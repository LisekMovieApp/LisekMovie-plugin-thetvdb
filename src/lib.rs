//! TheTVDB (v4 API) metadata provider extension for LisekMovie.
//!
//! Implements `lisek_plugin_api::MetadataProvider` (see that crate's own
//! doc comment for why this is a normal Cargo dependency compiled into
//! `lisek-server`, not a `.dll`/`.so` loaded at runtime) on top of a plain
//! HTTP client for TVDB's v4 API: authenticates with an API key to get a
//! short-lived bearer token, then searches for a TV series by name.
//!
//! Unlike TMDB, TVDB's v4 API is a two-step flow: `POST /login` exchanges
//! the admin-configured API key for a JWT, which every subsequent request
//! carries as a `Bearer` token. [`TvdbClient`] caches that token in memory
//! (behind a [`tokio::sync::Mutex`], since `search_series` can be called
//! concurrently) and logs in lazily on first use, rather than eagerly at
//! construction — a client built for a provider the admin has since
//! disabled should never make a network call at all. On a `401` from a
//! search (an expired or revoked token — TVDB's own docs describe tokens
//! as valid for roughly a month, not tracked precisely here since v4 never
//! actually returns an expiry timestamp to parse), the cached token is
//! dropped and one fresh login + retry is attempted before giving up.
//!
//! `base_url` is injectable so this crate's tests run against a local
//! `wiremock` server rather than the real `api4.thetvdb.com` — the
//! request/response shapes here follow TVDB's published v4 API
//! documentation; a first real scan with a configured key is what gives
//! that its final live confirmation.
//!
//! Films (Faza 18) use the same flow with `type=movie` searches,
//! `/movies/{id}` records and `{ movie }` remote ids.

//!
//! Faza 50: a match is read from `/series/{id}/extended` (or `/movies/…`)
//! with `meta=translations`: one request with the overview in every
//! language, genres, ids elsewhere, seasons and all pictures. The seasons
//! are those of TVDB's "official" (aired) order; each gets the poster
//! TVDB tags with its id. Schemas: <https://thetvdb.github.io/v4-api/>.

#![cfg_attr(
    not(test),
    warn(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use lisek_plugin_api::cache::Cache;
use lisek_plugin_api::{
    DirectId, MediaKind, MetadataProvider, MovieQuery, ProviderCandidate, ProviderEpisode,
    ProviderError, ProviderImage, ProviderMatch, ProviderSeason, ProviderSeasonDetails,
    SeriesQuery, extended, lenient, matching, net,
};
use serde::Deserialize;
use thiserror::Error;
use tokio::sync::Mutex;

const DEFAULT_BASE_URL: &str = "https://api4.thetvdb.com/v4";
/// Records sometimes carry a picture as a path of this host.
const ARTWORK_HOST: &str = "https://artworks.thetvdb.com";
/// Episodes come 500 to a page.
const MAX_EPISODE_PAGES: usize = 20;

#[derive(Debug, Error)]
pub enum TvdbError {
    #[error("request to TVDB failed: {0}")]
    Request(String),
    #[error("TVDB rejected the API key (unauthorized)")]
    Unauthorized,
    #[error("TVDB returned an unexpected response: {0}")]
    UnexpectedResponse(String),
    #[error("TVDB's request limit is reached")]
    RateLimited { retry_after: Option<Duration> },
}

/// Never the request's address.
impl From<reqwest::Error> for TvdbError {
    fn from(err: reqwest::Error) -> Self {
        net::request_error(err).into()
    }
}

impl From<ProviderError> for TvdbError {
    fn from(err: ProviderError) -> Self {
        match err {
            ProviderError::Request(msg) => TvdbError::Request(msg),
            ProviderError::Unauthorized => TvdbError::Unauthorized,
            ProviderError::UnexpectedResponse(msg) => TvdbError::UnexpectedResponse(msg),
            ProviderError::RateLimited { retry_after } => TvdbError::RateLimited { retry_after },
        }
    }
}

impl From<TvdbError> for ProviderError {
    fn from(err: TvdbError) -> Self {
        match err {
            TvdbError::Request(msg) => ProviderError::Request(msg),
            TvdbError::Unauthorized => ProviderError::Unauthorized,
            TvdbError::UnexpectedResponse(msg) => ProviderError::UnexpectedResponse(msg),
            TvdbError::RateLimited { retry_after } => ProviderError::RateLimited { retry_after },
        }
    }
}

/// One result of a search.
#[derive(Debug, Clone, PartialEq)]
pub struct TvdbSeriesMatch {
    pub tvdb_id: String,
    pub title: String,
    pub overview: String,
    /// The result's primary picture, a ready address.
    pub image_url: Option<String>,
    pub year: Option<i32>,
}

#[derive(Debug, Deserialize)]
struct LoginData {
    token: String,
}

/// Every answer wraps its content in `data`.
#[derive(Debug, Deserialize)]
struct DataResponse<T> {
    data: T,
}

#[derive(Debug, Deserialize)]
#[serde(bound = "T: serde::de::DeserializeOwned")]
struct ListResponse<T> {
    #[serde(default, deserialize_with = "lenient::list")]
    data: Vec<T>,
}

#[derive(Debug, Deserialize)]
struct RawSearchResult {
    #[serde(default, deserialize_with = "lenient::text")]
    tvdb_id: Option<String>,
    #[serde(default, deserialize_with = "lenient::text")]
    name: Option<String>,
    #[serde(default, deserialize_with = "lenient::list")]
    aliases: Vec<String>,
    /// Titles and overviews by language code.
    #[serde(default, deserialize_with = "lenient::object")]
    translations: Option<BTreeMap<String, Option<String>>>,
    #[serde(default, deserialize_with = "lenient::object")]
    overviews: Option<BTreeMap<String, Option<String>>>,
    #[serde(default, deserialize_with = "lenient::text")]
    overview: Option<String>,
    #[serde(default, deserialize_with = "lenient::text")]
    image_url: Option<String>,
    #[serde(default, deserialize_with = "lenient::text")]
    year: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct Named {
    #[serde(default, deserialize_with = "lenient::string")]
    name: String,
}

#[derive(Debug, Clone, Deserialize)]
struct RawRemoteId {
    #[serde(default, deserialize_with = "lenient::string")]
    id: String,
    #[serde(default, rename = "sourceName", deserialize_with = "lenient::string")]
    source_name: String,
}

#[derive(Debug, Clone, Deserialize)]
struct RawSeasonType {
    #[serde(default, deserialize_with = "lenient::int")]
    id: Option<u64>,
    #[serde(default, rename = "type", deserialize_with = "lenient::string")]
    kind: String,
}

#[derive(Debug, Clone, Deserialize)]
struct RawSeason {
    #[serde(default, deserialize_with = "lenient::int")]
    id: Option<u64>,
    #[serde(default, deserialize_with = "lenient::int")]
    number: Option<i32>,
    #[serde(default, deserialize_with = "lenient::text")]
    name: Option<String>,
    #[serde(default, deserialize_with = "lenient::text")]
    image: Option<String>,
    #[serde(default, deserialize_with = "lenient::text")]
    year: Option<String>,
    #[serde(default, rename = "type", deserialize_with = "lenient::object")]
    season_type: Option<RawSeasonType>,
}

/// `type` is one of `/artwork/types`: for series 1 banner, 2 poster, 3
/// background, 23 clear logo; for seasons 7 poster; for films 14 poster,
/// 15 background, 16 banner, 25 clear logo.
#[derive(Debug, Clone, Deserialize)]
struct RawArtwork {
    #[serde(default, deserialize_with = "lenient::text")]
    image: Option<String>,
    #[serde(default, deserialize_with = "lenient::text")]
    thumbnail: Option<String>,
    #[serde(default, deserialize_with = "lenient::text")]
    language: Option<String>,
    #[serde(default, deserialize_with = "lenient::float")]
    score: Option<f64>,
    #[serde(default, rename = "type", deserialize_with = "lenient::int")]
    kind: Option<u32>,
    #[serde(default, rename = "seasonId", deserialize_with = "lenient::int")]
    season_id: Option<u64>,
    #[serde(default, deserialize_with = "lenient::int")]
    width: Option<u32>,
    #[serde(default, deserialize_with = "lenient::int")]
    height: Option<u32>,
}

const SEASON_POSTER: u32 = 7;

#[derive(Debug, Clone, Deserialize)]
struct RawTranslation {
    #[serde(default, deserialize_with = "lenient::string")]
    language: String,
    #[serde(default, deserialize_with = "lenient::text")]
    name: Option<String>,
    #[serde(default, deserialize_with = "lenient::text")]
    overview: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct RawTranslations {
    #[serde(
        default,
        rename = "nameTranslations",
        deserialize_with = "lenient::list"
    )]
    names: Vec<RawTranslation>,
    #[serde(
        default,
        rename = "overviewTranslations",
        deserialize_with = "lenient::list"
    )]
    overviews: Vec<RawTranslation>,
}

/// `/series/{id}/extended?meta=translations`, `/movies/{id}/extended?…`.
#[derive(Debug, Clone, Deserialize)]
struct RawRecord {
    id: u64,
    #[serde(default, deserialize_with = "lenient::string")]
    name: String,
    #[serde(default, deserialize_with = "lenient::text")]
    overview: Option<String>,
    #[serde(default, deserialize_with = "lenient::text")]
    image: Option<String>,
    #[serde(default, deserialize_with = "lenient::text")]
    year: Option<String>,
    #[serde(
        default,
        rename = "originalLanguage",
        deserialize_with = "lenient::text"
    )]
    original_language: Option<String>,
    #[serde(default, deserialize_with = "lenient::list")]
    genres: Vec<Named>,
    #[serde(default, rename = "remoteIds", deserialize_with = "lenient::list")]
    remote_ids: Vec<RawRemoteId>,
    #[serde(
        default,
        rename = "defaultSeasonType",
        deserialize_with = "lenient::int"
    )]
    default_season_type: Option<u64>,
    #[serde(default, deserialize_with = "lenient::list")]
    seasons: Vec<RawSeason>,
    #[serde(default, deserialize_with = "lenient::list")]
    artworks: Vec<RawArtwork>,
    #[serde(default, deserialize_with = "lenient::object")]
    translations: Option<RawTranslations>,
    /// Everything not named above.
    #[serde(flatten)]
    rest: serde_json::Map<String, serde_json::Value>,
}

/// The kinds of `RawRecord::attach_extended`; all come with the record.
const EXTENDED: &[extended::Capability] = &[
    extended::free("videos"),
    extended::free("titles"),
    extended::free("characters"),
    extended::free("companies"),
    extended::free("content_ratings"),
    extended::free("external_links"),
    extended::free("images"),
    extended::free("facts"),
];

#[derive(Debug, Clone, Deserialize)]
struct RawEpisode {
    #[serde(default, rename = "seasonNumber", deserialize_with = "lenient::int")]
    season: Option<i32>,
    #[serde(default, deserialize_with = "lenient::int")]
    number: Option<i32>,
    #[serde(default, deserialize_with = "lenient::text")]
    name: Option<String>,
    #[serde(default, deserialize_with = "lenient::text")]
    overview: Option<String>,
    #[serde(default, deserialize_with = "lenient::int")]
    runtime: Option<u32>,
    #[serde(default, deserialize_with = "lenient::text")]
    image: Option<String>,
    #[serde(default, deserialize_with = "lenient::text")]
    aired: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RawEpisodePage {
    #[serde(default, deserialize_with = "lenient::list")]
    episodes: Vec<RawEpisode>,
}

#[derive(Debug, Deserialize)]
struct EpisodesResponse {
    data: RawEpisodePage,
    #[serde(default, deserialize_with = "lenient::object")]
    links: Option<RawLinks>,
}

#[derive(Debug, Deserialize)]
struct RawLinks {
    #[serde(default, deserialize_with = "lenient::text")]
    next: Option<String>,
}

/// `type=` of `/search` for an item kind.
fn search_type(kind: MediaKind) -> &'static str {
    match kind {
        MediaKind::Series => "series",
        MediaKind::Movie => "movie",
    }
}

/// The record collection of an item kind: `/series/{id}`, `/movies/{id}`.
fn record_path(kind: MediaKind) -> &'static str {
    match kind {
        MediaKind::Series => "series",
        MediaKind::Movie => "movies",
    }
}

/// Two-letter and TVDB's three-letter language codes.
const LANGUAGES: &[(&str, &str)] = &[
    ("en", "eng"),
    ("pl", "pol"),
    ("de", "deu"),
    ("fr", "fra"),
    ("es", "spa"),
    ("it", "ita"),
    ("cs", "ces"),
    ("sk", "slk"),
    ("ja", "jpn"),
    ("ko", "kor"),
    ("zh", "zho"),
    ("pt", "por"),
    ("ru", "rus"),
    ("uk", "ukr"),
    ("nl", "nld"),
    ("sv", "swe"),
    ("no", "nor"),
    ("da", "dan"),
    ("fi", "fin"),
    ("hu", "hun"),
    ("ro", "ron"),
    ("tr", "tur"),
    ("el", "ell"),
    ("he", "heb"),
    ("ar", "ara"),
];

/// TVDB names languages with three letters. Unknown ones read English.
fn tvdb_language(primary_language: &str) -> &'static str {
    let short = primary_language
        .split(['-', '_'])
        .next()
        .unwrap_or("")
        .to_ascii_lowercase();
    // Brazilian Portuguese is a language of its own there.
    if primary_language.eq_ignore_ascii_case("pt-br") {
        return "pt";
    }
    LANGUAGES
        .iter()
        .find(|(two, _)| *two == short)
        .map_or("eng", |(_, three)| three)
}

/// `pl` out of `pol`.
fn two_letters(tvdb: &str) -> Option<&'static str> {
    LANGUAGES
        .iter()
        .find(|(_, three)| *three == tvdb)
        .map(|(two, _)| *two)
}

fn year_of(text: Option<&str>) -> Option<i32> {
    let text = text?.trim();
    (text.len() == 4 && text.bytes().all(|b| b.is_ascii_digit())).then(|| text.parse().ok())?
}

/// A picture's address; TVDB answers some as paths of its artwork host.
fn picture(value: Option<&str>) -> Option<String> {
    let value = value?.trim();
    if value.is_empty() {
        None
    } else if value.starts_with("https://") || value.starts_with("http://") {
        Some(value.to_owned())
    } else {
        Some(format!("{ARTWORK_HOST}/{}", value.trim_start_matches('/')))
    }
}

/// The order pictures are chosen in: the language asked for, English,
/// without a language, the rest.
fn language_rank(language: Option<&str>, wanted: &str) -> u8 {
    match language {
        Some(l) if l == wanted => 0,
        Some("eng") => 1,
        None => 2,
        _ => 3,
    }
}

impl RawRecord {
    /// Pictures of one type (and season), the best first.
    fn pictures(&self, kind: u32, season_id: Option<u64>, wanted: &str) -> Vec<&RawArtwork> {
        let mut found: Vec<&RawArtwork> = self
            .artworks
            .iter()
            .filter(|a| {
                a.kind == Some(kind)
                    && a.image.is_some()
                    && (season_id.is_none() || a.season_id == season_id)
            })
            .collect();
        found.sort_by(|a, b| {
            language_rank(a.language.as_deref(), wanted)
                .cmp(&language_rank(b.language.as_deref(), wanted))
                .then(b.score.unwrap_or(0.0).total_cmp(&a.score.unwrap_or(0.0)))
        });
        found
    }

    fn picture(&self, kind: u32, wanted: &str) -> Option<String> {
        self.pictures(kind, None, wanted)
            .first()
            .and_then(|a| picture(a.image.as_deref()))
    }

    /// The seasons of the aired order (the one the scanner's S01E02
    /// follows); a record without it answers with its default order.
    fn official_seasons(&self) -> Vec<&RawSeason> {
        let of = |test: &dyn Fn(&RawSeasonType) -> bool| -> Vec<&RawSeason> {
            self.seasons
                .iter()
                .filter(|s| s.number.is_some() && s.season_type.as_ref().is_some_and(test))
                .collect()
        };
        let official = of(&|t| t.kind == "official");
        if official.is_empty() {
            of(&|t| t.id.is_some() && t.id == self.default_season_type)
        } else {
            official
        }
    }

    fn season(&self, season: &RawSeason, wanted: &str) -> Option<ProviderSeason> {
        let number = season.number?;
        let own = season.id.and_then(|id| {
            self.pictures(SEASON_POSTER, Some(id), wanted)
                .first()
                .and_then(|a| picture(a.image.as_deref()))
        });
        Some(ProviderSeason {
            number,
            name: season.name.clone(),
            overview: None,
            poster_url: own.or_else(|| picture(season.image.as_deref())),
            episode_count: None,
            air_year: year_of(season.year.as_deref()),
        })
    }

    fn translated<'a>(
        list: impl Fn(&'a RawTranslations) -> &'a [RawTranslation],
        value: impl Fn(&'a RawTranslation) -> Option<&'a String>,
        translations: Option<&'a RawTranslations>,
        language: &str,
    ) -> Option<String> {
        list(translations?)
            .iter()
            .find(|t| t.language == language)
            .and_then(value)
            .cloned()
    }

    fn overview_in(&self, language: &str) -> Option<String> {
        Self::translated(
            |t| &t.overviews,
            |t| t.overview.as_ref(),
            self.translations.as_ref(),
            language,
        )
    }

    fn name_in(&self, language: &str) -> Option<String> {
        Self::translated(
            |t| &t.names,
            |t| t.name.as_ref(),
            self.translations.as_ref(),
            language,
        )
    }

    fn remote_id(&self, source: &str) -> Option<&str> {
        self.remote_ids
            .iter()
            .find(|r| r.source_name.eq_ignore_ascii_case(source) && !r.id.trim().is_empty())
            .map(|r| r.id.trim())
    }

    /// What LisekMovie does not show yet, from the same request.
    fn attach_extended(&self, fields: &mut serde_json::Value) {
        use serde_json::{Value, json};
        let rest = |key: &str| self.rest.get(key).cloned().unwrap_or(Value::Null);
        let list = |key: &str, max: usize, keys: &[&str]| -> Value {
            let items = rest(key).as_array().cloned().unwrap_or_default();
            items
                .iter()
                .take(max)
                .map(|i| {
                    Value::Object(
                        keys.iter()
                            .filter_map(|k| Some(((*k).to_owned(), i.get(k)?.clone())))
                            .collect(),
                    )
                })
                .collect()
        };
        extended::attach(
            fields,
            "videos",
            list("trailers", 20, &["name", "url", "language", "runtime"]),
        );
        extended::attach(
            fields,
            "characters",
            list(
                "characters",
                40,
                &[
                    "name",
                    "peopleId",
                    "personName",
                    "peopleType",
                    "image",
                    "personImgURL",
                    "sort",
                ],
            ),
        );
        extended::attach(
            fields,
            "content_ratings",
            list("contentRatings", 40, &["name", "country", "fullname"]),
        );
        extended::attach(
            fields,
            "companies",
            list("companies", 20, &["name", "country", "companyType"]),
        );
        let names = self.translations.iter().flat_map(|t| &t.names);
        extended::attach(
            fields,
            "titles",
            json!({
                "aliases": rest("aliases"),
                "translations": names.map(|n| json!({ "language": n.language, "title": n.name })).collect::<Vec<_>>(),
            }),
        );
        extended::attach(
            fields,
            "external_links",
            json!(
                self.remote_ids
                    .iter()
                    .map(|r| json!({ "site": r.source_name, "id": r.id }))
                    .collect::<Vec<_>>()
            ),
        );
        // Addresses only: the ten best pictures of each type of the title.
        let mut seen: BTreeMap<u32, usize> = BTreeMap::new();
        let mut pictures: Vec<&RawArtwork> = self
            .artworks
            .iter()
            .filter(|a| a.season_id.is_none())
            .collect();
        pictures.sort_by(|a, b| b.score.unwrap_or(0.0).total_cmp(&a.score.unwrap_or(0.0)));
        pictures.retain(|a| {
            let count = seen.entry(a.kind.unwrap_or(0)).or_default();
            *count += 1;
            a.kind.is_some() && *count <= 10
        });
        extended::attach(fields, "images", json!(pictures
            .iter()
            .map(|a| json!({ "type": a.kind, "url": picture(a.image.as_deref()), "language": a.language, "width": a.width, "height": a.height }))
            .collect::<Vec<_>>()));
        extended::attach(
            fields,
            "facts",
            json!({
                "status": rest("status").get("name"), "first_aired": rest("firstAired"), "last_aired": rest("lastAired"),
                "next_aired": rest("nextAired"), "average_runtime": rest("averageRuntime"), "airs_time": rest("airsTime"),
                "airs_days": rest("airsDays"), "network": rest("originalNetwork").get("name"), "country": rest("originalCountry"),
                "budget": rest("budget"), "box_office": rest("boxOffice"),
            }),
        );
    }

    /// `with_title`: a lookup by id answers the title in any case, a scan
    /// only when TVDB has it in the language asked for.
    fn into_match(self, kind: MediaKind, language: &str, with_title: bool) -> ProviderMatch {
        let overview = self
            .overview_in(language)
            .or_else(|| self.overview_in("eng"))
            .or_else(|| self.overview.clone())
            .unwrap_or_default();
        let mut fields =
            serde_json::json!({ "tvdb_id": self.id.to_string(), "overview": overview });
        let translated = self.name_in(language);
        let title = translated.or_else(|| {
            with_title
                .then(|| self.name_in("eng").unwrap_or_else(|| self.name.clone()))
                .filter(|t| !t.is_empty())
        });
        if let Some(title) = title {
            fields["title"] = title.into();
        }
        if !self.name.is_empty() {
            fields["original_title"] = self.name.clone().into();
        }
        if let Some(year) = year_of(self.year.as_deref()) {
            fields["year"] = year.into();
        }
        if let Some(original) = self.original_language.as_deref().and_then(two_letters) {
            fields["original_language"] = original.into();
        }
        let genres: Vec<&str> = self
            .genres
            .iter()
            .map(|g| g.name.as_str())
            .filter(|g| !g.is_empty())
            .collect();
        if !genres.is_empty() {
            fields["genres"] = genres.into();
        }
        if let Some(imdb) = self.remote_id("IMDB").filter(|id| id.starts_with("tt")) {
            fields["imdb_id"] = imdb.into();
        }
        self.attach_extended(&mut fields);
        let (poster, background, banner, logo) = match kind {
            MediaKind::Series => (2, 3, 1, 23),
            MediaKind::Movie => (14, 15, 16, 25),
        };
        // The best poster by language; the record's own picture otherwise.
        let poster_url = self
            .picture(poster, language)
            .or_else(|| picture(self.image.as_deref()));
        let mut seasons: Vec<ProviderSeason> = self
            .official_seasons()
            .into_iter()
            .filter_map(|s| self.season(s, language))
            .collect();
        seasons.sort_by_key(|s| s.number);
        seasons.dedup_by_key(|s| s.number);
        ProviderMatch {
            poster_url,
            backdrop_url: self.picture(background, language),
            logo_url: self.picture(logo, language),
            banner_url: self.picture(banner, language),
            people: None,
            seasons,
            fields,
        }
    }
}

/// A match with only what the search told: the record could not be read.
fn match_from_search(m: &TvdbSeriesMatch) -> ProviderMatch {
    ProviderMatch {
        poster_url: m.image_url.clone(),
        backdrop_url: None,
        logo_url: None,
        banner_url: None,
        people: None,
        seasons: Vec::new(),
        fields: serde_json::json!({ "tvdb_id": m.tvdb_id, "overview": m.overview }),
    }
}

/// A search result as the plugin uses it, and every title it goes by.
struct Hit {
    found: TvdbSeriesMatch,
    titles: Vec<String>,
}

/// `None` for a result without an id or a name.
fn hit(raw: RawSearchResult, language: &str) -> Option<Hit> {
    let name = raw.name?;
    let in_language = |map: &Option<BTreeMap<String, Option<String>>>, code: &str| {
        map.as_ref()
            .and_then(|m| m.get(code))
            .cloned()
            .flatten()
            .filter(|t| !t.trim().is_empty())
    };
    let mut titles = vec![name.clone()];
    titles.extend(raw.aliases);
    titles.extend(
        raw.translations
            .iter()
            .flat_map(|m| m.values().flatten().cloned()),
    );
    let overview = in_language(&raw.overviews, language)
        .or(raw.overview)
        .or_else(|| in_language(&raw.overviews, "eng"))
        .unwrap_or_default();
    Some(Hit {
        found: TvdbSeriesMatch {
            tvdb_id: raw.tvdb_id?,
            title: in_language(&raw.translations, language).unwrap_or(name),
            overview,
            image_url: picture(raw.image_url.as_deref()),
            year: year_of(raw.year.as_deref()),
        },
        titles,
    })
}

pub struct TvdbClient {
    api_key: String,
    base_url: String,
    http: reqwest::Client,
    token: Mutex<Option<String>>,
    /// Records and episode lists of the last titles: a series with many
    /// seasons asks about each of them in turn.
    records: Cache<Arc<RawRecord>>,
    episodes: Cache<Arc<Vec<RawEpisode>>>,
}

impl TvdbClient {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self::with_base_url(api_key, DEFAULT_BASE_URL)
    }

    /// Same as [`TvdbClient::new`] but pointed at a caller-chosen base URL —
    /// how this crate's own tests substitute a local mock server; real
    /// callers should always use [`TvdbClient::new`].
    pub fn with_base_url(api_key: impl Into<String>, base_url: impl Into<String>) -> Self {
        let ten_minutes = Duration::from_secs(600);
        Self {
            api_key: api_key.into(),
            base_url: base_url.into(),
            http: net::client(),
            token: Mutex::new(None),
            records: Cache::new(ten_minutes, 8),
            episodes: Cache::new(ten_minutes, 8),
        }
    }

    async fn login(&self) -> Result<String, TvdbError> {
        let response = self
            .http
            .post(format!("{}/login", self.base_url))
            .json(&login_body(&self.api_key))
            .send()
            .await?;
        let response = net::check(response)?
            .ok_or_else(|| TvdbError::UnexpectedResponse("no login endpoint".to_string()))?;
        let body: DataResponse<LoginData> = net::json(response).await?;
        Ok(body.data.token)
    }

    async fn ensure_token(&self) -> Result<String, TvdbError> {
        let mut cached = self.token.lock().await;
        if let Some(token) = cached.as_ref() {
            return Ok(token.clone());
        }
        let fresh = self.login().await?;
        *cached = Some(fresh.clone());
        Ok(fresh)
    }

    /// Drops `used` when it is still the kept token: of several requests
    /// refused at once only the first one logs in again.
    async fn clear_token(&self, used: &str) {
        let mut cached = self.token.lock().await;
        if cached.as_deref() == Some(used) {
            *cached = None;
        }
    }

    /// One authorized GET, retried once with a fresh login after a 401 (an
    /// expired or revoked token). `Ok(None)` for a 404.
    async fn get_json<T: serde::de::DeserializeOwned>(
        &self,
        path: &str,
        query: &[(&str, &str)],
    ) -> Result<Option<T>, TvdbError> {
        let send = |token: String| {
            self.http
                .get(format!("{}{path}", self.base_url))
                .bearer_auth(token)
                .query(query)
                .send()
        };
        let token = self.ensure_token().await?;
        let mut response = send(token.clone()).await?;
        if response.status() == reqwest::StatusCode::UNAUTHORIZED {
            self.clear_token(&token).await;
            response = send(self.ensure_token().await?).await?;
        }
        match net::check(response)? {
            Some(response) => Ok(Some(net::json(response).await?)),
            None => Ok(None),
        }
    }

    async fn hits(
        &self,
        kind: MediaKind,
        title: &str,
        year: Option<i32>,
        language: &str,
    ) -> Result<Vec<Hit>, TvdbError> {
        let year = year.map(|y| y.to_string());
        let mut query = vec![("query", title), ("type", search_type(kind))];
        if let Some(year) = year.as_deref() {
            query.push(("year", year));
        }
        let body: Option<ListResponse<RawSearchResult>> = self.get_json("/search", &query).await?;
        Ok(body
            .map(|b| b.data)
            .unwrap_or_default()
            .into_iter()
            .filter_map(|raw| hit(raw, language))
            .collect())
    }

    /// Every result of one kind (`type=series` or `type=movie`) for one
    /// exact query, best first.
    pub async fn search_results(
        &self,
        kind: MediaKind,
        title: &str,
        year: Option<i32>,
        language: &str,
    ) -> Result<Vec<TvdbSeriesMatch>, TvdbError> {
        Ok(self
            .hits(kind, title, year, language)
            .await?
            .into_iter()
            .map(|h| h.found)
            .collect())
    }

    /// The best title for a scanned one, across an increasingly loose
    /// cascade of queries ([`lisek_plugin_api::query_candidates`]), with
    /// the year first and then without it; the result is chosen by
    /// [`matching::best`].
    async fn best(
        &self,
        kind: MediaKind,
        title: &str,
        year: Option<i32>,
        language: &str,
    ) -> Result<Option<TvdbSeriesMatch>, TvdbError> {
        for candidate in lisek_plugin_api::query_candidates(title) {
            let years = if year.is_some() {
                vec![year, None]
            } else {
                vec![None]
            };
            for asked in years {
                let hits = self.hits(kind, &candidate, asked, language).await?;
                let known: Vec<_> = hits
                    .iter()
                    .map(|h| (h.titles.iter().map(String::as_str).collect(), h.found.year))
                    .collect();
                let best = matching::best(title, year, &candidate, &known);
                if let Some(found) = best.and_then(|i| hits.into_iter().nth(i)) {
                    return Ok(Some(found.found));
                }
            }
        }
        Ok(None)
    }

    pub async fn search_series(&self, title: &str) -> Result<Option<TvdbSeriesMatch>, TvdbError> {
        self.best(MediaKind::Series, title, None, "eng").await
    }

    pub async fn search_movie(
        &self,
        title: &str,
        year: Option<i32>,
    ) -> Result<Option<TvdbSeriesMatch>, TvdbError> {
        self.best(MediaKind::Movie, title, year, "eng").await
    }

    /// One series (`/series/{id}/extended`) or film (`/movies/{id}/extended`)
    /// with every translation. `Ok(None)` for an unknown id.
    async fn record(
        &self,
        kind: MediaKind,
        tvdb_id: &str,
    ) -> Result<Option<Arc<RawRecord>>, TvdbError> {
        let path = format!("/{}/{tvdb_id}/extended", record_path(kind));
        if let Some(kept) = self.records.get(&path) {
            return Ok(Some(kept));
        }
        let body: Option<DataResponse<RawRecord>> =
            self.get_json(&path, &[("meta", "translations")]).await?;
        let record = body.map(|b| Arc::new(b.data));
        if let Some(record) = &record {
            self.records.put(&path, record.clone());
        }
        Ok(record)
    }

    /// Every episode of a series in the aired order, in one language.
    async fn all_episodes(
        &self,
        tvdb_id: &str,
        language: &str,
    ) -> Result<Arc<Vec<RawEpisode>>, TvdbError> {
        let path = format!("/series/{tvdb_id}/episodes/official/{language}");
        if let Some(kept) = self.episodes.get(&path) {
            return Ok(kept);
        }
        let mut episodes = Vec::new();
        for page in 0..MAX_EPISODE_PAGES {
            let page = page.to_string();
            let Some(body): Option<EpisodesResponse> =
                self.get_json(&path, &[("page", page.as_str())]).await?
            else {
                break;
            };
            let empty = body.data.episodes.is_empty();
            episodes.extend(body.data.episodes);
            if empty || body.links.and_then(|l| l.next).is_none() {
                break;
            }
        }
        let episodes = Arc::new(episodes);
        self.episodes.put(&path, episodes.clone());
        Ok(episodes)
    }

    /// The episodes of one season in `language`, with English where a
    /// title or overview is not translated.
    async fn season_episodes(
        &self,
        tvdb_id: &str,
        season: i32,
        language: &str,
    ) -> Result<Vec<ProviderEpisode>, TvdbError> {
        fn of_season(all: &[RawEpisode], season: i32) -> BTreeMap<i32, ProviderEpisode> {
            all.iter()
                .filter(|e| e.season == Some(season))
                .filter_map(|e| {
                    let number = e.number.filter(|n| *n >= 0)?;
                    let episode = ProviderEpisode {
                        season,
                        episode: number,
                        title: e.name.clone(),
                        overview: e.overview.clone(),
                        runtime_minutes: e.runtime.filter(|m| *m > 0),
                        // TVDB v4 has no episode score.
                        rating: None,
                        still_url: picture(e.image.as_deref()),
                        air_date: e.aired.clone().filter(|d| d.len() == 10),
                    };
                    Some((number, episode))
                })
                .collect()
        }
        let mut episodes = of_season(&self.all_episodes(tvdb_id, language).await?, season);
        let incomplete = episodes.is_empty()
            || episodes
                .values()
                .any(|e| e.title.is_none() || e.overview.is_none());
        if incomplete && language != "eng" {
            for (number, english) in of_season(&self.all_episodes(tvdb_id, "eng").await?, season) {
                let own = episodes.entry(number).or_insert_with(|| english.clone());
                own.title = own.title.take().or(english.title);
                own.overview = own.overview.take().or(english.overview);
            }
        }
        Ok(episodes.into_values().collect())
    }

    /// The TVDB id of the series or film with this IMDb id
    /// (`/search/remoteid/{id}` answers `{ series }` or `{ movie }`
    /// records). `Ok(None)`: TVDB has none of that kind for it.
    pub async fn id_by_imdb_id(
        &self,
        kind: MediaKind,
        imdb_id: &str,
    ) -> Result<Option<String>, TvdbError> {
        #[derive(Deserialize)]
        struct Record {
            id: u64,
        }
        #[derive(Deserialize)]
        struct RemoteResult {
            #[serde(default, deserialize_with = "lenient::object")]
            series: Option<Record>,
            #[serde(default, deserialize_with = "lenient::object")]
            movie: Option<Record>,
        }
        if !imdb_id.bytes().all(|b| b.is_ascii_alphanumeric()) {
            return Ok(None);
        }
        let body: Option<ListResponse<RemoteResult>> = self
            .get_json(&format!("/search/remoteid/{imdb_id}"), &[])
            .await?;
        Ok(body
            .and_then(|b| {
                b.data.into_iter().find_map(|r| match kind {
                    MediaKind::Series => r.series,
                    MediaKind::Movie => r.movie,
                })
            })
            .map(|record| record.id.to_string()))
    }
}

/// The [`lisek_plugin_api::MetadataProvider`] implementation `lisek-
/// server`'s provider registry constructs one of per API key and keeps:
/// one login and one connection pool for its life.
pub struct TvdbProvider {
    client: TvdbClient,
}

/// An id that can go into an address.
fn numeric(id: &str) -> Option<&str> {
    let id = id.trim();
    (!id.is_empty() && id.len() <= 12 && id.bytes().all(|b| b.is_ascii_digit())).then_some(id)
}

impl TvdbProvider {
    pub fn new(api_key: impl Into<String>) -> Self {
        Self::with_base_url(api_key, DEFAULT_BASE_URL)
    }

    /// Tests point the provider at a mock server.
    pub fn with_base_url(api_key: impl Into<String>, base_url: impl Into<String>) -> Self {
        Self {
            client: TvdbClient::with_base_url(api_key, base_url),
        }
    }

    /// Search, then the whole record of what was found. A record that
    /// cannot be read leaves what the search told.
    async fn find(
        &self,
        kind: MediaKind,
        title: &str,
        year: Option<i32>,
        primary_language: &str,
    ) -> Result<Option<ProviderMatch>, ProviderError> {
        let language = tvdb_language(primary_language);
        let Some(found) = self.client.best(kind, title, year, language).await? else {
            return Ok(None);
        };
        let record = match numeric(&found.tvdb_id) {
            Some(id) => self.client.record(kind, id).await,
            None => Ok(None),
        };
        match record {
            Ok(Some(record)) => Ok(Some(
                record.as_ref().clone().into_match(kind, language, false),
            )),
            Err(err @ TvdbError::RateLimited { .. }) => Err(err.into()),
            Ok(None) | Err(_) => Ok(Some(match_from_search(&found))),
        }
    }
}

#[async_trait]
impl MetadataProvider for TvdbProvider {
    fn provider_key(&self) -> &'static str {
        "tvdb"
    }

    /// Films through `/search?type=movie` (Faza 18; earlier versions
    /// answered series only).
    async fn find_movie(
        &self,
        query: &MovieQuery<'_>,
        primary_language: &str,
    ) -> Result<Option<ProviderMatch>, ProviderError> {
        self.find(MediaKind::Movie, query.title, query.year, primary_language)
            .await
    }

    async fn find_series(
        &self,
        query: &SeriesQuery<'_>,
        primary_language: &str,
    ) -> Result<Option<ProviderMatch>, ProviderError> {
        self.find(MediaKind::Series, query.title, None, primary_language)
            .await
    }

    async fn search(
        &self,
        kind: MediaKind,
        title: &str,
        year: Option<i32>,
        primary_language: &str,
    ) -> Result<Vec<ProviderCandidate>, ProviderError> {
        Ok(self
            .client
            .search_results(kind, title, year, tvdb_language(primary_language))
            .await?
            .into_iter()
            .take(10)
            .map(|m| ProviderCandidate {
                provider_id: m.tvdb_id,
                title: m.title,
                year: m.year,
                overview: m.overview,
                poster_url: m.image_url,
            })
            .collect())
    }

    /// A series id at `/series/{id}`, a film id at `/movies/{id}`.
    async fn lookup(
        &self,
        kind: MediaKind,
        provider_id: &str,
        primary_language: &str,
    ) -> Result<Option<ProviderMatch>, ProviderError> {
        let Some(id) = numeric(provider_id) else {
            return Ok(None);
        };
        let record = self.client.record(kind, id).await?;
        Ok(record.map(|r| {
            r.as_ref()
                .clone()
                .into_match(kind, tvdb_language(primary_language), true)
        }))
    }

    /// TVDB ids as they are, IMDb ids through TVDB's remote ids — series
    /// or films, as asked.
    async fn lookup_by_id(
        &self,
        kind: MediaKind,
        id: &DirectId,
        primary_language: &str,
    ) -> Result<Option<ProviderCandidate>, ProviderError> {
        let tvdb_id = match id {
            DirectId::Numeric(own) => own.clone(),
            DirectId::Imdb(imdb) => match self.client.id_by_imdb_id(kind, imdb).await? {
                Some(found) => found,
                None => return Ok(None),
            },
        };
        Ok(self
            .lookup(kind, &tvdb_id, primary_language)
            .await?
            .and_then(|matched| ProviderCandidate::from_match(&tvdb_id, &matched)))
    }

    async fn season_episodes(
        &self,
        series_id: &str,
        season: i32,
        primary_language: &str,
    ) -> Result<Vec<ProviderEpisode>, ProviderError> {
        match numeric(series_id) {
            Some(id) => Ok(self
                .client
                .season_episodes(id, season, tvdb_language(primary_language))
                .await?),
            None => Ok(Vec::new()),
        }
    }

    /// The season from the series record and its episodes. Both are kept
    /// for ten minutes: the next season of the series costs no request.
    async fn season_details(
        &self,
        series_id: &str,
        season: i32,
        primary_language: &str,
    ) -> Result<ProviderSeasonDetails, ProviderError> {
        let Some(id) = numeric(series_id) else {
            return Ok(ProviderSeasonDetails::default());
        };
        let language = tvdb_language(primary_language);
        let Some(record) = self.client.record(MediaKind::Series, id).await? else {
            return Ok(ProviderSeasonDetails::default());
        };
        let found = record
            .official_seasons()
            .into_iter()
            .find(|s| s.number == Some(season))
            .and_then(|s| record.season(s, language));
        let episodes = self.client.season_episodes(id, season, language).await?;
        let season = found.map(|s| ProviderSeason {
            episode_count: i32::try_from(episodes.len()).ok().filter(|n| *n > 0),
            ..s
        });
        Ok(ProviderSeasonDetails { season, episodes })
    }

    async fn season_posters(
        &self,
        series_id: &str,
        season: i32,
        primary_language: &str,
    ) -> Result<Vec<ProviderImage>, ProviderError> {
        let Some(id) = numeric(series_id) else {
            return Ok(Vec::new());
        };
        let Some(record) = self.client.record(MediaKind::Series, id).await? else {
            return Ok(Vec::new());
        };
        let found = record
            .official_seasons()
            .into_iter()
            .find(|s| s.number == Some(season));
        let Some(season_id) = found.and_then(|s| s.id) else {
            return Ok(Vec::new());
        };
        Ok(record
            .pictures(
                SEASON_POSTER,
                Some(season_id),
                tvdb_language(primary_language),
            )
            .into_iter()
            .filter_map(|a| {
                Some(ProviderImage {
                    url: picture(a.image.as_deref())?,
                    preview_url: picture(a.thumbnail.as_deref()),
                    language: a
                        .language
                        .as_deref()
                        .map(|l| two_letters(l).unwrap_or(l).to_owned()),
                    score: a.score,
                    width: a.width,
                    height: a.height,
                })
            })
            .collect())
    }

    fn capabilities(&self) -> &'static [extended::Capability] {
        EXTENDED
    }

    /// A login checks the key.
    async fn check(&self) -> Result<(), ProviderError> {
        self.client.login().await?;
        Ok(())
    }
}

/// `POST /login`: the project's key, for a user-supported key with the
/// subscriber's PIN, entered as `key:PIN`.
fn login_body(api_key: &str) -> serde_json::Value {
    match api_key.trim().split_once(':') {
        Some((key, pin)) => serde_json::json!({ "apikey": key.trim(), "pin": pin.trim() }),
        None => serde_json::json!({ "apikey": api_key.trim() }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// <https://github.com/thetvdb/v4-api>: a user-supported key needs `pin`.
    #[test]
    fn a_user_supported_key_logs_in_with_its_pin() {
        assert_eq!(login_body("k"), serde_json::json!({ "apikey": "k" }));
        assert_eq!(
            login_body("k:1234"),
            serde_json::json!({ "apikey": "k", "pin": "1234" })
        );
    }

    use wiremock::matchers::{header, method, path, query_param};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn login_mock_success() -> ResponseTemplate {
        ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "status": "success",
            "data": { "token": "test-jwt-token" }
        }))
    }

    #[tokio::test]
    async fn search_series_logs_in_then_searches_with_the_bearer_token() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/login"))
            .respond_with(login_mock_success())
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/search"))
            // Normalized (lowercased) by `query_candidates` before this
            // client ever sees it — see `lisek-plugin-api`'s own tests.
            .and(query_param("query", "breaking bad"))
            .and(query_param("type", "series"))
            .and(header("Authorization", "Bearer test-jwt-token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "status": "success",
                "data": [{
                    "tvdb_id": "81189",
                    "name": "Breaking Bad",
                    "overview": "A high school chemistry teacher...",
                    "image_url": "https://artworks.thetvdb.com/banners/posters/81189-1.jpg",
                    "year": "2008"
                }]
            })))
            .mount(&server)
            .await;

        let client = TvdbClient::with_base_url("test-key", server.uri());
        let result = client.search_series("Breaking Bad").await.unwrap();

        assert_eq!(
            result,
            Some(TvdbSeriesMatch {
                tvdb_id: "81189".to_string(),
                title: "Breaking Bad".to_string(),
                overview: "A high school chemistry teacher...".to_string(),
                image_url: Some(
                    "https://artworks.thetvdb.com/banners/posters/81189-1.jpg".to_string()
                ),
                year: Some(2008),
            })
        );
    }

    #[tokio::test]
    async fn search_series_reuses_a_cached_token_without_logging_in_again() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/login"))
            .respond_with(login_mock_success())
            .expect(1) // exactly once — the second search must not log in again
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/search"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({ "data": [] })),
            )
            .mount(&server)
            .await;

        let client = TvdbClient::with_base_url("test-key", server.uri());
        client.search_series("Show One").await.unwrap();
        client.search_series("Show Two").await.unwrap();
        // wiremock's `.expect(1)` above is verified when `server` drops at
        // the end of the test; reaching this point without a panic from
        // that verification is the assertion.
    }

    #[tokio::test]
    async fn search_series_retries_once_after_a_401_with_a_fresh_login() {
        let server = MockServer::start().await;
        // First login hands out a token that the search endpoint will then
        // reject once (simulating an expired/stale cached token), forcing
        // exactly one re-login before the search succeeds.
        Mock::given(method("POST"))
            .and(path("/login"))
            .respond_with(login_mock_success())
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/search"))
            .and(header("Authorization", "Bearer test-jwt-token"))
            .respond_with(ResponseTemplate::new(401))
            .up_to_n_times(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/search"))
            .and(header("Authorization", "Bearer test-jwt-token"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({ "data": [] })),
            )
            .mount(&server)
            .await;

        let client = TvdbClient::with_base_url("test-key", server.uri());
        let result = client.search_series("Some Show").await;
        assert_eq!(result.unwrap(), None);
    }

    #[tokio::test]
    async fn search_series_falls_back_to_the_first_two_words_once_the_full_title_finds_nothing() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/login"))
            .respond_with(login_mock_success())
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/search"))
            .and(query_param("query", "a very obscure show title"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({ "data": [] })),
            )
            .mount(&server)
            .await;
        // "a very" — the first two words — is what actually finds it.
        Mock::given(method("GET"))
            .and(path("/search"))
            .and(query_param("query", "a very"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [{
                    "tvdb_id": "12345",
                    "name": "A Very Obscure Show",
                    "overview": "It exists.",
                    "image_url": "https://artworks.thetvdb.com/banners/posters/12345-1.jpg",
                    "year": "2019"
                }]
            })))
            .mount(&server)
            .await;

        let client = TvdbClient::with_base_url("test-key", server.uri());
        let result = client
            .search_series("A Very Obscure Show Title")
            .await
            .unwrap();

        assert_eq!(result.map(|m| m.tvdb_id), Some("12345".to_string()));
    }

    #[tokio::test]
    async fn login_failure_is_reported_as_unauthorized() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/login"))
            .respond_with(ResponseTemplate::new(401))
            .mount(&server)
            .await;

        let client = TvdbClient::with_base_url("bad-key", server.uri());
        let result = client.search_series("Anything").await;
        assert!(matches!(result, Err(TvdbError::Unauthorized)));
    }

    #[tokio::test]
    async fn search_series_returns_none_when_tvdb_finds_nothing() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/login"))
            .respond_with(login_mock_success())
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/search"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({ "data": [] })),
            )
            .mount(&server)
            .await;

        let client = TvdbClient::with_base_url("test-key", server.uri());
        let result = client.search_series("Nonexistent Show Xyz").await.unwrap();
        assert_eq!(result, None);
    }

    #[test]
    fn provider_key_is_tvdb() {
        assert_eq!(TvdbProvider::new("k").provider_key(), "tvdb");
    }

    #[tokio::test]
    async fn fix_match_search_and_lookup_by_id() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/login"))
            .respond_with(login_mock_success())
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/search"))
            .and(query_param("query", "Inazuma Eleven"))
            .and(query_param("year", "2008"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [
                    { "tvdb_id": "81797", "name": "Inazuma Eleven", "year": "2008", "image_url": "https://img/ie.jpg" },
                    { "name": "no id, skipped" }
                ]
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/series/81797/extended"))
            .and(header("Authorization", "Bearer test-jwt-token"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": { "id": 81797, "name": "Inazuma Eleven", "image": "https://img/ie.jpg", "year": "2008",
                    "translations": { "overviewTranslations": [{ "language": "eng", "overview": "Soccer!" }] } }
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/series/1/extended"))
            .respond_with(ResponseTemplate::new(404))
            .mount(&server)
            .await;

        let provider = TvdbProvider::with_base_url("k", server.uri());
        let found = provider
            .search(MediaKind::Series, "Inazuma Eleven", Some(2008), "pl")
            .await
            .unwrap();
        assert_eq!(found.len(), 1);
        assert_eq!(
            (found[0].provider_id.as_str(), found[0].year),
            ("81797", Some(2008))
        );
        assert!(
            provider
                .search(MediaKind::Movie, "x", None, "pl")
                .await
                .unwrap()
                .is_empty()
        );

        let matched = provider
            .lookup(MediaKind::Series, "81797", "pl")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(matched.fields["title"], "Inazuma Eleven");
        assert_eq!(matched.fields["overview"], "Soccer!");
        assert_eq!(matched.fields["year"], 2008);
        assert_eq!(matched.poster_url.as_deref(), Some("https://img/ie.jpg"));
        assert!(
            provider
                .lookup(MediaKind::Series, "1", "pl")
                .await
                .unwrap()
                .is_none()
        );
        assert!(
            provider
                .lookup(MediaKind::Series, "../x", "pl")
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn an_imdb_id_is_resolved_through_the_remote_ids() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/login"))
            .respond_with(login_mock_success())
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/search/remoteid/tt0903747"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [{ "series": { "id": 81189, "name": "Breaking Bad" } }]
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/search/remoteid/tt0000001"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({ "data": [] })),
            )
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/series/81189/extended"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": { "id": 81189, "name": "Breaking Bad", "year": "2008" }
            })))
            .mount(&server)
            .await;

        let provider = TvdbProvider::with_base_url("k", server.uri());
        let found = provider
            .lookup_by_id(MediaKind::Series, &DirectId::Imdb("tt0903747".into()), "pl")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            (found.provider_id.as_str(), found.title.as_str(), found.year),
            ("81189", "Breaking Bad", Some(2008))
        );
        let unknown = DirectId::Imdb("tt0000001".into());
        assert!(
            provider
                .lookup_by_id(MediaKind::Series, &unknown, "pl")
                .await
                .unwrap()
                .is_none()
        );
        // Films are not looked up on TVDB.
        let movie = DirectId::Imdb("tt0903747".into());
        assert!(
            provider
                .lookup_by_id(MediaKind::Movie, &movie, "pl")
                .await
                .unwrap()
                .is_none()
        );
    }

    #[tokio::test]
    async fn films_use_the_movie_endpoints() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/login"))
            .respond_with(login_mock_success())
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/search"))
            .and(query_param("type", "movie"))
            .and(query_param("query", "dune"))
            .and(query_param("year", "2021"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(serde_json::json!({ "data": [] })),
            )
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/search"))
            .and(query_param("type", "movie"))
            .and(query_param("query", "dune"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [{ "tvdb_id": "375507", "name": "Dune", "year": "2021", "image_url": "https://img/dune.jpg", "overview": "Arrakis." }]
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/movies/375507/extended"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": { "id": 375507, "name": "Dune", "image": "https://img/dune.jpg", "year": "2021",
                    "translations": { "nameTranslations": [{ "language": "pol", "name": "Diuna" }],
                        "overviewTranslations": [{ "language": "pol", "overview": "Diuna." }, { "language": "eng", "overview": "Arrakis." }] } }
            })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/search/remoteid/tt1160419"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "data": [{ "movie": { "id": 375507 } }]
            })))
            .mount(&server)
            .await;
        let provider = TvdbProvider::with_base_url("k", server.uri());

        // The scanner: the year finds nothing, the search without it does.
        let matched = provider
            .find_movie(
                &MovieQuery {
                    title: "Dune",
                    year: Some(2021),
                },
                "pl",
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            (
                matched.fields["tvdb_id"].as_str(),
                matched.fields["overview"].as_str()
            ),
            (Some("375507"), Some("Diuna."))
        );

        let found = provider
            .search(MediaKind::Movie, "dune", None, "pl")
            .await
            .unwrap();
        assert_eq!(
            (found[0].provider_id.as_str(), found[0].year),
            ("375507", Some(2021))
        );

        // Fix match with the TVDB film id (and with its IMDb id).
        let by_id = provider
            .lookup_by_id(MediaKind::Movie, &DirectId::Numeric("375507".into()), "pl")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            (by_id.title.as_str(), by_id.year, by_id.overview.as_str()),
            ("Diuna", Some(2021), "Diuna.")
        );
        let by_imdb = provider
            .lookup_by_id(MediaKind::Movie, &DirectId::Imdb("tt1160419".into()), "pl")
            .await
            .unwrap()
            .unwrap();
        assert_eq!(by_imdb.provider_id, "375507");
        // The same number is no series.
        assert!(
            provider
                .lookup(MediaKind::Series, "375507", "pl")
                .await
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn languages_map_to_tvdb_codes() {
        assert_eq!(tvdb_language("pl"), "pol");
        assert_eq!(tvdb_language("pt-BR"), "pt");
        assert_eq!(tvdb_language("xx"), "eng");
    }

    /// Field names after <https://thetvdb.github.io/v4-api/> (SeriesExtendedRecord,
    /// SeasonBaseRecord, ArtworkBaseRecord, EpisodeBaseRecord).
    fn record_body() -> serde_json::Value {
        serde_json::json!({ "data": {
            "id": 81189, "name": "Breaking Bad", "image": "https://artworks.thetvdb.com/s.jpg", "year": "2008",
            "originalLanguage": "eng", "defaultSeasonType": 1,
            "genres": [{ "id": 12, "name": "Drama", "slug": "drama" }, { "id": 1 }],
            "status": { "id": 2, "name": "Ended" },
            "trailers": [{ "id": 1, "name": "Trailer", "url": "https://youtu.be/x", "language": "eng" }],
            "characters": [{ "name": "Walter White", "personName": "Bryan Cranston", "peopleType": "Actor", "id": 1 }],
            "remoteIds": [{ "id": "tt0903747", "type": 2, "sourceName": "IMDB" }, { "id": "1396", "type": 12, "sourceName": "TheMovieDB.com" }],
            "seasons": [
                { "id": 11, "number": 1, "type": { "id": 1, "type": "official", "name": "Aired Order" }, "image": "https://artworks.thetvdb.com/own1.jpg", "year": "2008" },
                { "id": 12, "number": 2, "type": { "id": 1, "type": "official" }, "image": "/banners/own2.jpg" },
                { "id": 13, "number": 3, "type": { "id": 1, "type": "official" }, "image": null },
                { "id": 91, "number": 1, "type": { "id": 2, "type": "dvd" }, "image": "https://artworks.thetvdb.com/dvd.jpg" }
            ],
            "artworks": [
                { "image": "https://artworks.thetvdb.com/en1.jpg", "thumbnail": "https://artworks.thetvdb.com/en1_t.jpg", "language": "eng", "score": 900, "type": 7, "seasonId": 11, "width": 680, "height": 1000 },
                { "image": "https://artworks.thetvdb.com/pl1.jpg", "language": "pol", "score": 5, "type": 7, "seasonId": 11 },
                { "image": "https://artworks.thetvdb.com/banner1.jpg", "language": "pol", "score": 5, "type": 6, "seasonId": 11 },
                { "image": "https://artworks.thetvdb.com/bg.jpg", "language": null, "score": 5, "type": 3 },
                { "broken": true }, null
            ],
            "translations": { "nameTranslations": [], "overviewTranslations": [{ "language": "eng", "overview": "A teacher." }] }
        } })
    }

    async fn with_login() -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/login"))
            .respond_with(login_mock_success())
            .expect(1)
            .mount(&server)
            .await;
        server
    }

    #[tokio::test]
    async fn every_season_has_its_own_poster_and_episodes() {
        let server = with_login().await;
        Mock::given(method("GET"))
            .and(path("/series/81189/extended"))
            .and(query_param("meta", "translations"))
            .respond_with(ResponseTemplate::new(200).set_body_json(record_body()))
            .expect(1)
            .mount(&server)
            .await;
        for (language, name) in [("pol", serde_json::Value::Null), ("eng", "Pilot".into())] {
            for (page, next) in [
                ("0", serde_json::json!("https://api4/next")),
                ("1", serde_json::Value::Null),
            ] {
                let season: i32 = page.parse::<i32>().unwrap() + 1;
                Mock::given(method("GET"))
                    .and(path(format!("/series/81189/episodes/official/{language}")))
                    .and(query_param("page", page))
                    .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                        "data": { "episodes": [
                            { "seasonNumber": season, "number": 1, "name": name, "overview": "O", "runtime": 58,
                              "image": "/banners/episodes/1.jpg", "aired": "2008-01-20" },
                            { "seasonNumber": season }
                        ] },
                        "links": { "next": next }
                    })))
                    .expect(1)
                    .mount(&server)
                    .await;
            }
        }
        let provider = TvdbProvider::with_base_url("k", server.uri());
        let matched = provider
            .lookup(MediaKind::Series, "81189", "pl")
            .await
            .unwrap()
            .unwrap();
        let posters: Vec<_> = matched
            .seasons
            .iter()
            .map(|s| (s.number, s.poster_url.as_deref()))
            .collect();
        assert_eq!(
            posters,
            [
                (1, Some("https://artworks.thetvdb.com/pl1.jpg")),
                (2, Some("https://artworks.thetvdb.com/banners/own2.jpg")),
                (3, None)
            ],
            "the dvd order is another numbering"
        );
        assert_eq!(matched.fields["genres"], serde_json::json!(["Drama"]));
        assert_eq!(
            (
                &matched.fields["imdb_id"],
                &matched.fields["original_language"]
            ),
            (&"tt0903747".into(), &"en".into())
        );
        let extra = &matched.fields[extended::KEY];
        assert_eq!(
            (&extra["videos"][0]["url"], &extra["facts"]["status"]),
            (&"https://youtu.be/x".into(), &"Ended".into())
        );
        assert_eq!(extra["characters"][0]["personName"], "Bryan Cranston");
        assert_eq!(
            extra["images"].as_array().unwrap().len(),
            1,
            "season pictures are not repeated here"
        );
        assert!(
            extra
                .as_object()
                .unwrap()
                .keys()
                .all(|k| EXTENDED.iter().any(|c| c.kind == k))
        );
        assert_eq!(
            matched.backdrop_url.as_deref(),
            Some("https://artworks.thetvdb.com/bg.jpg")
        );

        let first = provider.season_details("81189", 1, "pl").await.unwrap();
        assert_eq!(first.season.unwrap().episode_count, Some(1));
        assert_eq!(
            first.episodes.len(),
            1,
            "an entry without a number is skipped"
        );
        assert_eq!(
            first.episodes[0].title.as_deref(),
            Some("Pilot"),
            "English where there is no translation"
        );
        assert_eq!(
            first.episodes[0].still_url.as_deref(),
            Some("https://artworks.thetvdb.com/banners/episodes/1.jpg")
        );
        // The second season costs no request (every mock expects one call).
        assert_eq!(
            provider
                .season_details("81189", 2, "pl")
                .await
                .unwrap()
                .episodes
                .len(),
            1
        );

        let choice = provider.season_posters("81189", 1, "pl").await.unwrap();
        assert_eq!(
            choice
                .iter()
                .map(|c| c.language.as_deref())
                .collect::<Vec<_>>(),
            [Some("pl"), Some("en")]
        );
        assert!(
            provider
                .season_posters("81189", 7, "pl")
                .await
                .unwrap()
                .is_empty()
        );
    }

    /// BUG-W006: the first result without a name failed the whole search.
    #[tokio::test]
    async fn broken_results_are_skipped_and_an_unreadable_record_keeps_the_search_result() {
        let server = with_login().await;
        Mock::given(method("GET"))
            .and(path("/search"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "data": [
                { "tvdb_id": "1" }, 7, { "tvdb_id": 81189, "name": "Breaking Bad", "overview": "x", "year": 2008 }
            ] })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/series/81189/extended"))
            .respond_with(ResponseTemplate::new(500))
            .mount(&server)
            .await;
        let provider = TvdbProvider::with_base_url("k", server.uri());
        let found = provider
            .find_series(
                &SeriesQuery {
                    title: "Breaking Bad",
                },
                "pl",
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            (&found.fields["tvdb_id"], &found.fields["overview"]),
            (&"81189".into(), &"x".into())
        );
    }

    #[tokio::test]
    async fn a_scan_reads_the_translated_overview() {
        let server = with_login().await;
        Mock::given(method("GET"))
            .and(path("/search"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({ "data": [
                { "tvdb_id": "81189", "name": "Breaking Bad", "translations": { "pol": "Breaking Bad" } }
            ] })))
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(path("/series/81189/extended"))
            .respond_with(ResponseTemplate::new(200).set_body_json(record_body()))
            .mount(&server)
            .await;
        let provider = TvdbProvider::with_base_url("k", server.uri());
        let found = provider
            .find_series(
                &SeriesQuery {
                    title: "breaking.bad",
                },
                "pl",
            )
            .await
            .unwrap()
            .unwrap();
        assert_eq!(found.fields["overview"], "A teacher.");
        assert!(
            found.fields.get("title").is_none(),
            "no Polish title: the server keeps its own"
        );
        assert_eq!(found.seasons.len(), 3);
    }

    #[tokio::test]
    async fn a_rate_limit_and_a_bad_key_are_told_apart() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/login"))
            .respond_with(ResponseTemplate::new(429).insert_header("Retry-After", "3"))
            .mount(&server)
            .await;
        let provider = TvdbProvider::with_base_url("SECRETKEY", server.uri());
        assert!(matches!(
            provider.check().await,
            Err(ProviderError::RateLimited {
                retry_after: Some(_)
            })
        ));
        let offline = TvdbProvider::with_base_url("SECRETKEY", "http://127.0.0.1:9")
            .check()
            .await
            .unwrap_err();
        assert!(!format!("{offline} {offline:?}").contains("SECRETKEY"));
    }
}
