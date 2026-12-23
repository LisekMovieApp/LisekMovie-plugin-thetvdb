# LisekMovie-plugin-thetvdb

TheTVDB metadata provider extension for [LisekMovie](https://github.com/LisekMovieApp/LisekMovie-app), the self-hosted video-on-demand server.

| | |
|---|---|
| Provider key | `tvdb` |
| Covers | Series, movies |
| Status | Full |
| API key | Required: v4 key from https://thetvdb.com/api-information; for a user-supported key enter `key:PIN` |
| Fix match ids | `tvdb:121361`, thetvdb.com links, or the number with TheTVDB picked |

## What it does

Search, details, artwork and age ratings through API v4. For every season of the official order: name, year, episode count and its **own poster**, and for every episode: title, overview, date, runtime and still, in your language with English filling the gaps.

Extra data for later (`item_external_metadata`): `videos`, `titles`, `characters`, `companies`, `content_ratings`, `external_links`, `images`, `facts`, all in the requests made anyway.

What every plugin can and cannot do: [docs/WTYCZKI_STAN.md](docs/WTYCZKI_STAN.md) (Polish).

## Terms of the source

A licence or a user subscription and visible attribution are required ([v4 API](https://github.com/thetvdb/v4-api)). Answers should be cached; this plugin keeps them for 10 minutes and the server for days.

## How it plugs in

The crate implements `lisek_plugin_api::MetadataProvider` and is compiled into `lisek-server` as a Cargo path dependency; there is no runtime plugin loading. Clone it **next to** `LisekMovie-app`:

```
LisekMovie/
  LisekMovie-app/
  LisekMovie-plugin-thetvdb/
  ...
```

The server lists the provider under **Admin → Plugins**. Turn it on, add the key if it needs one, test the connection, and set its priority, globally or per library. A plugin that is off makes no requests.

## Development

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo deny check licenses sources bans
```

Tests run against a local mock server; nothing calls the real service.

## License

[MIT](LICENSE), like LisekMovie itself.
