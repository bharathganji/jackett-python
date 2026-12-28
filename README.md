## Jackett Search API - Python: Streaming API for searching torrent trackers efficiently

This project provides a FastAPI-based API for searching torrent trackers using Jackett. It leverages asynchronous programming for efficient concurrent requests to multiple indexers. The API streams results in a JSON format over Server-Sent Events (SSE), making it easy to integrate into web frontends and other applications.

### Features

- **Concurrent Indexing:** Fetches results from multiple configured Jackett indexers concurrently with bounded fanout, connection pooling, and per-indexer circuit breaking.
- **Error Handling & Redaction:** Gracefully handles upstream errors while sanitizing credentials, query parameters, and internal URLs from responses and logs.
- **Streaming Responses:** Uses Server-Sent Events (SSE) with structured task cleanup on client disconnect and a bounded total search deadline.
- **Caching:** Caches configured indexers with singleflight refresh coalescing, stale fallback, and non-blocking `diskcache` I/O. Session cookies are kept in memory only.
- **Bearer Token Authentication & CORS:** Protects all Jackett-proxying endpoints with `APP_AUTH_TOKEN` (`Authorization: Bearer <token>`) and supports an explicit `CORS_ALLOWED_ORIGINS` allowlist.

### Setup

#### 1. Prerequisites

- Python 3.12+
- [`uv`](https://docs.astral.sh/uv/) package manager
- A Jackett instance with API access enabled (e.g., [https://jackett.xyz/](https://jackett.xyz/))

#### 2. Install Dependencies

```bash
uv sync --frozen
```

#### 3. Configure Environment Variables

Create a `.env` file in the project root (see `.env.example`):

```env
JACKETT_API_URL=https://your-jackett-instance.com
API_KEY=your_jackett_api_key
APP_AUTH_TOKEN=change-me-to-a-strong-random-token
CORS_ALLOWED_ORIGINS=http://localhost:5173
CORS_ALLOW_CREDENTIALS=false
PORT=9889
```

- `APP_AUTH_TOKEN` is required to authenticate requests to `GET /indexers`, `POST /indexers/{indexer_id}/test`, `GET /search`, `GET /search/{indexer_id}`, `POST /search/multiple`, `GET /downloads/clients`, `GET /downloads/torrent`, `GET /downloads/torrent/inspect`, `GET /downloads/torrents`, `GET /downloads/torrents/diagnostics`, `GET /downloads/torrents/files`, `POST /downloads/torrents/files`, `POST /downloads/torrents/action`, `POST /downloads/torrents/metadata`, `POST /downloads/speed-limit`, and `POST /downloads/send` via the `Authorization: Bearer <APP_AUTH_TOKEN>` header. If unset or empty, protected endpoints fail closed with HTTP `503`. Do not reuse your upstream Jackett `API_KEY`.
- `GET /search`, `GET /search/{indexer_id}`, and `POST /search/multiple` support optional structured Torznab parameters (`search_type`, `imdb_id`, `tmdb_id`, `tvdb_id`, `season`, `ep`, `episode`, `year`) as well as queryless browse mode (`mode=browse`); `GET /search` and `POST /search/multiple` also support `include_mirrors=true` to bypass cross-indexer `InfoHash` deduplication. `POST /indexers/{indexer_id}/test` runs an active reachability probe against a single indexer without tripping its circuit breaker on Jackett auth errors.
- `GET /downloads/clients` probes configured qBittorrent and Transmission clients for live reachability, categories, and tags/labels; `GET /downloads/torrent` streams validated Jackett `.torrent` files (or returns `302` for validated `magnet:` redirects); `GET /downloads/torrent/inspect` inspects `.torrent` files or `magnet:` URIs for 0-based indexed file lists, suspicious executables, and redacted tracker hosts; `GET /downloads/torrents` lists normalized active torrents with live client telemetry; `GET /downloads/torrents/files` and `POST /downloads/torrents/files` list and update per-file priorities on queued torrents; `POST /downloads/torrents/action` pauses, resumes, `recheck`s, `reannounce`s, moves to `top_prio`, toggles sequential download (`toggle_sequential`), or removes torrents; `POST /downloads/torrents/metadata` updates category, tags/labels, and allowlisted `save_path` on queued torrents; `POST /downloads/speed-limit` toggles alternate speed-limit mode; `POST /downloads/send` submits single or batch magnet/torrent items with optional request-level and per-item `category`, `tags`, `paused`, `save_path`, and `unwanted_file_indices` overrides.
- `GET /` returns a basic API welcome message and `GET /health` remains unauthenticated and returns `{"status": "ok"}` for container healthchecks.
- **Public Read-Only MCP Server (`POST /mcp`):** Exposes a stateless Streamable HTTP Model Context Protocol (MCP) endpoint at `/mcp` without requiring `APP_AUTH_TOKEN`, isolating private `/downloads/*` and `/indexers/{indexer_id}/test` routes. It registers exactly three read-only tools:
  - `list_indexers`: Lists configured indexers, categories, subcategories, tags, search capabilities, and live circuit breaker status (`refresh=False`).
  - `search_torrents`: Executes bounded, deduplicated, single-flight coalesced, TTL-cached (`force=False`) torrent searches across `search`, `movie`, `tvsearch`, `music` (`artist`, `album`, `track`, `label`, `genre`), and `book` (`author`, `title`, `publisher`) modes, returning secret-scrubbed public metadata (including sanitized `Genres`, `Tags`, and public `Comments`, while omitting `DownloadLink`, tracker passkeys, and internal `JACKETT_API_URL`/`jackett_apikey` URLs) and short-lived opaque `inspect_token` values for `.torrent` inspection.
  - `inspect_torrent`: Safely inspects a `magnet:` URI or an opaque `inspect_token` returned by `search_torrents` (rejecting raw HTTP(S) URLs, forged tokens, and expired tokens) with file-list truncation capped by `MCP_INSPECT_MAX_FILES`.
  - **DNS-Rebinding, CORS & Reverse-Proxy Notes:** `/mcp` validates `Host` against `MCP_ALLOWED_HOSTS` and optional `Origin` against `MCP_ALLOWED_ORIGINS` (returning HTTP `403` on disallowed or duplicate values; missing `Origin` is permitted for non-browser MCP clients when `Host` is allowed). Path-scoped CORS applies `MCP_ALLOWED_ORIGINS` (with `allow_credentials=False`) to `/mcp` while keeping `CORS_ALLOWED_ORIGINS` isolated to REST routes, allowing `DELETE` and the Streamable HTTP headers `Mcp-Session-Id`, `MCP-Protocol-Version`, and `Last-Event-ID` (exposing `Mcp-Session-Id`). All `Settings` and `MCP_*` environment variables are forwarded in `docker-compose.yml`. When deploying behind a reverse proxy (e.g. Cloudflare Pages or nginx), include the public hostname in `MCP_ALLOWED_HOSTS`, configure `MCP_TRUSTED_PROXY_IPS` only for trusted proxy CIDRs if forwarding `X-Forwarded-For` or `CF-Connecting-IP`, and ensure the proxy does not inject `APP_AUTH_TOKEN` on `/mcp`.
- `CORS_ALLOWED_ORIGINS` accepts a comma-separated list of explicit origins. `CORS_ALLOW_CREDENTIALS` defaults to `false` and cannot be `true` when `*` is configured.

Optional tuning environment variables (with defaults):

| Variable | Default | Description |
| --- | --- | --- |
| `CACHE_DIR` | `./cache_dir` | Directory path for `diskcache` SQLite storage |
| `MAX_CONCURRENT_INDEXERS` | `25` | Maximum concurrent in-flight HTTP requests to Jackett indexers |
| `MAX_INDEXER_IDS` | `100` | Maximum indexer IDs accepted by `POST /search/multiple` |
| `MAX_QUERY_LENGTH` | `500` | Maximum allowed length of the `query` parameter |
| `SEARCH_DEADLINE_SECONDS` | `120.0` | Total wall-clock deadline for a streaming search request |
| `SSE_KEEPALIVE_INTERVAL_SECONDS` | `15.0` | Interval in seconds between `: keepalive` SSE comment frames during idle waits (`0.0` disables keepalives) |
| `INDEXER_REQUEST_TIMEOUT_SECONDS` | `30.0` | Per-attempt HTTP timeout for an individual indexer search |
| `INDEXER_TOTAL_TIMEOUT_SECONDS` | `60.0` | Total monotonic timeout budget per indexer across retries |
| `REFRESH_COOLDOWN_SECONDS` | `5.0` | Minimum interval between explicit `GET /indexers?refresh=true` upstream refreshes |
| `STALE_FALLBACK_RETRY_SECONDS` | `30.0` | Short in-memory retry TTL for stale indexer fallbacks during transient Jackett outages |
| `CIRCUIT_BREAKER_FAILURE_THRESHOLD` | `5` | Consecutive failures before opening an indexer's circuit breaker |
| `CIRCUIT_BREAKER_COOLDOWN_SECONDS` | `60.0` | Open-circuit cooldown duration before admitting a half-open probe |
| `HTTP_MAX_CONNECTIONS` | `100` | Maximum pooled connections in `httpx.AsyncClient` |
| `HTTP_MAX_KEEPALIVE_CONNECTIONS` | `30` | Maximum keep-alive connections in `httpx.AsyncClient` |
| `RETRY_MAX_ATTEMPTS` | `2` | Maximum retries on transient HTTP 502/503/504 or transport/timeout errors |
| `RETRY_BASE_DELAY_SECONDS` | `0.25` | Base delay (seconds) for exponential retry backoff with jitter |
| `AUTH_FAILURE_COOLDOWN_SECONDS` | `5.0` | Cooldown window after failed Jackett login attempts |
| `AUTH_LOGIN_TIMEOUT_SECONDS` | `30.0` | Independent timeout for the shared singleflight Jackett login task |
| `TORZNAB_UNSUPPORTED_CACHE_TTL_SECONDS` | `3600.0` | In-memory negative cache TTL for unsupported Torznab functions/parameters (`0` disables) |
| `NEGATIVE_CACHE_MAX_ENTRIES` | `1024` | Maximum entries kept per in-memory negative cache with LRU eviction (`0` disables negative caching) |
| `TORZNAB_XML_PARSE_WORKERS` | `2` | Worker processes for offloading large Torznab XML and `.torrent` bencode parses (`0` disables process pool) |
| `TORZNAB_XML_PROCESS_POOL_MIN_BYTES` | `65536` | Minimum Torznab XML payload size in bytes before offloading parsing to the process pool |
| `JACKETT_JSON_PROCESS_POOL_MIN_BYTES` | `65536` | Minimum Jackett JSON payload size in bytes before offloading search/catalog parsing to the process pool |
| `PROCESS_POOL_RECOVERY_COOLDOWN_SECONDS` | `5.0` | Cooldown window (seconds) before recreating a crashed CPU worker process pool |
| `TORRENT_BENCODE_PROCESS_POOL_MIN_BYTES` | `65536` | Minimum `.torrent` payload size in bytes before offloading bencode parsing or base64 encoding |
| `QBITTORRENT_URL` | `""` | Base URL for qBittorrent Web API (must satisfy `is_secure_url`: HTTPS, localhost, private IP, or dotless hostname) |
| `QBITTORRENT_USERNAME` | `""` | Optional qBittorrent Web API username |
| `QBITTORRENT_PASSWORD` | `""` | Optional qBittorrent Web API password |
| `QBITTORRENT_DEFAULT_CATEGORY` | `""` | Default category applied when submitting to qBittorrent |
| `QBITTORRENT_DEFAULT_TAGS` | `""` | Comma-separated default tags applied when submitting to qBittorrent |
| `QBITTORRENT_DEFAULT_PAUSED` | `false` | Whether torrents added to qBittorrent start paused by default |
| `TRANSMISSION_URL` | `""` | Base or RPC URL for Transmission (must satisfy `is_secure_url`) |
| `TRANSMISSION_USERNAME` | `""` | Optional Transmission RPC username |
| `TRANSMISSION_PASSWORD` | `""` | Optional Transmission RPC password |
| `TRANSMISSION_DEFAULT_LABELS` | `""` | Comma-separated default labels applied when submitting to Transmission |
| `TRANSMISSION_DEFAULT_PAUSED` | `false` | Whether torrents added to Transmission start paused by default |
| `DOWNLOAD_CLIENT_DEFAULT` | `""` | Preferred default client ID (`qbittorrent` or `transmission`) |
| `DOWNLOAD_ALLOWED_SAVE_PATHS` | `""` | Comma-separated allowlist of absolute POSIX directories permitted for custom `save_path` |
| `DOWNLOAD_CLIENT_TIMEOUT_SECONDS` | `15.0` | Per-request timeout for download client probes and submissions |
| `DOWNLOAD_CLIENTS_CACHE_TTL_SECONDS` | `15.0` | TTL in seconds for caching reachable `GET /downloads/clients` probe results (`0` disables caching) |
| `DOWNLOAD_BATCH_CONCURRENCY` | `5` | Maximum concurrent item submissions in `POST /downloads/send` |
| `DOWNLOAD_BATCH_DEADLINE_SECONDS` | `60.0` | Total monotonic deadline for a `POST /downloads/send` batch |
| `TORRENT_PROXY_TIMEOUT_SECONDS` | `15.0` | Total monotonic timeout for proxied Jackett `.torrent` fetches |
| `TORRENT_PROXY_MAX_BYTES` | `10485760` | Maximum allowed `.torrent` payload size in bytes (10 MiB) |
| `TORRENT_INSPECT_CACHE_TTL_SECONDS` | `300.0` | In-memory TTL in seconds for cached torrent inspection metadata (`0` disables caching) |
| `TORRENT_INSPECT_CACHE_MAX_ENTRIES` | `256` | Maximum number of cached torrent inspection entries (`0` disables caching) |
| `GZIP_ENABLED` | `true` | Enable selective ASGI gzip compression for eligible JSON/text responses |
| `GZIP_MIN_BYTES` | `500` | Minimum uncompressed response body size in bytes before applying gzip |
| `GZIP_COMPRESS_LEVEL` | `5` | Standard library gzip compression level (`1`–`9`) |
| `MCP_SEARCH_DEFAULT_LIMIT` | `20` | Default maximum results returned by MCP `search_torrents` (`<= MCP_SEARCH_MAX_LIMIT`) |
| `MCP_SEARCH_MAX_LIMIT` | `50` | Hard upper bound on results returned by MCP `search_torrents` |
| `MCP_MAX_INDEXER_IDS` | `25` | Maximum indexers queried per MCP `search_torrents` call (`<= MAX_INDEXER_IDS`) |
| `MCP_SEARCH_DEADLINE_SECONDS` | `30.0` | Total wall-clock deadline in seconds for an MCP `search_torrents` call (`<= SEARCH_DEADLINE_SECONDS`) |
| `MCP_INSPECT_MAX_FILES` | `100` | Maximum file entries returned by MCP `inspect_torrent` (`1`–`500`) |
| `MCP_INSPECT_MAX_EXTENSIONS` | `50` | Maximum aggregated extension entries returned by MCP `inspect_torrent` (`1`–`500`) |
| `MCP_INSPECT_MAX_TRACKERS` | `20` | Maximum public tracker URLs returned by MCP `inspect_torrent` (`1`–`100`) |
| `MCP_INSPECT_TOKEN_TTL_SECONDS` | `900.0` | Lifetime in seconds for opaque `inspect_token` values issued by MCP `search_torrents` |
| `MCP_INSPECT_TOKEN_MAX_ENTRIES` | `4096` | Maximum entries retained in the LRU-bounded opaque `inspect_token` store |
| `MCP_INSPECT_CACHE_TTL_SECONDS` | `300.0` | TTL in seconds for in-memory MCP `inspect_torrent` metadata caching (`0.0` disables caching) |
| `MCP_INSPECT_CACHE_MAX_ENTRIES` | `256` | Maximum entries retained in the LRU-bounded MCP `inspect_torrent` metadata cache (`0` disables caching) |
| `MCP_INSPECT_MAX_CONCURRENT_FETCHES` | `8` | Global maximum concurrent upstream `.torrent` fetches across all client IPs for MCP `inspect_torrent` |
| `MCP_SEARCH_CACHE_TTL_SECONDS` | `60.0` | TTL in seconds for normalized MCP search result caching (`0.0` disables caching) |
| `MCP_SEARCH_CACHE_MAX_ENTRIES` | `256` | Maximum entries retained in the LRU-bounded MCP search result cache (`0` disables caching) |
| `MCP_RATE_LIMIT_RPS` | `2.0` | Per-IP token-bucket refill rate (requests/second) on `/mcp` |
| `MCP_RATE_LIMIT_BURST` | `10` | Per-IP token-bucket burst capacity on `/mcp` |
| `MCP_MAX_CONCURRENT_REQUESTS_PER_IP` | `4` | Maximum concurrent in-flight `/mcp` requests allowed per client IP |
| `MCP_IP_TRACKER_MAX_ENTRIES` | `4096` | Maximum distinct client IPs tracked in the LRU-bounded `/mcp` rate/concurrency maps |
| `MCP_MAX_REQUEST_BODY_BYTES` | `65536` | Maximum allowed request body size in bytes on `/mcp` (returns HTTP `413` when exceeded) |
| `MCP_TRUSTED_PROXY_IPS` | `""` | Comma-separated trusted proxy IP/CIDR allowlist permitted to supply `X-Forwarded-For` on `/mcp` |
| `MCP_ALLOWED_HOSTS` | `localhost,127.0.0.1,[::1]` | Comma-separated allowed `Host` header values/patterns for `/mcp` DNS-rebinding protection |
| `MCP_ALLOWED_ORIGINS` | `http://localhost,http://localhost:*,http://127.0.0.1,http://127.0.0.1:*` | Comma-separated allowed `Origin` header values/patterns for browser `/mcp` requests |

#### 4. Run the API

To run the API locally for development:

```bash
uv run uvicorn app:app --reload --port 9889
```

Or for production:

```bash
uv run uvicorn app:app --host 0.0.0.0 --port 9889
```

#### 5. Local Verification

Run formatting, linting, complexity checks, typechecking, dependency audit, and the hermetic test suite (no live Jackett server required):

```bash
uv run ruff format --check app tests
uv run ruff check app tests
uv run ruff check --select C90 app
uv run mypy app tests
uv run pyright
uv run pip-audit
uv run pytest --cov=app --cov-fail-under=85
```

#### 6. Project Structure

```text
app/
    __init__.py             # Entry point, exports and launches FastAPI app
    config.py               # Frozen Pydantic Settings with cached get_settings()
    api/
        __init__.py         # FastAPI app factory, lifespan, and AppState
        downloads.py        # /downloads/* routes (clients, torrent, torrent/inspect, torrents, torrents/action, speed-limit, send)
        indexers.py         # Singleflight indexer catalog loading & cooldown
        mcp_server.py       # Stateless Streamable HTTP MCPServer (/mcp) with read-only tools
        middleware/         # ASGI middlewares (security.py, gzip.py, mcp_guard.py)
        routes.py           # HTTP & SSE route handlers (/, /health, /indexers, /indexers/{indexer_id}/test, /search*)
        security.py         # Bearer token auth, request settings DI, and input validation
        streaming.py        # SSE framing, coalesced queue draining, and event generators
    services/
        auth.py             # Jackett cookie login flow, budget-bounded refresh, & auth-retry wrapper
        bencode.py          # Strict bounds- and depth-checked single-pass bencode parser
        cache/              # In-memory & diskcache-based caching, O(1) capability map, negative Torznab/browse cache, MCP search cache
        cpu_pool.py         # Self-healing ProcessPoolExecutor with thread fallback for XML & bencode parsing
        download_clients/   # Isolated qBittorrent/ & Transmission/ subpackages (schemas, config, http, adapters, service)
        download_helpers.py # Save-path validation, infohash extraction, shared telemetry & torrent normalization
        http_client.py      # Pooled httpx.AsyncClient & URL/error sanitization
        jackett_client/     # Jackett API client package (pool, retry, torznab_search, search, indexers, probe, stream)
        mcp_search/         # MCP search aggregation, single-flight coalescing, schemas, and torrent/magnet inspection
        mcp_serializer.py   # Public MCP result serializer, magnet/URL scrubbing, and opaque inspect_token store
        resilience.py       # CircuitBreaker, semaphore, execution budgets, and retry backoff
        torrent_proxy/      # SSRF-hardened torrent proxy package (validation, fetch, stream, inspect)
        torznab.py          # Expat-hardened Torznab XML parsing, capabilities, and fallback query synthesis
        utils.py            # Magnet link, result formatting, deduplication
```

#### 7. Dependencies

Key runtime packages (locked in `uv.lock`):
- fastapi
- uvicorn
- httpx
- diskcache
- pydantic-settings

![swagger page](2024-08-20_13-19.png)
![search api](2024-08-20_13-22.png)

### Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues.

### License

This project is licensed under the [MIT License](LICENSE).

### Disclaimer

This project is for educational purposes and is not intended for illegal activities. Please respect the copyright and intellectual property rights of others.
