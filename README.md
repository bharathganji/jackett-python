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

- `APP_AUTH_TOKEN` is required to authenticate requests to `GET /indexers`, `GET /search`, `GET /search/{indexer_id}`, `POST /search/multiple`, `GET /downloads/clients`, `GET /downloads/torrent`, and `POST /downloads/send` via the `Authorization: Bearer <APP_AUTH_TOKEN>` header. If unset or empty, protected endpoints fail closed with HTTP `503`. Do not reuse your upstream Jackett `API_KEY`.
- `GET /search` and `POST /search/multiple` support an optional `include_mirrors=true` query parameter to bypass cross-indexer `InfoHash` deduplication.
- `GET /downloads/clients` probes configured qBittorrent and Transmission clients for live reachability and categories; `GET /downloads/torrent` streams validated Jackett `.torrent` files (or returns `302` for validated `magnet:` redirects); `POST /downloads/send` submits single or batch magnet/torrent items to a configured client.
- `GET /health` remains unauthenticated and returns `{"status": "ok"}` for container healthchecks.
- `CORS_ALLOWED_ORIGINS` accepts a comma-separated list of explicit origins. `CORS_ALLOW_CREDENTIALS` defaults to `false` and cannot be `true` when `*` is configured.

Optional tuning environment variables (with defaults):

| Variable | Default | Description |
| --- | --- | --- |
| `CACHE_DIR` | `./cache_dir` | Directory path for `diskcache` SQLite storage |
| `MAX_CONCURRENT_INDEXERS` | `10` | Maximum concurrent in-flight HTTP requests to Jackett indexers |
| `MAX_INDEXER_IDS` | `100` | Maximum indexer IDs accepted by `POST /search/multiple` |
| `MAX_QUERY_LENGTH` | `500` | Maximum allowed length of the `query` parameter |
| `SEARCH_DEADLINE_SECONDS` | `120.0` | Total wall-clock deadline for a streaming search request |
| `INDEXER_REQUEST_TIMEOUT_SECONDS` | `30.0` | Per-attempt HTTP timeout for an individual indexer search |
| `INDEXER_TOTAL_TIMEOUT_SECONDS` | `60.0` | Total monotonic timeout budget per indexer across retries |
| `REFRESH_COOLDOWN_SECONDS` | `5.0` | Minimum interval between explicit `GET /indexers?refresh=true` upstream refreshes |
| `STALE_FALLBACK_RETRY_SECONDS` | `30.0` | Short in-memory retry TTL for stale indexer fallbacks during transient Jackett outages |
| `CIRCUIT_BREAKER_FAILURE_THRESHOLD` | `5` | Consecutive failures before opening an indexer's circuit breaker |
| `CIRCUIT_BREAKER_COOLDOWN_SECONDS` | `60.0` | Open-circuit cooldown duration before admitting a half-open probe |
| `HTTP_MAX_CONNECTIONS` | `100` | Maximum pooled connections in `httpx.AsyncClient` |
| `HTTP_MAX_KEEPALIVE_CONNECTIONS` | `20` | Maximum keep-alive connections in `httpx.AsyncClient` |
| `RETRY_MAX_ATTEMPTS` | `2` | Maximum retries on transient HTTP 502/503/504 or transport/timeout errors |
| `RETRY_BASE_DELAY_SECONDS` | `0.25` | Base delay (seconds) for exponential retry backoff with jitter |
| `AUTH_FAILURE_COOLDOWN_SECONDS` | `5.0` | Cooldown window after failed Jackett login attempts |
| `QBITTORRENT_URL` | `""` | Base URL for qBittorrent Web API (must satisfy `is_secure_url`: HTTPS, localhost, private IP, or dotless hostname) |
| `QBITTORRENT_USERNAME` | `""` | Optional qBittorrent Web API username |
| `QBITTORRENT_PASSWORD` | `""` | Optional qBittorrent Web API password |
| `QBITTORRENT_DEFAULT_CATEGORY` | `""` | Default category applied when submitting to qBittorrent |
| `QBITTORRENT_DEFAULT_TAGS` | `""` | Comma-separated default tags applied when submitting to qBittorrent |
| `QBITTORRENT_DEFAULT_PAUSED` | `false` | Whether torrents added to qBittorrent start paused by default |
| `TRANSMISSION_URL` | `""` | Base or RPC URL for Transmission (must satisfy `is_secure_url`) |
| `TRANSMISSION_USERNAME` | `""` | Optional Transmission RPC username |
| `TRANSMISSION_PASSWORD` | `""` | Optional Transmission RPC password |
| `TRANSMISSION_DEFAULT_PAUSED` | `false` | Whether torrents added to Transmission start paused by default |
| `DOWNLOAD_CLIENT_DEFAULT` | `""` | Preferred default client ID (`qbittorrent` or `transmission`) |
| `DOWNLOAD_CLIENT_TIMEOUT_SECONDS` | `15.0` | Per-request timeout for download client probes and submissions |
| `DOWNLOAD_BATCH_CONCURRENCY` | `5` | Maximum concurrent item submissions in `POST /downloads/send` |
| `DOWNLOAD_BATCH_DEADLINE_SECONDS` | `60.0` | Total monotonic deadline for a `POST /downloads/send` batch |
| `TORRENT_PROXY_TIMEOUT_SECONDS` | `15.0` | Total monotonic timeout for proxied Jackett `.torrent` fetches |
| `TORRENT_PROXY_MAX_BYTES` | `10485760` | Maximum allowed `.torrent` payload size in bytes (10 MiB) |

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
        downloads.py        # /downloads/clients, /downloads/torrent, /downloads/send routes
        indexers.py         # Singleflight indexer catalog loading & cooldown
        middleware.py       # SecurityHeadersMiddleware and CORS configuration
        routes.py           # HTTP & SSE route handlers
        security.py         # Bearer token auth, request settings DI, and input validation
        streaming.py        # SSE framing, coalesced queue draining, and event generators
    services/
        auth.py             # Jackett cookie login flow & auth-retry wrapper
        cache.py            # In-memory & diskcache-based caching logic
        download_clients.py # Pooled qBittorrent & Transmission bridge with session caching
        http_client.py      # Pooled httpx.AsyncClient & URL/error sanitization
        jackett_client.py   # Jackett API client & search streaming
        resilience.py       # CircuitBreaker, semaphore, and retry backoff
        torrent_proxy.py    # SSRF-hardened streaming .torrent proxy & magnet redirect resolver
        utils.py            # Magnet link, result formatting, deduplication
```

#### 7. Dependencies

Key runtime packages (locked in `uv.lock`):
- fastapi
- uvicorn
- httpx
- orjson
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
