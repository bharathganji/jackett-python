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

- `APP_AUTH_TOKEN` is required to authenticate requests to `GET /indexers`, `GET /search`, `GET /search/{indexer_id}`, and `POST /search/multiple` via the `Authorization: Bearer <APP_AUTH_TOKEN>` header. If unset or empty, protected endpoints fail closed with HTTP `503`. Do not reuse your upstream Jackett `API_KEY`.
- `GET /health` remains unauthenticated and returns `{"status": "ok"}` for container healthchecks.
- `CORS_ALLOWED_ORIGINS` accepts a comma-separated list of explicit origins. `CORS_ALLOW_CREDENTIALS` defaults to `false` and cannot be `true` when `*` is configured.

#### 4. Run the API

To run the API locally for development:

```bash
uv run uvicorn app:app --reload
```

Or for production:

```bash
uv run uvicorn app:app --host 0.0.0.0 --port 9889
```

#### 5. Local Verification

Run linting, typechecking, and the hermetic test suite (no live Jackett server required):

```bash
uv run ruff check app tests
uv run mypy app tests
uv run pytest
```

#### 6. Project Structure

```text
app/
    __init__.py         # Entry point, exports and launches FastAPI app
    api/                # API endpoints, auth, CORS, and SSE streaming (__init__.py)
    services/
        cache.py        # In-memory & diskcache-based caching logic
        jackett_client.py # Jackett API client, pooling, retries, circuit breaker
        utils.py        # Utility functions (magnet link, result formatting, deduplication)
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
