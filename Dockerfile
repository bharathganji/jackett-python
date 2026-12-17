# Use the official Python image from Docker Hub
FROM python:3.12-slim

# Copy uv binary for reproducible dependency installation
COPY --from=ghcr.io/astral-sh/uv:0.6 /uv /usr/local/bin/uv

# Set the working directory in the container
WORKDIR /app

# Runtime configuration is supplied via environment variables at container run time:
#   JACKETT_API_URL        - Base URL of the upstream Jackett instance
#   API_KEY                - Upstream Jackett API key
#   APP_AUTH_TOKEN         - Required bearer token for authenticating API clients
#   CORS_ALLOWED_ORIGINS   - Comma-separated allowed browser origins (default: none)
#   CORS_ALLOW_CREDENTIALS - Set to true only with explicit origins (default: false)
#   PORT                   - Listening port (default: 9889)

# Install locked production dependencies only
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

# Ensure the virtual environment is on PATH
ENV PATH="/app/.venv/bin:${PATH}"

# Copy application code
COPY app ./app

# Create a non-root user and restrict cache directory permissions
RUN useradd --create-home --shell /bin/sh appuser \
    && mkdir -p /app/cache_dir \
    && chmod 700 /app/cache_dir \
    && chown -R appuser:appuser /app

USER appuser

# Expose the default port
EXPOSE 9889

# Run uvicorn in production mode without --reload; exec ensures PID 1 receives SIGTERM for lifespan shutdown
CMD ["sh", "-c", "exec uvicorn app:app --host 0.0.0.0 --port ${PORT:-9889}"]
