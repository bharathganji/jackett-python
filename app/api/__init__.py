import asyncio
import logging

import orjson
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.services.cache import (
    get_detailed_configured_indexers_from_cache,
    set_configured_indexers_in_cache,
    set_detailed_configured_indexers_in_cache,
)
from app.services.jackett_client import (
    get_configured_indexers,
    get_detailed_configured_indexers,
    get_jackett_cookie_cached,
    stream_jackett_results_for_indexer,
)
from app.services.utils import ResultDeduplicator, trimmed_result

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Constants for error messages and media types
AUTHENTICATION_ERROR = "Failed to authenticate with Jackett"
INDEXER_FETCH_ERROR = "Unexpected error occurred while fetching indexers"
SEARCH_ERROR = "Unexpected error occurred during search"
CRITICAL_ERROR = "Critical error occurred"
QUERY_REQUIRED_ERROR = "Query parameter is required and cannot be empty"
STREAM_MEDIA_TYPE = "text/event-stream"


def get_indexer_ids_from_cache() -> set[str] | None:
    """
    Helper function to get indexer IDs from cache using detailed format.
    Returns a set of indexer IDs or None if not found.
    """
    detailed_indexers = get_detailed_configured_indexers_from_cache()
    if detailed_indexers:
        return {indexer["id"] for indexer in detailed_indexers if "id" in indexer}

    return None


async def ensure_jackett_auth_and_indexers():
    """
    Common helper for authentication and indexer fetching/caching.
    Returns (jackett_cookie, configured_indexers) or raises AuthError with error message.
    Used by all event generators to avoid duplication.
    """
    jackett_cookie = await get_jackett_cookie_cached()
    if not jackett_cookie:
        raise AuthError(AUTHENTICATION_ERROR)

    configured_indexers = get_indexer_ids_from_cache()

    if not configured_indexers:
        try:
            configured_indexers_list = await get_configured_indexers(jackett_cookie)
            set_configured_indexers_in_cache(configured_indexers_list)
            configured_indexers = set(configured_indexers_list)
        except HTTPException as e:
            detail = e.detail if isinstance(e.detail, str) else orjson.dumps(e.detail).decode()
            logger.error(f"Failed to fetch indexers: {detail}")
            raise AuthError(detail) from e
        except Exception as e:  # noqa: BLE001
            logger.error(f"Unexpected error fetching indexers: {e!s}")
            raise AuthError(INDEXER_FETCH_ERROR) from e

    return jackett_cookie, configured_indexers


class AuthError(Exception):
    """Custom exception for authentication/indexer errors in generators"""
    pass


# Pydantic models
class MultipleIndexerSearchRequest(BaseModel):
    indexer_ids: list[str] = Field(..., min_length=1, description="List of configured indexer IDs to search")


app = FastAPI(
    title="Jackett Python API",
    version="2.1.0",
    description="FastAPI streaming wrapper for Jackett API",
)
origins = ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def process_results_queue(
    result_queue: asyncio.Queue,
    valid_indexers: set,
    deduplicator=None,
    is_single: bool = False,
):
    """Common queue polling loop for generators."""
    completed_indexers = set()
    failed_indexers = set()
    total_indexers = len(valid_indexers)
    results_streamed = 0

    # Process results as they arrive in the queue
    while len(completed_indexers) + len(failed_indexers) < total_indexers:
        try:
            # Wait for next result with timeout to avoid hanging
            item = await asyncio.wait_for(result_queue.get(), timeout=120.0)

            if item["type"] == "result":
                # Check for duplicates before streaming
                if deduplicator is None or not deduplicator.is_duplicate(item["data"]):
                    result_data = trimmed_result(item["data"])
                    result_data["IndexerId"] = item["indexer_id"]
                    yield f"data: {orjson.dumps(result_data).decode()}\n\n"
                    results_streamed += 1

            elif item["type"] == "indexer_complete":
                completed_indexers.add(item["indexer_id"])
                yield f"event: indexer_complete\ndata: {item['indexer_id']}\n\n"

            elif item["type"] == "indexer_error":
                failed_indexers.add(item["indexer_id"])
                yield f"event: indexer_error\ndata: {item['indexer_id']}: {item['data']['error']}\n\n"

        except TimeoutError:
            # If we timeout, consider remaining indexers as failed
            remaining_indexers = list(valid_indexers.difference(completed_indexers, failed_indexers))
            for indexer_id in remaining_indexers:
                failed_indexers.add(indexer_id)
                yield f"event: indexer_error\ndata: {indexer_id}: Timeout\n\n"
            if is_single:
                logger.warning(
                    f"Single indexer search timeout: {list(remaining_indexers)[0] if remaining_indexers else 'unknown'}"
                )
            else:
                logger.warning(f"Search timeout: {len(remaining_indexers)} indexers timed out")
            break
        except Exception as e:  # noqa: BLE001
            if is_single:
                idx = list(valid_indexers)[0] if valid_indexers else 'unknown'
                logger.error(f"Error processing results from {idx}: {e!s}")
                yield f"event: indexer_error\ndata: {idx}: Processing error\n\n"
            else:
                logger.error(f"Unexpected error during search: {e!s}")
                yield "event: error\ndata: " + SEARCH_ERROR + "\n\n"
            break

    yield {
        "completed": completed_indexers,
        "failed": failed_indexers,
        "results_streamed": results_streamed,
    }


async def event_generator(query: str):
    """Stream individual results from all indexers in parallel as they arrive"""
    try:
        try:
            jackett_cookie, configured_indexers = await ensure_jackett_auth_and_indexers()
        except AuthError as e:
            yield f"event: error\ndata: {e}\n\n"
            return

        # Initialize result deduplicator
        deduplicator = ResultDeduplicator()

        # Create a queue to collect results from all indexers
        result_queue = asyncio.Queue()

        # Launch all indexers in parallel, each streaming to the queue
        tasks = []
        for indexer_id in configured_indexers:
            task = asyncio.create_task(
                stream_jackett_results_for_indexer(indexer_id, query, result_queue, jackett_cookie)
            )
            tasks.append(task)

        stats = {}
        async for event in process_results_queue(result_queue, configured_indexers, deduplicator):
            if isinstance(event, dict):
                stats = event
                break
            yield event

        # Cancel any remaining tasks
        for task in tasks:
            if not task.done():
                task.cancel()

        # Final status with results count
        yield (
            f"event: search_complete\ndata: "
            f"{orjson.dumps({'completed': list(stats.get('completed', [])), 'failed': list(stats.get('failed', [])), 'results_count': stats.get('results_streamed', 0)}).decode()}\n\n"
        )

    except Exception as e:  # noqa: BLE001
        logger.error(f"Critical error in event generator: {e!s}")
        yield "event: error\ndata: " + CRITICAL_ERROR + "\n\n"


async def multiple_indexers_event_generator(indexer_ids: list[str], query: str):
    """Stream individual results from specified indexers in parallel as they arrive"""
    try:
        try:
            jackett_cookie, configured_indexers = await ensure_jackett_auth_and_indexers()
        except AuthError as e:
            yield f"event: error\ndata: {e}\n\n"
            return

        # Validate that all requested indexers exist
        invalid_indexers = []
        valid_indexers = []

        for indexer_id in indexer_ids:
            if indexer_id in configured_indexers:
                valid_indexers.append(indexer_id)
            else:
                invalid_indexers.append(indexer_id)

        # Report invalid indexers as errors
        if invalid_indexers:
            for invalid_id in invalid_indexers:
                yield f"event: indexer_error\ndata: {invalid_id}: Indexer not found or not configured\n\n"
            logger.warning(f"Invalid indexers requested: {invalid_indexers}")

        # If no valid indexers, stop here
        if not valid_indexers:
            yield (
                f"event: search_complete\ndata: "
                f"{orjson.dumps({'completed': [], 'failed': invalid_indexers, 'message': 'No valid indexers provided'}).decode()}\n\n"
            )
            return

        # Create a queue to collect results from valid indexers
        result_queue = asyncio.Queue()

        # Launch valid indexers in parallel, each streaming to the queue
        tasks = []
        for indexer_id in valid_indexers:
            task = asyncio.create_task(
                stream_jackett_results_for_indexer(indexer_id, query, result_queue, jackett_cookie)
            )
            tasks.append(task)

        stats = {}
        async for event in process_results_queue(result_queue, set(valid_indexers)):
            if isinstance(event, dict):
                stats = event
                break
            yield event

        failed_indexers = stats.get('failed', set()).union(set(invalid_indexers))

        # Cancel any remaining tasks
        for task in tasks:
            if not task.done():
                task.cancel()

        # Final status
        yield (
            f"event: search_complete\ndata: "
            f"{orjson.dumps({'completed': list(stats.get('completed', [])), 'failed': list(failed_indexers)}).decode()}\n\n"
        )

    except Exception as e:  # noqa: BLE001
        logger.error(f"Critical error in multiple indexers generator: {e!s}")
        yield "event: error\ndata: " + CRITICAL_ERROR + "\n\n"


@app.get("/search")
async def search(query: str):
    if not query or not query.strip():
        raise HTTPException(status_code=400, detail=QUERY_REQUIRED_ERROR)

    try:
        return StreamingResponse(event_generator(query.strip()), media_type=STREAM_MEDIA_TYPE)
    except Exception as e:  # noqa: BLE001
        logger.error(f"Error in search endpoint: {e!s}")
        raise HTTPException(status_code=500, detail="Internal server error occurred during search") from e


@app.get("/indexers")
async def get_indexers(refresh: bool = False):
    """
    Get configured indexers with detailed information including id, site_link, and categories.
    Returns: {
        "indexers": [
            {
                "id": "indexer_id",
                "site_link": "https://example.com",
                "categories": [{"id": "2000", "name": "Movies", "group": "Movies"}]
            },
            ...
        ],
        "total": 5
    }
    """
    try:
        # Try to get detailed indexers from cache first unless refresh is requested
        if not refresh:
            detailed_indexers = get_detailed_configured_indexers_from_cache()
            if detailed_indexers:
                return JSONResponse(content={
                    "indexers": detailed_indexers,
                    "total": len(detailed_indexers),
                })

        # If not in cache, fetch from Jackett API
        jackett_cookie = await get_jackett_cookie_cached()
        if not jackett_cookie:
            raise HTTPException(status_code=500, detail="Failed to retrieve Jackett cookie")

        # Get detailed indexer information
        detailed_indexers = await get_detailed_configured_indexers(jackett_cookie)

        # Cache the detailed information
        set_detailed_configured_indexers_in_cache(detailed_indexers)

        # Also cache the simple list for backward compatibility with search functions
        simple_indexers = [indexer["id"] for indexer in detailed_indexers if "id" in indexer]
        set_configured_indexers_in_cache(simple_indexers)

        return JSONResponse(content={
            "indexers": detailed_indexers,
            "total": len(detailed_indexers),
        })

    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        logger.error(f"Error in indexers endpoint: {e!s}")
        raise HTTPException(status_code=500, detail="Internal server error occurred while fetching indexers") from e


async def single_indexer_event_generator(indexer_id: str, query: str):
    """Stream results from a single indexer"""
    try:
        try:
            jackett_cookie, configured_indexers = await ensure_jackett_auth_and_indexers()
        except AuthError as e:
            yield f"event: error\ndata: {e}\n\n"
            return

        if indexer_id not in configured_indexers:
            logger.error(f"Indexer not found: {indexer_id}")
            yield f"event: error\ndata: Indexer '{indexer_id}' not found or not configured\n\n"
            return

        # Create a queue for this single indexer
        result_queue = asyncio.Queue()

        # Launch the single indexer task
        task = asyncio.create_task(
            stream_jackett_results_for_indexer(indexer_id, query, result_queue, jackett_cookie)
        )

        stats = {}
        async for event in process_results_queue(result_queue, {indexer_id}, is_single=True):
            if isinstance(event, dict):
                stats = event
                break
            yield event

        # Cancel the task if it's still running
        if not task.done():
            task.cancel()

        # Final status
        status = "completed" if indexer_id in stats.get('completed', set()) else "failed"
        yield (
            f"event: search_complete\ndata: "
            f"{orjson.dumps({'indexer': indexer_id, 'status': status, 'results_count': stats.get('results_streamed', 0)}).decode()}\n\n"
        )

    except Exception as e:  # noqa: BLE001
        logger.error(f"Critical error in single indexer generator: {e!s}")
        yield "event: error\ndata: " + CRITICAL_ERROR + "\n\n"


@app.get("/search/{indexer_id}")
async def search_single_indexer(indexer_id: str, query: str):
    """Search a specific indexer"""
    if not indexer_id or not indexer_id.strip():
        raise HTTPException(status_code=400, detail="Indexer ID is required and cannot be empty")

    if not query or not query.strip():
        raise HTTPException(status_code=400, detail="Query parameter is required and cannot be empty")

    try:
        return StreamingResponse(
            single_indexer_event_generator(indexer_id.strip(), query.strip()),
            media_type=STREAM_MEDIA_TYPE,
        )
    except Exception as e:  # noqa: BLE001
        logger.error(f"Error in single indexer search endpoint: {e!s}")
        raise HTTPException(status_code=500, detail="Internal server error occurred during single indexer search") from e


@app.post("/search/multiple")
async def search_multiple_indexers(query: str, request: MultipleIndexerSearchRequest):
    """Search multiple specific indexers"""
    # Validate input
    if not request.indexer_ids or len(request.indexer_ids) == 0:
        raise HTTPException(status_code=400, detail="At least one indexer ID is required")

    if not query or not query.strip():
        raise HTTPException(status_code=400, detail="Query parameter is required and cannot be empty")

    # Remove duplicates and empty/whitespace-only IDs
    unique_indexer_ids = list({idx.strip() for idx in request.indexer_ids if idx and idx.strip()})

    if not unique_indexer_ids:
        raise HTTPException(status_code=400, detail="At least one valid indexer ID is required")

    try:
        return StreamingResponse(
            multiple_indexers_event_generator(unique_indexer_ids, query.strip()),
            media_type=STREAM_MEDIA_TYPE,
        )
    except Exception as e:  # noqa: BLE001
        logger.error(f"Error in multiple indexer search endpoint: {e!s}")
        raise HTTPException(
            status_code=500,
            detail="Internal server error occurred during multiple indexer search"
        ) from e


@app.get("/")
async def root():
    return {
        "message": "Jackett Python API - Enhanced",
        "version": "2.1.0",
        "endpoints": {
            "/search": "Search all configured indexers",
            "/search/{indexer_id}": "Search a specific indexer",
            "/search/multiple": "Search multiple specific indexers (POST with JSON body)",
            "/indexers": "Get detailed list of configured indexers with site links and supported categories",
        },
        "enhancements": {
            "multiple_indexer_search": "New POST endpoint at /search/multiple accepts array of indexer IDs",
            "indexers_endpoint": "Returns [{'id': 'indexer_id', 'site_link': 'https://...', 'categories': [...]}] instead of just IDs",
            "backward_compatibility": "All existing search functions remain unchanged",
            "caching": "Enhanced caching with detailed indexer information",
        },
        "usage_examples": {
            "multiple_search": {
                "method": "POST",
                "url": "/search/multiple?query=your+search+query",
                "body": {
                    "indexer_ids": ["indexer1", "indexer2", "indexer3"],
                },
                "description": "Search only the specified indexers with query in URL parameter",
            },
        },
    }
