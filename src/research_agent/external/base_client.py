"""Base HTTP client with retry logic, rate limiting, and caching."""

import asyncio
import logging
from datetime import datetime, timedelta
from functools import wraps
from typing import Any, Callable, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)


class RateLimiter:
    """
    Rate limiter for API calls.

    Implements token bucket algorithm to limit requests per time period.
    """

    def __init__(self, max_calls: int, period: timedelta):
        """
        Initialize rate limiter.

        Args:
            max_calls: Maximum number of calls allowed in period
            period: Time period for rate limiting

        Example:
            >>> limiter = RateLimiter(max_calls=10, period=timedelta(seconds=60))
        """
        self.max_calls = max_calls
        self.period = period
        self.calls: List[datetime] = []

    async def acquire(self) -> None:
        """
        Wait if rate limit would be exceeded.

        Blocks until a call can be made without exceeding rate limit.
        """
        now = datetime.now()

        # Remove old calls outside the period
        self.calls = [c for c in self.calls if now - c < self.period]

        if len(self.calls) >= self.max_calls:
            # Calculate wait time
            oldest_call = min(self.calls)
            wait_time = (oldest_call + self.period - now).total_seconds()

            if wait_time > 0:
                logger.info(f"Rate limit reached, waiting {wait_time:.1f}s")
                await asyncio.sleep(wait_time)
                # Recursively check again
                await self.acquire()

        self.calls.append(datetime.now())


def rate_limited(max_calls: int = 10, period_seconds: int = 60):
    """
    Decorator for rate-limited async functions.

    Args:
        max_calls: Maximum calls per period
        period_seconds: Period in seconds

    Example:
        >>> @rate_limited(max_calls=5, period_seconds=60)
        ... async def fetch_data():
        ...     pass
    """
    limiter = RateLimiter(max_calls, timedelta(seconds=period_seconds))

    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args, **kwargs):
            await limiter.acquire()
            return await func(*args, **kwargs)

        return wrapper

    return decorator


class SimpleCache:
    """
    Simple in-memory cache for API responses.

    Stores responses with TTL (time-to-live) expiration.
    """

    def __init__(self, ttl_seconds: int = 3600):
        """
        Initialize cache.

        Args:
            ttl_seconds: Time-to-live for cached items in seconds
        """
        self.ttl = timedelta(seconds=ttl_seconds)
        self.cache: Dict[str, tuple[Any, datetime]] = {}

    def get(self, key: str) -> Optional[Any]:
        """
        Get item from cache if not expired.

        Args:
            key: Cache key

        Returns:
            Cached value or None if expired/missing
        """
        if key in self.cache:
            value, timestamp = self.cache[key]
            if datetime.now() - timestamp < self.ttl:
                logger.debug(f"Cache hit: {key}")
                return value
            else:
                # Expired, remove it
                del self.cache[key]
                logger.debug(f"Cache expired: {key}")

        logger.debug(f"Cache miss: {key}")
        return None

    def set(self, key: str, value: Any) -> None:
        """
        Store item in cache.

        Args:
            key: Cache key
            value: Value to cache
        """
        self.cache[key] = (value, datetime.now())
        logger.debug(f"Cached: {key}")

    def clear(self) -> None:
        """Clear all cached items."""
        self.cache.clear()
        logger.info("Cache cleared")

    def size(self) -> int:
        """Get number of cached items."""
        return len(self.cache)


class BaseHTTPClient:
    """
    Base HTTP client with retry, rate limiting, and caching.

    Provides common functionality for external API clients.
    """

    def __init__(
        self,
        base_url: str,
        timeout: float = 30.0,
        max_retries: int = 3,
        cache_ttl: int = 3600,
    ):
        """
        Initialize base HTTP client.

        Args:
            base_url: Base URL for API
            timeout: Request timeout in seconds
            max_retries: Maximum number of retries on failure
            cache_ttl: Cache time-to-live in seconds

        Example:
            >>> client = BaseHTTPClient(base_url="https://api.example.com")
        """
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.cache = SimpleCache(ttl_seconds=cache_ttl)

    async def _fetch_with_retry(
        self,
        url: str,
        method: str = "GET",
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        **kwargs,
    ) -> httpx.Response:
        """
        Fetch URL with exponential backoff retry.

        Args:
            url: URL to fetch
            method: HTTP method (GET, POST, etc.)
            params: Query parameters
            headers: HTTP headers
            **kwargs: Additional httpx arguments

        Returns:
            httpx.Response: HTTP response

        Raises:
            httpx.HTTPError: If all retries fail
        """
        last_exception = None

        for attempt in range(self.max_retries):
            try:
                async with httpx.AsyncClient() as client:
                    response = await client.request(
                        method=method,
                        url=url,
                        params=params,
                        headers=headers,
                        timeout=self.timeout,
                        **kwargs,
                    )
                    response.raise_for_status()
                    return response

            except (httpx.RequestError, httpx.HTTPStatusError) as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    # Exponential backoff: 2^attempt seconds
                    wait_time = 2**attempt
                    logger.warning(
                        f"Request failed (attempt {attempt + 1}/{self.max_retries}), "
                        f"retrying in {wait_time}s: {e}"
                    )
                    await asyncio.sleep(wait_time)
                else:
                    logger.error(f"All {self.max_retries} retries failed: {e}")

        # All retries failed
        raise last_exception  # type: ignore

    def _make_cache_key(
        self, url: str, params: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Create cache key from URL and parameters.

        Args:
            url: URL
            params: Query parameters

        Returns:
            str: Cache key
        """
        if params:
            param_str = "&".join(f"{k}={v}" for k, v in sorted(params.items()))
            return f"{url}?{param_str}"
        return url

    async def get(
        self,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        use_cache: bool = True,
    ) -> httpx.Response:
        """
        GET request with caching and retry.

        Args:
            endpoint: API endpoint (appended to base_url)
            params: Query parameters
            headers: HTTP headers
            use_cache: Whether to use cache

        Returns:
            httpx.Response: HTTP response

        Example:
            >>> response = await client.get("/search", params={"q": "test"})
        """
        # Build URL - only add slash if endpoint is not empty
        if endpoint:
            url = f"{self.base_url}/{endpoint.lstrip('/')}"
        else:
            url = self.base_url
        cache_key = self._make_cache_key(url, params)

        # Check cache
        if use_cache:
            cached = self.cache.get(cache_key)
            if cached is not None:
                # Return a mock response with cached data
                # Note: This is a simplified approach; in production,
                # you might cache the full response object
                return cached

        # Fetch from API
        response = await self._fetch_with_retry(
            url, method="GET", params=params, headers=headers
        )

        # Cache successful response
        if use_cache and response.status_code == 200:
            self.cache.set(cache_key, response)

        return response

    async def post(
        self,
        endpoint: str,
        data: Optional[Dict[str, Any]] = None,
        json: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> httpx.Response:
        """
        POST request with retry (no caching).

        Args:
            endpoint: API endpoint
            data: Form data
            json: JSON data
            headers: HTTP headers

        Returns:
            httpx.Response: HTTP response

        Example:
            >>> response = await client.post("/submit", json={"key": "value"})
        """
        # Build URL - only add slash if endpoint is not empty
        if endpoint:
            url = f"{self.base_url}/{endpoint.lstrip('/')}"
        else:
            url = self.base_url
        return await self._fetch_with_retry(
            url, method="POST", data=data, json=json, headers=headers
        )
