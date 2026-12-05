import httpx
from fastapi import Request


def get_http_client(request: Request) -> httpx.AsyncClient:
    """Provide the shared AsyncClient stored on FastAPI app state."""
    return request.app.state.http_client
