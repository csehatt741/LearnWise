"""HTTP API (FastAPI): routes, request/response DTOs and error mapping.

The host includes `router`, calls `install_error_handlers(app)` and binds the
placeholders in `dependencies` to its own providers.
"""

from fastapi import APIRouter

from learnwise.infrastructure.http_api import dependencies, process, reviews
from learnwise.infrastructure.http_api.errors import install_error_handlers

router = APIRouter()
router.include_router(process.router)
router.include_router(reviews.router)

__all__ = ["dependencies", "install_error_handlers", "router"]
