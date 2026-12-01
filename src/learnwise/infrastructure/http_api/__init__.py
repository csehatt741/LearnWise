"""HTTP API (FastAPI): routes, request/response DTOs, error mapping and request
correlation.

The host includes `router`, calls `install_error_handlers(app)`, adds
`RequestContextMiddleware` and binds the placeholders in `dependencies` to its
own providers.
"""

from fastapi import APIRouter

from learnwise.infrastructure.http_api import dependencies, observability, process, reviews
from learnwise.infrastructure.http_api.errors import install_error_handlers
from learnwise.infrastructure.http_api.middleware import RequestContextMiddleware

router = APIRouter()
router.include_router(process.router)
router.include_router(reviews.router)
router.include_router(observability.router)

__all__ = ["RequestContextMiddleware", "dependencies", "install_error_handlers", "router"]
