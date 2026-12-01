from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from learnwise.app_host.api import health
from learnwise.app_host.container import Container, LLMProviders
from learnwise.app_host.dependencies import bind_http_api
from learnwise.app_host.settings import Settings
from learnwise.infrastructure.http_api import install_error_handlers
from learnwise.infrastructure.http_api import router as http_api_router


def create_app(
    settings: Settings | None = None, providers: LLMProviders | None = None
) -> FastAPI:
    """Build the app. The container (database connection, repositories,
    services, background review jobs) is created at startup and closed at shutdown."""
    resolved_settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        # Built per startup: the container closes the providers' connections at shutdown.
        resolved_providers = providers or LLMProviders.from_settings(resolved_settings)
        container = await Container.create(resolved_settings, resolved_providers)
        app.state.container = container
        try:
            await container.start()
            yield
        finally:
            await container.close()

    app = FastAPI(title="LearnWise", lifespan=lifespan)
    install_error_handlers(app)
    app.include_router(health.router)
    app.include_router(http_api_router)
    bind_http_api(app)
    return app


app = create_app()
