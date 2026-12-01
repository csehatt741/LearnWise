from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from learnwise.app_host.api import health
from learnwise.app_host.container import Container, LLMProviders
from learnwise.app_host.settings import Settings


def create_app(
    settings: Settings | None = None, providers: LLMProviders | None = None
) -> FastAPI:
    """Build the app. The container (database connection, repositories,
    services, background review jobs) is created at startup and closed at shutdown."""
    resolved_settings = settings or Settings.from_env()
    resolved_providers = providers or LLMProviders.unavailable()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        container = await Container.create(resolved_settings, resolved_providers)
        app.state.container = container
        try:
            await container.start()
            yield
        finally:
            await container.close()

    app = FastAPI(title="LearnWise", lifespan=lifespan)
    app.include_router(health.router)
    return app


app = create_app()
