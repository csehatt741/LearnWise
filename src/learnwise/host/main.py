from fastapi import FastAPI

from learnwise.host.api import health


def create_app() -> FastAPI:
    app = FastAPI(title="LearnWise")
    app.include_router(health.router)
    return app


app = create_app()
