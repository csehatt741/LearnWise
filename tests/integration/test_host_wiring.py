"""The host's composition root over a real SQLite file: startup, dependency
providers and shutdown, with LLM providers swapped in from outside."""

from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from learnwise.app_host.bootstrap import INITIAL_INSTRUCTIONS
from learnwise.app_host.container import Container, LLMProviders
from learnwise.app_host.dependencies import (
    ContainerDep,
    ProcessMessageServiceDep,
    ReviewServiceDep,
)
from learnwise.app_host.main import create_app
from learnwise.app_host.settings import Settings
from learnwise.application.errors import ClassificationFailed
from learnwise.domain import Category, PromptStatus, ReviewStage, ReviewStatus
from learnwise.infrastructure.sqlite import Database, SqlitePromptRepository
from tests.application.fakes import ScriptedProvider


def app_with_probe(settings: Settings, providers: LLMProviders | None = None) -> FastAPI:
    """The real app plus a route that reports what the dependency providers hand out."""
    app = create_app(settings, providers)

    @app.get("/probe")
    async def probe(
        container: ContainerDep,
        process: ProcessMessageServiceDep,
        review: ReviewServiceDep,
    ) -> dict[str, int | bool]:
        return {
            "process": id(process),
            "review": id(review),
            "from_container": process is container.process_message_service
            and review is container.review_service,
        }

    return app


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(database_path=str(tmp_path / "learnwise.db"))


def test_settings_read_database_path_from_env() -> None:
    assert Settings.from_env({"LEARNWISE_DATABASE_PATH": "/data/lw.db"}).database_path == "/data/lw.db"
    assert Settings.from_env({}).database_path == "learnwise.db"


def test_routes_get_the_same_service_instances(settings: Settings) -> None:
    with TestClient(app_with_probe(settings)) as client:
        first = client.get("/probe").json()
        second = client.get("/probe").json()
    assert first["from_container"] is True
    assert first == second  # singletons, not built per request


async def test_first_start_seeds_the_initial_prompt_once(settings: Settings) -> None:
    for _ in range(2):  # second start must not seed again
        with TestClient(create_app(settings)):
            pass

    db = Database(settings.database_path)
    await db.connect()
    try:
        prompts = SqlitePromptRepository(db)
        active = await prompts.get_active()
        assert active is not None
        assert (active.version, active.instructions) == (1, INITIAL_INSTRUCTIONS)
        assert active.status is PromptStatus.ACTIVE
        assert await prompts.next_version() == 2
    finally:
        await db.close()


async def test_container_wires_services_to_sqlite_and_providers(settings: Settings) -> None:
    classifier = ScriptedProvider(['{"category": "match_result"}'])
    container = await Container.create(settings, LLMProviders(classifier, ScriptedProvider([])))
    try:
        sample = await container.process_message_service.process_message(
            "Who won the Champions League final in 2024?", idempotency_key="k1"
        )
        assert sample.output.category is Category.MATCH_RESULT
        assert sample.prompt_version.instructions == INITIAL_INSTRUCTIONS
        assert classifier.calls[0].system_prompt == INITIAL_INSTRUCTIONS
        assert await container.samples_repository.find("k1") == sample  # stored in SQLite
    finally:
        await container.close()


async def test_without_a_provider_processing_fails_fast(settings: Settings) -> None:
    container = await Container.create(settings, LLMProviders.unavailable())
    try:
        with pytest.raises(ClassificationFailed, match="no LLM provider is configured"):
            await container.process_message_service.process_message("Who is Pedri?")
    finally:
        await container.close()


async def test_container_runs_review_stages_in_the_background(settings: Settings) -> None:
    container = await Container.create(settings, LLMProviders.unavailable())
    try:
        await container.start()
        review = await container.review_service.request_review()
        await container.scheduler.join()  # the background jobs ran the review

        done = await container.reviews_repository.get(review.id)
        assert (done.status, done.stage) == (ReviewStatus.COMPLETED, ReviewStage.DONE)
        assert done.reason == "no samples to review"
    finally:
        await container.close()


async def test_startup_resumes_a_review_left_unfinished(settings: Settings) -> None:
    container = await Container.create(settings, LLMProviders.unavailable())
    review = await container.review_service.request_review()  # queued, never run
    await container.close()  # the process stops before the job runs

    container = await Container.create(settings, LLMProviders.unavailable())
    try:
        await container.start()  # recovery reschedules it
        await container.scheduler.join()
        assert (await container.reviews_repository.get(review.id)).status is ReviewStatus.COMPLETED
    finally:
        await container.close()
