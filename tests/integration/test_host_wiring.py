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
from learnwise.infrastructure.llm import FakeLLMProvider, FaultInjection, OllamaLLMProvider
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


def test_settings_read_ollama_configuration_from_env() -> None:
    settings = Settings.from_env(
        {
            "LEARNWISE_LLM_PROVIDER": "Ollama",
            "LEARNWISE_OLLAMA_URL": "http://gpu-box:11434",
            "LEARNWISE_CLASSIFIER_MODEL": "qwen3:1.7b",
            "LEARNWISE_JUDGE_MODEL": "qwen3:8b",
            "LEARNWISE_JUDGE_THINK": "high",
            "LEARNWISE_LLM_TIMEOUT": "90",
            "LEARNWISE_PROCESS_TIMEOUT": "45",
        }
    )
    assert settings.llm_provider == "ollama"
    assert settings.ollama_url == "http://gpu-box:11434"
    assert (settings.classifier_model, settings.judge_model) == ("qwen3:1.7b", "qwen3:8b")
    assert (settings.classifier_think, settings.judge_think) == (False, "high")
    assert settings.llm_timeout_seconds == 90
    assert settings.process_retry_policy.total_timeout == 45
    assert settings.review.retry_policy.total_timeout == 180


def test_settings_defaults_keep_llm_calls_off() -> None:
    settings = Settings.from_env({})
    assert settings.llm_provider == "none"
    assert settings.classifier_think is False  # classification is fast without "thinking"
    assert settings.judge_think is None
    assert settings.ollama_url == "http://localhost:11434"


@pytest.mark.parametrize(
    ("value", "think"),
    [("", None), ("true", True), ("FALSE", False), ("0", False), ("medium", "medium")],
)
def test_think_values_are_parsed(value: str, think: object) -> None:
    assert Settings.from_env({"LEARNWISE_JUDGE_THINK": value}).judge_think == think


def test_unknown_think_value_is_rejected() -> None:
    with pytest.raises(ValueError, match="think"):
        Settings.from_env({"LEARNWISE_CLASSIFIER_THINK": "maybe"})


def test_settings_read_fake_provider_faults_from_env() -> None:
    settings = Settings.from_env(
        {
            "LEARNWISE_LLM_PROVIDER": "fake",
            "LEARNWISE_FAKE_FAILURE_RATE": "0.2",
            "LEARNWISE_FAKE_INVALID_RATE": "0.1",
            "LEARNWISE_FAKE_LATENCY": "0.5",
            "LEARNWISE_FAKE_SEED": "42",
        }
    )
    assert settings.llm_provider == "fake"
    assert settings.fake_faults == FaultInjection(
        failure_rate=0.2, invalid_output_rate=0.1, latency_seconds=0.5, seed=42
    )


def test_fake_provider_plays_both_roles() -> None:
    providers = LLMProviders.from_settings(Settings(llm_provider="fake"))
    assert isinstance(providers.classifier, FakeLLMProvider)
    assert providers.judge is providers.classifier
    assert providers.close is None


def test_unknown_llm_provider_is_rejected() -> None:
    with pytest.raises(ValueError, match="LEARNWISE_LLM_PROVIDER"):
        Settings.from_env({"LEARNWISE_LLM_PROVIDER": "openai"})


async def test_ollama_providers_share_one_client() -> None:
    providers = LLMProviders.from_settings(
        Settings(
            llm_provider="ollama",
            classifier_model="small",
            judge_model="big",
            judge_think="high",
        )
    )
    classifier, judge = providers.classifier, providers.judge
    assert isinstance(classifier, OllamaLLMProvider) and isinstance(judge, OllamaLLMProvider)
    assert classifier._client is judge._client
    assert (classifier._model, classifier._think) == ("small", False)
    assert (judge._model, judge._think) == ("big", "high")
    assert providers.close is not None
    await providers.close()


def test_without_a_provider_setting_llm_calls_fail_fast() -> None:
    providers = LLMProviders.from_settings(Settings())
    assert providers.close is None
    assert type(providers.classifier).__name__ == "UnavailableLLMProvider"


async def test_container_closes_the_providers(settings: Settings) -> None:
    closed: list[bool] = []

    async def close() -> None:
        closed.append(True)

    provider = ScriptedProvider([])
    container = await Container.create(settings, LLMProviders(provider, provider, close=close))
    await container.close()
    assert closed == [True]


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
