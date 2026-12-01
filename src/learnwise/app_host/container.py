from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from learnwise.app_host.bootstrap import ensure_active_prompt
from learnwise.app_host.settings import Settings
from learnwise.application.clients import LLMClient, LlmCallLog, LLMProvider
from learnwise.application.queries import ReviewTraceQuery, UsageStatsQuery
from learnwise.application.services import ProcessMessageService, ReviewService
from learnwise.domain import (
    PromptEvaluationService,
    PromptRepository,
    ReviewRepository,
    SampleRepository,
)
from learnwise.infrastructure.llm import (
    FakeLLMProvider,
    OllamaLLMProvider,
    UnavailableLLMProvider,
    create_ollama_client,
)
from learnwise.infrastructure.observability import (
    MeteredLlmCallLog,
    MeteredReviewRepository,
    Metrics,
)
from learnwise.infrastructure.scheduling import InProcessJobScheduler
from learnwise.infrastructure.sqlite import (
    Database,
    SqliteLlmCallLog,
    SqlitePromptRepository,
    SqliteReviewRepository,
    SqliteSampleRepository,
)


@dataclass(frozen=True, slots=True)
class LLMProviders:
    """Which provider serves which role: the classifier runs `/process` and
    candidate evaluation, the (stronger) judge grades samples and proposes prompts."""

    classifier: LLMProvider
    judge: LLMProvider
    close: Callable[[], Awaitable[None]] | None = None
    """Releases the providers' connections; called when the container closes."""

    @classmethod
    def unavailable(cls) -> "LLMProviders":
        provider = UnavailableLLMProvider()
        return cls(classifier=provider, judge=provider)

    @classmethod
    def from_settings(cls, settings: Settings) -> "LLMProviders":
        if settings.llm_provider == "ollama":
            client = create_ollama_client(settings.ollama_url, settings.llm_timeout_seconds)
            return cls(
                classifier=OllamaLLMProvider(client, settings.classifier_model, settings.classifier_think),
                judge=OllamaLLMProvider(client, settings.judge_model, settings.judge_think),
                close=client.close,
            )
        if settings.llm_provider == "fake":
            fake = FakeLLMProvider(settings.fake_faults)
            return cls(classifier=fake, judge=fake)
        return cls.unavailable()


@dataclass(frozen=True, slots=True)
class Container:
    """Composition root: builds every dependency once per application.

    Concrete adapters (SQLite, LLM providers) are chosen only here; services
    receive them through the domain and application interfaces. Services are
    singletons: `ReviewService` relies on a single instance for its request lock.

    `start` launches the background review jobs and resumes unfinished reviews;
    `close` stops them and closes the database.
    """

    database: Database
    prompts_repository: PromptRepository
    samples_repository: SampleRepository
    reviews_repository: ReviewRepository
    process_message_service: ProcessMessageService
    review_service: ReviewService
    scheduler: InProcessJobScheduler
    providers: LLMProviders
    metrics: Metrics
    llm_call_log: LlmCallLog
    review_trace_query: ReviewTraceQuery
    usage_stats_query: UsageStatsQuery

    @classmethod
    async def create(
        cls, settings: Settings, providers: LLMProviders, metrics: Metrics | None = None
    ) -> "Container":
        metrics = metrics or Metrics()
        database = Database(settings.database_path)
        await database.connect()
        try:
            prompts = SqlitePromptRepository(database)
            samples = SqliteSampleRepository(database)
            # Metrics are collected by decorators, so services know nothing about them.
            reviews = MeteredReviewRepository(SqliteReviewRepository(database), metrics)
            llm_call_log = MeteredLlmCallLog(SqliteLlmCallLog(database), metrics)
            classifier_client = LLMClient(providers.classifier, llm_call_log)
            judge_client = LLMClient(providers.judge, llm_call_log)
            scheduler = InProcessJobScheduler()

            await ensure_active_prompt(prompts)

            return cls(
                database=database,
                prompts_repository=prompts,
                samples_repository=samples,
                reviews_repository=reviews,
                process_message_service=ProcessMessageService(
                    prompts_repository=prompts,
                    samples_repository=samples,
                    llm_client=classifier_client,
                    retry_policy=settings.process_retry_policy,
                ),
                review_service=ReviewService(
                    evaluation_service=PromptEvaluationService(),
                    prompts_repository=prompts,
                    samples_repository=samples,
                    reviews_repository=reviews,
                    judge_client=judge_client,
                    classifier_client=classifier_client,
                    scheduler=scheduler,
                    settings=settings.review,
                ),
                scheduler=scheduler,
                providers=providers,
                metrics=metrics,
                llm_call_log=llm_call_log,
                review_trace_query=ReviewTraceQuery(reviews, prompts, llm_call_log),
                usage_stats_query=UsageStatsQuery(llm_call_log, prompts),
            )
        except BaseException:
            await database.close()
            raise

    async def start(self) -> None:
        self.scheduler.start(self.review_service.run_stage)
        await self.review_service.recover()

    async def close(self) -> None:
        await self.scheduler.stop()
        if self.providers.close is not None:
            await self.providers.close()
        await self.database.close()
