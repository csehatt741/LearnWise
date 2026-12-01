from dataclasses import dataclass

from learnwise.app_host.bootstrap import ensure_active_prompt
from learnwise.app_host.settings import Settings
from learnwise.application.clients import LLMClient, LLMProvider
from learnwise.application.services import ProcessMessageService, ReviewService
from learnwise.domain import (
    PromptEvaluationService,
    PromptRepository,
    ReviewRepository,
    SampleRepository,
)
from learnwise.infrastructure.llm import UnavailableLLMProvider
from learnwise.infrastructure.scheduling import InProcessJobScheduler
from learnwise.infrastructure.sqlite import (
    Database,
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

    @classmethod
    def unavailable(cls) -> "LLMProviders":
        provider = UnavailableLLMProvider()
        return cls(classifier=provider, judge=provider)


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

    @classmethod
    async def create(cls, settings: Settings, providers: LLMProviders) -> "Container":
        database = Database(settings.database_path)
        await database.connect()
        try:
            prompts = SqlitePromptRepository(database)
            samples = SqliteSampleRepository(database)
            reviews = SqliteReviewRepository(database)
            classifier_client = LLMClient(providers.classifier)
            judge_client = LLMClient(providers.judge)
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
            )
        except BaseException:
            await database.close()
            raise

    async def start(self) -> None:
        self.scheduler.start(self.review_service.run_stage)
        await self.review_service.recover()

    async def close(self) -> None:
        await self.scheduler.stop()
        await self.database.close()
