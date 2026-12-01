"""Repository interfaces for domain objects, implemented by infrastructure."""

from learnwise.domain.repositories.prompt_repository import PromptRepository
from learnwise.domain.repositories.review_repository import ReviewRepository
from learnwise.domain.repositories.sample_repository import SampleRepository

__all__ = ["PromptRepository", "ReviewRepository", "SampleRepository"]
