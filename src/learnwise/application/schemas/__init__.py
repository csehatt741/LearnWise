"""Structured-output schemas the LLM must produce (pydantic models)."""

from learnwise.application.schemas.classification import ClassificationOutput
from learnwise.application.schemas.judgment import JudgmentOutput
from learnwise.application.schemas.prompt_proposal import PromptProposalOutput

__all__ = ["ClassificationOutput", "JudgmentOutput", "PromptProposalOutput"]
