from pydantic import BaseModel, ConfigDict, Field


class PromptProposalOutput(BaseModel):
    """Structured output of the proposer LLM: a new prompt and why it changed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    instructions: str = Field(min_length=20, max_length=4000)
    reason: str = Field(min_length=1, max_length=500)
