from pydantic import BaseModel, ValidationError

from learnwise.application.clients.llm.errors import LlmInvalidOutputError
from learnwise.application.clients.llm.llm_provider import LLMProvider


class LLMClient:
    """Asks the LLM for structured output and validates the reply.

    Validation happens here, once, for every provider: callers either get an
    instance of `output_type` or an `LlmError`.
    """

    def __init__(self, provider: LLMProvider) -> None:
        self._provider = provider

    async def generate[M: BaseModel](
        self, *, system_prompt: str, user_prompt: str, output_type: type[M]
    ) -> M:
        raw = await self._provider.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_schema=output_type.model_json_schema(),
        )
        try:
            return output_type.model_validate_json(raw)
        except ValidationError as exc:
            # Only the count and schema name: the raw reply may be large or echo user input.
            raise LlmInvalidOutputError(
                f"{output_type.__name__}: {exc.error_count()} validation error(s)"
            ) from exc
