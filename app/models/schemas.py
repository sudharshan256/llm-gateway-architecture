
from typing import Literal

from pydantic import BaseModel, Field, model_validator


ModelName = Literal[
    "auto",
    "gemini/gemini-2.5-flash",
    "groq/openai/gpt-oss-120b",
    "cloudflare/@cf/meta/llama-3.3-70b-instruct-fp8-fast",
]


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, max_length=20000)


class ChatCompletionRequest(BaseModel):
    model: ModelName = "auto"

    messages: list[ChatMessage] = Field(
        min_length=1,
        max_length=40,
    )

    temperature: float = Field(
        default=0.7,
        ge=0,
        le=2,
    )

    max_tokens: int = Field(
        default=500,
        gt=0,
        le=4096,
    )

    @model_validator(mode="after")
    def validate_total_message_length(self):
        total_characters = sum(
            len(message.content)
            for message in self.messages
        )

        if total_characters > 100000:
            raise ValueError(
                "Combined message content cannot exceed 100,000 characters."
            )

        return self
