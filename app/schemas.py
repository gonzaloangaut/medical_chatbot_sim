"""Public request and response contract for the local web and CLI clients."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from app.chatbot.conversation import HISTORY_WINDOW

MAX_MESSAGE_CHARS = 8000


class Message(BaseModel):
    role: Literal["user", "assistant"] = Field(
        default="user",
        description="Role of the message sender.",
    )
    content: str = Field(
        ...,
        min_length=1,
        max_length=MAX_MESSAGE_CHARS,
        examples=["Tengo fiebre."],
    )

    @field_validator("content")
    @classmethod
    def require_nonblank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Message content must not be blank.")
        return value


class ChatRequest(BaseModel):
    messages: list[Message] = Field(
        ...,
        min_length=1,
        max_length=HISTORY_WINDOW + 1,
    )

    @model_validator(mode="after")
    def require_latest_user_message(self):
        if self.messages[-1].role != "user":
            raise ValueError("The latest message must be from the user.")
        return self


class SourceResponse(BaseModel):
    title: str
    section: str
    source: str
    source_url: str


class ChatResponse(BaseModel):
    response: str
    sources: list[SourceResponse]
