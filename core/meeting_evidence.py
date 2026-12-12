"""Evidence schemas for stored meeting facts. Every supplied field needs an exact quote."""
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")
    segment_id: str
    quote: str = Field(min_length=1, max_length=4000)


class MeetingFact(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["action", "decision"]
    text: str = Field(min_length=1, max_length=2000)
    evidence: list[Evidence] = Field(min_length=1, max_length=10)
    owner: str | None = None
    deadline: str | None = None
    status: Literal["pending", "done"] | None = None
    topic: str | None = None
    supersedes: str | None = None
