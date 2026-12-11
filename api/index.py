"""ScamShield UK API.

Run locally from the repository root:
    uv run --group dev uvicorn api.index:app --reload
Then open http://127.0.0.1:8000/docs to try it in the browser.

On Vercel this file is the Python function; it exposes `app`.

Privacy: the message text is scored in memory and returned to the caller.
It is never logged or stored.
"""

import sys
from pathlib import Path
from typing import Literal

# Make the `scamshield` package importable when this file runs as a Vercel function.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI  # noqa: E402
from pydantic import BaseModel, Field, field_validator  # noqa: E402

from scamshield.agent import analyse  # noqa: E402
from scamshield.predict import load_model, predict  # noqa: E402

MAX_LENGTH = 2000  # characters; a long email, far more than any text message

app = FastAPI(
    title="ScamShield UK API",
    description="Scores a text or email for how likely it is to be a scam.",
    version="0.1.0",
)


class ClassifyRequest(BaseModel):
    text: str = Field(
        min_length=1,
        max_length=MAX_LENGTH,
        description="The suspicious message, pasted as plain text.",
        examples=["Royal Mail: your parcel is held. Pay £1.99 at https://rm-fee.example"],
    )

    @field_validator("text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank")
        return value.strip()


Channel = Literal["text", "email", "call", "messaging_app", "website"]


class AnalyseRequest(ClassifyRequest):
    channel: Channel = Field(default="text", description="How the message arrived.")


class TopTerm(BaseModel):
    term: str
    contribution: float


class ClassifyResponse(BaseModel):
    probability: float = Field(description="Scam probability from 0 to 1.")
    is_scam: bool
    risk_level: Literal["low", "medium", "high"]
    top_terms: list[TopTerm] = Field(description="Terms that raised the score most.")


class ToolCall(BaseModel):
    tool: str
    arguments: str
    result: dict


class AnalyseResponse(BaseModel):
    verdict: Literal["likely_scam", "suspicious", "likely_genuine"]
    summary: str
    red_flags: list[str]
    next_steps: list[str] = Field(description="UK reporting steps, from a fixed table.")
    classifier: ClassifyResponse
    mode: Literal["agent", "fallback"] = Field(
        description="'agent' when the AI review ran, 'fallback' when only the automatic checks did."
    )
    tool_calls: list[ToolCall] = Field(description="Every check the agent ran, for transparency.")


class HealthResponse(BaseModel):
    status: Literal["ok"]
    model_terms: int


def risk_level(probability: float) -> Literal["low", "medium", "high"]:
    if probability >= 0.7:
        return "high"
    if probability >= 0.3:
        return "medium"
    return "low"


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Confirms the API is up and the model file loads."""
    return HealthResponse(status="ok", model_terms=len(load_model()["terms"]))


def to_classify_response(result: dict) -> ClassifyResponse:
    return ClassifyResponse(
        probability=round(result["probability"], 4),
        is_scam=result["is_scam"],
        risk_level=risk_level(result["probability"]),
        top_terms=result["top_terms"],
    )


@app.post("/api/classify", response_model=ClassifyResponse)
def classify(request: ClassifyRequest) -> ClassifyResponse:
    """Score one message with the trained classifier. Fast, no AI call."""
    return to_classify_response(predict(request.text))


@app.post("/api/analyse", response_model=AnalyseResponse)
def analyse_message(request: AnalyseRequest) -> AnalyseResponse:
    """Full check: classifier score plus the agent's link and domain checks."""
    result = analyse(request.text, channel=request.channel)
    return AnalyseResponse(
        verdict=result["verdict"],
        summary=result["summary"],
        red_flags=result["red_flags"],
        next_steps=result["next_steps"],
        classifier=to_classify_response(result["classifier"]),
        mode=result["mode"],
        tool_calls=result["tool_calls"],
    )
