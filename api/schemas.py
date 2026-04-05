# api/schemas.py
from pydantic import BaseModel
from typing import Optional


class AnalyzeRequest(BaseModel):
    text:      str
    speaker:   Optional[str] = None
    debate_id: Optional[str] = None


class ArgumentOut(BaseModel):
    text:       str
    arg_type:   str
    confidence: float
    speaker:    Optional[str]


class StanceOut(BaseModel):
    stance:     str
    confidence: float
    topic:      str


class TopicOut(BaseModel):
    label:      str
    keywords:   list[str]
    confidence: float


class EvidenceOut(BaseModel):
    text:            str
    source:          str
    relevance_score: float


class SuggestionOut(BaseModel):
    suggestion: str
    reasoning:  str
    evidence:   list[EvidenceOut]
    confidence: float


class AnalyzeResponse(BaseModel):
    debate_id:           str
    arguments:           list[ArgumentOut]
    stance:              StanceOut
    topics:              list[TopicOut]
    counter_suggestions: list[SuggestionOut]
    latency_ms:          float
