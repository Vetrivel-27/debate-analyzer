# core/schemas.py
from dataclasses import dataclass, field
from typing import Optional
from enum import Enum


class ArgumentType(str, Enum):
    CLAIM   = "claim"
    PREMISE = "premise"
    OTHER   = "other"


class Stance(str, Enum):
    FAVOR   = "favor"
    AGAINST = "against"
    NEUTRAL = "neutral"


@dataclass
class Argument:
    text:       str
    arg_type:   ArgumentType
    confidence: float
    speaker:    Optional[str] = None


@dataclass
class StanceResult:
    stance:     Stance
    confidence: float
    topic:      str


@dataclass
class Topic:
    label:      str
    keywords:   list[str]
    confidence: float


@dataclass
class RetrievedEvidence:
    text:            str
    source:          str          # "pgvector" or "neo4j"
    relevance_score: float
    topic:           Optional[str] = None
    stance:          Optional[str] = None


@dataclass
class CounterSuggestion:
    suggestion: str
    reasoning:  str
    evidence:   list[RetrievedEvidence]
    confidence: float


@dataclass
class DebateAnalysis:
    raw_text:            str
    arguments:           list[Argument]
    stance:              StanceResult
    topics:              list[Topic]
    counter_suggestions: list[CounterSuggestion]
    debate_id:           str
    latency_ms:          float
