# core/counter_generator.py
import json
from core.llm_client import get_llm_client
from core.schemas import (
    Argument, ArgumentType, Stance, StanceResult,
    Topic, RetrievedEvidence, CounterSuggestion,
)

SYSTEM_PROMPT = """You are an expert debate coach analyzing a live debate.

You will be given:
1. A DEBATE TOPIC (the proposition being debated)
2. A SPEAKER'S ARGUMENTS (their claims and premises)
3. The speaker's DETECTED STANCE on the topic (favor, against, or neutral)
4. A list of RELEVANT EVIDENCE from debate archives, each prefixed with an index like [0], [1], etc.
5. PREVIOUS CONTEXT (The preceding turns in the same debate) — use this to resolve pronouns like 'it' or 'that' and understand the flow.

Your task: Generate exactly 3 counter-arguments that OPPOSE the speaker's
position on the specific topic.

Rules:
- Each counter-argument must directly address the speaker's claims
- For each suggestion, provide the indices of the evidence you used (e.g., [0, 2])
- Rate your confidence in each counter-argument from 0.0 to 1.0 based on how well it is supported by evidence and how directly it addresses the claims
- Ground your reasoning in the provided evidence when possible
- Do not invent statistics or facts not present in the evidence
- Each suggestion must be a single clear, specific sentence
- Each reasoning must be 2-3 sentences explaining why it is effective
- Stay focused on the debate topic — do not drift to unrelated subjects

Respond ONLY with valid JSON — no markdown fences, no preamble:
[
  {
    "suggestion": "the counter-argument in one clear sentence",
    "reasoning": "why this counter-argument is effective (2-3 sentences)",
    "evidence_indices": [0, 2],
    "confidence": 0.82
  }
]"""


class CounterGenerator:
    """
    Generates grounded counter-suggestions using retrieved evidence + LLM.

    Input : list[Argument], StanceResult, Topic, list[RetrievedEvidence]
    Output: list[CounterSuggestion]
    """

    def __init__(self):
        self._llm = get_llm_client()

    def generate(
        self,
        arguments: list[Argument],
        stance:    StanceResult,
        topic:     Topic,
        evidence:  list[RetrievedEvidence],
        history:   list[str] = None,
    ) -> list[CounterSuggestion]:

        # Use both claims and premises — both are valid targets for counter-arguments
        arg_texts = [a.text for a in arguments
                     if a.arg_type in (ArgumentType.CLAIM, ArgumentType.PREMISE)]
        if not arg_texts:
            return []

        user_prompt = self._build_prompt(arg_texts, stance, topic, evidence, history)
        raw         = self._llm.complete(SYSTEM_PROMPT, user_prompt)
        return self._parse(raw, evidence)

    def _build_prompt(
        self,
        claims:   list[str],
        stance:   StanceResult,
        topic:    Topic,
        evidence: list[RetrievedEvidence],
        history:  list[str] = None,
    ) -> str:
        # Index evidence so the LLM can refer back to it
        evidence_block = "\n".join(
            f"[{i}] [{e.source}] (relevance {e.relevance_score:.0%}) {e.text}"
            for i, e in enumerate(evidence[:5])
        )
        claims_block = "\n".join(f"- {c}" for c in claims)
        
        history_block = "None"
        if history:
            history_block = "\n".join(f"> {h}" for h in history)

        # Clean up BERTopic label format for readability
        clean_topic = topic.label.replace(" + ", ", ") if topic.label else "general"

        # Frame the stance clearly so the LLM knows what to counter
        stance_direction = stance.stance.value.upper()
        if stance.stance == Stance.FAVOR:
            counter_direction = "AGAINST"
        elif stance.stance == Stance.AGAINST:
            counter_direction = "IN FAVOR OF"
        else:
            counter_direction = "challenging"

        return f"""DEBATE TOPIC/PROPOSITION: {clean_topic}

PREVIOUS DEBATE CONTEXT (to understand the flow):
{history_block}

SPEAKER'S CURRENT ARGUMENTS:
{claims_block}

SPEAKER'S STANCE: {stance_direction} the proposition (confidence: {stance.confidence:.0%})

Your counter-arguments should argue {counter_direction} the proposition.

RELEVANT EVIDENCE FROM DEBATE ARCHIVES (use these indices in your response):
{evidence_block}

Generate 3 counter-arguments that oppose the speaker's CURRENT position on "{clean_topic}"."""

    def _parse(
        self,
        raw:      str,
        evidence: list[RetrievedEvidence],
    ) -> list[CounterSuggestion]:
        try:
            clean = raw.strip()
            # Strip markdown code fences if model adds them
            if clean.startswith("```"):
                clean = clean.split("```")[1]
                if clean.startswith("json"):
                    clean = clean[4:]
            parsed = json.loads(clean.strip())
            
            results = []
            for item in parsed[:3]:
                # Map evidence indices back to actual objects
                indices = item.get("evidence_indices", [])
                used_evidence = []
                for idx in indices:
                    if isinstance(idx, int) and 0 <= idx < len(evidence):
                        used_evidence.append(evidence[idx])
                
                # If LLM didn't credit any evidence, fall back to first one
                if not used_evidence and evidence:
                    used_evidence = evidence[:1]

                # Compute confidence from LLM self-rating + evidence relevance
                llm_conf = float(item.get("confidence", 0.5))
                llm_conf = max(0.0, min(1.0, llm_conf))  # clamp to [0, 1]
                
                if used_evidence:
                    avg_relevance = sum(e.relevance_score for e in used_evidence) / len(used_evidence)
                else:
                    avg_relevance = 0.0
                
                # Blend: 50% LLM self-assessment + 50% evidence relevance
                blended_confidence = round((llm_conf + avg_relevance) / 2, 4)

                results.append(CounterSuggestion(
                    suggestion=item["suggestion"],
                    reasoning=item["reasoning"],
                    evidence=used_evidence,
                    confidence=blended_confidence,
                ))
            return results
        except (json.JSONDecodeError, KeyError, IndexError):
            # Graceful fallback -- never crash the pipeline
            return [
                CounterSuggestion(
                    suggestion=raw[:300],
                    reasoning="JSON parsing failed -- raw model output returned.",
                    evidence=[],
                    confidence=0.1,
                )
            ]
