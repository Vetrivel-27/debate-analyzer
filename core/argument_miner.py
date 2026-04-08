# core/argument_miner.py
import re
import os
from transformers import pipeline
from core.schemas import Argument, ArgumentType


# Heuristic keyword sets for claim vs premise distinction
_PREMISE_KEYWORDS = [
    "because", "since", "therefore", "thus", "as a result",
    "which means", "this shows", "evidence shows", "studies show",
    "data shows", "according to", "research shows", "percent", "%",
    "million", "billion", "trillion", "statistics show", "has shown",
    "have shown", "demonstrates", "proves", "indicates", "suggests",
    "without intervention", "if we", "when we",
    "due to", "caused by", "lead to", "leads to", "resulting in",
]

_CLAIM_KEYWORDS = [
    "is necessary", "must be", "should be", "need to", "is essential",
    "is required", "is important", "is the only", "is the best",
    "we must", "we should", "we need", "i believe", "i argue",
    "i contend", "it is clear", "it is obvious", "it is evident",
    "absolutely", "fundamentally", "critically", "urgently",
    "better than", "worse than", "well prepared", "bad preparation",
    "is good", "is bad", "will help", "won't help", "prepared well",
]


def _refine_type(sentence: str, raw_label: str) -> ArgumentType:
    """
    Refine argument type using keyword heuristics.
    Only called when roberta-argument flagged the sentence as argumentative.
    """
    lower = sentence.lower()

    premise_hits = sum(1 for kw in _PREMISE_KEYWORDS if kw in lower)
    claim_hits   = sum(1 for kw in _CLAIM_KEYWORDS   if kw in lower)

    if premise_hits > claim_hits:
        return ArgumentType.PREMISE
    elif claim_hits > premise_hits:
        return ArgumentType.CLAIM
    else:
        # Default: if roberta said ARGUMENT/LABEL_1 keep CLAIM, else PREMISE
        if raw_label in ("LABEL_1", "ARGUMENT"):
            return ArgumentType.CLAIM
        return ArgumentType.PREMISE


class ArgumentMiner:
    """
    Classifies each sentence in debate text as claim, premise, or other.

    Stage 1: chkla/roberta-argument detects if sentence is argumentative
    Stage 2: keyword heuristics refine argumentative sentences into
             CLAIM (asserting a position) vs PREMISE (providing evidence)

    Model : chkla/roberta-argument (125M params, CPU-friendly)
    Input : raw debate text (str), optional speaker name (str)
    Output: list[Argument]
    """

    # roberta-argument labels:
    # LABEL_0 / NON-ARGUMENT = not an argument (OTHER)
    # LABEL_1 / ARGUMENT = argument (we then refine to CLAIM or PREMISE)
    NON_ARG_LABELS = ("LABEL_0", "NON-ARGUMENT")

    def __init__(self):
        model_name = os.getenv("ARGUMENT_MODEL", "chkla/roberta-argument")
        local_path = os.path.abspath(os.path.join("models", "argument_miner"))

        from huggingface_hub import snapshot_download
        if not os.path.exists(local_path):
            print(f"Downloading {model_name} to {local_path}...")
            snapshot_download(repo_id=model_name, local_dir=local_path, local_dir_use_symlinks=False)

        self._pipe = pipeline(
            "text-classification",
            model=local_path,
            device=-1,       # CPU always
            batch_size=8,
        )

    def extract(self, text: str, speaker: str = None) -> list[Argument]:
        sentences = self._split(text)
        if not sentences:
            return []

        results = self._pipe(sentences, truncation=True, max_length=512)

        arguments = []
        for sentence, r in zip(sentences, results):
            if r["label"] in self.NON_ARG_LABELS:
                # Promotion heuristic: force check if it has strong debate keywords
                lower = sentence.lower()
                premise_hits = sum(1 for kw in _PREMISE_KEYWORDS if kw in lower)
                claim_hits   = sum(1 for kw in _CLAIM_KEYWORDS   if kw in lower)
                
                if premise_hits + claim_hits > 0 and len(sentence.split()) > 4:
                    arg_type = _refine_type(sentence, "LABEL_1") # Force promotion
                    conf = 0.51 # Just above threshold to bypass 'OTHER'
                else:
                    arg_type = ArgumentType.OTHER
                    conf = round(r["score"], 4)
            else:
                # Sentence is argumentative -- refine to CLAIM vs PREMISE
                arg_type = _refine_type(sentence, r["label"])
                conf = round(r["score"], 4)

            arguments.append(Argument(
                text=sentence,
                arg_type=arg_type,
                confidence=conf,
                speaker=speaker,
            ))

        return arguments

    def _split(self, text: str) -> list[str]:
        parts = re.split(r'(?<=[.!?])\s+', text.strip())
        return [s for s in parts if len(s.split()) > 3]

    def llm_verify(self, text: str, speaker: str = None) -> list[Argument]:
        """Fallback to LLM if local model + heuristics fail to find any arguments."""
        try:
            from core.llm_client import get_llm_client
            client = get_llm_client()
            prompt = f"""
Analyze this debate sentence. Is the speaker making a claim (stating an opinion/position) or providing a premise (providing evidence/reasoning)?
Sentence: "{text}"
Reply only with one word: CLAIM, PREMISE, or OTHER.
"""
            resp = client.complete("You are an argument detection agent.", prompt).strip().upper()
            if "CLAIM" in resp:
                return [Argument(text=text, arg_type=ArgumentType.CLAIM, confidence=0.8, speaker=speaker)]
            elif "PREMISE" in resp:
                return [Argument(text=text, arg_type=ArgumentType.PREMISE, confidence=0.8, speaker=speaker)]
        except Exception:
            pass
        return [Argument(text=text, arg_type=ArgumentType.OTHER, confidence=0.5, speaker=speaker)]
