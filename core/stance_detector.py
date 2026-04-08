# core/stance_detector.py
import os
from transformers import pipeline
from core.schemas import Argument, ArgumentType, Stance, StanceResult


class StanceDetector:
    """
    Zero-shot stance classification using NLI.

    Evaluates the speaker's stance relative to the detected topic.
    The hypothesis is templated against the actual topic label for accuracy.

    Model : cross-encoder/nli-MiniLM2-L6-H768 (66M params, CPU-friendly)
    Input : list[Argument], topic string (from TopicModeler)
    Output: StanceResult

    To upgrade to a heavier model, change STANCE_MODEL in .env:
    STANCE_MODEL=facebook/bart-large-mnli  (400M params, needs 1.6GB RAM)
    """

    def __init__(self):
        model_name = os.getenv(
            "STANCE_MODEL",
            "cross-encoder/nli-MiniLM2-L6-H768"
        )
        local_path = os.path.abspath(os.path.join("models", "stance_detector"))

        from huggingface_hub import snapshot_download
        if not os.path.exists(local_path):
            print(f"Downloading {model_name} to {local_path}...")
            snapshot_download(repo_id=model_name, local_dir=local_path, local_dir_use_symlinks=False)

        self._pipe = pipeline(
            "zero-shot-classification",
            model=local_path,
            device=-1,
        )

    def detect(self, arguments: list[Argument], topic: str) -> StanceResult:
        claims = [a.text for a in arguments if a.arg_type == ArgumentType.CLAIM]

        # If no claims found, use all argumentative sentences
        if not claims:
            claims = [
                a.text for a in arguments
                if a.arg_type != ArgumentType.OTHER
            ]

        # Last resort: use the raw text if literally nothing was flagged
        if not claims:
            claims = [a.text for a in arguments]
            
            # Absolute worst-case scenario fallback
            if not claims:
                return StanceResult(
                    stance=Stance.NEUTRAL,
                    confidence=0.0,
                    topic=topic,
                )

        combined = " ".join(claims[:4])   # use up to 4 sentences

        # Topic-relative candidate labels give NLI more context
        if topic and topic not in ("General", "debate", "general"):
            candidate_labels = [
                f"in favor of {topic}",
                f"against {topic}",
                f"neutral on {topic}",
            ]
        else:
            candidate_labels = ["in favor", "against", "neutral"]

        result    = self._pipe(combined, candidate_labels)
        top_label = result["labels"][0]
        top_score = result["scores"][0]

        # Map back to Stance enum
        if "in favor" in top_label or "favor" in top_label:
            stance = Stance.FAVOR
        elif "against" in top_label:
            stance = Stance.AGAINST
        else:
            stance = Stance.NEUTRAL

        return StanceResult(
            stance=stance,
            confidence=round(top_score, 4),
            topic=topic,
        )
