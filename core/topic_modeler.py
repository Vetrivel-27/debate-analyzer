# core/topic_modeler.py
import os
import re
import numpy as np
from sentence_transformers import SentenceTransformer
from core.schemas import Topic


# Predefined topic taxonomy -- maps to clean human-readable labels
TOPIC_TAXONOMY = {
    "Wealth Tax Policy": [
        "tax billionaires wealth inequality rich poor income redistribution"
    ],
    "Climate Change": [
        "climate change global warming carbon emissions fossil fuels renewable energy"
    ],
    "Healthcare": [
        "healthcare universal health insurance medical access hospital"
    ],
    "Education": [
        "education school university tuition student loan college"
    ],
    "Immigration": [
        "immigration border migrants asylum refugee citizenship"
    ],
    "Criminal Justice": [
        "criminal justice prison police reform sentence crime"
    ],
    "Democracy and Elections": [
        "democracy election voting rights electoral system political"
    ],
    "Economic Policy": [
        "economy gdp growth recession inflation employment wages"
    ],
    "Technology and AI": [
        "artificial intelligence technology automation jobs robot digital"
    ],
    "Gender and Equality": [
        "gender equality women rights feminist discrimination pay gap"
    ],
    "Drug Policy": [
        "drug legalization marijuana cannabis addiction prohibition"
    ],
    "Foreign Policy": [
        "foreign policy war military diplomacy sanctions international"
    ],
    "Capital Punishment": [
        "death penalty capital punishment execution crime justice"
    ],
    "Free Speech": [
        "free speech censorship expression platform hate speech"
    ],
    "Animal Rights": [
        "animal rights vegan vegetarian factory farming experimentation"
    ],
    "Government and Leadership": [
        "government leader prime minister president administration policy governance"
    ],
    "Basic Income": [
        "universal basic income ubi stipend welfare poverty economic security"
    ],
}


class TopicModeler:
    """
    Detects the topic of debate text.

    Two-path approach based on input length:
    - Short text (< 10 sentences): keyword matching against topic taxonomy
    - Long text (>= 10 sentences): BERTopic clustering (multi-document)

    Model: all-MiniLM-L6-v2 for embedding-based topic matching
    Input : list of text strings
    Output: list[Topic]
    """

    def __init__(self):
        model_name    = os.getenv("RETRIEVER_MODEL", "all-MiniLM-L6-v2")
        local_path    = os.path.abspath(os.path.join("models", "retriever"))

        from huggingface_hub import snapshot_download
        if not os.path.exists(local_path):
            snapshot_download(repo_id=model_name, local_dir=local_path, local_dir_use_symlinks=False)

        self._encoder  = SentenceTransformer(local_path, device="cpu")
        self._bertopic = None  # lazy load -- only needed for long texts
        self._fitted   = False

        # Pre-compute topic anchor embeddings
        self._topic_names  = list(TOPIC_TAXONOMY.keys())
        self._topic_embeds = self._encoder.encode(
            [phrases[0] for phrases in TOPIC_TAXONOMY.values()],
            device="cpu",
            show_progress_bar=False,
        )

    def detect(self, texts: list[str]) -> list[Topic]:
        if not texts or not any(t.strip() for t in texts):
            return [Topic(label="General", keywords=[], confidence=0.5)]

        combined    = " ".join(texts)
        n_sentences = len([s for s in re.split(r'[.!?]', combined) if s.strip()])

        if n_sentences < 10:
            return self._detect_short(combined)
        else:
            return self._detect_long(texts)

    def _detect_short(self, text: str) -> list[Topic]:
        """
        Keyword + embedding matching for short texts.
        Returns a clean, human-readable topic label from the taxonomy.
        """
        text_emb = self._encoder.encode(
            [text], device="cpu", show_progress_bar=False
        )[0]

        norms     = np.linalg.norm(self._topic_embeds, axis=1)
        text_norm = np.linalg.norm(text_emb)
        if text_norm == 0 or np.any(norms == 0):
            return [Topic(label="General", keywords=[], confidence=0.5)]

        similarities = (self._topic_embeds @ text_emb) / (norms * text_norm)
        best_idx     = int(np.argmax(similarities))
        best_score   = float(similarities[best_idx])

        # Extract top keywords from the text itself for display
        words     = re.findall(r'\b[a-zA-Z]{4,}\b', text.lower())
        stopwords = {
            "this", "that", "with", "have", "from", "they", "will",
            "been", "their", "more", "also", "than", "would", "which",
            "about", "were", "when", "very", "only", "some", "just",
        }
        keywords = list(dict.fromkeys(w for w in words if w not in stopwords))[:5]

        return [Topic(
            label=self._topic_names[best_idx],
            keywords=keywords,
            confidence=round(best_score, 4),
        )]

    def _detect_long(self, texts: list[str]) -> list[Topic]:
        """BERTopic for multi-document inputs (10+ sentences)."""
        if self._bertopic is None:
            from bertopic import BERTopic
            self._bertopic = BERTopic(
                language="english",
                calculate_probabilities=True,
                verbose=False,
            )

        if not self._fitted:
            self._bertopic.fit(texts)
            self._fitted = True

        topics, probs = self._bertopic.transform(texts)

        seen, result = set(), []
        for i, topic_id in enumerate(topics):
            if topic_id == -1 or topic_id in seen:
                continue
            seen.add(topic_id)
            row  = np.asarray(probs[i]) if probs is not None else np.array([0.5])
            conf = float(row.max()) if row.size else 0.5
            info     = self._bertopic.get_topic(topic_id)
            keywords = [word for word, _ in info[:5]] if info else []
            label    = " + ".join(keywords[:3]) if keywords else f"topic_{topic_id}"
            result.append(Topic(
                label=label,
                keywords=keywords,
                confidence=round(conf, 4),
            ))

        return result or [Topic(label="General", keywords=[], confidence=0.5)]
