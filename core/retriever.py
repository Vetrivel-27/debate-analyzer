# core/retriever.py
import os
from dotenv import load_dotenv
load_dotenv()

from sentence_transformers import SentenceTransformer
from sqlalchemy import create_engine, text
from core.schemas import RetrievedEvidence


def _pgvector_literal(values: list[float]) -> str:
    """Format a float list as a pgvector literal, e.g. '[0.1,0.2,...]'."""
    return "[" + ",".join(str(float(x)) for x in values) + "]"


class Retriever:
    """
    Semantic similarity search over pre-indexed debate arguments.

    Model  : all-MiniLM-L6-v2 (80MB, very fast on CPU)
    Store  : pgvector (PostgreSQL extension)
    Input  : claim string
    Output : list[RetrievedEvidence]
    """

    def __init__(self):
        model_name    = os.getenv("RETRIEVER_MODEL", "all-MiniLM-L6-v2")
        local_path    = os.path.abspath(os.path.join("models", "retriever"))
        
        from huggingface_hub import snapshot_download
        if not os.path.exists(local_path):
            print(f"Downloading {model_name} to {local_path}...")
            snapshot_download(repo_id=model_name, local_dir=local_path, local_dir_use_symlinks=False)
            
        self._encoder = SentenceTransformer(local_path, device="cpu")
        self._dim     = self._encoder.get_sentence_embedding_dimension()
        self._engine  = create_engine(
            os.getenv(
                "POSTGRES_URI",
                "postgresql://debateuser:debatepass@localhost:5432/debate_analyzer"
            )
        )
        self._db_available = False
        try:
            self._ensure_table()
            self._db_available = True
            print("  [pgvector] Connected to PostgreSQL.")
        except Exception as e:
            print(f"  [pgvector] WARNING: PostgreSQL not available ({e.__class__.__name__}). "
                  f"Vector retrieval disabled -- NLP pipeline will still work.")

    def _ensure_table(self):
        with self._engine.connect() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.execute(text(f"""
                CREATE TABLE IF NOT EXISTS argument_store (
                    id        SERIAL PRIMARY KEY,
                    text      TEXT NOT NULL,
                    topic     TEXT,
                    stance    TEXT,
                    source    TEXT,
                    embedding vector({self._dim})
                )
            """))
            conn.commit()

    def index_with_metadata(
        self,
        texts:   list[str],
        topics:  list[str],
        stances: list[str],
        source:  str = "args.me",
    ):
        if not self._db_available:
            print("  [pgvector] Skipping indexing -- database not available.")
            return

        embeddings = self._encoder.encode(
            texts,
            batch_size=32,
            show_progress_bar=True,
            device="cpu",
        )
        with self._engine.connect() as conn:
            for txt, topic, stance, emb in zip(texts, topics, stances, embeddings):
                emb_list = emb.tolist() if hasattr(emb, "tolist") else list(emb)
                conn.execute(
                    text("""
                        INSERT INTO argument_store
                            (text, topic, stance, source, embedding)
                        VALUES
                            (:txt, :topic, :stance, :source, CAST(:emb AS vector))
                    """),
                    {
                        "txt":    txt,
                        "topic":  topic,
                        "stance": stance,
                        "source": source,
                        "emb":    _pgvector_literal(emb_list),
                    }
                )
            conn.commit()

    def retrieve(self, claim: str, top_k: int = 5) -> list[RetrievedEvidence]:
        if not self._db_available:
            return []

        query_emb = self._encoder.encode([claim], device="cpu")[0].tolist()
        emb_lit = _pgvector_literal(query_emb)

        try:
            with self._engine.connect() as conn:
                rows = conn.execute(
                    text("""
                        SELECT text, topic, stance, source,
                               1 - (embedding <=> CAST(:emb AS vector)) AS score
                        FROM argument_store
                        ORDER BY embedding <=> CAST(:emb AS vector)
                        LIMIT :k
                    """),
                    {"emb": emb_lit, "k": top_k}
                ).fetchall()
        except Exception:
            return []

        return [
            RetrievedEvidence(
                text=row.text,
                source=row.source or "pgvector",
                relevance_score=round(float(row.score), 4),
                topic=row.topic,
                stance=row.stance,
            )
            for row in rows
        ]
