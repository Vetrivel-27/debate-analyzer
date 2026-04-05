# data/index_arguments.py
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
load_dotenv()

from datasets import load_dataset
from core.retriever import Retriever


def index_args_me(max_records: int = 5000):
    """
    Downloads args.me from HuggingFace and indexes into pgvector.

    max_records=5000  → enough for a working demo (~3 min on CPU)
    max_records=387000 → full dataset, run overnight for production
    """
    print(f"Loading args.me dataset (first {max_records} records)...")
    ds = load_dataset("webis/args_me", split="train")

    retriever = Retriever()

    texts, topics, stances = [], [], []
    stance_map = {"PRO": "favor", "CON": "against"}

    for i, record in enumerate(ds):
        if i >= max_records:
            break

        txt    = record.get("argument", "").strip()
        topic  = record.get("topic", "").strip()
        stance = stance_map.get(record.get("stance", ""), "neutral")

        if len(txt.split()) < 5:
            continue

        texts.append(txt)
        topics.append(topic)
        stances.append(stance)

        if len(texts) % 500 == 0:
            print(f"  Queued {len(texts)} records...")

    print(f"\nIndexing {len(texts)} arguments into pgvector...")
    retriever.index_with_metadata(texts, topics, stances, source="args.me")
    print("Indexing complete. Run test_run.py again to see grounded evidence.")


if __name__ == "__main__":
    index_args_me(max_records=5000)
