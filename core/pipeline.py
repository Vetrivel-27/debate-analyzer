# core/pipeline.py
import time
import uuid
import os
from dotenv import load_dotenv
load_dotenv()

from core.schemas          import DebateAnalysis, Topic, RetrievedEvidence, ArgumentType
from core.argument_miner   import ArgumentMiner
from core.stance_detector  import StanceDetector
from core.topic_modeler    import TopicModeler
from core.graph_store      import GraphStore
from core.retriever        import Retriever
from core.counter_generator import CounterGenerator


class DebatePipeline:
    """
    Orchestrates the full debate analysis pipeline.

    Sequence:
      1. Argument mining     -> extract claims and premises
      2. Stance detection    -> favor / against / neutral
      3. Topic modeling      -> cluster and label topic
      4. Graph store         -> save to Neo4j, retrieve related args
      5. Vector retrieval    -> semantic search in pgvector
      6. Evidence merge      -> combine graph + vector results
      7. Counter generation  -> Groq LLM + RAG suggestions

    Input : raw debate text (str), optional speaker and debate_id
    Output: DebateAnalysis dataclass
    """

    def __init__(self):
        print("Loading models -- first run downloads ~600MB, takes ~2 minutes...")
        self.miner     = ArgumentMiner()
        self.detector  = StanceDetector()
        self.modeler   = TopicModeler()
        self.graph     = GraphStore()
        self.retriever = Retriever()
        self.generator = CounterGenerator()
        print("All modules ready.")
        self._warmup()

    def _warmup(self):
        """
        Run a silent dummy inference through each local model.
        Forces PyTorch to compile its kernels so real inferences are fast.
        The warmup itself is slow on first run but subsequent calls are instant.
        """
        print("Warming up models (first run only)...")
        _dummy = "This is a warmup sentence for model initialization."
        try:
            self.miner.extract(_dummy)
            self.detector.detect([], topic="General")
            self.modeler.detect([_dummy])
            self.retriever.retrieve(_dummy, top_k=1)
            print("Warmup complete.")
        except Exception as e:
            print(f"Warmup note: {e}")

    def analyze(
        self,
        text:      str,
        speaker:   str = None,
        debate_id: str = None,
    ) -> DebateAnalysis:

        start     = time.time()
        debate_id = debate_id or str(uuid.uuid4())

        # argument mining
        arguments = self.miner.extract(text, speaker=speaker)
        
        # Fallback if local model and heuristics failed
        if all(a.arg_type == ArgumentType.OTHER for a in arguments):
            llm_args = self.miner.llm_verify(text, speaker=speaker)
            if any(a.arg_type != ArgumentType.OTHER for a in llm_args):
                arguments = llm_args

        # Fetch recent debate history from Neo4j (for Co-Reference Resolution)
        history = self.graph.get_debate_history(debate_id, limit=4)

        # Step 2 -- topic modeling
        # If input is very short, append recent history as context clues.
        topic_texts = [text]
        if len(text.split()) < 20 and history:
            topic_texts.extend(history[-2:]) # Add last 2 turns
            
        detected = self.modeler.detect(topic_texts)
        topic    = detected[0] if detected else Topic("General", [], 0.5)

        # Step 3 -- stance detection against the real detected topic
        stance = self.detector.detect(arguments, topic=topic.label)

        # Step 4 -- save to graph, get related past arguments
        self.graph.save_arguments(debate_id, arguments, stance)
        graph_args = self.graph.get_related_arguments(topic.label)

        # Step 5 vector retrieval
        vector_evidence = self.retriever.retrieve(text, top_k=5)

        # Step 6 merge graph + vector evidence (deduplicated, top 5)
        graph_evidence = [
            RetrievedEvidence(
                text=arg,
                source="neo4j",
                relevance_score=0.7,
                topic=topic.label,
            )
            for arg in graph_args
        ]
        all_evidence = vector_evidence + graph_evidence
        seen, merged = set(), []
        for e in all_evidence:
            if e.text not in seen:
                seen.add(e.text)
                merged.append(e)
        merged = sorted(merged, key=lambda e: e.relevance_score, reverse=True)[:5]

        # Step 7 generate counter-suggestions with HISTORY for context
        suggestions = self.generator.generate(arguments, stance, topic, merged, history=history)

        return DebateAnalysis(
            raw_text=text,
            arguments=arguments,
            stance=stance,
            topics=detected,
            counter_suggestions=suggestions,
            debate_id=debate_id,
            latency_ms=round((time.time() - start) * 1000, 1),
        )
