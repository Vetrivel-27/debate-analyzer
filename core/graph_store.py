# core/graph_store.py
import os
from dotenv import load_dotenv
load_dotenv()

from neo4j import GraphDatabase
from core.schemas import Argument, StanceResult


class GraphStore:
    """
    Reads and writes the Neo4j argument graph.

    Nodes  : Debate, Argument
    Edges  : HAS_ARGUMENT, SUPPORTS, ATTACKS
    Input  : debate_id, list[Argument], StanceResult
    Output : list of related argument texts (for retrieval context)
    """

    def __init__(self):
        self._db_available = False
        try:
            self._driver = GraphDatabase.driver(
                os.getenv("NEO4J_URI",      "bolt://localhost:7687"),
                auth=(
                    os.getenv("NEO4J_USER",     "neo4j"),
                    os.getenv("NEO4J_PASSWORD", "debateanalyzer"),
                ),
            )
            # Test the connection immediately
            self._driver.verify_connectivity()
            self._db_available = True
            print("  [neo4j] Connected to Neo4j.")
        except Exception as e:
            print(f"  [neo4j] WARNING: Neo4j not available ({e.__class__.__name__}). "
                  f"Graph storage disabled -- NLP pipeline will still work.")

    def close(self):
        if self._db_available:
            self._driver.close()

    def save_arguments(
        self,
        debate_id: str,
        arguments: list[Argument],
        stance:    StanceResult,
    ):
        if not self._db_available:
            return

        try:
            with self._driver.session() as session:
                for arg in arguments:
                    session.run(
                        """
                        MERGE (d:Debate {id: $debate_id})
                        CREATE (a:Argument {
                            text:       $text,
                            type:       $type,
                            confidence: $confidence,
                            speaker:    $speaker,
                            stance:     $stance,
                            topic:      $topic,
                            timestamp:  timestamp()
                        })
                        CREATE (d)-[:HAS_ARGUMENT]->(a)
                        """,
                        debate_id=debate_id,
                        text=arg.text,
                        type=arg.arg_type.value,
                        confidence=arg.confidence,
                        speaker=arg.speaker or "unknown",
                        stance=stance.stance.value,
                        topic=stance.topic,
                    )
        except Exception as e:
            print(f"  [neo4j] WARNING: Failed to save arguments ({e.__class__.__name__})")

    def get_debate_history(self, debate_id: str, limit: int = 5) -> list[str]:
        """
        Retrieves the most recent context from the current debate session.
        Useful for solving co-reference resolution in multi-turn debates.
        """
        if not self._db_available:
            return []

        try:
            with self._driver.session() as session:
                result = session.run(
                    """
                    MATCH (d:Debate {id: $debate_id})-[:HAS_ARGUMENT]->(a:Argument)
                    RETURN a.speaker AS speaker, a.text AS text
                    ORDER BY a.timestamp ASC
                    """,
                    debate_id=debate_id,
                )
                
                # Fetch all history, keep only the last `limit` correctly ordered
                history = [f"{record['speaker']}: {record['text']}" for record in result]
                return history[-limit:]
        except Exception as e:
            print(f"  [neo4j] WARNING: Failed to get debate history ({e.__class__.__name__})")
            return []

    def get_related_arguments(self, topic: str, limit: int = 5) -> list[str]:
        if not self._db_available:
            return []

        try:
            with self._driver.session() as session:
                result = session.run(
                    """
                    MATCH (a:Argument)
                    WHERE toLower(a.topic) CONTAINS toLower($topic)
                      AND a.type = 'claim'
                    RETURN a.text AS text, a.confidence AS confidence
                    ORDER BY confidence DESC
                    LIMIT $limit
                    """,
                    topic=topic,
                    limit=limit,
                )
                return [record["text"] for record in result]
        except Exception:
            return []

    def link_arguments(
        self,
        from_text: str,
        to_text:   str,
        relation:  str,
    ):
        """
        relation must be 'SUPPORTS' or 'ATTACKS'.
        Creates a directed edge between two Argument nodes.
        """
        if not self._db_available:
            return

        try:
            with self._driver.session() as session:
                session.run(
                    """
                    MATCH (a:Argument {text: $from_text})
                    MATCH (b:Argument {text: $to_text})
                    MERGE (a)-[r:RELATED_TO {type: $relation}]->(b)
                    """,
                    from_text=from_text,
                    to_text=to_text,
                    relation=relation,
                )
        except Exception as e:
            print(f"  [neo4j] WARNING: Failed to link arguments ({e.__class__.__name__})")
