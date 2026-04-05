# test_run.py
from core.pipeline import DebatePipeline

pipeline = DebatePipeline()

result = pipeline.analyze(
    text=(
        "Taxing billionaires is absolutely necessary because economic inequality "
        "has grown every single year for the past three decades. "
        "The top 1 percent now hold more wealth than the bottom 50 percent combined. "
        "Without intervention, this gap will only widen further."
    ),
    speaker="Speaker A",
)

print("\n" + "="*60)
print("DEBATE ANALYSIS RESULT")
print("="*60)
print(f"Debate ID : {result.debate_id}")
print(f"Latency   : {result.latency_ms}ms\n")

print("ARGUMENTS DETECTED:")
for a in result.arguments:
    print(f"  [{a.arg_type.value.upper():8}] ({a.confidence:.0%})  {a.text}")

print(f"\nSTANCE  : {result.stance.stance.value.upper()}")
print(f"CONFIDENCE: {result.stance.confidence:.0%}")
print(f"TOPIC   : {result.topics[0].label if result.topics else 'none'}")

print("\nCOUNTER-SUGGESTIONS:")
for i, s in enumerate(result.counter_suggestions, 1):
    print(f"\n  {i}. {s.suggestion}")
    print(f"     Reasoning : {s.reasoning}")
    if s.evidence:
        for j, e in enumerate(s.evidence, 1):
            print(f"     Evidence {j}: [{e.source}] {e.text[:100]}...")
print("\n" + "="*60)

# Clean up database connections
pipeline.graph.close()
