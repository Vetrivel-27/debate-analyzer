# api/main.py
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv
load_dotenv()

from api.schemas import AnalyzeRequest, AnalyzeResponse
from core.pipeline import DebatePipeline

pipeline: DebatePipeline = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    pipeline = DebatePipeline()
    yield
    pipeline.graph.close()


app = FastAPI(
    title="Debate Analyzer API",
    description="Real-time NLP pipeline for debate analysis",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    result = pipeline.analyze(
        text=req.text,
        speaker=req.speaker,
        debate_id=req.debate_id,
    )
    return AnalyzeResponse(
        debate_id=result.debate_id,
        arguments=[
            {"text": a.text, "arg_type": a.arg_type.value,
             "confidence": a.confidence, "speaker": a.speaker}
            for a in result.arguments
        ],
        stance={
            "stance":     result.stance.stance.value,
            "confidence": result.stance.confidence,
            "topic":      result.stance.topic,
        },
        topics=[
            {"label": t.label, "keywords": t.keywords, "confidence": t.confidence}
            for t in result.topics
        ],
        counter_suggestions=[
            {
                "suggestion": s.suggestion,
                "reasoning":  s.reasoning,
                "confidence": s.confidence,
                "evidence": [
                    {"text": e.text, "source": e.source,
                     "relevance_score": e.relevance_score}
                    for e in s.evidence
                ],
            }
            for s in result.counter_suggestions
        ],
        latency_ms=result.latency_ms,
    )
