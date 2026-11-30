import json
from pathlib import Path
from rag.pipeline import RAGPipeline

ROOT = Path(__file__).resolve().parents[1]
EVALUATION_TOP_K = 1


def evaluate(top_k=EVALUATION_TOP_K):
    cases = json.loads((ROOT / "data/evaluation/questions.json").read_text(encoding="utf-8"))
    if not cases:
        raise RuntimeError("No evaluation cases found.")

    pipeline = RAGPipeline()
    pipeline.load_index()
    hits = 0
    keyword_hits = 0
    total_keywords = sum(len(case["expected_keywords"]) for case in cases)

    for case in cases:
        contexts = pipeline.retrieve(case["question"], top_k=top_k)
        sources = [context["source"] for context in contexts]
        if case["expected_source"] in sources:
            hits += 1
        combined = " ".join(context["text"].lower() for context in contexts)
        keyword_hits += sum(keyword.lower() in combined for keyword in case["expected_keywords"])

    return {
        "hit_rate": hits / len(cases),
        "keyword_coverage": keyword_hits / total_keywords,
        "top_k": top_k,
    }


def main():
    metrics = evaluate()
    print(f"Retrieval hit rate at top-{metrics['top_k']}: {metrics['hit_rate']:.2%}")
    print(f"Context keyword coverage: {metrics['keyword_coverage']:.2%}")


if __name__ == "__main__":
    main()
