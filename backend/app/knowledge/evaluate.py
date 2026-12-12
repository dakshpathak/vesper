"""Retrieval evaluation: `python -m app.knowledge.evaluate [--embedder fastembed]`.

Metrics, over the answerable questions of the golden set:
- hit@k: the share of questions where an expected chunk is among the top k passages
- MRR: mean reciprocal rank of the first expected chunk (1.0 = always first)
and, over the out-of-scope questions:
- abstention: the share where the retriever correctly returned nothing.
Run it after changing chunking, the embedding model, the reranker or the thresholds, and
compare. `--min-hit` / `--min-abstain` make it exit non-zero, so it can gate CI.
"""

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import yaml

from app.config import Settings
from app.knowledge.factory import build_retriever
from app.knowledge.retriever import HybridRetriever


@dataclass
class EvalReport:
    hit_at_k: float
    mrr: float
    abstention: float
    answerable: int
    out_of_scope: int
    mean_latency_ms: float
    failures: list[dict]

    def as_dict(self) -> dict:
        return self.__dict__


def evaluate(retriever: HybridRetriever, golden_path: str | Path, k: int = 3) -> EvalReport:
    data = yaml.safe_load(Path(golden_path).read_text(encoding="utf-8"))
    hits = rr = abstained = answerable = oos = 0
    latencies: list[float] = []
    failures: list[dict] = []
    for item in data["questions"]:
        expected = set(item["expect"])
        result = retriever.search(item["q"], top_k=k)
        latencies.append(result.latency_ms)
        got = [p.chunk.id for p in result.passages]
        if not expected:
            oos += 1
            if not result.grounded:
                abstained += 1
            else:
                failures.append({"q": item["q"], "expected": "no answer", "got": got})
            continue
        answerable += 1
        rank = next((i for i, cid in enumerate(got, 1) if cid in expected), None)
        if rank:
            hits += 1
            rr += 1.0 / rank
        else:
            failures.append({"q": item["q"], "expected": sorted(expected), "got": got})
    return EvalReport(
        hit_at_k=hits / answerable if answerable else 0.0,
        mrr=rr / answerable if answerable else 0.0,
        abstention=abstained / oos if oos else 1.0,
        answerable=answerable, out_of_scope=oos,
        mean_latency_ms=sum(latencies) / len(latencies) if latencies else 0.0,
        failures=failures,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--golden", default="evals_retrieval/golden.yaml")
    ap.add_argument("--embedder", choices=["fastembed", "ollama", "hashing"])
    ap.add_argument("--no-rerank", action="store_true")
    ap.add_argument("-k", type=int, default=3)
    ap.add_argument("--min-hit", type=float, default=0.0)
    ap.add_argument("--min-abstain", type=float, default=0.0)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    overrides: dict = {"rag_vector_store": "memory"}
    if args.embedder:
        overrides["rag_embedder"] = args.embedder
    if args.no_rerank:
        overrides["rag_rerank"] = False
    retriever = build_retriever(Settings(**overrides))
    assert retriever is not None
    report = evaluate(retriever, args.golden, args.k)

    if args.json:
        print(json.dumps(report.as_dict(), indent=2))
    else:
        rer = retriever.reranker.model_id if retriever.reranker else "none"
        print(f"embedder: {retriever.embedder.model_id}   reranker: {rer}")
        print(f"hit@{args.k}: {report.hit_at_k:.0%} ({report.answerable} questions)   "
              f"MRR: {report.mrr:.2f}   abstention: {report.abstention:.0%} "
              f"({report.out_of_scope} out-of-scope)   "
              f"mean latency: {report.mean_latency_ms:.1f} ms")
        for f in report.failures:
            print(f"  MISS  {f['q']}\n        expected {f['expected']}, got {f['got']}")
    ok = report.hit_at_k >= args.min_hit and report.abstention >= args.min_abstain
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
