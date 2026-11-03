"""Retrieval eval: does the index surface the evidence a human marked as relevant?

Queries are the requirements in evals/fit_cases.jsonl (English) plus Hebrew paraphrases in
evals/retrieval_queries_he.jsonl. Requirements with no relevant evidence are skipped.

    python -m jobagent.retrieval_eval --embedder semantic
"""

import argparse
import json
import sys
from pathlib import Path

from .evals import ROOT
from .models import Job
from .pipeline import load_profile
from .retrieval import EvidenceIndex, get_embedder


def _queries() -> list[dict]:
    out = []
    for line in (ROOT / "evals" / "fit_cases.jsonl").read_text(encoding="utf-8").splitlines():
        case = json.loads(line)
        for req, rel in zip(case["job"]["requirements"], case["expected"]["relevant_evidence"]):
            if rel:
                out.append({"id": case["id"], "query": req["text"], "relevant": rel, "lang": "en"})
    for line in (ROOT / "evals" / "retrieval_queries_he.jsonl").read_text(encoding="utf-8").splitlines():
        out.append(json.loads(line) | {"lang": "he"})
    return out


def evaluate(index: EvidenceIndex, k: int) -> dict:
    by_lang: dict[str, dict[str, list[float]]] = {}
    for q in _queries():
        ranked = [item.id for item, _ in index.search(q["query"], k=len(index.items))]
        relevant = set(q["relevant"])
        first = next((pos for pos, i in enumerate(ranked, 1) if i in relevant), None)
        m = by_lang.setdefault(q["lang"], {"recall": [], "hit": [], "mrr": []})
        m["recall"].append(len(relevant & set(ranked[:k])) / len(relevant))
        m["hit"].append(float(first is not None and first <= k))
        m["mrr"].append(1 / first if first else 0.0)

    def mean(xs):
        return round(sum(xs) / len(xs), 3)

    return {
        lang: {"queries": len(m["recall"]), f"recall@{k}": mean(m["recall"]),
               f"hit@{k}": mean(m["hit"]), "mrr": mean(m["mrr"])}
        for lang, m in by_lang.items()
    }


def context_size(index: EvidenceIndex) -> float:
    jobs = [Job.model_validate(json.loads(l)["job"])
            for l in (ROOT / "evals" / "fit_cases.jsonl").read_text(encoding="utf-8").splitlines()]
    return round(sum(len(index.for_job(j)) for j in jobs) / len(jobs), 1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embedder", default="semantic", choices=["semantic", "hashing"])
    parser.add_argument("--profile", type=Path, default=ROOT / "data" / "demo_profile.json")
    parser.add_argument("--k", type=int, default=3)
    args = parser.parse_args(argv)

    profile = load_profile(args.profile)
    index = EvidenceIndex(profile, get_embedder(args.embedder))
    result = {
        "embedder": index.embedder.name,
        "library_size": len(profile.evidence),
        "avg_items_sent_per_job": context_size(index),
        **evaluate(index, args.k),
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
