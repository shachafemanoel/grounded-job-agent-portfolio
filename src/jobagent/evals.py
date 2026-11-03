"""Evals for the two LLM steps.

fit:       does the assessment land in an acceptable tier, and does it flag the real gaps?
grounding: does the tailored CV claim anything the evidence library doesn't support?

Usage:
    python -m jobagent.evals --provider mock
    python -m jobagent.evals --provider claude --limit 5
"""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from .models import Job
from .pipeline import assess, load_profile, tailor
from .providers import ProviderError, get_provider
from .retrieval import EvidenceIndex, get_embedder

ROOT = Path(__file__).resolve().parents[2]


def run_case(provider, profile, case: dict, index: EvidenceIndex | None = None) -> dict:
    job = Job.model_validate(case["job"])
    expected = case["expected"]
    row: dict = {"id": case["id"]}
    try:
        a = assess(provider, profile, job, index)
        t = tailor(provider, profile, job, index)
    except ProviderError as exc:
        return row | {"error": str(exc)}

    statuses = [r.status for r in a.assessment.requirements]
    aligned = len(statuses) == len(job.requirements)
    gap_hits = [aligned and statuses[i] == "gap" for i in expected["gap_requirements"]]
    false_gaps = [
        i for i, s in enumerate(statuses)
        if aligned and s == "gap" and i not in expected["gap_requirements"]
    ]
    return row | {
        "tier": a.final_tier,
        "model_tier": a.assessment.tier,
        "tier_ok": a.final_tier in expected["acceptable_tiers"],
        "capped": bool(a.cap_reasons) and a.final_tier != a.assessment.tier,
        "requirements_aligned": aligned,
        "gaps_found": sum(gap_hits),
        "gaps_expected": len(gap_hits),
        "false_gaps": false_gaps,
        "assessment_grounded": a.grounding.ok,
        "resume_grounded": t.grounding.ok,
        "unsupported_claims": t.grounding.unsupported,
        "uncited_bullets": t.grounding.uncited,
        "unknown_ids": a.grounding.unknown_ids + t.grounding.unknown_ids,
    }


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if "error" not in r]

    def rate(xs) -> float:
        xs = list(xs)
        return round(sum(xs) / len(xs), 3) if xs else 0.0

    gaps_expected = sum(r["gaps_expected"] for r in ok)
    return {
        "cases": len(rows),
        "errors": len(rows) - len(ok),
        "tier_accuracy": rate(r["tier_ok"] for r in ok),
        "gap_recall": round(sum(r["gaps_found"] for r in ok) / gaps_expected, 3) if gaps_expected else 1.0,
        "false_gaps": sum(len(r["false_gaps"]) for r in ok),
        "tier_caps_applied": sum(r["capped"] for r in ok),
        "assessments_grounded": rate(r["assessment_grounded"] for r in ok),
        "resumes_grounded": rate(r["resume_grounded"] for r in ok),
        "unsupported_claims": sum(len(r["unsupported_claims"]) for r in ok),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--provider", default="mock", choices=["mock", "claude"])
    parser.add_argument("--profile", type=Path, default=ROOT / "data" / "demo_profile.json")
    parser.add_argument("--cases", type=Path, default=ROOT / "evals" / "fit_cases.jsonl")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--retrieval", default="none", choices=["none", "hashing", "semantic"],
                        help="Send only retrieved evidence to the provider.")
    parser.add_argument("--min-tier-accuracy", type=float, default=0.0)
    args = parser.parse_args(argv)

    profile = load_profile(args.profile)
    cases = [json.loads(l) for l in args.cases.read_text(encoding="utf-8").splitlines() if l.strip()]
    if args.limit:
        cases = cases[: args.limit]
    provider = get_provider(args.provider)
    index = None if args.retrieval == "none" else EvidenceIndex(profile, get_embedder(args.retrieval))
    rows = [run_case(provider, profile, c, index) for c in cases]
    summary = summarize(rows)

    out_dir = ROOT / "evals" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = out_dir / f"{args.provider}-{args.retrieval}-{stamp}.json"
    out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")

    summary["retrieval"] = args.retrieval
    print(json.dumps(summary, indent=2))
    misses = [f"{r['id']} ({r.get('tier', 'error')})" for r in rows if not r.get("tier_ok")]
    if misses:
        print("Tier outside acceptable range:", ", ".join(misses))
    print(f"Saved {out.relative_to(ROOT)}")
    failed = summary["unsupported_claims"] > 0 or summary["tier_accuracy"] < args.min_tier_accuracy
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
