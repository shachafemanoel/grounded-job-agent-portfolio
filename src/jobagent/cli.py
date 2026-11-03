"""Command line entry point.

    jobagent scan --boards acme,globex          list candidate postings from public ATS APIs
    jobagent package --job job.json             assess fit and write a CV package for review
    jobagent approve out/<job-id> --reviewer me record approval of the exact PDF that passed the gate
"""

import argparse
import json
import sys
from pathlib import Path

from .evals import ROOT
from .ingest import collect
from .models import Job
from .pipeline import assess, load_profile, tailor, write_package
from .providers import get_provider
from .quality_gate import ApprovalError, approve
from .retrieval import EvidenceIndex, get_embedder


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="jobagent", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    scan = sub.add_parser("scan", help="Collect postings from Greenhouse, Lever and Ashby boards.")
    scan.add_argument("--boards", required=True, help="Comma-separated board slugs.")

    pkg = sub.add_parser("package", help="Assess a job and write a tailored CV package.")
    pkg.add_argument("--job", type=Path, required=True)
    pkg.add_argument("--profile", type=Path, default=ROOT / "data" / "demo_profile.json")
    pkg.add_argument("--provider", default="mock", choices=["mock", "claude"])
    pkg.add_argument("--out", type=Path, default=ROOT / "out")
    pkg.add_argument("--retrieval", default="none", choices=["none", "hashing", "semantic"])

    appr = sub.add_parser("approve", help="Approve a package after reviewing its PDF.")
    appr.add_argument("package", type=Path)
    appr.add_argument("--reviewer", required=True)

    args = parser.parse_args(argv)

    if args.command == "approve":
        try:
            record = approve(args.package, args.reviewer)
        except ApprovalError as exc:
            print(f"Not approved: {exc}", file=sys.stderr)
            return 1
        print(f"Approved by {record['reviewer']} for sha256 {record['sha256'][:12]}. Apply manually.")
        return 0

    if args.command == "scan":
        postings = collect([b.strip() for b in args.boards.split(",") if b.strip()])
        print(json.dumps(postings, indent=2, ensure_ascii=False))
        return 0

    profile = load_profile(args.profile)
    job = Job.model_validate_json(args.job.read_text(encoding="utf-8"))
    provider = get_provider(args.provider)
    index = None if args.retrieval == "none" else EvidenceIndex(profile, get_embedder(args.retrieval))
    assessed = assess(provider, profile, job, index)
    tailored = tailor(provider, profile, job, index)
    folder = write_package(args.out, profile, assessed, tailored)
    print(f"{job.company} - {job.title}: tier {assessed.final_tier}"
          + (f" (capped: {'; '.join(assessed.cap_reasons)})" if assessed.cap_reasons else ""))
    status = json.loads((folder / "package.json").read_text(encoding="utf-8"))["status"]
    print(f"Status: {status}. Package: {folder}")
    return 0 if status == "awaiting_human_review" else 1


if __name__ == "__main__":
    sys.exit(main())
