"""Build a static demo page from real pipeline runs into dist/static-space/.

Every number and line on the page comes from running the agent (keyword baseline +
lexical retrieval) on the example jobs below. A static page needs no application server.

    python scripts/build_static_demo.py
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jobagent.grounding import check_resume  # noqa: E402
from jobagent.models import Job, ResumeBullet, ResumeDraft  # noqa: E402
from jobagent.pipeline import assess, load_profile, render_markdown, tailor, write_package  # noqa: E402
from jobagent.providers import MockProvider  # noqa: E402
from jobagent.retrieval import EvidenceIndex, get_embedder  # noqa: E402

OUT = ROOT / "dist" / "static-space"
REPO_URL = "https://github.com/shachafemanoel/grounded-job-agent-portfolio"

EXAMPLES = [
    ("junior-python", "Fintech", "Junior Python Backend Developer", 1,
     [("Python", "must"), ("SQL and PostgreSQL", "must"), ("REST API development", "must"),
      ("Docker", "must"), ("Kafka", "nice")]),
    ("fde-entry", "Software services", "Forward Deployed Engineer", 0,
     [("Proficiency in Python", "must"), ("Developing and integrating REST APIs", "must"),
      ("Working directly with customers to gather requirements", "must"),
      ("Experience with RAG and vector databases", "nice")]),
    ("node-kafka", "Banking integrator", "Backend Node.js Developer", 2,
     [("2+ years of backend development with Node.js", "must"), ("2+ years with Kafka or RabbitMQ", "must"),
      ("2+ years developing microservices", "must")]),
    ("hebrew-junior", "חברת תוכנה", "מפתח/ת Python ג'וניור", 0,
     [("ניסיון בפיתוח ממשקי REST בפייתון", "must"), ("זיהוי אובייקטים בזמן אמת עם YOLO", "must"),
      ("עבודה מול לקוחות ואיסוף דרישות", "nice")]),
]


def run_examples(profile, index, pdf_dir: Path) -> list[dict]:
    provider = MockProvider()
    results = []
    for job_id, company, title, years, reqs in EXAMPLES:
        job = Job(id=job_id, company=company, title=title, years_required=years,
                  requirements=[{"text": t, "kind": k} for t, k in reqs])
        assessed = assess(provider, profile, job, index)
        tailored = tailor(provider, profile, job, index)
        folder = write_package(Path(tempfile.mkdtemp()), profile, assessed, tailored)
        package = json.loads((folder / "package.json").read_text(encoding="utf-8"))
        pdf_name = f"{job_id}.pdf"
        shutil.copy(next(folder.glob("*.pdf")), pdf_dir / pdf_name)
        retrieved = index.for_job(job)
        results.append({
            "id": job_id, "title": title, "company": company, "years": years,
            "tier": assessed.final_tier, "model_tier": assessed.assessment.tier,
            "cap_reasons": assessed.cap_reasons, "score": assessed.assessment.score,
            "requirements": [
                {"text": a.requirement, "kind": r.kind, "status": a.status, "evidence": a.evidence_ids}
                for a, r in zip(assessed.assessment.requirements, job.requirements)
            ],
            "retrieved": [{"id": i.id, "claim": i.claim} for i in retrieved],
            "cv": render_markdown(profile, tailored.draft),
            "bullets": [{"text": b.text, "evidence": b.evidence_ids} for b in tailored.draft.bullets],
            "headline": tailored.draft.headline,
            "grounded": tailored.grounding.ok,
            "gate": package["quality_gate"],
            "status": package["status"],
            "pdf": f"pdfs/{pdf_name}",
        })
    return results


def fabricated_example(profile) -> dict:
    """What the grounding check does with a CV line an LLM might invent."""
    draft = ResumeDraft(
        headline="Backend Engineer | Python, Kafka",
        summary="Graduate building backend services.",
        bullets=[
            ResumeBullet(text="Built FastAPI services and ran them in Docker on Linux.", evidence_ids=["E8"]),
            ResumeBullet(text="Built event-driven microservices on Kafka with FastAPI.", evidence_ids=["E8"]),
            ResumeBullet(text="Led a team of five engineers.", evidence_ids=[]),
        ],
    )
    report = check_resume(profile, draft)
    return {
        "bullets": [{"text": b.text, "evidence": b.evidence_ids} for b in draft.bullets],
        "headline": draft.headline,
        "unsupported": [{"text": t, "term": term} for t, term in report.unsupported],
        "uncited": report.uncited,
        "ok": report.ok,
    }


def main() -> None:
    profile = load_profile(ROOT / "data" / "demo_profile.json")
    index = EvidenceIndex(profile, get_embedder("hashing"))
    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "pdfs").mkdir(parents=True)

    data = {
        "examples": run_examples(profile, index, OUT / "pdfs"),
        "fabricated": fabricated_example(profile),
        "library_size": len(profile.evidence),
        "embedder": index.embedder.name,
        "repo": REPO_URL,
    }
    template = (ROOT / "scripts" / "static_demo.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    (OUT / "index.html").write_text(template.replace("__DATA__", payload), encoding="utf-8")
    (OUT / "README.md").write_text(
        "---\ntitle: Grounded Job Agent\nemoji: 🧾\ncolorFrom: blue\ncolorTo: gray\nsdk: static\n"
        "pinned: false\nlicense: mit\nshort_description: Evidence-backed CV preparation with bounded checks\n---\n",
        encoding="utf-8",
    )
    print(f"Static demo written to {OUT.relative_to(ROOT)} ({len(data['examples'])} examples)")


if __name__ == "__main__":
    main()
