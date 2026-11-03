"""The agent's steps, with deterministic guards around each LLM call."""

import json
from dataclasses import dataclass
from pathlib import Path

from .grounding import GroundingReport, cap_tier, check_assessment, check_resume
from .models import FitAssessment, Job, Profile, ResumeDraft, Tier
from .pdf import export_pdf
from .providers import Provider
from .quality_gate import check_pdf
from .retrieval import EvidenceIndex


@dataclass
class Assessed:
    job: Job
    assessment: FitAssessment
    final_tier: Tier
    cap_reasons: list[str]
    grounding: GroundingReport


@dataclass
class Tailored:
    job: Job
    draft: ResumeDraft
    grounding: GroundingReport


def load_profile(path: Path) -> Profile:
    return Profile.model_validate_json(path.read_text(encoding="utf-8"))


def assess(provider: Provider, profile: Profile, job: Job, index: EvidenceIndex | None = None) -> Assessed:
    """With an index, the model sees only the evidence retrieved for this job.

    Grounding is still checked against the full library.
    """
    view = index.focused_profile(job) if index else profile
    result = provider.assess(view, job)
    tier, reasons = cap_tier(job, profile, result)
    return Assessed(job, result, tier, reasons, check_assessment(profile, result))


def tailor(provider: Provider, profile: Profile, job: Job, index: EvidenceIndex | None = None) -> Tailored:
    view = index.focused_profile(job) if index else profile
    draft = provider.tailor(view, job)
    return Tailored(job, draft, check_resume(profile, draft))


def render_markdown(profile: Profile, draft: ResumeDraft) -> str:
    contact = " | ".join([profile.email] + [f"[{link.removeprefix('https://')}]({link})" for link in profile.links])
    lines = [f"# {profile.name}", "", draft.headline, ""]
    lines += [contact, ""] if profile.email or profile.links else []
    lines += ["## Summary", "", draft.summary, "", "## Relevant experience", ""]
    lines += [f"- {b.text}" for b in draft.bullets]
    return "\n".join(lines) + "\n"


def write_package(out_dir: Path, profile: Profile, assessed: Assessed, tailored: Tailored) -> Path:
    """Write a CV package for human review: Markdown, PDF and the gate result. Nothing is sent."""
    folder = out_dir / assessed.job.id
    folder.mkdir(parents=True, exist_ok=True)
    markdown = render_markdown(profile, tailored.draft)
    (folder / "resume.md").write_text(markdown, encoding="utf-8")
    pdf = export_pdf(markdown, folder / f"{profile.name}.pdf", title=f"{profile.name} - CV")
    gate = check_pdf(markdown, pdf, grounded=tailored.grounding.ok)

    if not tailored.grounding.ok:
        status = "blocked_ungrounded_claims"
    elif not gate["passed"]:
        status = "blocked_quality_gate"
    else:
        status = "awaiting_human_review"
    package = {
        "job": assessed.job.model_dump(),
        "tier": assessed.final_tier,
        "cap_reasons": assessed.cap_reasons,
        "assessment": assessed.assessment.model_dump(),
        "unsupported_claims": tailored.grounding.unsupported,
        "quality_gate": gate,
        # The agent never applies. A person reviews, approves and applies themselves.
        "status": status,
    }
    (folder / "package.json").write_text(json.dumps(package, indent=2, ensure_ascii=False), encoding="utf-8")
    return folder
