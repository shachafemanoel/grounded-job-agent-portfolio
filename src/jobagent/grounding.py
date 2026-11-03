"""Deterministic checks that keep LLM output tied to the evidence library."""

import re
from dataclasses import dataclass, field

from .models import TIER_ORDER, FitAssessment, Job, Profile, ResumeDraft, Tier

# Technologies a CV could claim. A term in generated text must also appear in the
# evidence it cites, otherwise it counts as an unsupported claim.
TECH_TERMS = [
    "python", "java", "spring", "kotlin", "scala", "golang", "c++", "c#", ".net", "rust",
    "javascript", "typescript", "node.js", "react", "angular", "vue", "django", "fastapi", "flask",
    "sql", "postgresql", "mysql", "mongodb", "redis", "elasticsearch", "kafka", "rabbitmq",
    "spark", "airflow", "dbt", "snowflake", "databricks",
    "docker", "kubernetes", "terraform", "aws", "gcp", "azure", "lambda", "linux", "ci/cd",
    "microservices", "graphql", "grpc", "rest api",
    "rag", "vector database", "embeddings", "langchain", "langgraph", "llamaindex", "mcp",
    "pytorch", "tensorflow", "scikit-learn", "opencv", "yolo", "onnx", "cuda",
    "copilot studio", "power platform", "power automate", "salesforce", "apex", "servicenow",
]
_PATTERNS = {
    # An optional plural "s" lets "REST APIs" match "rest api".
    term: re.compile(r"(?<![\w.+#])" + re.escape(term) + r"s?(?![\w+#])", re.I) for term in TECH_TERMS
}
# "Go" the language is left out: as a word it is too ambiguous to match reliably.


def tech_terms(text: str) -> set[str]:
    return {term for term, pattern in _PATTERNS.items() if pattern.search(text)}


def evidence_terms(profile: Profile, ids: list[str]) -> set[str]:
    items = profile.by_id()
    terms: set[str] = set()
    for i in ids:
        if i in items:
            terms |= tech_terms(items[i].claim + " " + " ".join(items[i].skills))
    return terms


@dataclass
class GroundingReport:
    unknown_ids: list[str] = field(default_factory=list)
    uncited: list[str] = field(default_factory=list)
    unsupported: list[tuple[str, str]] = field(default_factory=list)  # (text, term)

    @property
    def ok(self) -> bool:
        return not (self.unknown_ids or self.uncited or self.unsupported)


def check_resume(profile: Profile, draft: ResumeDraft) -> GroundingReport:
    report = GroundingReport()
    known = set(profile.by_id())
    all_ids = sorted(known)

    for bullet in draft.bullets:
        report.unknown_ids += [i for i in bullet.evidence_ids if i not in known]
        if not bullet.evidence_ids:
            report.uncited.append(bullet.text)
        allowed = evidence_terms(profile, bullet.evidence_ids)
        report.unsupported += [(bullet.text, t) for t in sorted(tech_terms(bullet.text) - allowed)]

    # Headline and summary may draw on the whole library, but nothing outside it.
    allowed_all = evidence_terms(profile, all_ids)
    for text in (draft.headline, draft.summary):
        report.unsupported += [(text, t) for t in sorted(tech_terms(text) - allowed_all)]
    return report


def check_assessment(profile: Profile, assessment: FitAssessment) -> GroundingReport:
    report = GroundingReport()
    known = set(profile.by_id())
    for req in assessment.requirements:
        report.unknown_ids += [i for i in req.evidence_ids if i not in known]
        if req.status in ("met", "partial") and not req.evidence_ids:
            report.uncited.append(req.requirement)
    return report


def cap_tier(job: Job, profile: Profile, assessment: FitAssessment) -> tuple[Tier, list[str]]:
    """Apply hard screening rules the model may not override.

    - A must-have marked as a gap means the job is at best a stretch.
    - Required years more than one year above the candidate's means at best a stretch.
    Returns the capped tier and the reasons for any cap.
    """
    reasons = []
    if any(
        req.kind == "must" and got.status == "gap"
        for req, got in zip(job.requirements, assessment.requirements)
    ):
        reasons.append("must-have requirement is a gap")
    if job.years_required > profile.years_professional + 1:
        reasons.append(f"requires {job.years_required:g} years, candidate has {profile.years_professional:g}")

    tier = assessment.tier
    if reasons and TIER_ORDER.index(tier) < TIER_ORDER.index("stretch"):
        tier = "stretch"
    return tier, reasons
