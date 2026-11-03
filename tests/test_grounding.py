from pathlib import Path

from jobagent.grounding import cap_tier, check_assessment, check_resume, tech_terms
from jobagent.models import FitAssessment, Job, RequirementAssessment, ResumeBullet, ResumeDraft
from jobagent.pipeline import load_profile

PROFILE = load_profile(Path(__file__).resolve().parents[1] / "data" / "demo_profile.json")


def _draft(*bullets, headline="Software Engineer", summary="Graduate with backend projects."):
    return ResumeDraft(headline=headline, summary=summary,
                       bullets=[ResumeBullet(text=t, evidence_ids=ids) for t, ids in bullets])


def test_tech_terms_avoids_substrings():
    assert tech_terms("PostgreSQL and Redis") == {"postgresql", "redis"}
    assert "sql" not in tech_terms("PostgreSQL")
    assert tech_terms("C++ and C# services") == {"c++", "c#"}


def test_grounded_bullet_passes():
    report = check_resume(PROFILE, _draft(("Built FastAPI services on Docker and Linux", ["E8"])))
    assert report.ok


def test_invented_technology_is_caught():
    report = check_resume(PROFILE, _draft(("Built FastAPI microservices on Kafka", ["E8"])))
    assert not report.ok
    assert {t for _, t in report.unsupported} == {"kafka", "microservices"}


def test_technology_from_a_different_item_needs_that_citation():
    # Redis is in E5, not E8: the bullet must cite where the claim comes from.
    assert not check_resume(PROFILE, _draft(("FastAPI services with Redis", ["E8"]))).ok
    assert check_resume(PROFILE, _draft(("FastAPI services with Redis", ["E8", "E5"]))).ok


def test_uncited_and_unknown_ids_are_caught():
    report = check_resume(PROFILE, _draft(("Shipped features", []), ("Led a team", ["E99"])))
    assert report.uncited == ["Shipped features"]
    assert report.unknown_ids == ["E99"]


def test_headline_cannot_add_skills():
    report = check_resume(PROFILE, _draft(("Python services", ["E8"]), headline="Java and AWS Engineer"))
    assert {t for _, t in report.unsupported} == {"java", "aws"}


def _job(years=0, kinds=("must", "nice")):
    return Job.model_validate({"id": "j", "company": "c", "title": "t", "years_required": years,
                               "requirements": [{"text": f"r{i}", "kind": k} for i, k in enumerate(kinds)]})


def _assessment(statuses, tier="fit"):
    return FitAssessment(
        requirements=[RequirementAssessment(requirement=f"r{i}", status=s, evidence_ids=["E1"] if s != "gap" else [], note="")
                      for i, s in enumerate(statuses)],
        tier=tier, score=8, summary="")


def test_must_have_gap_caps_tier():
    tier, reasons = cap_tier(_job(), PROFILE, _assessment(["gap", "met"]))
    assert tier == "stretch" and reasons


def test_nice_to_have_gap_does_not_cap():
    tier, reasons = cap_tier(_job(), PROFILE, _assessment(["met", "gap"]))
    assert tier == "fit" and not reasons


def test_years_requirement_caps_tier():
    tier, _ = cap_tier(_job(years=3), PROFILE, _assessment(["met", "met"]))
    assert tier == "stretch"


def test_cap_never_raises_a_tier():
    tier, _ = cap_tier(_job(years=5), PROFILE, _assessment(["gap", "gap"], tier="no_fit"))
    assert tier == "no_fit"


def test_met_requirement_needs_evidence():
    a = _assessment(["met"])
    a.requirements[0].evidence_ids = []
    assert check_assessment(PROFILE, a).uncited == ["r0"]
