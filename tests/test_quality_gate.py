import json

import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from jobagent.models import ResumeBullet, ResumeDraft
from jobagent.pdf import export_pdf
from jobagent.pipeline import assess, render_markdown, tailor, write_package
from jobagent.providers import MockProvider
from jobagent.quality_gate import ApprovalError, approve, check_pdf


def _markdown(profile, bullets=("Writes Python services with FastAPI.",)):
    draft = ResumeDraft(headline="Software Engineer", summary="Graduate.",
                        bullets=[ResumeBullet(text=b, evidence_ids=["E8"]) for b in bullets])
    return render_markdown(profile, draft)


def test_generated_pdf_passes(tmp_path, demo_profile):
    md = _markdown(demo_profile)
    pdf = export_pdf(md, tmp_path / "cv.pdf", title="cv")
    result = check_pdf(md, pdf, grounded=True)
    assert result["passed"], result["checks"]
    assert len(result["sha256"]) == 64


def test_ungrounded_claims_fail_the_gate(tmp_path, demo_profile):
    md = _markdown(demo_profile)
    result = check_pdf(md, export_pdf(md, tmp_path / "cv.pdf", title="cv"), grounded=False)
    assert not result["passed"] and not result["checks"]["claims_grounded"]


def test_base14_font_is_not_embedded(tmp_path, demo_profile):
    md = "# Demo Candidate\n\nHello"
    pdf = tmp_path / "plain.pdf"
    c = canvas.Canvas(str(pdf), pagesize=A4)
    c.setFont("Helvetica", 12)
    c.drawString(72, 750, "Demo Candidate")
    c.drawString(72, 730, "Hello")
    c.save()
    checks = check_pdf(md, pdf, grounded=True)["checks"]
    assert not checks["fonts_embedded"]


def test_long_cv_fails_page_limit(tmp_path, demo_profile):
    md = _markdown(demo_profile, bullets=[f"Writes Python services, item {i}." for i in range(160)])
    result = check_pdf(md, export_pdf(md, tmp_path / "cv.pdf", title="cv"), grounded=True)
    assert result["pages"] > 2 and not result["checks"]["at_most_2_pages"]


@pytest.fixture
def package(tmp_path, demo_profile, sample_job):
    provider = MockProvider()
    return write_package(tmp_path, demo_profile, assess(provider, demo_profile, sample_job),
                         tailor(provider, demo_profile, sample_job))


def test_package_awaits_review_and_approval_binds_hash(package):
    data = json.loads((package / "package.json").read_text())
    assert data["status"] == "awaiting_human_review"
    record = approve(package, "reviewer")
    assert record["sha256"] == data["quality_gate"]["sha256"]
    assert json.loads((package / "package.json").read_text())["status"] == "approved_for_manual_application"


def test_approval_refused_after_pdf_changes(package):
    pdf = next(package.glob("*.pdf"))
    pdf.write_bytes(pdf.read_bytes() + b" ")
    with pytest.raises(ApprovalError):
        approve(package, "reviewer")


def test_approval_refused_when_gate_failed(package):
    path = package / "package.json"
    data = json.loads(path.read_text())
    data["quality_gate"]["passed"] = False
    path.write_text(json.dumps(data))
    with pytest.raises(ApprovalError):
        approve(package, "reviewer")
