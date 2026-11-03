"""Check a generated CV PDF before a person reviews it, and bind approval to its hash.

The gate checks what an applicant-tracking system needs to read the file (selectable text
in source order, embedded fonts, no encryption, working links) and what the agent promised
(no ungrounded claims, at most two pages). A pass is local evidence only: no employer's
parser was tested.
"""

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from pypdf import PdfReader

MAX_PAGES = 2


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _plain(markdown: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", markdown)
    return re.sub(r"^#{1,3} ", "", text, flags=re.M).replace("**", "")


def check_pdf(markdown: str, pdf: Path, grounded: bool) -> dict:
    reader = PdfReader(pdf)
    text = "\n".join(page.extract_text() or "" for page in reader.pages)

    embedded: list[bool] = []
    links: set[str] = set()

    def on_text(chunk, _cm, _tm, font, _size):
        if chunk.strip():
            descriptor = font.get("/FontDescriptor") if font else None
            embedded.append(bool(descriptor and any(
                descriptor.get_object().get(k) for k in ("/FontFile", "/FontFile2", "/FontFile3"))))

    for page in reader.pages:
        page.extract_text(visitor_text=on_text)
        for annotation in page.get("/Annots", []) or []:
            action = annotation.get_object().get("/A")
            if action and action.get("/URI"):
                links.add(str(action["/URI"]))

    name = markdown.splitlines()[0].removeprefix("# ").strip()
    emails = re.findall(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", markdown)
    expected_links = set(re.findall(r"\]\((https://[^)]+)\)", markdown))
    checks = {
        "not_encrypted": not reader.is_encrypted,
        "selectable_text": bool(text.strip()),
        "text_matches_source_in_order": _normalise(_plain(markdown)) == _normalise(text),
        "name_present": bool(name) and name in text,
        "email_present": all(e in text for e in emails),
        "links_preserved": expected_links <= links,
        "fonts_embedded": bool(embedded) and all(embedded),
        f"at_most_{MAX_PAGES}_pages": len(reader.pages) <= MAX_PAGES,
        "claims_grounded": grounded,
    }
    return {
        "checked_at": datetime.now(timezone.utc).isoformat(),
        "file": pdf.name,
        "sha256": sha256(pdf),
        "pages": len(reader.pages),
        "checks": checks,
        "passed": all(checks.values()),
        "employer_ats_tested": False,
    }


class ApprovalError(RuntimeError):
    pass


def approve(package_dir: Path, reviewer: str) -> dict:
    """Record a person's approval of the exact PDF that passed the gate.

    Refuses if the gate failed or the PDF changed since it was checked.
    """
    package_path = package_dir / "package.json"
    package = json.loads(package_path.read_text(encoding="utf-8"))
    gate = package.get("quality_gate")
    if not gate or not gate["passed"]:
        raise ApprovalError("Quality gate has not passed; fix the package and regenerate it.")
    pdf = package_dir / gate["file"]
    if not pdf.exists() or sha256(pdf) != gate["sha256"]:
        raise ApprovalError("The PDF changed after the quality gate ran; regenerate and re-check it.")

    package["approval"] = {
        "reviewer": reviewer,
        "sha256": gate["sha256"],
        "approved_at": datetime.now(timezone.utc).isoformat(),
    }
    # Approval means "ready for me to apply by hand". The agent still never applies.
    package["status"] = "approved_for_manual_application"
    package_path.write_text(json.dumps(package, indent=2, ensure_ascii=False), encoding="utf-8")
    return package["approval"]
