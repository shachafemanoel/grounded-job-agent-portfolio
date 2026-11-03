"""Model providers for the two LLM steps: fit assessment and CV tailoring."""

import copy
import json
import re
from typing import Protocol, TypeVar

from pydantic import BaseModel

from .grounding import tech_terms
from .models import (
    FitAssessment,
    Job,
    Profile,
    RequirementAssessment,
    ResumeBullet,
    ResumeDraft,
)

M = TypeVar("M", bound=BaseModel)

ASSESS_SYSTEM = """\
You assess how well a candidate fits a job, using only the candidate's evidence library.

Return one entry per job requirement, in the same order, copying each requirement's text
exactly. For each, decide met / partial / gap and cite the IDs of the evidence items that
support it. Never cite an ID that is not in the library, and mark a requirement as a gap
when no evidence supports it, even if the candidate could probably learn it.

Tiers:
- fit: every must-have is met.
- near: no must-have is a gap, but some are only partial.
- stretch: at least one must-have is a gap, or the job asks for more than one year of
  experience beyond what the candidate has.
- no_fit: the core of the role is outside the candidate's evidence, or several must-haves
  are gaps.
Score 1-10 strictly: 8+ only for a clear fit. Write the summary in one or two sentences."""

TAILOR_SYSTEM = """\
You tailor a CV to a job using only the candidate's evidence library.

Write a headline, a two-sentence summary and four to six bullets ordered by relevance to
the job. Every bullet cites the evidence IDs it rests on, and may only name technologies,
tools, numbers and responsibilities that appear in those cited items. You may rephrase,
shorten and reorder; you may not add skills, metrics, years, titles or seniority.
If the job asks for something the evidence does not show, leave it out: do not hint at it."""


def _payload(profile: Profile, job: Job) -> str:
    return (
        f"<evidence_library>\n{profile.model_dump_json(indent=2)}\n</evidence_library>\n\n"
        f"<job>\n{job.model_dump_json(indent=2)}\n</job>"
    )


def output_schema(model: type[BaseModel]) -> dict:
    """Pydantic JSON schema with $refs inlined and numeric bounds removed.

    Bounds are still enforced when the response is validated with Pydantic.
    """
    schema = model.model_json_schema()
    defs = schema.pop("$defs", {})

    def resolve(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return resolve(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            return {
                k: resolve(v)
                for k, v in node.items()
                if k not in ("title", "minimum", "maximum", "default")
            }
        if isinstance(node, list):
            return [resolve(v) for v in node]
        return node

    return resolve(schema)


class Provider(Protocol):
    name: str

    def assess(self, profile: Profile, job: Job) -> FitAssessment: ...

    def tailor(self, profile: Profile, job: Job) -> ResumeDraft: ...


class ProviderError(RuntimeError):
    pass


class ClaudeProvider:
    name = "claude"

    def __init__(self, model: str = "claude-opus-5-5") -> None:
        import anthropic

        self._client = anthropic.Anthropic()
        self._model = model

    def _structured(self, system: str, user: str, model: type[M]) -> M:
        response = self._client.beta.messages.create(
            model=self._model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={
                "effort": "medium",
                "format": {"type": "json_schema", "schema": output_schema(model)},
            },
            cache_control={"type": "ephemeral"},
            # If a safety classifier declines, the API retries on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise ProviderError(f"Model declined: {response.stop_details}")
        if response.stop_reason == "max_tokens":
            raise ProviderError("Response hit max_tokens before finishing.")
        text = next((b.text for b in response.content if b.type == "text"), None)
        if text is None:
            raise ProviderError(f"No text output (stop_reason={response.stop_reason}).")
        return model.model_validate_json(text)

    def assess(self, profile: Profile, job: Job) -> FitAssessment:
        return self._structured(ASSESS_SYSTEM, _payload(profile, job), FitAssessment)

    def tailor(self, profile: Profile, job: Job) -> ResumeDraft:
        return self._structured(TAILOR_SYSTEM, _payload(profile, job), ResumeDraft)


_WORD = re.compile(r"[a-z][a-z+#.]{3,}")
_STOP = {"with", "experience", "years", "strong", "knowledge", "working", "ability", "using", "skills",
         "understanding", "familiarity", "hands", "plus", "advantage", "least", "production"}


def _words(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOP}


class MockProvider:
    """Keyword-overlap baseline. Offline and deterministic; it is not an LLM.

    It exists so CI runs without keys and the evals have a floor to beat.
    """

    name = "mock"

    def assess(self, profile: Profile, job: Job) -> FitAssessment:
        results = []
        for req in job.requirements:
            terms = tech_terms(req.text)
            if re.search(r"\d+\+?\s*(?:-\s*\d+\s*)?years?", req.text, re.I):
                over = job.years_required > profile.years_professional + 1
                status, ids, note = ("gap" if over else "partial"), [], "experience length"
            elif terms:
                ids = [e.id for e in profile.evidence if tech_terms(e.claim + " " + " ".join(e.skills)) & terms]
                covered = set().union(*(tech_terms(e.claim + " " + " ".join(e.skills))
                                        for e in profile.evidence if e.id in ids)) if ids else set()
                status = "met" if terms <= covered else "partial" if terms & covered else "gap"
                note = f"technologies: {', '.join(sorted(terms))}"
            else:
                req_words = _words(req.text)
                ids = [e.id for e in profile.evidence if len(req_words & _words(e.claim)) >= 2]
                status, note = ("partial" if ids else "gap"), "keyword overlap"
            results.append(RequirementAssessment(requirement=req.text, status=status, evidence_ids=ids, note=note))

        must_status = [r.status for r, q in zip(results, job.requirements) if q.kind == "must"]
        gaps = must_status.count("gap")
        if gaps >= 2:
            tier, score = "no_fit", 2
        elif gaps == 1 or job.years_required > profile.years_professional + 1:
            tier, score = "stretch", 4
        elif "partial" in must_status:
            tier, score = "near", 6
        else:
            tier, score = "fit", 8
        return FitAssessment(requirements=results, tier=tier, score=score,
                             summary=f"Keyword baseline: {gaps} must-have gap(s).")

    def tailor(self, profile: Profile, job: Job) -> ResumeDraft:
        job_text = " ".join([job.title] + [r.text for r in job.requirements])
        job_terms, job_words = tech_terms(job_text), _words(job_text)

        def relevance(e) -> int:
            body = e.claim + " " + " ".join(e.skills)
            return 3 * len(tech_terms(body) & job_terms) + len(_words(e.claim) & job_words)

        ranked = sorted(profile.evidence, key=relevance, reverse=True)[:5]
        bullets = [ResumeBullet(text=e.claim, evidence_ids=[e.id]) for e in ranked]
        # The headline names only technologies the job asks for and the evidence shows.
        shown = set().union(*(tech_terms(e.claim + " " + " ".join(e.skills)) for e in profile.evidence))
        overlap = sorted(job_terms & shown)[:3]
        return ResumeDraft(
            headline="Software Engineer" + (f" | {', '.join(overlap)}" if overlap else ""),
            summary=f"{profile.name}: evidence-backed experience selected for this role.",
            bullets=bullets,
        )


def get_provider(name: str) -> Provider:
    if name == "claude":
        return ClaudeProvider()
    if name == "mock":
        return MockProvider()
    raise ValueError(f"Unknown provider {name!r}; use 'claude' or 'mock'.")
