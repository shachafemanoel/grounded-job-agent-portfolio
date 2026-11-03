"""Data contracts. LLM outputs are validated against these models."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Tier = Literal["fit", "near", "stretch", "no_fit"]
TIER_ORDER: tuple[Tier, ...] = ("fit", "near", "stretch", "no_fit")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvidenceItem(Strict):
    id: str
    claim: str
    skills: list[str] = Field(default_factory=list)


class Profile(Strict):
    name: str
    email: str = ""
    links: list[str] = Field(default_factory=list)
    years_professional: float
    evidence: list[EvidenceItem]

    def by_id(self) -> dict[str, EvidenceItem]:
        return {item.id: item for item in self.evidence}


class Requirement(Strict):
    text: str
    kind: Literal["must", "nice"]


class Job(Strict):
    id: str
    company: str
    title: str
    location: str = ""
    url: str = ""
    years_required: float = 0
    requirements: list[Requirement] = Field(default_factory=list)


# ---- LLM outputs ----

class RequirementAssessment(Strict):
    requirement: str
    status: Literal["met", "partial", "gap"]
    evidence_ids: list[str] = Field(description="IDs of evidence items that support this requirement.")
    note: str


class FitAssessment(Strict):
    requirements: list[RequirementAssessment]
    tier: Tier
    score: int = Field(ge=1, le=10)
    summary: str


class ResumeBullet(Strict):
    text: str
    evidence_ids: list[str] = Field(description="Every bullet must cite at least one evidence ID.")


class ResumeDraft(Strict):
    headline: str
    summary: str
    bullets: list[ResumeBullet]
