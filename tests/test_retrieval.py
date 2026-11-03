import os

import numpy as np
import pytest

from jobagent.models import Job
from jobagent.pipeline import assess, tailor
from jobagent.providers import MockProvider
from jobagent.retrieval import EvidenceIndex, HashingEmbedder


def test_hashing_embedder_is_deterministic_and_normalised():
    a = HashingEmbedder().embed(["FastAPI services", "FastAPI services"])
    assert np.allclose(a[0], a[1])
    assert np.isclose(np.linalg.norm(a[0]), 1.0)


def test_search_ranks_relevant_item_first(demo_profile):
    index = EvidenceIndex(demo_profile, HashingEmbedder())
    top, _ = index.search("real-time object detection with YOLO", k=1)[0]
    assert top.id in {"E6", "E19"}


def test_for_job_is_bounded_and_unique(demo_profile, sample_job):
    items = EvidenceIndex(demo_profile, HashingEmbedder()).for_job(sample_job, max_items=5)
    ids = [i.id for i in items]
    assert 0 < len(ids) <= 5 and len(ids) == len(set(ids))


def test_pipeline_sends_only_retrieved_evidence(demo_profile, sample_job):
    seen = {}

    class Spy(MockProvider):
        def assess(self, profile, job):
            seen["n"] = len(profile.evidence)
            return super().assess(profile, job)

    index = EvidenceIndex(demo_profile, HashingEmbedder())
    result = assess(Spy(), demo_profile, sample_job, index)
    assert seen["n"] < len(demo_profile.evidence)
    assert result.grounding.ok
    assert tailor(MockProvider(), demo_profile, sample_job, index).grounding.ok


@pytest.mark.skipif(not os.environ.get("RUN_SEMANTIC"), reason="downloads an embedding model; set RUN_SEMANTIC=1")
def test_semantic_matches_hebrew_query_to_english_evidence(demo_profile):
    from jobagent.retrieval import SemanticEmbedder

    index = EvidenceIndex(demo_profile, SemanticEmbedder())
    top, _ = index.search("זיהוי אובייקטים בזמן אמת עם YOLO", k=1)[0]
    assert top.id in {"E6", "E19"}
