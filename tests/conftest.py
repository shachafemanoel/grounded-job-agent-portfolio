from pathlib import Path

import pytest

from jobagent.models import Job
from jobagent.pipeline import load_profile

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def demo_profile():
    return load_profile(ROOT / "data" / "demo_profile.json")


@pytest.fixture
def sample_job():
    return Job.model_validate({
        "id": "junior-python", "company": "Fintech", "title": "Junior Python Backend Developer",
        "years_required": 1,
        "requirements": [{"text": "Python", "kind": "must"}, {"text": "Kafka", "kind": "nice"}],
    })
