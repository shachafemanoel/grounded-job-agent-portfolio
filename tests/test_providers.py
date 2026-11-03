import json
from types import SimpleNamespace

import pytest

from jobagent.models import FitAssessment, ResumeDraft
from jobagent.providers import ClaudeProvider, ProviderError, output_schema


def _walk(node):
    if isinstance(node, dict):
        yield node
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


@pytest.mark.parametrize("model", [FitAssessment, ResumeDraft])
def test_output_schema_is_self_contained(model):
    schema = output_schema(model)
    nodes = list(_walk(schema))
    assert not any("$ref" in n or "$defs" in n or "minimum" in n for n in nodes)
    objects = [n for n in nodes if n.get("type") == "object"]
    assert objects and all(n.get("additionalProperties") is False for n in objects)


class FakeMessages:
    def __init__(self, response):
        self.response, self.calls = response, []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


def _provider(response):
    provider = ClaudeProvider.__new__(ClaudeProvider)
    fake = FakeMessages(response)
    provider._client = SimpleNamespace(beta=SimpleNamespace(messages=fake))
    provider._model = "claude-opus-5-5"
    return provider, fake


def test_structured_response_is_validated(demo_profile, sample_job):
    draft = {"headline": "Backend developer", "summary": "Graduate.",
             "bullets": [{"text": "FastAPI services", "evidence_ids": ["E8"]}]}
    text = SimpleNamespace(type="text", text=json.dumps(draft))
    provider, fake = _provider(SimpleNamespace(stop_reason="end_turn", stop_details=None, content=[text]))
    result = provider.tailor(demo_profile, sample_job)
    assert result.bullets[0].evidence_ids == ["E8"]
    call = fake.calls[0]
    assert call["fallbacks"] == "default"
    assert call["output_config"]["format"]["type"] == "json_schema"


def test_refusal_raises(demo_profile, sample_job):
    provider, _ = _provider(SimpleNamespace(stop_reason="refusal", stop_details="x", content=[]))
    with pytest.raises(ProviderError):
        provider.assess(demo_profile, sample_job)
