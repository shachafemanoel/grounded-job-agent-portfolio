from jobagent.ingest import collect, greenhouse, is_candidate, lever


def fake_get(payloads):
    return lambda url: next((v for k, v in payloads.items() if k in url), None)


def test_greenhouse_and_lever_are_normalised():
    get = fake_get({
        "greenhouse.io": {"jobs": [{"title": "Backend Engineer", "location": {"name": "Tel Aviv, Israel"},
                                     "absolute_url": "https://x/1"}]},
        "lever.co": [{"text": "Data Engineer", "categories": {"location": "Haifa"}, "hostedUrl": "https://x/2"}],
    })
    assert greenhouse("acme", get)[0]["location"] == "Tel Aviv, Israel"
    assert lever("acme", get)[0]["title"] == "Data Engineer"


def test_unknown_board_returns_none():
    assert greenhouse("missing", lambda url: None) is None


def test_filters_keep_junior_tech_roles_in_israel():
    assert is_candidate({"title": "Backend Engineer", "location": "Tel Aviv"})
    assert not is_candidate({"title": "Senior Backend Engineer", "location": "Tel Aviv"})
    assert not is_candidate({"title": "Backend Engineer", "location": "Berlin"})
    assert not is_candidate({"title": "Account Executive", "location": "Tel Aviv"})


def test_collect_deduplicates_and_filters():
    posting = {"source": "greenhouse", "company": "acme", "title": "AI Engineer", "location": "Israel", "url": "u1"}
    fetcher = lambda board: [posting, dict(posting), dict(posting, title="Head of AI", url="u2")]
    assert collect(["a", "b"], fetchers=(fetcher,), workers=2) == [posting]
