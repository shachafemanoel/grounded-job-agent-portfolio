"""Collect postings from public applicant-tracking-system APIs (no login, no scraping).

Each fetcher returns a list of raw postings normalised to a small dict; the filters
keep roles in Israel that look technical and not senior.
"""

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor

ISRAEL = re.compile(
    r"israel|tel[ -]?aviv|ramat gan|herzliya|haifa|jerusalem|petah|ra'?anana|rehovot|yokneam|"
    r"be'?er sheva|netanya|kfar saba|hod hasharon|ישראל|תל אביב",
    re.I,
)
TECH = re.compile(
    r"engineer|developer|software|backend|full[- ]?stack|data|machine learning|\bml\b|\bai\b|llm|"
    r"python|automation|integration|implementation|solutions?|forward deployed|agent",
    re.I,
)
SENIOR = re.compile(r"\b(senior|sr\.?|staff|principal|lead|head|director|manager|architect|vp)\b", re.I)

Fetcher = Callable[[str], list[dict] | None]


def _get_json(url: str, timeout: float = 15) -> object | None:
    request = urllib.request.Request(url, headers={"User-Agent": "grounded-job-agent/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
        return None


def greenhouse(board: str, get=_get_json) -> list[dict] | None:
    data = get(f"https://boards-api.greenhouse.io/v1/boards/{board}/jobs")
    if not isinstance(data, dict) or "jobs" not in data:
        return None
    return [
        {"source": "greenhouse", "company": board, "title": j["title"],
         "location": (j.get("location") or {}).get("name", ""), "url": j["absolute_url"]}
        for j in data["jobs"]
    ]


def lever(board: str, get=_get_json) -> list[dict] | None:
    data = get(f"https://api.lever.co/v0/postings/{board}?mode=json")
    if not isinstance(data, list):
        return None
    return [
        {"source": "lever", "company": board, "title": j["text"],
         "location": (j.get("categories") or {}).get("location", ""), "url": j["hostedUrl"]}
        for j in data
    ]


def ashby(board: str, get=_get_json) -> list[dict] | None:
    data = get(f"https://api.ashbyhq.com/posting-api/job-board/{board}")
    if not isinstance(data, dict) or "jobs" not in data:
        return None
    return [
        {"source": "ashby", "company": board, "title": j["title"],
         "location": j.get("location", ""), "url": j["jobUrl"]}
        for j in data["jobs"]
    ]


FETCHERS: tuple[Fetcher, ...] = (greenhouse, lever, ashby)


def is_candidate(posting: dict) -> bool:
    return (
        bool(ISRAEL.search(posting["location"]))
        and bool(TECH.search(posting["title"]))
        and not SENIOR.search(posting["title"])
    )


def collect(boards: Iterable[str], fetchers: tuple[Fetcher, ...] = FETCHERS, workers: int = 8) -> list[dict]:
    def one(board: str) -> list[dict]:
        out = []
        for fetch in fetchers:
            out += fetch(board) or []
        return out

    with ThreadPoolExecutor(workers) as pool:
        postings = [p for batch in pool.map(one, boards) for p in batch]

    seen, unique = set(), []
    for p in postings:
        if p["url"] not in seen and is_candidate(p):
            seen.add(p["url"])
            unique.append(p)
    return unique
