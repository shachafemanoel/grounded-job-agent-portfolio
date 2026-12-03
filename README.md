# Grounded Job Agent

![license](https://img.shields.io/badge/license-MIT-blue) ![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB) ![evals](https://img.shields.io/badge/evals-0%20unsupported%20claims-2ea44f)

An AI pipeline that scores how well a candidate fits a job and tailors their CV, **using only claims it can trace back to an evidence library**. Every generated bullet cites its sources, code checks the draft before a PDF is produced, and a person approves the result. The agent never applies on its own.

![Demo: requirement-by-requirement fit assessment with cited evidence and a tailored CV](docs/demo.jpg)

**Try it:** [open the live demo](https://shachafemanoel.github.io/grounded-job-agent-portfolio/demo/), or download the [`demo/`](demo/) folder and open `demo/index.html`. It shows four example runs, including one Hebrew job posting, with a fictional candidate and downloadable CV PDFs. No install or API key needed.

## The problem

LLMs are good at tailoring CVs, and just as good at inventing plausible skills the candidate never had. A tailored CV with one made-up technology does more harm than an untailored one. The design question was: **how do you let a model write while making unsupported claims detectable before anyone sees them?**

## How it works

```mermaid
flowchart LR
  Job[Job posting] --> Retrieve
  Lib[Evidence library<br/>projects · roles · skills] --> Retrieve[Retrieve evidence<br/>per requirement]
  Retrieve --> Assess["Assess fit<br/>met / partial / gap + cited IDs"]
  Assess --> Tailor[Tailor CV bullets<br/>each cites evidence IDs]
  Tailor --> Check{"Grounding checks<br/>(code, not the model)"}
  Check -- unsupported claim --> Block[Package blocked]
  Check -- pass --> Gate[PDF quality gate]
  Gate --> Human[Human review<br/>approval bound to file hash]
```

1. **Retrieve.** For each job requirement, pull the most relevant evidence items. Only those go to the model, not the whole profile.
2. **Assess.** A structured output (Pydantic schema) marks each requirement as *met*, *partial* or a *gap*, with the IDs of the evidence it relied on.
3. **Tailor.** Draft CV bullets, each citing the evidence IDs it's based on.
4. **Check.** Deterministic code verifies that the cited IDs exist and that every recognized technology term in a bullet appears in its cited evidence. Hard gaps cap the fit tier, so an optimistic model score can't override a missing must-have.
5. **Gate.** The PDF is checked for text extraction, links and embedded fonts, then hashed. An approval is recorded against that exact file.

## Results

Measured on the included synthetic evaluation sets ([details](docs/validation.md), raw output in [`docs/results/`](docs/results/)):

| Evaluation | Result |
|---|---|
| Unsupported technology claims in generated CVs | **0** across 16 labelled jobs |
| Gap recall: missing requirements correctly flagged | **95%** |
| Fit-tier accuracy against labels | **75%** (13 false gaps; the keyword baseline is conservative) |
| Retrieval Hit@3, English (30 queries) | 0.80 lexical → **0.90** multilingual MiniLM |
| Retrieval Hit@3, Hebrew (6 queries) | 0.50 lexical → **1.00** multilingual MiniLM |
| Test suite | 33 tests (pytest) |

These numbers come from the offline keyword baseline, so they show what the guardrails catch, not how a live LLM performs. The Hebrew set is small. It shows why semantic retrieval matters for Hebrew, not general accuracy.

## Engineering decisions

| Decision | Why |
|---|---|
| **Verification in code, not in a second prompt** | A model asked "is this supported?" can be wrong in the same way as the model that wrote it. String-level checks against cited evidence are cheap, deterministic and testable. Their limit: they only know a fixed vocabulary of technologies. |
| **Retrieval per requirement** | It sends ~10 of 36 evidence items per job instead of the whole profile. That means smaller prompts, less room to blend unrelated experience, and a visible trace of what the model saw. |
| **Lexical by default, semantic optional** | The baseline runs anywhere with no model download. Multilingual embeddings (`fastembed`) are one flag away and clearly better for Hebrew. |
| **Provider interface with a mock** | The whole pipeline and its evals run offline and deterministically. A Claude adapter plugs into the same interface for real generation. |
| **Human approval bound to a SHA-256 hash** | An approval can't silently carry over to a file regenerated after review. |
| **Dropped the Gradio UI from this edition** | The tested Gradio release pins Pillow below the version with the latest security fixes. A static demo was the safer way to show the same runs. |

## Run from source

Requires Python 3.11 or later.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                          # 33 tests
python -m jobagent.evals --provider mock           # fit evaluation
python -m jobagent.retrieval_eval --embedder hashing
jobagent package --job data/demo_job.json --provider mock --retrieval hashing
python scripts/build_static_demo.py                # rebuild the demo
```

Optional semantic retrieval: `pip install -e ".[rag]"`, then pass `--embedder semantic`.

## Tech stack

Python · Pydantic (structured outputs) · Anthropic SDK (provider adapter) · NumPy and fastembed (retrieval) · ReportLab and pypdf (PDF generation and checks) · pytest

## Security

No credentials are committed. Copy [`.env.example`](.env.example) to `.env` for a local run. The `.gitignore` blocks env files, keys and local data; [`.gitleaks.toml`](.gitleaks.toml) and [`.pre-commit-config.yaml`](.pre-commit-config.yaml) can scan staged changes (`pip install pre-commit && pre-commit install`).

## Scope

This public edition is exported from my private job-search tooling with a fresh Git history. The candidate profile and all job data are fictional. Live job-board ingestion, real profiles and application history stay private. The Claude adapter is included but wasn't evaluated in this edition. Licensed under [MIT](LICENSE).
