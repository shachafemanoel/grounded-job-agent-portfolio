# Validation — 2026-11-03

## Reproduced results

| Check | Result |
|---|---|
| Full test suite, semantic retrieval enabled | 33 passed |
| Fresh environment | Python 3.13.7; dependencies installed in a new virtual environment; pip check passed |
| Static demo | Four synthetic jobs, generated PDFs and quality-gate results; builds without network connections |
| CLI example | PDF gate passed; status `awaiting_human_review`; no approval recorded |
| Browser review | Chromium at widths 390 and 1440; four examples selectable, PDF link responds, no horizontal overflow, external requests or JavaScript errors |

The default CI run omits the optional semantic-model test. Local semantic testing downloads/loads an embedding model; it does not call a paid generation model.

## Fit evaluation

The [keyword baseline result](results/fit-mock.json) covers 16 synthetic labelled jobs: tier accuracy **75%**, gap recall **95%**, **13 false gaps**, and **0 unsupported recognized technology claims**. Four tiers fall outside their labelled acceptable ranges. These are observed limitations, not passing production-quality claims. No Claude evaluation was run.

## Retrieval evaluation

| Retrieval | Language / queries | Hit@3 | Recall@3 | MRR |
|---|---|---|---|---|
| Hashed lexical | English / 30 | 0.800 | 0.550 | 0.631 |
| Multilingual MiniLM | English / 30 | 0.900 | 0.572 | 0.822 |
| Hashed lexical | Hebrew / 6 | 0.500 | 0.333 | 0.460 |
| Multilingual MiniLM | Hebrew / 6 | 1.000 | 0.667 | 0.917 |

[Lexical results](results/retrieval-hashing.json) and [semantic results](results/retrieval-semantic.json) use the same 36-item synthetic library. Six Hebrew queries are a small test set, not evidence of general Hebrew accuracy. Semantic retrieval sends an average 9.9 of 36 records per job; lexical retrieval sends 10.2. The effect on real LLM output quality was not measured.

## Review sample

[Sample CV](example/Demo%20Candidate.pdf), [Markdown](example/resume.md) and [package checks](example/package.json) were produced by the CLI using `data/demo_job.json`. The profile is fictional, not the author's CV. The gate checks extraction, link/font preservation and bounded grounding; employer ATS compatibility was not tested. No human approval or application submission is claimed.

## Dependency review

Gradio 6.31.0 requires Pillow below 13; OSV matched advisories against its resolved Pillow 12.3.0. The Gradio UI and hosting packager were excluded from this edition. The published pipeline requires Pillow >=13; the tested environment resolved 13.0.0. The upstream [Pillow release](https://github.com/python-pillow/Pillow/releases/tag/13.0.0) and [advisory](https://github.com/python-pillow/Pillow/security/advisories/GHSA-22hg-r758-rrw9) document the fix boundary.

An OSV batch query on the final installed environment returned no known-vulnerability matches for 50 third-party package coordinates, excluding pip and this local project. This is a dated database check, not a malware, exploitability or license audit.

GitHub-hosted CI and a public deployment have not verified this edition. This review did not exercise live job-board ingestion, the experimental Claude adapter or real candidate data.
