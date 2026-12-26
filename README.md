# Spend Control AI — transaction review for purchase-card spending

> Graduation thesis (HUST SoICT, 2026): *An AI application to support analysis and checking of financial transactions.*
> Runs on **485,616 real public transactions** (State of Oklahoma purchase cards, 07/2025 – 08/2026), not synthetic data.

The system helps an accountant decide which card transactions need a closer look, and why.
Deterministic rules handle everything that can be stated exactly; machine learning and LLMs are used only
where rules cannot do the job. In explanations and investigation reports, code checks quotes, amounts, percentages and
rule IDs before they are shown.
The final decision always stays with a human.

![AI explanation of a review case: code findings first, then the LLM summary with policy articles quoted in the margin](docs/screenshots/ai-explanation.png)

| Review queue (39k cases) | Investigation agent report | Feedback calibration |
|:-:|:-:|:-:|
| ![Case list with risk level, rules and anomaly flags](docs/screenshots/case-list.png) | ![Agent findings, each tied to evidence transactions](docs/screenshots/agent-investigation.png) | ![Per-signal precision from accountant feedback](docs/screenshots/calibration.png) |

*The UI is in Vietnamese, the thesis language.*

```mermaid
graph LR
    raw[(14 monthly CSVs<br>485k transactions)] --> clean[Cleaning +<br>expense grouping]
    clean --> clf[Expense classifier<br>TF-IDF + linear model]
    clean --> rules[Rule engine<br>R01–R09, TOML thresholds]
    clean --> anom[Isolation Forest<br>transaction + cardholder×day]
    rules --> risk[Risk level]
    anom --> risk
    risk --> cases[(PostgreSQL<br>39k review cases)]
    cases --> explain[LLM explanation<br>RAG over spending policy]
    clf -->|group of unlabeled<br>Amazon / general retail| explain
    cases --> agent[Investigation agent<br>rule-based or planned retrieval]
    explain --> verify{Code verification<br>quotes, numbers, rule IDs}
    agent --> verify
    verify --> ui[React review UI<br>accountant / manager workflow]
    ui -->|per-signal feedback| calib[Feedback calibration<br>Beta posterior, manager approval]
    calib --> risk
```

## Results

Model experiments use the notebooks and evaluation scripts. The agent tables use separate frozen scenarios and run logs.

| Component | Method | Result |
|---|---|---|
| Expense classification (14 MCC-labelled training classes, 16 reporting groups) | TF-IDF on description + merchant, plus agency and amount | **95.0% accuracy, 94.1% macro-F1** (merchant-lookup baseline: 88.9% / 91.0%); unseen merchants **72.8%** vs 11.5%. The description-only variant, which the app uses for Amazon and general stores, scores 69.2% accuracy, 65.1% macro-F1 on the same labelled data |
| Rule engine (9 business rules) | pandas, thresholds in `config/rules.toml` | All 485,616 transactions in ~8 s; 3.4% end up as high alert |
| Anomaly detection | Isolation Forest, 8 behavioural features, period-end snapshots | ROC-AUC **0.860**, AP **0.179** on 1,596 injected anomalies. Top 3% captures 43% (z-score 13%). At validation thresholds, rules and both models flag 958/1,596: bursts 98%, late posting 78%, inflated amounts 37%, unseen expense groups 27%. |
| Policy retrieval (26-article policy, 50 questions) | BM25 (syllable bigrams) + MiniLM embeddings, reciprocal rank fusion | Recall@3 **0.91**, Recall@5 **0.97**, MRR 0.844 |
| LLM explanations (16 cases, gpt-oss-120b on Groq) | Strict JSON schema, citations restricted to retrieved articles | 16/16 valid JSON, **97% of citations verified verbatim**, 100% of rule violations covered |
| LLM explanations saved by the app (39 cases, Claude Sonnet 5.5, not a random sample) | Raw answers re-graded offline with the current checks (`scripts/evaluate_saved_explanations.py`) | **131/131** citations verbatim, 64/64 rule violations covered, 5/39 cases with a warning, ~0.024 USD and 10.9 s per case |
| LLM vs code for rule checking (44 transactions) | Same rule spec given to the LLM | LLM 89%, code 100% — and the disagreement exposed a real bug in the code (below) |
| Investigation agent vs single-step (6 cases) | Planner + read-only tools + self-correction round | Cites 4.0 related transactions per case (single step: 0.17); weighs mitigating factors in 4/6 cases (0/6); costs ~5.9× tokens |
| Historical planted cases | 15 scenarios × 3 runs | The legacy verdict check still passes 43/45 after removing evidence IDs. It is unsuitable for measuring investigation success. |
| Development cases (v3, Claude Sonnet 5.5) | 24 synthetic cases, 6 templates × 4 variants, compared with fixed retrieval | Both match 20/24 final verdicts. All checks pass on **2/24 agent** and **7/24 fixed**. Both find 44/44 additional target IDs. The agent uses 3.71× as many tokens. |
| Held-out investigations (v4) | 48 synthetic cases, 12 templates, same cases across all arms | All four criteria: revised **26/48**, previous **13/48**, fixed retrieval **32/48**. Revised agent uses 2.18× the tokens of fixed retrieval. |
| Hybrid investigation (v5) | 42 synthetic cases, 14 templates, paired against both v4 methods | All four criteria met on **17/42** Hybrid, **26/42** planning and **37/42** fixed. Hybrid uses 42.5% fewer tokens than fixed. |
| Hybrid reconciliation (v7) | 16 new synthetic cases, 8 templates, two versions | Five checks met on **8/16** v7 and **3/16** v6. v7 used 78.6% more tokens. |
| Hybrid investigation (v6) | 16 fresh synthetic cases, 8 pairs, 4 methods | All four criteria met on **12/16** v6, **5/16** v5, **7/16** planning and **9/16** fixed. v6 uses 80.7% fewer tokens than fixed. |
| Receipt checking for rule R01 (Find it again, ICDAR 2023) | Claude transcribes the receipt into a fixed schema; code checks arithmetic, matches amount/date/seller to the card transaction | Edited-receipt detection on the untouched val split: arithmetic precision **0.43**, recall 0.39, 11% of genuine receipts flagged (combined with the visual signs: recall 0.48, 23% flagged); ~0.017 USD per image (`scripts/run_receipt_eval.py`) |

### Things the evaluation caught

- **A silent rule bug.** Comparing LLM rule-checking against the code showed the "split purchase" rule (R04) was wrong:
  `groupby(...).rolling()` returned rows in group order, not input order, so 1,719 transactions were flagged by mistake
  and 1,719 were missed (the total count looked correct). Fixed with a binary-search window in `src/window.py` plus a
  regression test that shuffles group order.
- **Arithmetic hallucinations.** The assistant computed a budget remainder off by $100, and the explainer mixed a
  month-to-date total with a point-in-time percentage. Fix: tools return pre-computed values, and a verifier checks that every
  amount and percentage in the output matches a value in the case, the policy, or a tool result.
- **An inflated headline.** The first feedback-learning simulation counted transactions instead of review cases, which
  inflated the false-alert reduction (35%). After the fix, the reported figure is 7.6% at the default risk threshold.
- **An agent that looked thorough but wasn't.** On planted split purchases the agent found the hidden transaction 0/7 times:
  it called every tool once in a fixed order. Lookup guidance per alert type fixed it (7/7), and the result held on 15
  held-out scenarios. The strong baseline then showed that, for this alert type, pre-fetched context is enough.
- **Tax-inclusive receipts.** The first receipt run flagged 37% of genuine receipts because Malaysian receipts print GST
  that is already included in the total. The fix was derived from the test split, so the reported numbers come from the
  val split, which was not looked at.

## Features

- **Review workflow** following the business analysis: New → In review → Accepted / Needs documents / Needs approval → Approved / Rejected.
  High-alert cases cannot be accepted by an accountant; only a manager can approve or reject; every change is audit-logged.
- **AI explanation** of each case with policy citations shown in the margin, kept separate from the code's own findings.
- **Receipt check (R01):** upload a receipt image to a case; the model only transcribes it, and code decides whether it
  matches the transaction (*matches / needs review / not enough information*).
- **Tool-calling assistant** (5 tools). It can *propose* a review request, but nothing is saved until a human confirms.
- **Investigation** running as a background job with step-by-step progress. By default code runs six fixed queries and the
  LLM writes the report; a planning agent is an option; evidence and recommended actions are
  constrained by enums to transactions it actually read and to the conclusions an accountant may reach when reviewing
  (a high-alert case never gets "accept", per article 6).
- **Learning from accountant feedback:** per-signal "correct / false alert" ratings feed a Beta posterior per context.
  The system *suggests* downgrading a signal only when P(precision < τ) ≥ 95%, accounts for reviewer error, never touches
  hard-policy rules, and requires manager approval.

## Tech stack

Python 3.13 · pandas · scikit-learn · SHAP · fastembed (ONNX) · rank-bm25 · Claude Sonnet 5.5 (Groq gpt-oss as fallback) ·
FastAPI · SQLAlchemy 2 · PostgreSQL 17 · React + Vite + TypeScript · pytest (315 tests) · Docker Compose + Caddy for deployment

## Run it

```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env                      # add ANTHROPIC_API_KEY (and GROQ_API_KEY as fallback)

# models/ is not committed: train the classifier and the anomaly models first
.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace notebooks\02_classification.ipynb notebooks\04_anomaly.ipynb

docker compose up -d                        # PostgreSQL on port 5433
.venv\Scripts\python scripts\load_db.py     # rules + models over all data, ~2 minutes
.venv\Scripts\python -m uvicorn app.main:app --port 8000

cd web && npm install && npm run dev        # http://localhost:5173
```

Deployment: `docker-compose.prod.yml` runs PostgreSQL, the API and Caddy (static UI, `/api` proxy, automatic HTTPS). It
expects `.env` (API keys), `deploy/prod.env` (`POSTGRES_PASSWORD`, `SITE_ADDRESS`) and `deploy/auth.caddy` (a shared
`basic_auth` login, needed because the app has no user accounts yet and every AI action calls a paid API) on the server:
`docker compose -f docker-compose.prod.yml --env-file deploy/prod.env up -d --build`, then load the data with
`docker compose ... run --rm api python scripts/load_db.py`. The API image copies `models/*.joblib`, which are not in
git: train them (see above) or copy them into `models/` before building.

The first API start downloads the MiniLM embedding model (~90 MB, cached by fastembed afterwards), so it needs internet once.
Tests: `.venv\Scripts\python -m pytest tests -q` (in-memory SQLite and fake LLM clients: no database or API key needed).

## Repository layout

```
src/        data loading, features, rules, anomaly, risk, RAG, LLM, assistant, agent, feedback
app/        FastAPI backend, review workflow, calibration
web/        React review UI
notebooks/  01 EDA → 08 feedback, complemented by scripts/
config/     rule thresholds and feedback parameters
data/       raw public data, spending policy, evaluation sets, recorded LLM runs
tests/      315 tests (rules, anomaly, LLM verification, agent, receipts, API, feedback)
deploy/     Caddyfile and web image for the production compose file
```

## Limitations

- The UI and the sample spending policy are in Vietnamese (the thesis language); the source data is in English.
- Budgets and the approved-merchant list are generated from historical spending, because the State does not publish them.
- There are no real fraud labels: anomaly detection is evaluated on injected anomalies, and the feedback loop on a simulated reviewer.
- No authentication yet; the role is chosen in the UI (the deployed demo sits behind one shared password).
- The LLM experiments are small (6–44 cases, 41 planted scenarios) because of API cost, and the planted scenarios were
  designed by the author: they measure evidence finding on known problem types, not real fraud detection rates.
- Receipt reading in Vietnamese has only been tried on images rendered from labels; no labelled set of real Vietnamese
  receipt photos was available.

## Data

Oklahoma Office of Management and Enterprise Services, Purchase Card (PCard) data, published on data.ok.gov.
See [data/README.md](data/README.md) for the format quirks that the loader handles.

## Reproducing the development study (v3)

Run from the repository root with dependencies installed. The default evaluator only reads saved runs.

    python scripts/run_agent_eval.py /path/to/agent_eval_v3
    python scripts/evaluate_anomaly.py
    python -m pytest tests -q

For a new paid trial, supply ANTHROPIC_API_KEY through the local environment and run
`python scripts/run_agent_eval.py /path/to/new-empty-folder --live --workers 4 --cap 18`.
Use one process per folder. The meter assumes USD 2/10 per million input/output tokens,
reserves USD 0.60 per request and keeps pending reservations on failure. Check pricing before reuse.
Never mix versions or trials in one folder. Existing case files are skipped.

The study uses synthetic data, fixed initial alerts and BM25. It isolates investigation from upstream detection.
The joint score requires the expected overall verdict, a permitted action, supporting observed IDs with no
out-of-set citations, and successful verification with a retained policy citation. Counts exclude the trigger
and deduplicate per case. All cases permit a request for documents. Some non-target IDs may help establish context.
The two sensitivity checks are diagnostics. They do not replace the primary score. No independent ratings are included.
The anomaly experiment uses posting cutoffs at train/validation/test ends and groups cardholder days by purchase date.
It measures retrospective detection on injected patterns. Feature selection previously used the same calendar period.

## Held-out protocol (v4)

Run from the project root with the recorded logs and protocol in one directory.

    python scripts/analyze_heldout.py ../agent_eval_v4
    python -m pytest tests -q

The analysis verifies the protocol and source digests, re-scores 144 stored runs, and writes
scores.csv, by_kind.csv, paired.csv, errors.csv and confusion.csv. It does not use the network.
Use the same dependency versions, Python 3.12, and LF line endings for reproducible digests.

For a separate paid study, use a fresh output directory and review pricing before supplying the API key.
Freeze before running, and use one process per directory.

    python scripts/run_heldout.py NEW_FOLDER --freeze
    python scripts/run_heldout.py NEW_FOLDER --live --cap 19 --workers 8

The fixed arm uses the revised reporting prompt and six preconfigured queries. The previous
agent runs in legacy mode. The revised agent chooses tools dynamically, including exact item
history and same-supplier credits. One model run per arm per case does not measure repeatability.
Scoring requires the target verdict, next step, evidence supporting that verdict and a retained
citation to the target article without warnings. Extra observed direct IDs reduce precision and
fail the strict secondary metric. The any_finding column is a post-hoc check that relaxes
finding polarity. Evidence ID checks alone cannot verify reasoning. Freeze fresh test cases
before subsequent tuning. No inference about fraud prevalence follows from these simulations.

## Hybrid Agent (v5)

The panel and the API field strategy now default to fixed, the six-query baseline, because it met
more criteria than the planner in every paired set. A post-hoc breakdown of the three held-out sets shows that most of
the gap comes from unapproved-vendor alerts (R07: 30/37 against 13/37), where the planner looked up the history of the same item
in only 4 cases; the other alert types are close (48/69 against 46/69). Select agent for the v4 planner or hybrid for
rule-directed retrieval, a bounded optional routing decision and a compact report with evidence for and against.
A warning in the report requires manual verification. This experiment does not demonstrate
higher reliability for Hybrid. The compact report sometimes omits the anchor ID or returns
a counterargument without an evidence ID.

Offline replay verifies the model, generation protocol, source digests, case inputs and log IDs.
Use the same Python and dependency versions as v4 and preserve LF line endings.

    python scripts/analyze_hybrid.py ../hybrid_v5
    python -m pytest tests -q

For a separate paid repeat after reviewing the rates, freeze in a fresh directory and use
a single process. The cap covers that folder only, including prior reservations in meter.jsonl.

    python scripts/run_hybrid.py NEW_FOLDER --freeze
    python scripts/run_hybrid.py NEW_FOLDER --live --cap 10.9 --workers 7

The protocol uses 14 templates with three variants each. This is a held-out test of synthetic
episodes, with simulated alerts and author-defined labels. It does not establish performance
on unseen organisations or real violations. Cases used for this analysis are now development data.
The primary metric requires verdict, action, direct IDs including the anchor, and a verified
target policy citation with no residual warnings. Direct counterevidence counts in all three
arms. Context IDs do not count. The aligned and strict columns test sensitivity to requiring
same-label findings and excluding extra IDs, respectively. Do not compare scores across v4 and v5.

## Evidence-managed Hybrid (v6)

Select "Hệ thống chọn bằng chứng" (Hybrid v6) in the investigation panel or use strategy=evidence in the investigate endpoint.
The default is fixed. The fixed and hybrid strategies reproduce the six-query baseline
and Hybrid v5. Python attaches the anchor and retrieved related IDs. Only selected rows go to
the writer. It explains matching credits separately. IDs in findings, evidence_sources and
excluded_ids can be inspected independently of the generated prose. A shared order number
is a retrieval signal, not proof that a reimbursement cleared a particular invoice.

Replay from the project root with Python 3.12, LF line endings and the original dependencies.

    python scripts/analyze_evidence.py ../hybrid_v6
    python -m pytest tests -q

The analyzer validates the protocol and writes five CSV files. It needs no API key.
The protocol includes source hashes, snapshot and alert digests, scoring keys and order.
For a new paid replication, review prices and use one process per fresh folder.

    python scripts/run_evidence.py NEW_FOLDER --freeze
    python scripts/run_evidence.py NEW_FOLDER --live --cap 3.95 --workers 4

The per-directory limit is independent of other studies. All four methods process the same
16 synthetic cases with the v5 scorer. Eight scenario families have two variants each.
Missing evidence, incorrect next steps or unresolved validation warnings fail the primary
metric even when the final verdict matches. ID coverage measures the complete pipeline.
It does not show the model used each transaction correctly. These cases are now development
examples. Use new cases and independent human ratings for future claims.

## Hybrid v7 and document checks

Select "Hệ thống đối chiếu khoản hoàn" (Hybrid v7) in the investigation panel (strategy=reconcile). A possible match by amount
or a pair of credits with no shared reference is a candidate for review. Word checks can flag
a negated assertion incorrectly. Each R01 transaction requires manual supporting evidence.
Posting more than 30 days after purchase requires checking the original invoice and recording
the accounting period. Both final approval paths enforce these checks. The loader now promotes
late postings to at least review. The historical demo counts predate that change. Roles still
come from the client, so production use requires server-side identity and access control.

From the source checkout, with the project dependencies and PCard files available:

    python scripts/audit_reconciliation.py
    python -m pytest tests -q

The first command measures local retrieval volume only. The separate experiment archive
includes the frozen source for offline replay. From its extracted root run:

    python frozen/scripts/analyze_realistic.py .

The archived v7 uses a single input transaction per alert. After the trial the application
normalized dates for additional members of multi-transaction cases. Replay uses the exact
original source and protocol. The v4, v5 and v6 protocols pin app/workflow.py,
src/llm.py, the investigation modules and the policy text, which have changed since. Their replay
commands stop with a mismatch on this checkout, so use the original source in a separate offline copy. Never replace document checks in a deployed instance.

Each arm saw the same 16 synthetic scenarios once. The original rule code for the chosen rule
ran on transactions available at the cutoff. The all_checks column requires verdict, action,
direct evidence, verified citations without warnings and a narrative keyword screen.
The earlier four-check result on a different set is not directly comparable. Do not treat a
keyword match or an attached transaction ID as proof of semantic correctness. New live trials
require a fresh protocol, synthetic inputs and a separately approved spending limit.
