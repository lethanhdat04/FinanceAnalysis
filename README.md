# Spend Control AI — transaction review for purchase-card spending

> Graduation thesis (HUST SoICT, 2026): *An AI application to support analysis and checking of financial transactions.*
> Runs on **485,616 real public transactions** (State of Oklahoma purchase cards, 07/2025 – 08/2026), not synthetic data.

The system helps an accountant decide which card transactions need a closer look, and why.
Deterministic rules handle everything that can be stated exactly; machine learning and LLMs are used only
where rules cannot do the job, and every LLM output is checked by code before it is shown.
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
    cases --> agent[Investigation agent<br>plan → ≤8 read-only tools]
    explain --> verify{Code verification<br>quotes, numbers, rule IDs}
    agent --> verify
    verify --> ui[React review UI<br>accountant / manager workflow]
    ui -->|per-signal feedback| calib[Feedback calibration<br>Beta posterior, manager approval]
    calib --> risk
```

## Results

All numbers come from the notebooks in `notebooks/` and can be reproduced.

| Component | Method | Result |
|---|---|---|
| Expense classification (16 groups) | TF-IDF on description + merchant, plus agency and amount | **95.0% accuracy, 94.1% macro-F1** (merchant-lookup baseline: 88.9% / 91.0%); unseen merchants **72.8%** vs 11.5% |
| Rule engine (9 business rules) | pandas, thresholds in `config/rules.toml` | All 485,616 transactions in ~8 s; 3.4% end up as high alert |
| Anomaly detection | Isolation Forest, 8 behavioural features, SHAP explanations | ROC-AUC **0.874**, PR-AUC 0.192 on 1,596 injected anomalies; catches 45% in the top 3% (z-score baseline: 13%) |
| Policy retrieval (26-article policy, 50 questions) | BM25 (syllable bigrams) + MiniLM embeddings, reciprocal rank fusion | Recall@3 **0.91**, Recall@5 **0.97**, MRR 0.844 |
| LLM explanations (16 cases, gpt-oss-120b on Groq) | Strict JSON schema, citations restricted to retrieved articles | 16/16 valid JSON, **97% of citations verified verbatim**, 100% of rule violations covered |
| LLM vs code for rule checking (44 transactions) | Same rule spec given to the LLM | LLM 89%, code 100% — and the disagreement exposed a real bug in the code (below) |
| Investigation agent vs single-step (6 cases) | Planner + read-only tools + self-correction round | Cites 4.0 related transactions per case (single step: 0.17); weighs mitigating factors in 4/6 cases (0/6); costs ~5.9× tokens |
| Agent on planted scenarios with known answers (Claude Sonnet 5.5) | 15 held-out scenarios, 3 runs each, plus 6 prompt-injection scenarios (`scripts/run_agent_planted.py`) | Expected verdict **15/15** (95% CI 80–100%); **43/45** runs correct across 3 repetitions; ignores instructions injected into transaction data **6/6**. A strong baseline (code pre-fetches the same context, one LLM call) also finds the hidden split purchase 5/5 at ~1/5 of the tokens; the agent wins clearly only where lookups are open-ended (burst days: 100% vs 34% of evidence) |
| Receipt checking for rule R01 (Find it again, ICDAR 2023) | Claude transcribes the receipt into a fixed schema; code checks arithmetic, matches amount/date/seller to the card transaction | Edited-receipt detection on the untouched val split: arithmetic precision **0.43**, recall 0.39, 11% of genuine receipts flagged; ~0.017 USD per image (`scripts/run_receipt_eval.py`) |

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
- **Investigation agent** running as a background job with step-by-step progress; evidence and recommended actions are
  constrained by enums to transactions it actually read and to the conclusions an accountant may reach when reviewing
  (a high-alert case never gets "accept", per article 6).
- **Learning from accountant feedback:** per-signal "correct / false alert" ratings feed a Beta posterior per context.
  The system *suggests* downgrading a signal only when P(precision < τ) ≥ 95%, accounts for reviewer error, never touches
  hard-policy rules, and requires manager approval.

## Tech stack

Python 3.13 · pandas · scikit-learn · SHAP · fastembed (ONNX) · rank-bm25 · Claude Sonnet 5.5 (Groq gpt-oss as fallback) ·
FastAPI · SQLAlchemy 2 · PostgreSQL 17 · React + Vite + TypeScript · pytest (132 tests) · Docker Compose + Caddy for deployment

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
notebooks/  01 EDA → 08 feedback: every reported number comes from here
config/     rule thresholds and feedback parameters
data/       raw public data, spending policy, evaluation sets, recorded LLM runs
tests/      132 tests (rules, anomaly, LLM verification, agent, receipts, API, feedback)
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
