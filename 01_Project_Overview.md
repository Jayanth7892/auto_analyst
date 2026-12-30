# AutoAnalyst — Project Overview

## What This Project Is

**AutoAnalyst** is a multi-agent AI system that automates the exploratory data
analysis (EDA) and predictive modeling workflow. A user uploads a tabular
dataset (CSV) through a web interface, optionally specifies a few preferences
(target column, problem type, models to try, train/test split), and the
system autonomously cleans the data, analyzes it, trains models, and produces
a complete, human-readable report — with a team of LLM-powered agents making
the judgment calls that require reasoning, while deterministic code handles
the mechanical computation.

This is a final-year Data Science project.

---

## Problem Statement

Traditional data analysis requires a data scientist to manually clean data,
explore it, engineer features, select and tune models, and communicate
results — a process that is slow, requires domain expertise, and doesn't
scale to the volume of datasets organizations generate today.

This project proposes a multi-agent system in which specialized LLM-powered
agents collaborate autonomously to take a raw tabular dataset from upload to
a complete analysis report with minimal human intervention — reducing
analysis time while keeping the process transparent and auditable at every
step.

---

## Why This Project (Not Something More Common)

- Most final-year DS projects are single-model prediction tasks (disease
  prediction, fraud detection, sentiment analysis). This project is
  architecturally different: it's a **system**, not a single model.
- It uses agentic AI — a current, actively-researched area — but with an
  **honest, defensible design**: agents are used only where judgment is
  genuinely required, not as a buzzword wrapper around a normal pipeline.
- It produces a demoable, interactive product (not just a notebook with
  results), which is stronger for both viva presentation and portfolio use.

---

## Scope (What This Project Does and Does NOT Do)

**In scope:**
- Structured tabular datasets (CSV), under roughly 50MB
- Supervised learning problems: classification and regression
- User-selected target column (not auto-guessed, unless "no preference" is
  chosen)
- Standard cleaning (nulls, duplicates, basic outlier handling)
- Standard EDA (distributions, correlations, summary stats)
- Comparison across a handful of standard ML models
  (Logistic Regression, Random Forest, XGBoost, KNN, SVM)

**Out of scope (explicitly, to avoid scope creep):**
- Unstructured data (images, text corpora, audio, video)
- Deep learning / neural architecture search
- Truly arbitrary/malformed CSVs (mixed encodings, broken schemas)
- Real-time/streaming data
- Unsupervised learning (clustering, anomaly detection) — future extension,
  not core deliverable

---

## High-Level Architecture

```
User uploads CSV
       │
       ▼
[Ingestion]  →  plain code: read schema, dtypes, preview
       │
       ▼
User selects (or leaves as "no preference"):
   - target column
   - problem type (classification / regression / auto-detect)
   - models to try (or "let agent choose")
   - train/test split (or default 80/20)
       │
       ▼
[Strategy Agent]        → only runs for "no preference" choices
       │
       ▼
[Cleaning Strategy Agent] → decides per-column cleaning plan
[plain code]               → executes the plan (fillna, dedupe, etc.)
       │
       ▼
[plain code]             → compute EDA stats, correlations, distributions
[Insight Agent]           → narrates findings in plain English
       │
       ▼
[plain code]             → train models, compute metrics
[Model Explanation Agent] → explains why the best model won
       │
       ▼
[plain code]             → compile final report
[Recovery Agent]          → invoked ad-hoc whenever a step throws an error
       │
       ▼
Streamlit UI displays: cleaning summary, EDA insights + charts,
model comparison table, best model, downloadable report
```

*(Full agent-by-agent detail is in the companion document,
`02_Agent_Architecture_Reference.md`.)*

---

## Tech Stack

| Layer | Tool |
|---|---|
| Language | Python 3.10/3.11 |
| Agent orchestration | CrewAI (or LangGraph as a later upgrade) |
| LLM | OpenAI API / Anthropic Claude API (cheap model for dev, stronger model for demo) |
| Data handling | pandas, numpy |
| ML | scikit-learn (+ optionally XGBoost) |
| Visualization | matplotlib, seaborn, plotly |
| UI | Streamlit |
| Env/secrets | python-dotenv |
| Version control | Git + GitHub |

---

## Evaluation Plan

1. **Success rate** — % of test datasets the system completes without
   crashing
2. **Model accuracy vs. manual baseline** — compare AutoAnalyst's best model
   to a model built manually (by us) on the same dataset
3. **Time saved** — system runtime vs. estimated manual analysis time
4. **Auto mode vs. manual mode comparison** — does letting the Strategy
   Agent decide (vs. user-specified choices) produce comparable results?
5. **Optional: small user study** (5–10 people) rating usefulness of the
   generated insights

Fixed test datasets used throughout development (do not change mid-project):
- e.g. Titanic (classification)
- e.g. a housing price dataset (regression)
- e.g. a customer churn dataset (classification, imbalanced)
- 2–3 more from Kaggle, chosen early and kept fixed

---

## Base Papers

**Primary (closest architectural/conceptual match):**
1. Trirat, P., Jeong, W., Hwang, S. J. *AutoML-Agent: A Multi-Agent LLM
   Framework for Full-Pipeline AutoML.* ICML 2025.
   https://arxiv.org/abs/2410.02958
2. Akilesh, S., Sekar, R., Om Kumar C. U., Prakalya D., Suguna M.
   *Multi-Agent hierarchical workflow for autonomous code generation with
   Large Language Models.* 2025 IEEE International Students' Conference on
   Electrical, Electronics and Computer Science (SCEECS), pp. 1–5.
   https://ieeexplore.ieee.org/document/10940635

**Supporting literature:**
3. SageCopilot: An LLM-Empowered Autonomous Agent for Data Science as a
   Service. IEEE 2025. https://ieeexplore.ieee.org/document/11264326
4. Exploring LLM Agents for Cleaning Tabular Machine Learning Datasets.
   arXiv 2503.06664 (2025).
5. An LLM-Based Approach for Insight Generation in Data Analysis.
   arXiv 2503.11664 (2025).
6. Large Language Models for Constructing and Optimizing Machine Learning
   Workflows: A Survey. arXiv 2411.10478 (2024).

*(Note: papers 1, 4, 5, 6 are not IEEE-published — they are arXiv preprints,
disclosed honestly since agentic AI is a fast-moving field where much of the
best recent work is still in preprint form.)*

---

## Known Risks and How They're Handled

| Risk | Mitigation |
|---|---|
| LLM gives wrong/inconsistent output | Low temperature, validation checks, capped retries, safe fallbacks |
| Scope creep ("works on any dataset") | Explicit scope defined above; stated clearly in report |
| API cost during development | Cheap/free model for dev, stronger model for final demo only |
| Agent debugging takes longer than normal code | Simple pipeline built first (plain code), agents layered in after |
| Live demo failure (API down, rate limit) | Pre-recorded backup video/screenshots always ready |
| "Why is this AI and not just code?" from evaluators | Documented, defensible split between agent-tasks (judgment) and code-tasks (computation) — see companion doc |

---

## Project Status / Next Steps

- [ ] Simple end-to-end pipeline (no agents) working on fixed test datasets
- [ ] Cleaning Strategy Agent integrated
- [ ] Insight Agent integrated
- [ ] Model Explanation Agent integrated
- [ ] Strategy Agent (auto mode) integrated
- [ ] Recovery Agent integrated
- [ ] Streamlit UI built around working backend
- [ ] Evaluation run across fixed datasets, results documented
- [ ] Final report + demo video prepared
