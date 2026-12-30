# AutoAnalyst — Agent Architecture Reference

**Purpose of this document:** This is a technical reference capturing every
design decision made about the agent architecture for AutoAnalyst. It is
written so that any AI assistant or developer picking up this project later
can understand exactly what was decided, why, and how the pieces fit
together — without needing the original conversation history.

---

## 1. Core Design Principle

> **An agent (LLM call) is used only where a decision requires judgment or
> interpretation of meaning. Anything that is mechanical, deterministic, or
> has a fixed formula is implemented as plain Python code.**

This principle was arrived at deliberately, after questioning whether the
project was "really" using AI agents or just wrapping normal code in
buzzwords. The answer: **some parts of the pipeline are plain code, and the
agents are layered on top specifically where reasoning is needed.** This is
considered a strength, not a weakness — it's a more honest and defensible
architecture than making everything an "agent" for its own sake.

| Task type | Implementation |
|---|---|
| Fixed formula / mechanical transformation | Plain Python / pandas / sklearn |
| Judgment call based on interpreting data meaning | LLM agent |
| Natural language explanation/narration | LLM agent |
| Adaptive response to an unexpected failure | LLM agent |

---

## 2. The Five Agents

### Agent 1 — Strategy Agent (Auto-Mode Brain)

- **When it runs:** Only when the user selects "no preference" for one or
  more of: problem type, target column, models, or train/test split.
- **Input:** Dataset schema (column names, types, sample values, basic
  stats) + any preferences the user DID explicitly specify.
- **Reasoning task:** Determine problem type (classification vs.
  regression) from the target column's characteristics; suggest a sensible
  target column if none was picked (fallback heuristic: look for columns
  named "target"/"label"/"class", else last column, else prompt user rather
  than guess silently); pick a sensible set of models given dataset size and
  shape; pick a sensible train/test split.
- **Output:** Structured JSON, e.g.:
  ```json
  {
    "problem_type": "classification",
    "target": "churn",
    "models": ["RandomForest", "LogisticRegression", "XGBoost"],
    "split": 0.8,
    "reasoning": "Target column has 2 unique values (Yes/No) → classification..."
  }
  ```
- **Why this needs an LLM, not code:** These are genuine judgment calls
  based on interpreting the *meaning* of columns and dataset characteristics
  — not a fixed formula that a lookup table or simple heuristic alone can
  reliably handle across arbitrary datasets.

---

### Agent 2 — Cleaning Strategy Agent

- **When it runs:** Always, after ingestion, before any cleaning code
  executes.
- **Input:** Column-by-column stats — null %, dtype, unique value count,
  skewness (for numeric columns), sample values.
- **Reasoning task:** For each column, decide the appropriate cleaning
  action:
  - Skewed numeric column → impute with median, not mean
  - Column with very high null % (e.g., >50%) → consider dropping
    entirely rather than imputing
  - Categorical column dominated by one value (low variance) → flag as
    low-value rather than over-engineering
  - Column with mixed/inconsistent types → flag for special handling
- **Output:** A per-column cleaning plan (JSON) — a *plan*, not executed
  code.
- **Execution:** Plain Python code (`df.fillna()`, `df.drop_duplicates()`,
  `SimpleImputer`, etc.) executes the plan the agent produced.
- **Why this needs an LLM:** Deciding *which* strategy fits a specific
  column requires interpreting the column's distribution and context; the
  actual data manipulation (once decided) is pure mechanical code.

**Important separation:** The agent decides WHAT to do. Plain code does the
actual dataframe manipulation. The LLM never directly touches the data.

---

### Agent 3 — Insight Agent (EDA Narrator)

- **When it runs:** After EDA statistics have been computed by plain code
  (pandas describe(), correlation matrix, value_counts(), etc.).
- **Input:** Already-computed stats/correlations/distributions — numbers,
  not raw data.
- **Reasoning task:** Translate numeric patterns into 3–5 plain-English
  insight sentences a non-technical stakeholder could understand. Example:
  *"Age and Income are moderately correlated (0.62), meaning older
  customers tend to earn more in this dataset. The target class is
  imbalanced (78% vs 22%), which may bias model predictions toward the
  majority class."*
- **Output:** Natural language text (not code, not structured decisions).
- **Why this needs an LLM:** Pattern-to-language translation is exactly
  what LLMs are strong at and what a for-loop cannot do.

---

### Agent 4 — Model Explanation Agent

- **When it runs:** After all candidate models have been trained and
  evaluated by plain sklearn code.
- **Input:** The model comparison table (accuracy/F1/RMSE/etc. per model,
  computed mechanically) + feature importances if available.
- **Reasoning task:** Explain in natural language *why* the best model
  likely won (e.g., "Random Forest likely outperformed Logistic Regression
  because the data has non-linear relationships between features") and
  summarize which features mattered most.
- **Output:** Short natural language explanation for the final report.
- **Why this needs an LLM:** Interpreting *why* a result occurred, in
  accessible language, is interpretation — not computation.

---

### Agent 5 — Recovery / Adaptation Agent

- **When it runs:** Ad-hoc, triggered whenever a pipeline step throws an
  unexpected error.
- **Input:** The error message/exception + context of what step failed.
- **Reasoning task:** Decide how to adapt and continue rather than crash.
  Example: a column expected to be numeric fails to parse → decide to treat
  it as categorical instead and continue, logging the decision.
- **Output:** A decision on how to adapt, logged and surfaced to the user
  in the UI (transparency — never silently change behavior without showing
  it).
- **Guardrail:** Capped retries (e.g., max 3 attempts per step). If still
  failing after retries, the step is skipped with a clear message rather
  than the agent looping indefinitely or forcing a bad fix.
- **Why this needs an LLM:** Fixed error-handling code can only catch
  errors that were anticipated in advance; this agent handles the ones that
  weren't.

---

## 3. What Is Explicitly NOT an Agent (Plain Code)

| Task | Implementation |
|---|---|
| Removing duplicate rows | `df.drop_duplicates()` |
| Executing the cleaning plan (once decided) | `df.fillna()`, `SimpleImputer`, etc. |
| Train/test split | `sklearn.model_selection.train_test_split` |
| Training each model | `.fit()` |
| Computing accuracy/F1/RMSE/etc. | `sklearn.metrics` |
| Generating charts | matplotlib/plotly (chart *selection focus* may be informed by the Insight Agent, but chart *rendering* is code) |

This list exists specifically so that if asked "why is X not an agent?", the
answer is already documented and defensible.

---

## 4. User-Controlled Inputs (UI Requirements)

The user always has the option to specify preferences manually, OR select
"I don't have a specific choice" for any of the following, which triggers
the Strategy Agent (Agent 1) to decide on their behalf:

| Input | UI element | Default / fallback if "no preference" |
|---|---|---|
| Target column | Dropdown (populated after ingestion reads schema) | Strategy Agent inspects columns; heuristic: column named target/label/class, else last column, else must ask user (never silently guess on this one — wrong target invalidates the whole run) |
| Problem type | Radio: Classification / Regression / Auto-detect | Strategy Agent infers from target column (numeric + many unique values → regression; categorical or few unique values → classification) |
| Models to try | Multi-select checklist (Logistic Regression, Random Forest, XGBoost, SVM, KNN) | Strategy Agent picks a default sensible set (e.g., Logistic Regression, Random Forest, XGBoost, KNN) |
| Train/test split | Slider (60–90%) | Default 80/20 |

**Validation before running the pipeline:**
- Confirm target column exists and has valid (non-null-only) values
- If classification is chosen but target has very high cardinality (e.g.,
  500 unique values), warn the user rather than silently proceeding
- If dataset is very small (e.g., <50 rows), warn that results may be
  unreliable

---

## 5. UI Flow (Streamlit)

```
1. Upload CSV
2. [Ingestion runs automatically] → show preview + schema
3. User selects: target column (required dropdown)
                  problem type (radio, default: auto-detect)
                  models (multi-select, or "let agent choose")
                  train/test split (slider, default 80/20)
4. "Run Analysis" button
5. Agents run — progress shown LIVE using st.status(), narrating each
   agent's step as it happens (this is the key "agentic feel" moment —
   not just a generic progress bar):
     🔍 Ingestion: reading schema...
     🧹 Cleaning Agent: analyzing data quality...
        ✅ Removed X duplicates, filled Y missing values
     📊 EDA Agent: generating insights...
     🎯 Modeling Agent: training and comparing models...
     ✅ Analysis complete!
6. Results displayed:
   - Cleaning summary (duplicates removed, nulls per column + strategy
     used, outliers flagged)
   - EDA section (auto-generated charts + Insight Agent's plain-English
     summary)
   - Model comparison table + best model highlighted + Model Explanation
     Agent's summary
   - Downloadable final report (PDF/HTML)
```

---

## 6. Orchestration Flow (Backend)

```
User uploads CSV
     │
     ▼
[Plain code] Ingestion — read schema, stats
     │
     ▼
[Strategy Agent] — only if "no preference" chosen → fills in decisions
     │
     ▼
[Cleaning Strategy Agent] → decides plan
[Plain code] → executes the plan (fill/drop/dedupe)
     │
     ▼
[Plain code] → compute EDA stats/correlations
[Insight Agent] → narrates them
     │
     ▼
[Plain code] → train models, compute metrics
[Model Explanation Agent] → narrates results
     │
     ▼
[Plain code] → compile everything into final report
     │
     ▼
[Recovery Agent] → invoked ad-hoc whenever any step above throws an error
```

Recommended orchestration framework: **CrewAI** (gentler learning curve for
defining agents/roles/tasks). LangGraph is a possible later upgrade if more
fine-grained state control is needed.

---

## 7. Build Order (Do Not Skip Ahead)

This order was deliberately chosen to avoid debugging two unknowns (pipeline
logic + agent framework) simultaneously:

1. Set up Python environment, install core libraries (pandas, sklearn) —
   confirm they work standalone
2. Get LLM API key working with a raw, simple test call (no framework) —
   confirm this works before touching any agent framework
3. Install chosen agent framework (CrewAI), run its official "hello world"
   example — confirm the framework itself works
4. Build the **simplest possible end-to-end pipeline with NO agents** —
   ingest → clean (fixed rules) → model → report, as plain functions. Get
   this fully working on the fixed test datasets first.
5. Wrap the working pipeline into agents **one at a time**, testing each
   individually before adding the next
6. Wire all agents into the orchestrator
7. Build the Streamlit UI last, once the backend is reliable

---

## 8. Known Risks (Agent-Specific)

| Risk | Mitigation |
|---|---|
| LLM output is non-deterministic — different results on repeat runs | Low temperature (0–0.3) for code/decision-generating agents; test repeatedly on demo dataset before presenting |
| Debugging agent could loop indefinitely trying to "fix" its own output | Hard cap on retries (e.g., 3); fall back to skipping the step with a logged message rather than forcing success |
| LLM occasionally produces wrong column names / invalid JSON | Validate all agent outputs before using them; wrap in try/except; have safe defaults |
| Cost of iterative testing during development | Use a cheap/free model (e.g., GPT-4o-mini, or a free-tier provider like Groq) during dev; switch to a stronger model only for final polished demo |
| "Why is this AI and not just code?" pushback from evaluators | Point directly to Section 1 (Core Design Principle) and Section 3 (explicit non-agent task list) — this is the pre-built answer |

---

## 9. Base Papers Mapped to Specific Agents

| Agent | Most relevant paper(s) |
|---|---|
| Overall multi-agent pipeline concept | AutoML-Agent (arXiv 2410.02958); Multi-Agent Hierarchical Workflow (IEEE, doc/10940635) |
| Recovery/Debugging Agent | Multi-Agent Hierarchical Workflow (IEEE, doc/10940635) — has an explicit debugging agent in its architecture |
| Cleaning Strategy Agent | Exploring LLM Agents for Cleaning Tabular ML Datasets (arXiv 2503.06664); LLM Workflows Survey, Section 3.1.2 (arXiv 2411.10478) |
| Insight Agent | An LLM-Based Approach for Insight Generation in Data Analysis (arXiv 2503.11664) |
| Broader pipeline automation (supporting) | SageCopilot (IEEE, doc/11264326) |

---

## 10. Summary for Quick Reference

**One-line description:** A multi-agent system where deterministic pipeline
steps (cleaning execution, model training, metric computation) are plain
Python/sklearn code, and five LLM-powered agents (Strategy, Cleaning
Strategy, Insight, Model Explanation, Recovery) handle the steps that
require judgment, interpretation, or adaptive reasoning — surfaced through a
Streamlit UI that shows each agent's work live as it happens.
