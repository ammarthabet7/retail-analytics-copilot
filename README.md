
# Retail Analytics Copilot – DSPy + LangGraph

Local, CPU‑only agent that answers Northwind retail analytics questions by combining:

- RAG over 4 local docs (marketing calendar, KPI definitions, catalog, product policy)
- SQL over a local SQLite Northwind DB
- DSPy modules inside a LangGraph workflow

---

## Graph Design (Nodes & Flow)

Stateful LangGraph with **7 nodes** (≥6 required):

- **Router (DSPy)**  
  Classifies each question as sql / rag / hybrid.

- **Planner (Retriever + Constraints)**  
  Retrieves top‑k doc chunks and extracts campaign dates, KPI formulas, and categories into context.

- **SQL Generator (DSPy NLSQL)**  
  Generates SQLite queries using:  
  - Whitelisted views: orders, order_items, products, customers, categories  
  - Live schema from PRAGMA table_info  
  - Strict rules: only allowed tables/columns, SQLite syntax, no invented functions.

- **Executor**  
  Runs SQL on data/northwind.sqlite and returns columns, rows, error, and tables actually used.

- **Synthesizer**  
  Maps results into the exact `format_hint` shape:  
  - int / float  
  - {category: str, quantity: int}  
  - list[{product: str, revenue: float}]  
  - {customer: str, margin: float}  
  Also adds confidence, short explanation, and citations.

- **Repair**  
  On SQL error or invalid shape:
  - Analyzes the SQLite error (unknown column/table, bad function, syntax, multi‑statement)
  - Sends a targeted error_feedback back into SQL Generator
  - Retries up to 2 times; retry count down‑weights confidence.

**Routing:**  
- sql → SQL Generator → Executor → (Repair if needed) → Synthesizer  
- rag → Planner → Synthesizer  
- hybrid → Planner → SQL Generator → Executor → (Repair if needed) → Synthesizer

---

## Model & Constraints

- **LLM:** phi3.5:3.8b‑mini‑instruct‑q8_0 via Ollama, LiteLLM client, caching disabled.

---

## DSPy Optimization

**SQLGenerator**:
- Optimized with BootstrapFewShot
- 12 training examples (campaign queries, AOV, revenue, gross margin, repair‑aware cases)
- 3 held‑out test examples
- Metric: Pattern‑based check for use of BETWEEN, strftime, enough JOINs, aggregates, WHERE
- **Result:** Baseline: 66.7% (2/3). Trained: 66.7% (2/3). Improvement: +0.0%.

**Router Optimization Note:**  
Router was evaluated on 12 labeled examples and achieved **91% accuracy (11/12)** without additional improvement after training, so the base DSPy Chain-of-Thought module was retained.

---

## Resilience: Validation & Repair Loop

- **Static validation:**  
  Checks every SQL for allowed tables and columns before running. Invalid queries are regenerated with error_feedback.

- **Runtime repair:**  
  SQL errors are parsed for misspelled keywords, bad columns/tables, unsupported functions, syntax. Specific error_feedback is used to retry SQL up to 2 times. Repairs increase valid‑SQL rate even when DB data is sparse.

---

## Evaluation & Outputs

Supports **10 questions** for demonstration:
- 6 original assignment (1997 campaigns)
- 4 extra debug questions (2016 dates)

Each output (`outputs_hybrid.jsonl`) has:
- `id`
- `final_answer` (type matches `format_hint`)
- `sql` (last query or '' for pure RAG)
- `confidence`
- `explanation`
- `citations`

---

## Data Limitation (1997 vs 2016)

1997 questions follow the assignment and are used in the main eval.  
Sparse data leads to 0 rows / NULL aggregates in many 1997 campaign queries—these are mapped to 0.0 or None.  
Extra 2016 questions show the same SQL templates return real results when the DB contains matching rows.

---
