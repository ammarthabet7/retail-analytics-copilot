import os
from typing import TypedDict, Literal

import dspy
from langgraph.graph import StateGraph, END

from agent.dspy_signatures import Router, SQLGenerator
from agent.tools.sqlite_tool import SQLiteExecutor
from agent.planner import Planner
from agent.synthesizer import Synthesizer
from agent.rag.retrieval import BM25Retriever, MarkdownCorpus
lm = dspy.LM(
    model="ollama_chat/phi3.5:3.8b-mini-instruct-q8_0",
    api_base="http://127.0.0.1:11434",
    api_key=None,
    max_tokens=2000,
    temperature=0.0,
    cache=False,
)
dspy.configure(lm=lm)
dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)





MODEL_DIR = "models"
ROUTER_PATH = os.path.join(MODEL_DIR, "router_compiled.pkl")
SQL_GEN_PATH = os.path.join(MODEL_DIR, "sql_generator_compiled.pkl")


class AgentState(TypedDict):
    question: str
    format_hint: str
    query_type: str
    doc_chunks: list
    context_text: str
    sql_query: str
    sql_result: dict
    final_answer: dict
    error: str
    retry_count: int
    error_feedback: str


# Use baseline (untrained) modules
router = Router()
planner = Planner(docs_dir="docs")
sql_generator = SQLGenerator()
executor = SQLiteExecutor(db_path="data/northwind.sqlite")
synthesizer = Synthesizer()


def route_node(state: AgentState) -> AgentState:
    query_type = router(question=state["question"])
    state["query_type"] = query_type
    print(f"[Router] Query type: {query_type}")
    return state


def planner_node(state: AgentState) -> AgentState:
    constraints = planner.extract_constraints(state["question"])
    state["doc_chunks"] = constraints["doc_chunks"]
    state["context_text"] = constraints["context_text"]
    print(f"[Planner] Retrieved {len(constraints['doc_chunks'])} chunks")
    return state


def sql_generation_node(state: AgentState) -> AgentState:
    # WHITELIST: only core tables/views to prevent hallucinations
    ALLOWED_TABLES = ["orders", "order_items", "products", "customers", "categories"]
    
    # Build schema for ALLOWED_TABLES only
    schema_info = []
    schema_dict = {}  # for validation: table -> set(columns)
    
    for table in ALLOWED_TABLES:
        cols_result = executor.execute(f"PRAGMA table_info('{table}');")
        if cols_result["success"] and cols_result["rows"]:
            col_names = [row[1] for row in cols_result["rows"]]
            schema_info.append(f"- {table}: {', '.join(col_names)}")
            schema_dict[table] = set(col_names)
    
    schema_text = "\n".join(schema_info)
    
    print(f"[SQL Generator] Using whitelisted tables: {ALLOWED_TABLES}")

    rules = (
        "You are a strict SQLite query generator.\n"
        f"- Use ONLY these tables: {', '.join(ALLOWED_TABLES)}.\n"
        "- Use ONLY column names that appear in the schema below.\n"
        "- Use SQLite syntax only: use ORDER BY ... LIMIT N for top-N (do NOT use TOP).\n"
        "- For dates, use SQLite functions like strftime.\n"
        "- Do NOT invent new functions; stick to standard SQLite built-ins.\n"
        "- If error_feedback is not empty, it explains a previous error. Fix that exact problem "
        "while keeping the rest of the query logically similar.\n"
        "- Return ONLY the raw SQL query (no comments, markdown, or backticks).\n"
    )

    full_context = f"""{rules}

DATABASE SCHEMA (whitelisted tables only):
{schema_text}

DOCUMENT CONTEXT (campaign dates, KPI definitions):
{state.get('context_text', 'None')}
"""

    error_feedback = state.get("error_feedback", "")

    sql = sql_generator(
        question=state["question"],
        schema=full_context,
        error_feedback=error_feedback,
    )

    # Clean markdown fences
    sql = sql.strip()
    if sql.startswith("```"):
        sql = sql.split("\n", 1) if "\n" in sql else sql[3:][1]
    if sql.endswith("```"):
        sql = sql.rsplit("\n", 1)[0] if "\n" in sql else sql[:-3]
    sql = sql.replace("``````", "").strip()

    # Remove inline comments
    lines = [line.split("--")[0].strip() for line in sql.split("\n")]
    sql = " ".join(line for line in lines if line)

    # VALIDATION: check for unknown tables/columns
    validation_feedback = validate_sql_identifiers(sql, schema_dict, ALLOWED_TABLES)
    if validation_feedback:
        print(f"[SQL Generator] Validation failed: {validation_feedback[:80]}...")
        # Regenerate once with feedback
        sql = sql_generator(
            question=state["question"],
            schema=full_context,
            error_feedback=validation_feedback,
        )
        # Clean again
        sql = sql.strip()
        if sql.startswith("```"):
            sql = sql.split("\n", 1) if "\n" in sql else sql[3:][1]
        if sql.endswith("```"):
            sql = sql.rsplit("\n", 1)[0] if "\n" in sql else sql[:-3]
        sql = sql.replace("``````", "").strip()
        lines = [line.split("--")[0].strip() for line in sql.split("\n")]
        sql = " ".join(line for line in lines if line)

    state["sql_query"] = sql
    state["error_feedback"] = ""

    print(f"[SQL Generator] Generated SQL: {sql[:100]}...")
    return state


def validate_sql_identifiers(sql: str, schema_dict: dict, allowed_tables: list) -> str:
    """
    Check for unknown table/column references in generated SQL.
    Returns error_feedback string if issues found, else empty string.
    """
    import re
    
    feedback_parts = []
    sql_upper = sql.upper()
    
    # Extract table references from FROM/JOIN clauses
    # Pattern: FROM <table> [alias] or JOIN <table> [alias]
    table_pattern = re.compile(
        r'(?:FROM|JOIN)\s+([A-Za-z_][A-Za-z0-9_]*)',
        re.IGNORECASE
    )
    referenced_tables = table_pattern.findall(sql)
    
    for tbl in referenced_tables:
        tbl_lower = tbl.lower()
        if tbl_lower not in allowed_tables:
            feedback_parts.append(
                f"TABLE ERROR: Table '{tbl}' is not allowed. "
                f"Use only: {', '.join(allowed_tables)}."
            )
    
    # Extract column references: alias.column or table.column
    col_pattern = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)\.([A-Za-z_][A-Za-z0-9_]*)')
    col_refs = col_pattern.findall(sql)
    
    # Build alias->table map from FROM/JOIN
    alias_map = {}
    alias_pattern = re.compile(
        r'(?:FROM|JOIN)\s+([A-Za-z_][A-Za-z0-9_]*)\s+(?:AS\s+)?([A-Za-z_][A-Za-z0-9_]*)',
        re.IGNORECASE
    )
    for table_name, alias_name in alias_pattern.findall(sql):
        table_lower = table_name.lower()
        if table_lower in allowed_tables:
            alias_map[alias_name.lower()] = table_lower
    
    # Check columns
    for alias_or_table, col in col_refs:
        key = alias_or_table.lower()
        table = alias_map.get(key, key) 
        
        if table in schema_dict:
            if col not in schema_dict[table]:
                valid_cols = ', '.join(sorted(schema_dict[table]))
                feedback_parts.append(
                    f"COLUMN ERROR: Column '{alias_or_table}.{col}' does not exist. "
                    f"Valid columns in '{table}': {valid_cols}."
                )
    
    return "\n".join(feedback_parts)


def executor_node(state: AgentState) -> AgentState:
    result = executor.execute(state["sql_query"])

    print(f"[DEBUG Executor] Columns: {result['columns']}")
    print(f"[DEBUG Executor] Rows: {result['rows']}")
    print(f"[DEBUG Executor] Success: {result['success']}")

    sql_query = state["sql_query"].upper()
    used_tables = []

    table_aliases = {
        "ORDERS": "Orders",
        "ORDER_ITEMS": "Order Details",
        "PRODUCTS": "Products",
        "CUSTOMERS": "Customers",
        "CATEGORIES": "Categories",
    }

    for raw, canonical in table_aliases.items():
        if raw in sql_query and canonical not in used_tables:
            used_tables.append(canonical)

    state["sql_result"] = {
        "success": result["success"],
        "columns": result["columns"],
        "rows": result["rows"],
        "error": result["error"],
        "query": state["sql_query"],
        "tables": used_tables,
    }

    if result["success"]:
        print(f"[Executor] Success: {len(result['rows'])} rows returned")
        print(f"[Executor] Tables cited: {used_tables}")
    else:
        print(f"[Executor] Error: {result['error']}")
        state["error"] = result["error"]

    return state


def synthesizer_node(state: AgentState) -> AgentState:
    output = synthesizer.synthesize(
        question=state["question"],
        query_type=state["query_type"],
        sql_result=state.get("sql_result"),
        rag_chunks=state.get("doc_chunks"),
        format_hint=state.get("format_hint", ""),
        retry_count=state.get("retry_count", 0),
    )

    state["final_answer"] = output
    print(f"[Synthesizer] Final answer: {output['final_answer']}")
    return state


def repair_node(state: AgentState) -> AgentState:
    state["retry_count"] = state.get("retry_count", 0) + 1
    error_msg = state.get("error", "Unknown error")

    print(f"[Repair] Retry attempt {state['retry_count']}")
    print(f"[Repair] Error was: {error_msg}")

    if state["retry_count"] >= 2:
        print("[Repair] Max retries reached")
        state["final_answer"] = {
            "final_answer": None,
            "sql": state.get("sql_query", ""),
            "confidence": 0.0,
            "explanation": f"Failed after 2 retries: {error_msg}",
            "citations": [],
        }
    else:
        feedback = analyze_sql_error(error_msg, state.get("sql_query", ""))
        state["error_feedback"] = feedback
        state["sql_query"] = ""

    return state


def analyze_sql_error(error_msg, generated_sql):
    error_lower = error_msg.lower()

    if "near" in error_lower and "syntax error" in error_lower:
        import re

        match = re.search(r'near ["\']?([^"\':\n]+)["\']?', error_msg, re.IGNORECASE)
        if match:
            wrong_word = match.group(1).strip()
            common_keywords = {
                "between": ["betwe", "betwee", "betwewen", "betwews", "betwedir"],
                "select": ["selct", "slect"],
                "where": ["whre", "were"],
                "group": ["grup", "gropu"],
                "order": ["oder", "ordr"],
                "having": ["havng", "havign"],
                "distinct": ["distict", "distnct"],
            }
            for correct, misspellings in common_keywords.items():
                if any(ms in wrong_word.lower() for ms in misspellings):
                    return (
                        f"SYNTAX ERROR near '{wrong_word}': This appears to be a misspelled SQL keyword.\n"
                        f"You likely meant: {correct.upper()}\n"
                        "Correct the spelling and regenerate the full query.\n"
                        f"Example: WHERE column {correct.upper()} 'value1' AND 'value2'"
                    )
            return (
                f"SYNTAX ERROR near '{wrong_word}':\n"
                "SQLite cannot parse this part of your query. Common causes:\n"
                f"- Misspelled SQL keyword (check: {wrong_word})\n"
                "- Missing or extra parenthesis/comma\n"
                "- Incorrect operator or function name\n"
                "Review the query structure and regenerate WITHOUT the error."
            )

    elif "no such column" in error_lower:
        import re

        match = re.search(r"no such column:?\s*(\S+)", error_msg, re.IGNORECASE)
        if match:
            wrong_col = match.group(1)
            return (
                f"COLUMN ERROR: Column '{wrong_col}' does not exist.\n"
                "Possible causes:\n"
                "- You forgot to JOIN the table containing this column\n"
                "- The column name is misspelled\n"
                "- You used a table alias incorrectly\n"
                "Check the provided schema and ensure all columns are prefixed with correct table aliases."
            )

    elif "no such table" in error_lower:
        import re
        
        match = re.search(r"no such table:?\s*(\S+)", error_msg, re.IGNORECASE)
        if match:
            wrong_table = match.group(1)
            return (
                f"TABLE ERROR: Table '{wrong_table}' does not exist.\n"
                "Use only these tables: orders, order_items, products, customers, categories.\n"
                "Regenerate the query using only allowed table names."
            )

    elif "no such function" in error_lower:
        import re

        match = re.search(r"no such function:?\s*(\S+)", error_msg, re.IGNORECASE)
        if match:
            wrong_func = match.group(1).upper()
            sqlite_alternatives = {
                "YEAR": "strftime('%Y', date_column)",
                "MONTH": "strftime('%m', date_column)",
                "DAY": "strftime('%d', date_column)",
                "CONCAT": "column1 || column2",
                "LCASE": "LOWER(column)",
                "UCASE": "UPPER(column)",
            }
            suggestion = sqlite_alternatives.get(wrong_func, "Check SQLite function reference")
            return (
                f"FUNCTION ERROR: Function '{wrong_func}()' does not exist in SQLite.\n"
                f"SQLite alternative: {suggestion}\n"
                "Regenerate the query using SQLite-compatible functions only."
            )

    elif "one statement at a time" in error_lower:
        return (
            "MULTIPLE STATEMENTS ERROR: You generated multiple SQL statements (separated by semicolons).\n"
            "Return ONLY ONE query. Remove all semicolons except optionally at the very end.\n"
            "Do NOT include setup statements, comments, or multiple queries."
        )

    return (
        f"SQL ERROR: {error_msg}\n"
        "Review your query for:\n"
        "- Use only allowed tables: orders, order_items, products, customers, categories\n"
        "- Misspelled SQL keywords (SELECT, WHERE, JOIN, BETWEEN, etc.)\n"
        "- Missing or incorrect table/column names\n"
        "- Syntax errors (missing commas, parentheses, quotes)\n"
        "- SQLite-incompatible functions (use strftime() for dates)\n"
        "Regenerate the corrected query."
    )


def should_retrieve(state: AgentState) -> Literal["planner", "sql_generation"]:
    if state["query_type"] in ["rag", "hybrid"]:
        return "planner"
    return "sql_generation"


def after_planner(state: AgentState) -> Literal["sql_generation", "synthesizer"]:
    if state["query_type"] == "rag":
        return "synthesizer"
    return "sql_generation"


def should_repair(state: AgentState) -> Literal["repair", "synthesizer"]:
    sql_result = state.get("sql_result", {})
    if not sql_result.get("success") and state.get("retry_count", 0) < 2:
        return "repair"
    return "synthesizer"


def build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("route", route_node)
    workflow.add_node("planner", planner_node)
    workflow.add_node("sql_generation", sql_generation_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("synthesizer", synthesizer_node)
    workflow.add_node("repair", repair_node)

    workflow.set_entry_point("route")
    workflow.add_conditional_edges("route", should_retrieve)
    workflow.add_conditional_edges("planner", after_planner)
    workflow.add_edge("sql_generation", "executor")
    workflow.add_conditional_edges("executor", should_repair)
    workflow.add_edge("repair", "sql_generation")
    workflow.add_edge("synthesizer", END)

    return workflow.compile()


def test_graph():
    graph = build_graph()
    test_questions = [
        {"question": "How many orders were placed in 2014?", "format_hint": "int"},
        {"question": "What's the return window for unopened Beverages?", "format_hint": "int"},
        {
            "question": "Total revenue from the 'Beverages' category during June 2014. Return a float rounded to 2 decimals.",
            "format_hint": "float",
        },
    ]
    for q in test_questions:
        print("\n" + "=" * 60)
        print(f"Question: {q['question']}")
        print("=" * 60)
        result = graph.invoke(q)
        print(f"\nFinal Result: {result['final_answer']}")


if __name__ == "__main__":
    test_graph()
