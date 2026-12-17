import os
import re
import sqlite3
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree

load_dotenv()
root_dir = Path(__file__).resolve().parents[2]
DB_PATH = root_dir / "veridian_legal_dataset" / "veridian_legal.db"
groq_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
LLM_MODEL = os.getenv("GROQ_MODEL")

CONTRACTS_SCHEMA = """
View: v_contracts
Columns:
- contract_id (TEXT)
- counterparty (TEXT)
- contract_type (TEXT)
- business_unit (TEXT: 'Pharma', 'Corporate', 'Infrastructure', 'Manufacturing')
- contract_value_inr_lakh (REAL -- monetary value in INR lakh; 1 crore = 100 lakh)
- status (TEXT: 'Active', 'Expired', 'Under Review', 'Terminated')
- start_date (TEXT: YYYY-MM-DD)
- expiry_date (TEXT: YYYY-MM-DD)
- risk_tier (TEXT: 'High', 'Medium', 'Low')
- governing_law (TEXT)
- owner (TEXT)
- auto_renew (INTEGER: 0 or 1)
- matter_id (TEXT)
"""

LITIGATION_SCHEMA = """
View: v_litigation
Columns:
- case_id (TEXT)
- forum (TEXT: e.g. 'Bombay High Court', 'Delhi High Court', 'Commercial Court Pune', 'Arbitration (Mumbai)', 'NCLT Mumbai')
- case_type (TEXT)
- counterparty (TEXT)
- our_role (TEXT: e.g. 'Defendant/Respondent', 'Plaintiff/Claimant')
- claim_amount_inr_lakh (REAL -- monetary claim in INR lakh; 1 crore = 100 lakh)
- status (TEXT: 'Open', 'Settled', 'Closed', 'Judgment Reserved', 'Stayed')
- filing_date (TEXT: YYYY-MM-DD)
- next_hearing_date (TEXT: YYYY-MM-DD or NULL)
- outside_counsel (TEXT)
- exposure_category (TEXT: 'Low', 'Medium', 'High')
- matter_id (TEXT)
"""

def _build_scoped_connection(allowed_matters: list[str], role: str) -> sqlite3.Connection:
    """Opens SQLite connection and creates matter-scoped TEMP VIEWs."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    if "*" in allowed_matters:
        cursor.execute("CREATE TEMP VIEW v_contracts AS SELECT * FROM contracts_register;")
        if role == "general_counsel":
            cursor.execute("CREATE TEMP VIEW v_litigation AS SELECT * FROM litigation_cases;")
    else:
        # Sanitize matter IDs strictly (only allow alphanumeric + hyphen)
        safe_matters = [m for m in allowed_matters if re.fullmatch(r"MTR-\d+", m)]
        visible_ids = ["NONE"] + safe_matters
        placeholders = ", ".join(f"'{m}'" for m in visible_ids)

        cursor.execute(
            f"CREATE TEMP VIEW v_contracts AS SELECT * FROM contracts_register WHERE matter_id IN ({placeholders});"
        )
        if role == "general_counsel":
            cursor.execute(
                f"CREATE TEMP VIEW v_litigation AS SELECT * FROM litigation_cases WHERE matter_id IN ({placeholders});"
            )

    return conn

@traceable(name="validate_scoped_sql", run_type="tool")
def _clean_and_validate_sql(raw_output:str, role:str) -> str:
    """Extracts SQL from LLM output and enforces strict read-only single-SELECT rules."""
    # Remove markdown fences if present
    cleaned = re.sub(r"```(?:sql)?", "", raw_output, flags=re.IGNORECASE).strip()
    cleaned = cleaned.rstrip(";").strip()

    # Extract starting from first SELECT if LLM included preamble text
    match = re.search(r"\bSELECT\b.*", cleaned, flags=re.IGNORECASE | re.DOTALL)
    if not match:
        raise ValueError("Generated output does not contain a valid SELECT statement.")
    sql = match.group(0).strip()

    # Block multiple statements
    if ";" in sql:
        raise ValueError("Multiple SQL statements are not allowed.")

    # Block mutating / schema / raw-table access
    forbidden_patterns = [
        r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM)\b",
        r"\bcontracts_register\b",
        r"\blitigation_cases\b",
    ]
    if role != "general_counsel":
        forbidden_patterns.append(r"\bv_litigation\b")

    for pattern in forbidden_patterns:
        if re.search(pattern, sql, flags=re.IGNORECASE):
            raise ValueError(f"Blocked forbidden SQL construct matching: {pattern}")

    return sql

@traceable(name="generate_sql_query", run_type="llm")
def _generate_sql(question: str, schema_text: str) -> str:
    sql_prompt = f"""You are a SQLite expert for Veridian Legal Hub.
Write a single SQLite SELECT query to answer the user's question using ONLY the views below.
Do NOT reference raw tables. Do NOT include explanations or markdown—return ONLY the SQL query.
Note: Monetary values are in INR lakh (1 crore = 100 lakh). Today's date for relative date queries is DATE('now').

Available Views:
{schema_text}

Question: {question}
SQL:"""

    sql_resp = groq_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": sql_prompt}],
        temperature=0.0,
    )
    return sql_resp.choices[0].message.content or ""


@traceable(name="synthesize_sql_answer", run_type="llm")
def _synthesize_sql_answer(question: str, sql_query: str, rows: list, columns: list[str]) -> str:
    formatted_rows = [dict(zip(columns, row)) for row in rows[:50]]
    answer_prompt = f"""You are CounselBot, an internal legal assistant at Veridian Legal Hub.
Answer the user's question clearly and concisely based strictly on the SQL query results below.
Monetary values are in ₹ lakh (you may also note the equivalent in ₹ crore where helpful, where 100 lakh = 1 crore).
Do not mention SQL views, internal table names, or hidden matters.

Question: {question}
SQL Executed: {sql_query}
Query Results ({len(rows)} rows): {formatted_rows}

Answer:"""

    final_resp = groq_client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": answer_prompt}],
        temperature=0.1,
    )
    return (final_resp.choices[0].message.content or "").strip()


@traceable(name="sql_rag_chain", run_type="chain")
def sql_rag_chain(
    question: str,
    allowed_matters: list[str],
    role: str = "general_counsel",
) -> str:
    run_tree = get_current_run_tree()
    if run_tree:
        run_tree.metadata.update({
            "role": role,
            "allowed_matters": allowed_matters,
        })

    if role not in ("general_counsel", "corporate_counsel"):
        raise PermissionError(f"SQL RAG is not permitted for role '{role}'.")

    schema_text = CONTRACTS_SCHEMA
    if role == "general_counsel":
        schema_text += "\n" + LITIGATION_SCHEMA

    raw_sql = _generate_sql(question, schema_text)
    sql_query = _clean_and_validate_sql(raw_sql, role)

    conn = _build_scoped_connection(allowed_matters, role)
    try:
        cursor = conn.cursor()
        cursor.execute(sql_query)
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        rows = cursor.fetchall()
    finally:
        conn.close()

    if run_tree:
        run_tree.metadata.update({
            "generated_sql": sql_query,
            "rows_returned": len(rows),
        })

    return _synthesize_sql_answer(question, sql_query, rows, columns)