"""Database connection + loading logic ONLY (separated per the modularity requirement).
SQLite is used so the project runs anywhere; the SQL is portable to PostgreSQL."""
import sqlite3
from pathlib import Path
import pandas as pd

SQL_FILE = Path(__file__).resolve().parents[1] / "database" / "setup_and_queries.sql"


def get_connection(db_path: str = ":memory:") -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _split_sections(sql_text: str):
    """Return (setup_sql, {query_name: sql}) using '-- name: xxx' markers."""
    head, *parts = sql_text.split("-- name:")
    queries = {}
    for p in parts:
        name, _, body = p.partition("\n")
        queries[name.strip()] = body.strip()
    return head, queries


def create_schema(conn: sqlite3.Connection) -> None:
    setup, _ = _split_sections(SQL_FILE.read_text(encoding="utf-8"))
    conn.executescript(setup)


def load_data(conn: sqlite3.Connection, clean: pd.DataFrame) -> None:
    from data_prep import QUIZ_COLS, SCORE_COLS
    cities = sorted(clean["cohort_city"].unique())
    conn.executemany("INSERT INTO cohorts(cohort_id, governorate) VALUES (?,?)",
                     list(enumerate(cities, 1)))
    cid = {c: i for i, c in enumerate(cities, 1)}
    conn.executemany("INSERT INTO learners(learner_id, cohort_id, dropped_out) VALUES (?,?,?)",
                     [(r.learner_id, cid[r.cohort_city], int(r.dropped_out)) for r in clean.itertuples()])
    modules = [(i, i, f"Week {i} Quiz", "quiz") for i in range(1, 6)] + [(6, 6, "Capstone Project", "project")]
    conn.executemany("INSERT INTO course_modules(module_id, week_no, module_name, module_type) VALUES (?,?,?,?)", modules)
    rows = []
    for r in clean.itertuples():
        for mid, col in enumerate(SCORE_COLS, 1):
            rows.append((r.learner_id, mid, float(getattr(r, col)), int(getattr(r, f"{col}_missing"))))
    conn.executemany("INSERT INTO grades(learner_id, module_id, score, is_imputed) VALUES (?,?,?,?)", rows)
    conn.executemany("INSERT INTO forum_feedback(learner_id, feedback_text) VALUES (?,?)",
                     [(r.learner_id, r.forum_feedback_text) for r in clean.itertuples() if r.forum_feedback_text])
    conn.commit()


def load_predictions(conn: sqlite3.Connection, profiles: pd.DataFrame) -> None:
    conn.executemany(
        "INSERT INTO risk_predictions(learner_id, risk_probability, risk_flag, seq_risk_probability, seq_flag, subtle_disengagement, silent_risk, top_drivers, sentiment, recommended_action) VALUES (?,?,?,?,?,?,?,?,?,?)",
        [(r.learner_id, float(r.risk_probability), int(r.risk_flag), None if pd.isna(r.seq_risk_probability) else float(r.seq_risk_probability),
          int(r.seq_flag), int(r.subtle_disengagement), int(r.silent_risk), r.top_drivers,
          None if pd.isna(r.sentiment) else float(r.sentiment), r.recommended_action) for r in profiles.itertuples()])
    conn.commit()


def run_query(conn: sqlite3.Connection, name: str) -> pd.DataFrame:
    _, queries = _split_sections(SQL_FILE.read_text(encoding="utf-8"))
    return pd.read_sql_query(queries[name], conn)


def list_queries():
    return list(_split_sections(SQL_FILE.read_text(encoding="utf-8"))[1])
