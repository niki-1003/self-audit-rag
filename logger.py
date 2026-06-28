import sqlite3
import json
from datetime import datetime

DB_PATH = "audit_log.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS query_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            question TEXT,
            answer TEXT,
            chunks_json TEXT,
            audit_score INTEGER,
            audit_reason TEXT,
            weakest_chunk TEXT,
            used_chunks INTEGER
        )
    """)
    conn.commit()
    conn.close()

def log_query(question, answer, retrieved_chunks, audit_result):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO query_log
        (timestamp, question, answer, chunks_json, audit_score, audit_reason, weakest_chunk, used_chunks)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(),
        question,
        answer,
        json.dumps(retrieved_chunks),
        audit_result.get("score"),
        audit_result.get("reason"),
        audit_result.get("weakest_chunk"),
        audit_result.get("used_chunks")
    ))
    conn.commit()
    conn.close()

def get_stats():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("""
        SELECT
            COUNT(*) as total_queries,
            ROUND(AVG(audit_score), 2) as avg_score,
            COUNT(CASE WHEN audit_score <= 3 THEN 1 END) as flagged_count
        FROM query_log
    """).fetchone()
    conn.close()
    return {"total": rows[0], "avg_score": rows[1], "flagged": rows[2]}