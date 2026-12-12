"""Aggregate model-reported usage across CLI sessions for one research thread."""
import math
import os
import sqlite3

from src.utils.config import OPENAI_MODEL


def estimate_cost(tokens, model):
    """Return estimated USD for text tokens, or None for unknown pricing."""
    defaults = ("2.50", "1.25", "10") if model == "gpt-4o" else ("", "", "")
    try:
        standard = float(os.getenv("INPUT_USD_PER_MILLION", defaults[0]))
        cached = float(os.getenv("CACHED_INPUT_USD_PER_MILLION", defaults[1] or str(standard)))
        output = float(os.getenv("OUTPUT_USD_PER_MILLION", defaults[2]))
    except ValueError:
        return None
    if not all(math.isfinite(rate) and rate >= 0 for rate in (standard, cached, output)):
        return None
    hits = tokens.get("input_token_details", {}).get("cache_read", 0)
    return ((tokens["input_tokens"] - hits) * standard + hits * cached
            + tokens["output_tokens"] * output) / 1_000_000


def record_usage(db: sqlite3.Connection, thread: str, usage: dict):
    with db:
        db.execute("""CREATE TABLE IF NOT EXISTS model_usage (
            thread TEXT, model TEXT, inputs INTEGER, outputs INTEGER, usd REAL
        )""")
        for model, tokens in usage.items():
            db.execute("INSERT INTO model_usage VALUES (?, ?, ?, ?, ?)", (
                thread, model, tokens["input_tokens"], tokens["output_tokens"],
                estimate_cost(tokens, OPENAI_MODEL),
            ))
        inputs, outputs, total, missing = db.execute("""
            SELECT SUM(inputs), SUM(outputs), SUM(usd), COUNT(*) - COUNT(usd)
            FROM model_usage WHERE thread = ?
        """, (thread,)).fetchone()
    if inputs is None:
        return None
    cost = "unavailable" if missing else f"${total:.6f}"
    return f"Thread usage: {inputs:,} input + {outputs:,} output tokens | Estimated model cost: {cost}"
