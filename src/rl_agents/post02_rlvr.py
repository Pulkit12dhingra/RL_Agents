"""Post 2 helpers: RLVR-style verifiable tasks."""

from __future__ import annotations

from dataclasses import dataclass
import sqlite3

import pandas as pd


@dataclass
class VerifierResult:
    task_name: str
    passed: bool
    reward: int
    details: str


def verify_math(expected: int, predicted: int) -> VerifierResult:
    passed = expected == predicted
    return VerifierResult("math", passed, int(passed), f"expected={expected}, predicted={predicted}")


def verify_code() -> VerifierResult:
    def is_even(n: int) -> bool:
        return n % 2 == 0

    tests = [is_even(2), not is_even(3), is_even(8)]
    passed = all(tests)
    return VerifierResult("code", passed, int(passed), f"tests={tests}")


def verify_sql() -> VerifierResult:
    conn = sqlite3.connect(":memory:")
    cur = conn.cursor()
    cur.execute("CREATE TABLE orders(customer TEXT, amount INTEGER)")
    cur.executemany(
        "INSERT INTO orders VALUES(?, ?)",
        [("alice", 120), ("bob", 40), ("alice", 80)],
    )
    cur.execute(
        "SELECT customer, SUM(amount) total FROM orders GROUP BY customer ORDER BY total DESC"
    )
    rows = cur.fetchall()
    conn.close()

    expected = [("alice", 200), ("bob", 40)]
    passed = rows == expected
    return VerifierResult("sql", passed, int(passed), f"rows={rows}")


def verify_tool(exit_code: int, stderr: str) -> VerifierResult:
    passed = exit_code == 0 and stderr.strip() == ""
    return VerifierResult(
        "tool_use",
        passed,
        int(passed),
        f"exit_code={exit_code}, stderr_empty={stderr.strip() == ''}",
    )


def run_verifier_batch() -> pd.DataFrame:
    results = [
        verify_math(expected=64, predicted=64),
        verify_code(),
        verify_sql(),
        verify_tool(exit_code=0, stderr=""),
    ]
    frame = pd.DataFrame(
        {
            "task": [r.task_name for r in results],
            "passed": [r.passed for r in results],
            "reward": [r.reward for r in results],
            "details": [r.details for r in results],
        }
    )
    frame["pass_rate"] = frame["passed"].expanding().mean().round(2)
    return frame
