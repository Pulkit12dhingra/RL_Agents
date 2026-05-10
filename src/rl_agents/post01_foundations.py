"""Post 1 helpers for RLHF and RLVR foundations demos."""

from __future__ import annotations

from dataclasses import dataclass
import random

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


@dataclass
class PreferenceSample:
    prompt: str
    response_a: str
    response_b: str
    quality_a: float
    quality_b: float


def build_preference_dataset(n_samples: int = 40, seed: int = 7) -> pd.DataFrame:
    """Create a small synthetic human-preference dataset for RLHF-style demos."""
    rng = random.Random(seed)
    rows: list[dict[str, object]] = []

    for idx in range(n_samples):
        qa = rng.uniform(0.0, 1.0)
        qb = rng.uniform(0.0, 1.0)
        rows.append(
            {
                "prompt": f"Task {idx + 1}: explain a concept clearly",
                "len_a": rng.randint(30, 220),
                "len_b": rng.randint(30, 220),
                "quality_a": qa,
                "quality_b": qb,
                "preferred": int(qa >= qb),
            }
        )

    return pd.DataFrame(rows)


def train_tiny_reward_model(df: pd.DataFrame) -> tuple[LogisticRegression, float]:
    """Fit a tiny reward model that predicts whether A is preferred over B."""
    features = pd.DataFrame(
        {
            "len_diff": df["len_a"] - df["len_b"],
            "quality_diff": df["quality_a"] - df["quality_b"],
        }
    )
    target = df["preferred"]
    model = LogisticRegression(max_iter=300)
    model.fit(features, target)
    accuracy = float(model.score(features, target))
    return model, accuracy


def verify_math_answer(predicted: int, expected: int) -> int:
    return int(predicted == expected)


def verify_code_tests(test_results: list[bool]) -> int:
    return int(all(test_results))


def verify_sql_output(predicted_rows: list[tuple], expected_rows: list[tuple]) -> int:
    return int(predicted_rows == expected_rows)


def verify_tool_run(exit_code: int, had_runtime_error: bool) -> int:
    return int(exit_code == 0 and not had_runtime_error)


def simulate_signal_density(steps: int = 12) -> dict[str, np.ndarray]:
    """Compare sparse outcome rewards and denser process rewards."""
    rng = np.random.default_rng(13)
    process_signal = rng.uniform(0.2, 1.0, size=steps)
    outcome_signal = np.zeros(steps)
    outcome_signal[-1] = 1.0
    return {
        "process": process_signal,
        "outcome": outcome_signal,
    }
