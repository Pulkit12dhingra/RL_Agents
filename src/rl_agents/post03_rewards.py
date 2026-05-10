"""Post 3 helpers: outcome vs process rewards."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_episode(steps: int = 20, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    quality = rng.uniform(0.2, 1.0, size=steps)
    frame = pd.DataFrame({"step": np.arange(1, steps + 1), "quality": quality})
    frame["process_reward"] = frame["quality"].round(3)
    frame["outcome_reward"] = 0.0
    frame.loc[steps - 1, "outcome_reward"] = 1.0
    return frame


def discounted_return(rewards: np.ndarray, gamma: float = 0.95) -> np.ndarray:
    returns = np.zeros_like(rewards, dtype=float)
    running = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        running = rewards[i] + gamma * running
        returns[i] = running
    return returns


def compare_credit_density(frame: pd.DataFrame) -> dict[str, float]:
    process_non_zero = float((frame["process_reward"] > 0).mean())
    outcome_non_zero = float((frame["outcome_reward"] > 0).mean())
    return {
        "process_signal_density": round(process_non_zero, 2),
        "outcome_signal_density": round(outcome_non_zero, 2),
        "density_ratio": round(process_non_zero / max(outcome_non_zero, 1e-9), 1),
    }
