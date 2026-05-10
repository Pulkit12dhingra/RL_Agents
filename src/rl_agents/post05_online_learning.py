"""Post 5 helpers: online trajectory learning loop."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random

import pandas as pd


@dataclass
class Trajectory:
    task_id: int
    strategy: str
    success: bool
    reward: float


def collect_trajectories(n: int = 40, seed: int = 9) -> list[Trajectory]:
    rng = random.Random(seed)
    strategies = ["safe_plan", "aggressive_shortcut", "balanced_plan", "tool_first"]
    data = []
    for task_id in range(1, n + 1):
        strategy = rng.choice(strategies)
        base = {"safe_plan": 0.72, "balanced_plan": 0.68, "tool_first": 0.63, "aggressive_shortcut": 0.55}[strategy]
        noise = rng.uniform(-0.2, 0.2)
        reward = min(max(base + noise, 0.0), 1.0)
        success = reward >= 0.65
        data.append(Trajectory(task_id, strategy, success, round(reward, 3)))
    return data


def trajectories_to_frame(trajectories: list[Trajectory]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "task_id": [t.task_id for t in trajectories],
            "strategy": [t.strategy for t in trajectories],
            "success": [t.success for t in trajectories],
            "reward": [t.reward for t in trajectories],
        }
    )


def select_replay_buffer(df: pd.DataFrame, top_k: int = 15) -> pd.DataFrame:
    return df.sort_values("reward", ascending=False).head(top_k).reset_index(drop=True)


def strategy_entropy(df: pd.DataFrame) -> float:
    probs = df["strategy"].value_counts(normalize=True)
    return round(float(-(probs * probs.apply(lambda p: math.log(p + 1e-12))).sum()), 3)


def summarize_online_iteration(df: pd.DataFrame) -> dict[str, float]:
    return {
        "mean_reward": round(float(df["reward"].mean()), 3),
        "success_rate": round(float(df["success"].mean()), 3),
        "strategy_entropy": strategy_entropy(df),
    }
