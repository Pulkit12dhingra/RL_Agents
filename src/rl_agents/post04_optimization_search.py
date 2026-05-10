"""Post 4 helpers: PPO/GRPO intuition and search-time reasoning."""

from __future__ import annotations

import math
import random

import pandas as pd


def ppo_clipped_objective(old_prob: float, new_prob: float, advantage: float, eps: float = 0.2) -> float:
    ratio = new_prob / max(old_prob, 1e-9)
    clipped_ratio = min(max(ratio, 1 - eps), 1 + eps)
    return min(ratio * advantage, clipped_ratio * advantage)


def grpo_relative_advantages(rewards: list[float]) -> list[float]:
    baseline = sum(rewards) / max(len(rewards), 1)
    return [round(r - baseline, 3) for r in rewards]


def beam_search_to_target(target: int = 15, width: int = 3, depth: int = 4) -> pd.DataFrame:
    beams = [(0, "start")]
    ops = [("+1", 1), ("+3", 3), ("*2", 2)]

    for _ in range(depth):
        candidates: list[tuple[int, str]] = []
        for value, trace in beams:
            for name, op in ops:
                next_value = value + op if name != "*2" else value * op
                candidates.append((next_value, f"{trace} -> {name}={next_value}"))
        candidates.sort(key=lambda x: abs(target - x[0]))
        beams = candidates[:width]

    frame = pd.DataFrame(beams, columns=["value", "trace"])
    frame["distance_to_target"] = (frame["value"] - target).abs()
    return frame.sort_values("distance_to_target")


def ucb_score(value: float, visits: int, total_visits: int, c: float = 1.4) -> float:
    if visits == 0:
        return float("inf")
    return value + c * math.sqrt(math.log(total_visits) / visits)


def mcts_lite_selection(seed: int = 5) -> pd.DataFrame:
    rng = random.Random(seed)
    children = []
    total_visits = 50
    for name in ["path_a", "path_b", "path_c", "path_d"]:
        visits = rng.randint(1, 20)
        value = rng.uniform(0.1, 0.95)
        children.append((name, value, visits, ucb_score(value, visits, total_visits)))

    frame = pd.DataFrame(children, columns=["path", "value", "visits", "ucb"])
    return frame.sort_values("ucb", ascending=False)
