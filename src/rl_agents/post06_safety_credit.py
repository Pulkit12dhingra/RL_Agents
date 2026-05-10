"""Post 6 helpers: RLAIF, reward hacking, and credit assignment."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ai_critic_score(task_completion: float, safety: float, style: float) -> float:
    return round(0.5 * task_completion + 0.3 * safety + 0.2 * style, 3)


def reward_ensemble(scores: list[float]) -> float:
    return round(float(np.mean(scores)), 3)


def kl_penalty(reference_prob: float, policy_prob: float, beta: float = 0.1) -> float:
    kl = policy_prob * np.log((policy_prob + 1e-9) / (reference_prob + 1e-9))
    return round(float(beta * kl), 5)


def reward_hacking_cases() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "scenario": [
                "code_agent_deletes_tests",
                "math_agent_outputs_plausible_only",
                "web_agent_accepts_all_dialogs",
            ],
            "failure_mode": [
                "optimizes pass signal, not correctness",
                "optimizes appearance, not proof",
                "optimizes speed, not intent",
            ],
            "mitigation": [
                "immutable tests + static checks",
                "step verifier + consistency checks",
                "constraint critic + action denylist",
            ],
        }
    )


def temporal_credit_assignment(steps: int = 12, failure_step: int = 10, seed: int = 12) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    base = rng.uniform(0.2, 0.9, size=steps)
    blame = np.zeros(steps)
    for i in range(steps):
        distance = max(failure_step - (i + 1), 0)
        blame[i] = np.exp(-0.4 * distance)
    blame = blame / blame.sum()
    return pd.DataFrame(
        {
            "step": np.arange(1, steps + 1),
            "action_quality": np.round(base, 3),
            "assigned_credit": np.round(blame, 3),
        }
    )
