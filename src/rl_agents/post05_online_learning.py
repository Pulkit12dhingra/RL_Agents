"""
Post 5 — Online Learning from Agent Trajectories (STaR-style loop)
====================================================================
Real RL implementation:
  ChainMDP / TabularPolicy  — same 5-step chain task from Post 3
                               (self-contained copy; no cross-module import).
  star_loop      — STaR (Self-Taught Reasoner) outer loop:
                   5 iterations × 60 episodes each.
                   Each iteration:
                     1. Collect episodes with current policy.
                     2. Filter: keep only successful trajectories (reward = 1).
                     3. Finetune: REINFORCE on the filtered set only.
                   Tracks success rate per iteration to show improvement.
  Runs in < 1 s on a MacBook Air (pure numpy, no GPU).

Original Trajectory helpers kept for the concept-demo cells.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd


# ── Original concept helpers (kept for trajectory / entropy demo cells) ──────

@dataclass
class Trajectory:
    """Single agent trajectory record (used in concept demo)."""
    task_id:  int
    strategy: str
    success:  bool
    reward:   float


def collect_trajectories(n: int = 40, seed: int = 9) -> list[Trajectory]:
    """Return synthetic trajectories (concept demo only — no actual learning)."""
    import random
    rng       = random.Random(seed)
    strategies = ["safe_plan", "aggressive_shortcut", "balanced_plan", "tool_first"]
    data      = []
    for task_id in range(1, n + 1):
        strategy = rng.choice(strategies)
        base     = {"safe_plan": 0.72, "balanced_plan": 0.68,
                    "tool_first": 0.63, "aggressive_shortcut": 0.55}[strategy]
        noise    = rng.uniform(-0.2, 0.2)
        reward   = min(max(base + noise, 0.0), 1.0)
        success  = reward >= 0.65
        data.append(Trajectory(task_id, strategy, success, round(reward, 3)))
    return data


def trajectories_to_frame(trajectories: list[Trajectory]) -> pd.DataFrame:
    return pd.DataFrame({
        "task_id":  [t.task_id  for t in trajectories],
        "strategy": [t.strategy for t in trajectories],
        "success":  [t.success  for t in trajectories],
        "reward":   [t.reward   for t in trajectories],
    })


def select_replay_buffer(df: pd.DataFrame, top_k: int = 15) -> pd.DataFrame:
    return df.sort_values("reward", ascending=False).head(top_k).reset_index(drop=True)


def strategy_entropy(df: pd.DataFrame) -> float:
    probs = df["strategy"].value_counts(normalize=True)
    return round(float(-(probs * probs.apply(lambda p: math.log(p + 1e-12))).sum()), 3)


def summarize_online_iteration(df: pd.DataFrame) -> dict[str, float]:
    return {
        "mean_reward":      round(float(df["reward"].mean()), 3),
        "success_rate":     round(float(df["success"].mean()), 3),
        "strategy_entropy": strategy_entropy(df),
    }


# ── Real RL: STaR-style online learning loop ─────────────────────────────────

class _ChainMDP:
    """
    5-step chain MDP (self-contained copy — avoids cross-module coupling).
    Correct action = 1 at every step.
    Episode reward = 1 if all 5 steps correct, else 0  (ORM).
    """
    N_STEPS     = 5
    CORRECT_ACT = 1

    def run_episode(self, policy: "_TabularPolicy") -> tuple[list[int], float]:
        actions   = [policy.sample(s) for s in range(self.N_STEPS)]
        n_correct = sum(a == self.CORRECT_ACT for a in actions)
        reward    = 1.0 if n_correct == self.N_STEPS else 0.0
        return actions, reward


class _TabularPolicy:
    """Independent softmax policy per state. Updated via REINFORCE."""
    def __init__(self, n_states: int, n_actions: int = 2,
                 lr: float = 0.12, seed: int = 0) -> None:
        self.logits = np.zeros((n_states, n_actions))
        self.lr     = lr
        self.rng    = np.random.default_rng(seed)

    def probs(self, state: int) -> np.ndarray:
        e = np.exp(self.logits[state] - self.logits[state].max())
        return e / e.sum()

    def sample(self, state: int) -> int:
        return int(self.rng.choice(self.logits.shape[1], p=self.probs(state)))

    def update(self, state: int, action: int,
               reward: float, baseline: float) -> None:
        advantage     = reward - baseline
        grad          = -self.probs(state)
        grad[action] += 1.0
        self.logits[state] += self.lr * advantage * grad


def star_loop(
    n_iterations: int = 5,
    episodes_per_iter: int = 60,
    seed: int = 0,
) -> pd.DataFrame:
    """
    STaR (Self-Taught Reasoner) outer loop on the ChainMDP.

    Each iteration:
      1. Collect `episodes_per_iter` episodes with the current policy.
      2. Filter: keep only the successful episodes (reward = 1).
      3. Finetune: run REINFORCE on the successful episodes only
         (mimics the "fine-tune on correct rationales" step in STaR).

    If no successes are found in the current iteration, the policy is left
    unchanged (the loop still records the low success rate and continues).

    n_iterations=5, episodes_per_iter=60  →  300 total episodes, < 0.5 s.
    Returns a DataFrame with per-iteration and per-episode statistics.
    """
    env      = _ChainMDP()
    policy   = _TabularPolicy(n_states=env.N_STEPS, lr=0.20, seed=seed)
    baseline = 0.03   # start near the random success rate (~3%)
    alpha_b  = 0.20   # baseline learning rate
    history  = []

    for iteration in range(1, n_iterations + 1):
        # ── 1. Collect ───────────────────────────────────────────────────────
        ep_records: list[tuple[list[int], float]] = []
        successes  = 0
        for _ in range(episodes_per_iter):
            actions, reward = env.run_episode(policy)
            ep_records.append((actions, reward))
            successes += int(reward == 1.0)

        success_rate = successes / episodes_per_iter

        # ── 2+3. Filter → Finetune on successful trajectories only ───────────
        # Baseline tracks the running mean success rate (not individual rewards)
        # so the REINFORCE advantage (1.0 - baseline) stays meaningful.
        for actions, reward in ep_records:
            if reward == 1.0:       # STaR: only learn from correct traces
                for s, a in enumerate(actions):
                    policy.update(s, a, reward, baseline)
        # Update baseline toward current iteration success rate
        baseline += alpha_b * (success_rate - baseline)

        # Probability of choosing correct action at step 0 (proxy for policy quality)
        p_correct = float(policy.probs(0)[_ChainMDP.CORRECT_ACT])

        history.append({
            "iteration":        iteration,
            "episodes":         episodes_per_iter,
            "successes":        successes,
            "success_rate":     round(success_rate, 3),
            "p_correct_step0":  round(p_correct, 3),
            "baseline":         round(baseline, 3),
        })

    return pd.DataFrame(history)
