"""
Post 4 — PPO, GRPO, and Search-Time Reasoning
===============================================
Real RL implementation:
  GRPOTrainer  — Group Relative Policy Optimisation on a 4-arm bandit.
                 Each step: sample k=4 candidate arms ("responses"),
                 compute relative advantages (rewards − mean reward),
                 update logits with PPO clipped objective per candidate.
  train_grpo   — 100 GRPO steps; runs in < 0.1 s on a MacBook Air.

Original formula helpers kept (ppo_clipped_objective, grpo_relative_advantages,
beam_search_to_target, mcts_lite_selection) — used by concept cells.
"""

from __future__ import annotations

import math
import random

import numpy as np
import pandas as pd


# ── Original concept helpers (kept for formula / search demo cells) ──────────

def ppo_clipped_objective(
    old_prob: float, new_prob: float, advantage: float, eps: float = 0.2,
) -> float:
    """
    PPO clipped surrogate objective (scalar form).
    L_CLIP = min( r·A,  clip(r, 1-ε, 1+ε)·A )   where r = π_new / π_old
    """
    ratio         = new_prob / max(old_prob, 1e-9)
    clipped_ratio = min(max(ratio, 1 - eps), 1 + eps)
    return min(ratio * advantage, clipped_ratio * advantage)


def grpo_relative_advantages(rewards: list[float]) -> list[float]:
    """
    GRPO: compute per-sample advantages as reward minus group mean.
    A_i = r_i − mean(r_1 … r_k)
    """
    baseline = sum(rewards) / max(len(rewards), 1)
    return [round(r - baseline, 3) for r in rewards]


def beam_search_to_target(
    target: int = 15, width: int = 3, depth: int = 4,
) -> pd.DataFrame:
    """Simulate beam search with operators {+1, +3, *2}, keeping top-width beams."""
    beams = [(0, "start")]
    ops   = [("+1", 1), ("+3", 3), ("*2", 2)]
    for _ in range(depth):
        candidates: list[tuple[int, str]] = []
        for value, trace in beams:
            for name, op in ops:
                nv = value + op if name != "*2" else value * op
                candidates.append((nv, f"{trace} -> {name}={nv}"))
        candidates.sort(key=lambda x: abs(target - x[0]))
        beams = candidates[:width]
    frame = pd.DataFrame(beams, columns=["value", "trace"])
    frame["distance_to_target"] = (frame["value"] - target).abs()
    return frame.sort_values("distance_to_target")


def ucb_score(
    value: float, visits: int, total_visits: int, c: float = 1.4,
) -> float:
    """UCB1: value + c·√(ln N / n)"""
    if visits == 0:
        return float("inf")
    return value + c * math.sqrt(math.log(total_visits) / visits)


def mcts_lite_selection(seed: int = 5) -> pd.DataFrame:
    """Simulate one round of MCTS UCB node selection across 4 child nodes."""
    rng          = random.Random(seed)
    total_visits = 50
    children     = []
    for name in ["path_a", "path_b", "path_c", "path_d"]:
        visits = rng.randint(1, 20)
        value  = rng.uniform(0.1, 0.95)
        children.append(
            (name, value, visits, ucb_score(value, visits, total_visits))
        )
    frame = pd.DataFrame(children, columns=["path", "value", "visits", "ucb"])
    return frame.sort_values("ucb", ascending=False)


# ── Real RL: GRPO training on a 4-arm bandit ─────────────────────────────────

class _ResponseBandit:
    """
    4-arm bandit used as a proxy for 'model responses' in GRPO.
      arm 0 = weak response    (true reward ≈ 0.20)
      arm 1 = mediocre         (true reward ≈ 0.50)
      arm 2 = good             (true reward ≈ 0.75)
      arm 3 = excellent        (true reward ≈ 0.92)
    """
    TRUE_REWARDS = np.array([0.20, 0.50, 0.75, 0.92])
    N_ARMS       = 4

    def __init__(self, noise: float = 0.04, seed: int = 5) -> None:
        self.noise = noise
        self.rng   = np.random.default_rng(seed)

    def pull(self, arm: int) -> float:
        r = self.TRUE_REWARDS[arm] + self.rng.normal(0.0, self.noise)
        return float(np.clip(r, 0.0, 1.0))


class GRPOTrainer:
    """
    Group Relative Policy Optimisation trainer.

    Each training step:
      1. Sample k candidate arms from the current policy  (one 'generation group').
      2. Pull the bandit for each candidate to get rewards r_1 … r_k.
      3. Compute relative advantages:  A_i = r_i − mean(r)  (group baseline).
      4. For each candidate, compute the PPO clipped gradient update:
           Δlogit_i += lr · L_CLIP(π_old, π_new, A_i)
      5. Update logits and record whether the PPO clip was active.

    This exactly mirrors the GRPO algorithm used to train DeepSeek-R1,
    but on a bandit instead of an LLM to keep training instantaneous.
    """
    K_GROUP = 4    # candidates sampled per step ("group size")
    EPS     = 0.2  # PPO clip ε

    def __init__(
        self,
        bandit: _ResponseBandit,
        lr: float = 0.15,
        seed: int = 42,
    ) -> None:
        self.bandit  = bandit
        self.lr      = lr
        self.logits  = np.zeros(bandit.N_ARMS)
        self.rng     = np.random.default_rng(seed)

    def _probs(self) -> np.ndarray:
        e = np.exp(self.logits - self.logits.max())
        return e / e.sum()

    def step(self) -> dict:
        """Run one GRPO training step, return stats."""
        old_probs = self._probs()

        # 1. Sample k candidate arms (with replacement)
        arms    = [int(self.rng.choice(self.bandit.N_ARMS, p=old_probs))
                   for _ in range(self.K_GROUP)]

        # 2. Observe rewards
        rewards = [self.bandit.pull(a) for a in arms]

        # 3. Relative advantages (GRPO baseline = group mean)
        advantages = grpo_relative_advantages(rewards)

        # 4+5. PPO-clipped logit update for each candidate
        # We compare new_probs (after previous candidates updated logits)
        # against old_probs (before this step).  When ratio drifts outside
        # [1-ε, 1+ε] the clip activates, limiting the gradient step.
        clip_count = 0
        for arm, adv in zip(arms, advantages):
            new_probs  = self._probs()
            ratio      = new_probs[arm] / max(old_probs[arm], 1e-9)
            clipped_ratio = np.clip(ratio, 1 - self.EPS, 1 + self.EPS)
            # PPO clip: take the minimum (pessimistic bound)
            unclipped   = ratio * adv
            clipped_obj = clipped_ratio * adv
            use_clipped = (adv > 0 and ratio > 1 + self.EPS) or \
                          (adv < 0 and ratio < 1 - self.EPS)
            clipped_adv = float(clipped_obj if use_clipped else unclipped)
            if use_clipped:
                clip_count += 1
            grad            = -new_probs.copy()
            grad[arm]      += 1.0
            self.logits    += self.lr * clipped_adv * grad

        return {
            "mean_reward":  round(float(np.mean(rewards)), 3),
            "best_arm_prob": round(float(self._probs()[-1]), 3),
            "clip_frac":    round(clip_count / self.K_GROUP, 2),
        }


def train_grpo(n_steps: int = 100, seed: int = 42) -> pd.DataFrame:
    """
    Run GRPO on the response-quality bandit for n_steps steps.
    n_steps=100 completes in < 0.1 s on a MacBook Air.
    Returns a DataFrame with per-step statistics for plotting.
    """
    bandit  = _ResponseBandit(seed=seed)
    trainer = GRPOTrainer(bandit=bandit, lr=0.15, seed=seed)
    history = []
    window  = []

    for step in range(1, n_steps + 1):
        stats = trainer.step()
        window.append(stats["mean_reward"])
        if len(window) > 10:
            window.pop(0)
        history.append({
            "step":          step,
            "mean_reward":   stats["mean_reward"],
            "best_arm_prob": stats["best_arm_prob"],
            "clip_frac":     stats["clip_frac"],
            "reward_ma10":   round(float(np.mean(window)), 3),
        })

    return pd.DataFrame(history)
