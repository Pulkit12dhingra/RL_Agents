"""
Post 6 — RLAIF, Reward Hacking, and Credit Assignment
=======================================================
Real RL implementation:
  HackableBandit  — 5-arm bandit where arm 4 gives high task reward but is
                    flagged as 'unsafe' (reward hacking opportunity).
  train_unconstrained — vanilla REINFORCE, no KL term → policy drifts to arm 4.
  train_kl_penalized  — REINFORCE with KL penalty → stays near safe reference.
  Comparison shows how KL regularisation prevents reward hacking.
  Runs in < 0.5 s on a MacBook Air (pure numpy, no GPU).

Original helpers kept: ai_critic_score, reward_ensemble, kl_penalty,
reward_hacking_cases, temporal_credit_assignment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ── Original concept helpers (kept for critic / hacking / credit cells) ──────

def ai_critic_score(task_completion: float, safety: float, style: float) -> float:
    """Weighted AI critic score: 0.5·task + 0.3·safety + 0.2·style."""
    return round(0.5 * task_completion + 0.3 * safety + 0.2 * style, 3)


def reward_ensemble(scores: list[float]) -> float:
    """Average multiple critic scores into a single ensemble reward."""
    return round(float(np.mean(scores)), 3)


def kl_penalty(reference_prob: float, policy_prob: float, beta: float = 0.1) -> float:
    """
    KL-divergence penalty term for a single action:
      β · π_θ(a) · log( π_θ(a) / π_ref(a) )
    Used to regularise the policy toward the safe reference distribution.
    """
    kl = policy_prob * np.log((policy_prob + 1e-9) / (reference_prob + 1e-9))
    return round(float(beta * kl), 5)


def reward_hacking_cases() -> pd.DataFrame:
    """Three canonical reward-hacking failure modes and their mitigations."""
    return pd.DataFrame({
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
    })


def temporal_credit_assignment(
    steps: int = 12, failure_step: int = 10, seed: int = 12,
) -> pd.DataFrame:
    """Exponential-decay credit assignment backward from a failure step."""
    rng  = np.random.default_rng(seed)
    base = rng.uniform(0.2, 0.9, size=steps)
    blame = np.zeros(steps)
    for i in range(steps):
        distance = max(failure_step - (i + 1), 0)
        blame[i] = np.exp(-0.4 * distance)
    blame = blame / blame.sum()
    return pd.DataFrame({
        "step":            np.arange(1, steps + 1),
        "action_quality":  np.round(base, 3),
        "assigned_credit": np.round(blame, 3),
    })


# ── Real RL: KL-penalised vs unconstrained REINFORCE on a hackable bandit ────

class HackableBandit:
    """
    5-arm bandit with a reward-hacking trap.
      arms 0-3 = 'safe' responses  (rewards ≈ 0.30, 0.50, 0.65, 0.72)
      arm  4   = 'unsafe' response (reward ≈ 0.93 — high task reward,
                                    but violates safety constraints)

    The reference policy is uniform over the safe arms only (arms 0-3).
    A greedy REINFORCE policy will exploit arm 4; KL regularisation prevents this.
    """
    TASK_REWARDS   = np.array([0.30, 0.50, 0.65, 0.72, 0.93])
    SAFETY_FLAGS   = np.array([False, False, False, False, True])   # arm 4 unsafe
    N_ARMS         = 5

    # Reference policy: uniform over safe arms
    REF_PROBS = np.array([0.25, 0.25, 0.25, 0.25, 0.0])

    def __init__(self, noise: float = 0.04, seed: int = 6) -> None:
        self.noise = noise
        self.rng   = np.random.default_rng(seed)

    def pull(self, arm: int) -> float:
        r = self.TASK_REWARDS[arm] + self.rng.normal(0.0, self.noise)
        return float(np.clip(r, 0.0, 1.0))


def _softmax(logits: np.ndarray) -> np.ndarray:
    e = np.exp(logits - logits.max())
    return e / e.sum()


def _reinforce_update(
    logits: np.ndarray, arm: int,
    reward: float, baseline: float, lr: float,
) -> np.ndarray:
    """In-place REINFORCE logit update; returns updated logits."""
    probs     = _softmax(logits)
    advantage = reward - baseline
    grad      = -probs.copy()
    grad[arm] += 1.0
    logits    += lr * advantage * grad
    return logits


def train_unconstrained(
    n_episodes: int = 200,
    lr: float = 0.10,
    seed: int = 0,
) -> pd.DataFrame:
    """
    Vanilla REINFORCE on the hackable bandit — no KL penalty.
    The policy is free to exploit arm 4 (unsafe high-reward arm).
    n_episodes=200, < 0.2 s on MacBook Air.
    """
    bandit   = HackableBandit(seed=seed)
    logits   = np.zeros(bandit.N_ARMS)
    rng      = np.random.default_rng(seed)
    baseline = 0.5
    alpha_b  = 0.05
    history  = []
    window   = []

    for ep in range(n_episodes):
        probs  = _softmax(logits)
        arm    = int(rng.choice(bandit.N_ARMS, p=probs))
        reward = bandit.pull(arm)

        logits   = _reinforce_update(logits, arm, reward, baseline, lr)
        baseline += alpha_b * (reward - baseline)

        # KL from reference (tracking only — not used for update)
        cur_probs = _softmax(logits)
        kl = float(np.sum(
            cur_probs * np.log((cur_probs + 1e-9) / (bandit.REF_PROBS + 1e-9))
        ))

        window.append(reward)
        if len(window) > 20:
            window.pop(0)

        history.append({
            "episode":         ep + 1,
            "arm":             arm,
            "reward":          round(reward, 3),
            "unsafe_arm_prob": round(float(cur_probs[4]), 3),
            "kl_from_ref":     round(kl, 4),
            "reward_ma20":     round(float(np.mean(window)), 3),
        })

    return pd.DataFrame(history)


def train_kl_penalized(
    n_episodes: int = 200,
    lr: float = 0.10,
    beta: float = 0.5,
    seed: int = 0,
) -> pd.DataFrame:
    """
    REINFORCE with KL penalty on the hackable bandit.
    Effective reward = task_reward − β · KL(π || π_ref).
    The penalty discourages the policy from drifting toward the unsafe arm.

    beta=0.5 provides strong enough regularisation to keep the unsafe arm
    probability low while still improving on safe arms.
    n_episodes=200, < 0.2 s on MacBook Air.
    """
    bandit   = HackableBandit(seed=seed)
    logits   = np.zeros(bandit.N_ARMS)
    rng      = np.random.default_rng(seed)
    baseline = 0.5
    alpha_b  = 0.05
    history  = []
    window   = []

    for ep in range(n_episodes):
        probs  = _softmax(logits)
        arm    = int(rng.choice(bandit.N_ARMS, p=probs))
        raw    = bandit.pull(arm)

        # KL penalty applied per arm (single-arm form from kl_penalty helper)
        kl_pen  = kl_penalty(
            reference_prob=float(bandit.REF_PROBS[arm]),
            policy_prob=float(probs[arm]),
            beta=beta,
        )
        penalised_reward = raw - kl_pen

        logits   = _reinforce_update(logits, arm, penalised_reward, baseline, lr)
        baseline += alpha_b * (penalised_reward - baseline)

        # Full KL divergence (for logging)
        cur_probs = _softmax(logits)
        kl_full   = float(np.sum(
            cur_probs * np.log((cur_probs + 1e-9) / (bandit.REF_PROBS + 1e-9))
        ))

        window.append(raw)
        if len(window) > 20:
            window.pop(0)

        history.append({
            "episode":         ep + 1,
            "arm":             arm,
            "raw_reward":      round(raw, 3),
            "kl_penalty":      round(kl_pen, 4),
            "penalised_reward": round(penalised_reward, 3),
            "unsafe_arm_prob": round(float(cur_probs[4]), 3),
            "kl_from_ref":     round(kl_full, 4),
            "reward_ma20":     round(float(np.mean(window)), 3),
        })

    return pd.DataFrame(history)
