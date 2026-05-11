"""
Post 1 — RLHF & RLVR Foundations
==================================
Real RL implementation:
  1. PreferenceBandit  — 4-arm bandit representing response quality tiers.
  2. collect_bandit_preferences — gather real preference pairs from bandit pulls.
  3. train_reward_model — logistic regression reward model on real preference data.
  4. SoftmaxPolicy + REINFORCE — actual policy gradient training loop.
  5. train_rlhf_loop — 300-episode REINFORCE using reward-model scores as signal.

Concept helpers kept for the verifiable-reward explanation cells:
  verify_math_answer, verify_code_tests, verify_sql_output, verify_tool_run,
  simulate_signal_density.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


# ── Concept helpers (used by signal-density demo cell) ───────────────────────

@dataclass
class PreferenceSample:
    """Holds a single human-preference comparison record."""
    prompt: str
    response_a: str
    response_b: str
    quality_a: float
    quality_b: float


def verify_math_answer(predicted: int, expected: int) -> int:
    return int(predicted == expected)


def verify_code_tests(test_results: list[bool]) -> int:
    return int(all(test_results))


def verify_sql_output(predicted_rows: list[tuple], expected_rows: list[tuple]) -> int:
    return int(predicted_rows == expected_rows)


def verify_tool_run(exit_code: int, had_runtime_error: bool) -> int:
    return int(exit_code == 0 and not had_runtime_error)


def simulate_signal_density(steps: int = 12) -> dict[str, np.ndarray]:
    """Return process (dense) vs outcome (sparse) reward arrays for concept demo."""
    rng = np.random.default_rng(13)
    process_signal = rng.uniform(0.2, 1.0, size=steps)
    outcome_signal = np.zeros(steps)
    outcome_signal[-1] = 1.0
    return {"process": process_signal, "outcome": outcome_signal}


# ── Real RL: Preference Bandit → Reward Model → REINFORCE ────────────────────

class PreferenceBandit:
    """
    4-arm bandit representing four response-quality tiers.
      arm 0 = low quality     (true reward ≈ 0.20)
      arm 1 = medium-low      (true reward ≈ 0.45)
      arm 2 = medium-high     (true reward ≈ 0.72)
      arm 3 = high quality    (true reward ≈ 0.92)
    Pulls return true_reward + Gaussian noise so the reward model must
    learn from imperfect signal, exactly as in real RLHF pipelines.
    """
    TRUE_REWARDS = np.array([0.20, 0.45, 0.72, 0.92])
    N_ARMS = 4

    def __init__(self, noise: float = 0.05, seed: int = 7) -> None:
        self.noise = noise
        self.rng = np.random.default_rng(seed)

    def pull(self, arm: int) -> float:
        """Return a noisy reward observation for arm."""
        r = self.TRUE_REWARDS[arm] + self.rng.normal(0.0, self.noise)
        return float(np.clip(r, 0.0, 1.0))

    def compare(self, arm_a: int, arm_b: int) -> tuple[float, float, int]:
        """
        Pull both arms and return (reward_a, reward_b, preferred).
        preferred=1 means arm_a was better; preferred=0 means arm_b was better.
        This mirrors the human-labelling step in RLHF.
        """
        ra, rb = self.pull(arm_a), self.pull(arm_b)
        return ra, rb, int(ra >= rb)


def collect_bandit_preferences(
    bandit: PreferenceBandit,
    n_pairs: int = 80,
    seed: int = 3,
) -> pd.DataFrame:
    """
    Collect real preference pairs by randomly sampling two arms, pulling the
    bandit for each, and recording which arm 'won'.  This is the data-collection
    phase of RLHF before any reward model training.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_pairs):
        a, b = int(rng.choice(bandit.N_ARMS)), int(rng.choice(bandit.N_ARMS))
        while b == a:
            b = int(rng.choice(bandit.N_ARMS))
        ra, rb, pref = bandit.compare(a, b)
        rows.append({
            "arm_a": a, "arm_b": b,
            "reward_a": round(ra, 3), "reward_b": round(rb, 3),
            "reward_diff": round(ra - rb, 3),
            "preferred": pref,
        })
    return pd.DataFrame(rows)


def train_reward_model(df: pd.DataFrame) -> tuple[LogisticRegression, float]:
    """
    Fit a logistic-regression reward model on real preference pairs.
    Feature: reward_diff = reward_a - reward_b.
    Label:   preferred  = 1 if arm_a was better.
    Returns (fitted_model, training_accuracy).
    """
    X = df[["reward_diff"]].values
    y = df["preferred"].values
    model = LogisticRegression(max_iter=300)
    model.fit(X, y)
    return model, float(model.score(X, y))


class SoftmaxPolicy:
    """
    Softmax policy over N arms.
    π(a) = softmax(logits)[a]
    Updated via REINFORCE (vanilla policy gradient):
      logits += lr * (R - baseline) * ∇ log π(a)
                   = lr * (R - baseline) * (1[a] - π)
    """
    def __init__(self, n_arms: int, lr: float = 0.08, seed: int = 42) -> None:
        self.logits = np.zeros(n_arms)
        self.lr = lr
        self.rng = np.random.default_rng(seed)

    def probs(self) -> np.ndarray:
        e = np.exp(self.logits - self.logits.max())
        return e / e.sum()

    def sample(self) -> int:
        return int(self.rng.choice(len(self.logits), p=self.probs()))

    def update(self, arm: int, reward: float, baseline: float = 0.0) -> None:
        """Single REINFORCE gradient step."""
        advantage = reward - baseline
        grad = -self.probs()
        grad[arm] += 1.0          # ∇ log π(arm)
        self.logits += self.lr * advantage * grad


def train_rlhf_loop(
    bandit: PreferenceBandit,
    reward_model: LogisticRegression,
    n_episodes: int = 300,
    seed: int = 1,
) -> pd.DataFrame:
    """
    Full REINFORCE training loop using reward-model scores as the reward signal.

    Each episode:
      1. Policy samples arm a  (= chooses a 'response').
      2. Bandit is pulled for raw reward.
      3. Reward model scores the pull: P(preferred | reward_diff).
      4. REINFORCE gradient step with exponential moving-average baseline.

    n_episodes=300 completes in < 1 s on a MacBook Air (pure numpy, no GPU).
    """
    policy = SoftmaxPolicy(n_arms=bandit.N_ARMS, lr=0.08, seed=seed)
    baseline = 0.5
    alpha_b  = 0.05          # baseline EMA rate
    history  = []

    for ep in range(n_episodes):
        arm     = policy.sample()
        raw     = bandit.pull(arm)
        mean_r  = float(bandit.TRUE_REWARDS.mean())
        diff    = np.array([[raw - mean_r]])
        rm_score = float(reward_model.predict_proba(diff)[0, 1])

        policy.update(arm, rm_score, baseline)
        baseline += alpha_b * (rm_score - baseline)

        history.append({
            "episode":       ep + 1,
            "arm":           arm,
            "raw_reward":    round(raw, 3),
            "rm_score":      round(rm_score, 3),
            "baseline":      round(baseline, 3),
            "best_arm_prob": round(float(policy.probs()[-1]), 3),
        })

    return pd.DataFrame(history)
