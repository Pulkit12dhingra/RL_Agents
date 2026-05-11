"""
Post 3 — Outcome Rewards (ORM) vs Process Rewards (PRM)
=========================================================
Real RL implementation:
  ChainMDP       — 5-step sequential decision task.
                   Correct action = 1 at every step.
                   ORM: reward=1 only if all 5 steps correct.
                   PRM: reward=1/5 per correct step (dense).
  TabularPolicy  — independent softmax over {0,1} for each step.
                   Updated via REINFORCE.
  train_orm / train_prm — 400-episode training runs for direct comparison.
                   Runs in < 1 s on a MacBook Air (pure numpy, no GPU).

Original helpers kept for the discounted-return concept cell.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ── Concept helpers (discounted-return explanation cell) ─────────────────────

def build_episode(steps: int = 20, seed: int = 11) -> pd.DataFrame:
    """Return a toy episode DataFrame illustrating ORM vs PRM signal structure."""
    rng   = np.random.default_rng(seed)
    quality = rng.uniform(0.2, 1.0, size=steps)
    frame = pd.DataFrame({"step": np.arange(1, steps + 1), "quality": quality})
    frame["process_reward"] = frame["quality"].round(3)
    frame["outcome_reward"] = 0.0
    frame.loc[steps - 1, "outcome_reward"] = 1.0
    return frame


def discounted_return(rewards: np.ndarray, gamma: float = 0.95) -> np.ndarray:
    """Compute discounted returns G_t = r_t + γ·G_{t+1} backwards."""
    returns = np.zeros_like(rewards, dtype=float)
    running = 0.0
    for i in range(len(rewards) - 1, -1, -1):
        running    = rewards[i] + gamma * running
        returns[i] = running
    return returns


def compare_credit_density(frame: pd.DataFrame) -> dict[str, float]:
    process_nz  = float((frame["process_reward"] > 0).mean())
    outcome_nz  = float((frame["outcome_reward"] > 0).mean())
    return {
        "process_signal_density": round(process_nz, 2),
        "outcome_signal_density": round(outcome_nz, 2),
        "density_ratio": round(process_nz / max(outcome_nz, 1e-9), 1),
    }


# ── Real RL: Chain MDP with ORM vs PRM REINFORCE ─────────────────────────────

class ChainMDP:
    """
    5-step chain MDP.
    State  : step index  (0 → 4).
    Action : 0 or 1.  Correct action = 1 at every step.
    ORM    : reward +1 at the end only if all 5 steps were correct; else 0.
    PRM    : reward +1/N_STEPS per correct step (dense, proportional credit).

    This is the minimal environment that isolates the credit-assignment
    difference between outcome-level and process-level reward shaping.
    """
    N_STEPS      = 5
    CORRECT_ACT  = 1

    def run_episode(self, policy: "TabularPolicy") -> tuple[list[int], float, float]:
        """
        Roll out one episode.
        Returns (actions, orm_reward, prm_reward).
        """
        actions = [policy.sample(s) for s in range(self.N_STEPS)]
        n_correct   = sum(a == self.CORRECT_ACT for a in actions)
        orm_reward  = 1.0 if n_correct == self.N_STEPS else 0.0
        prm_reward  = n_correct / self.N_STEPS
        return actions, orm_reward, prm_reward


class TabularPolicy:
    """
    Independent softmax policy for each state (step).
    π(a | s) = softmax([logit_s_0, logit_s_1])[a]
    Updated per step via REINFORCE:
      logit[s][a] += lr * (R - baseline) * (1[a] - π(a|s))
    """
    def __init__(self, n_states: int, n_actions: int = 2,
                 lr: float = 0.1, seed: int = 0) -> None:
        self.logits  = np.zeros((n_states, n_actions))
        self.lr      = lr
        self.rng     = np.random.default_rng(seed)

    def probs(self, state: int) -> np.ndarray:
        e = np.exp(self.logits[state] - self.logits[state].max())
        return e / e.sum()

    def sample(self, state: int) -> int:
        return int(self.rng.choice(self.logits.shape[1], p=self.probs(state)))

    def update(self, state: int, action: int,
               reward: float, baseline: float) -> None:
        advantage = reward - baseline
        grad      = -self.probs(state)
        grad[action] += 1.0
        self.logits[state] += self.lr * advantage * grad


def _run_training(
    reward_mode: str,      # "orm" or "prm"
    n_episodes: int = 400,
    seed: int = 0,
) -> pd.DataFrame:
    """Internal training loop shared by train_orm and train_prm.

    ORM: every step receives the same episode-level reward (1 if fully correct).
    PRM: every step receives its own reward (1 if that step was correct, else 0).
         This is genuine per-step credit — the key advantage of process rewards.
    """
    env      = ChainMDP()
    policy   = TabularPolicy(n_states=env.N_STEPS, lr=0.1, seed=seed)
    baseline = 0.5
    alpha_b  = 0.05
    history  = []
    window   = []

    for ep in range(n_episodes):
        actions, orm_r, prm_r = env.run_episode(policy)

        if reward_mode == "orm":
            # Sparse: same episode reward for every step
            for s, a in enumerate(actions):
                policy.update(s, a, orm_r, baseline)
            episode_reward = orm_r
        else:
            # Dense: per-step binary reward — truly local credit assignment
            for s, a in enumerate(actions):
                step_r = 1.0 if a == ChainMDP.CORRECT_ACT else 0.0
                policy.update(s, a, step_r, baseline)
            episode_reward = prm_r   # track fractional success for display

        baseline += alpha_b * (episode_reward - baseline)

        window.append(orm_r)       # track actual task-completion for both
        if len(window) > 30:
            window.pop(0)

        history.append({
            "episode":     ep + 1,
            "reward_mode": reward_mode,
            "reward":      round(episode_reward, 3),
            "success":     int(orm_r == 1.0),
            "success_rate_30": round(float(np.mean(window)), 3),
            "p_correct_step0": round(float(policy.probs(0)[ChainMDP.CORRECT_ACT]), 3),
        })

    return pd.DataFrame(history)


def train_orm(n_episodes: int = 400, seed: int = 0) -> pd.DataFrame:
    """
    Train with Outcome Reward Model (ORM): reward only at episode end.
    n_episodes=400, < 0.5 s on MacBook Air.
    """
    return _run_training("orm", n_episodes, seed)


def train_prm(n_episodes: int = 400, seed: int = 0) -> pd.DataFrame:
    """
    Train with Process Reward Model (PRM): reward at every step.
    Converges faster than ORM due to denser credit signal.
    """
    return _run_training("prm", n_episodes, seed)
