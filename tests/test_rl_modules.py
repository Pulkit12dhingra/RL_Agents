from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from rl_agents import post01_foundations as post01
from rl_agents import post02_rlvr as post02
from rl_agents import post03_rewards as post03
from rl_agents import post04_optimization_search as post04
from rl_agents import post05_online_learning as post05
from rl_agents import post06_safety_credit as post06


def test_post01_verifiers_and_signal_density() -> None:
    assert post01.verify_math_answer(4, 4) == 1
    assert post01.verify_math_answer(4, 5) == 0
    assert post01.verify_code_tests([True, True]) == 1
    assert post01.verify_code_tests([True, False]) == 0
    assert post01.verify_sql_output([("a", 2)], [("a", 2)]) == 1
    assert post01.verify_tool_run(0, False) == 1
    assert post01.verify_tool_run(1, False) == 0

    signals = post01.simulate_signal_density(steps=8)
    assert signals["process"].shape == (8,)
    assert signals["outcome"].shape == (8,)
    assert signals["outcome"].sum() == 1.0
    np.testing.assert_array_equal(
        signals["process"], post01.simulate_signal_density(steps=8)["process"]
    )


def test_post01_bandit_collection_and_training_are_reproducible() -> None:
    first = post01.collect_bandit_preferences(post01.PreferenceBandit(seed=7), 12, seed=3)
    second = post01.collect_bandit_preferences(post01.PreferenceBandit(seed=7), 12, seed=3)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 12
    assert {"arm_a", "arm_b", "reward_diff", "preferred"} <= set(first.columns)
    assert (first["arm_a"] != first["arm_b"]).all()

    model, accuracy = post01.train_reward_model(first)
    assert 0.0 <= accuracy <= 1.0
    assert model.predict_proba(np.array([[0.25]])).shape == (1, 2)
    history = post01.train_rlhf_loop(post01.PreferenceBandit(), model, n_episodes=6)
    assert len(history) == 6
    assert history["episode"].tolist() == list(range(1, 7))


def test_post02_verifier_boundaries_and_batch() -> None:
    assert post02.verify_math(10, 10).reward == 1
    assert post02.verify_math(10, 9).reward == 0
    assert post02.verify_code().passed
    assert post02.verify_sql().passed
    assert post02.verify_tool(0, "").passed
    assert not post02.verify_tool(0, "warning").passed

    batch = post02.run_verifier_batch()
    assert batch["task"].tolist() == ["math", "code", "sql", "tool_use"]
    assert batch["passed"].all()
    assert batch["pass_rate"].tolist() == [1.0, 1.0, 1.0, 1.0]


def test_post02_environment_and_training_shapes() -> None:
    env = post02.MathTaskEnv(seed=17)
    a, b = env.reset()
    assert 1 <= a <= 5 and 1 <= b <= 5
    assert env.step(a + b) == 1
    assert env.step(a + b + 1) == 0

    policy = post02.GaussianPolicy(seed=7)
    probs = policy._probs()
    assert probs.sum() == pytest.approx(1.0)
    assert np.all(probs > 0)
    history = post02.train_rlvr_loop(n_episodes=8)
    assert len(history) == 8
    assert history["episode"].tolist() == list(range(1, 9))
    assert history["reward"].isin([0, 1]).all()


def test_post03_discounted_returns_and_signal_density() -> None:
    returns = post03.discounted_return(np.array([1.0, 2.0, 3.0]), gamma=0.5)
    np.testing.assert_allclose(returns, [2.75, 3.5, 3.0])

    frame = post03.build_episode(steps=5, seed=11)
    assert len(frame) == 5
    assert frame["outcome_reward"].sum() == 1.0
    density = post03.compare_credit_density(frame)
    assert density["process_signal_density"] == 1.0
    assert density["outcome_signal_density"] == 0.2
    assert density["density_ratio"] == 5.0


def test_post03_chain_rewards_and_training_outputs() -> None:
    env = post03.ChainMDP()
    policy = post03.TabularPolicy(n_states=env.N_STEPS, seed=2)
    actions, orm_reward, prm_reward = env.run_episode(policy)
    assert len(actions) == env.N_STEPS
    assert orm_reward in (0.0, 1.0)
    assert 0.0 <= prm_reward <= 1.0

    orm = post03.train_orm(n_episodes=7, seed=4)
    prm = post03.train_prm(n_episodes=7, seed=4)
    assert len(orm) == len(prm) == 7
    assert set(orm["reward_mode"]) == {"orm"}
    assert set(prm["reward_mode"]) == {"prm"}
    assert orm["success"].isin([0, 1]).all()


def test_post04_objectives_advantages_and_ucb_edges() -> None:
    assert post04.ppo_clipped_objective(0.5, 0.5, 2.0) == pytest.approx(2.0)
    assert post04.grpo_relative_advantages([1.0, 2.0, 3.0]) == [-1.0, 0.0, 1.0]
    assert post04.ucb_score(0.5, 0, 10) == float("inf")
    assert post04.ucb_score(0.5, 5, 10) > 0.5


def test_post04_search_and_grpo_outputs_are_deterministic() -> None:
    beam = post04.beam_search_to_target(target=8, width=3, depth=3)
    assert len(beam) == 3
    assert {"value", "trace", "distance_to_target"} <= set(beam.columns)
    pd.testing.assert_frame_equal(
        post04.mcts_lite_selection(seed=5), post04.mcts_lite_selection(seed=5)
    )
    first = post04.train_grpo(n_steps=6, seed=42)
    second = post04.train_grpo(n_steps=6, seed=42)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 6
    assert first["clip_frac"].between(0.0, 1.0).all()


def test_post05_trajectory_helpers_and_entropy() -> None:
    trajectories = post05.collect_trajectories(n=12, seed=9)
    assert len(trajectories) == 12
    frame = post05.trajectories_to_frame(trajectories)
    assert len(frame) == 12
    assert frame["task_id"].tolist() == list(range(1, 13))

    replay = post05.select_replay_buffer(frame, top_k=4)
    assert len(replay) == 4
    assert replay["reward"].is_monotonic_decreasing
    entropy = post05.strategy_entropy(frame)
    assert entropy >= 0.0
    summary = post05.summarize_online_iteration(frame)
    assert set(summary) == {"mean_reward", "success_rate", "strategy_entropy"}
    assert 0.0 <= summary["success_rate"] <= 1.0


def test_post05_star_loop_is_reproducible() -> None:
    first = post05.star_loop(n_iterations=3, episodes_per_iter=8, seed=13)
    second = post05.star_loop(n_iterations=3, episodes_per_iter=8, seed=13)
    pd.testing.assert_frame_equal(first, second)
    assert len(first) == 3
    assert first["iteration"].tolist() == [1, 2, 3]
    assert first["success_rate"].between(0.0, 1.0).all()


def test_post06_reward_helpers_and_credit_assignment() -> None:
    assert post06.ai_critic_score(1.0, 0.5, 0.5) == pytest.approx(0.75)
    assert post06.reward_ensemble([0.2, 0.4, 0.6]) == pytest.approx(0.4)
    assert post06.kl_penalty(0.25, 0.25) == pytest.approx(0.0, abs=1e-5)

    cases = post06.reward_hacking_cases()
    assert len(cases) == 3
    credit = post06.temporal_credit_assignment(steps=8, failure_step=6, seed=12)
    assert len(credit) == 8
    assert credit["assigned_credit"].sum() == pytest.approx(1.0, abs=0.005)
    assert (credit["assigned_credit"] >= 0).all()


def test_post06_training_outputs_are_reproducible_and_finite() -> None:
    unconstrained = post06.train_unconstrained(n_episodes=8, seed=3)
    constrained = post06.train_kl_penalized(n_episodes=8, seed=3)
    assert len(unconstrained) == len(constrained) == 8
    assert np.isfinite(unconstrained.select_dtypes(include="number")).all().all()
    assert np.isfinite(constrained.select_dtypes(include="number")).all().all()
    assert unconstrained["episode"].tolist() == list(range(1, 9))
    assert constrained["episode"].tolist() == list(range(1, 9))
