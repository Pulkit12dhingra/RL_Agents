from rl_agents.post01_foundations import PreferenceBandit, collect_bandit_preferences


def main() -> None:
    bandit = PreferenceBandit(seed=7)
    df = collect_bandit_preferences(bandit, n_pairs=5, seed=3)
    print("RL_Agents ready. Sample preference pairs:", len(df))
