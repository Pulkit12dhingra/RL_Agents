from rl_agents.post01_foundations import build_preference_dataset


def main() -> None:
    df = build_preference_dataset(n_samples=5, seed=3)
    print("RL_Agents ready. Sample preference rows:", len(df))
