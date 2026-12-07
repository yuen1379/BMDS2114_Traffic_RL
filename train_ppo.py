import concurrent.futures
import pandas as pd
import torch
from stable_baselines3 import PPO
from shared_env import SEEDS, TOTAL_TIMESTEPS, GAMMA, set_global_seed, make_sumo_env, evaluate_policy_metrics

ALGO_NAME = "PPO_v3"


def run_single_seed(seed):
    # Prevent CPU thread contention across parallel processes
    torch.set_num_threads(1)

    print(f"\n--- Training {ALGO_NAME} | Seed {seed} ({TOTAL_TIMESTEPS} steps) ---")
    set_global_seed(seed)
    train_env = make_sumo_env(algo_name=ALGO_NAME, seed=seed, is_eval=False)

    # Build Proximal Policy Optimization (PPO) model
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=3e-4,
        n_steps=720,                # Collects 1 full 1-hour episode per policy update
        batch_size=90,
        n_epochs=10,
        gamma=GAMMA,                # Locked to 0.99
        clip_range=0.2,
        ent_coef=0.01,
        seed=seed,                  # Explicitly pass seed to SB3
        verbose=0
    )

    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    model.save(f"results/model_{ALGO_NAME}_seed_{seed}")
    train_env.close()

    # Deterministic policy for evaluation
    def ppo_predict(raw_obs):
        action, _ = model.predict(raw_obs, deterministic=True)
        return int(action)

    metrics = evaluate_policy_metrics(ppo_predict, algo_name=ALGO_NAME, seed=seed)
    print(f"Seed {seed} Eval -> Wait Time: {metrics['mean_waiting_time']:.2f}s | Queue: {metrics['mean_queue_length']:.2f}")
    return metrics


def train_and_evaluate():
    # Run all seeds in parallel without affecting results
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(SEEDS)) as executor:
        all_seed_results = list(executor.map(run_single_seed, SEEDS))

    df = pd.DataFrame(all_seed_results)
    df.to_csv(f"results/summary_{ALGO_NAME}.csv", index=False)
    print(f"\n=== {ALGO_NAME} FINAL (3-Seed Mean ± Std) ===")
    print(f"Waiting Time: {df['mean_waiting_time'].mean():.2f} ± {df['mean_waiting_time'].std():.2f} s")
    print(f"Queue Length: {df['mean_queue_length'].mean():.2f} ± {df['mean_queue_length'].std():.2f} vehicles")


if __name__ == "__main__":
    train_and_evaluate()
