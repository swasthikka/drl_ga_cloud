"""
Phase 2: DRL-Based Autoscaling Agent (PPO)
-------------------------------------------
Wraps Stable-Baselines3 PPO with helpers for:
  - training with TensorBoard logging
  - saving / loading checkpoints
  - collecting rollout data for evaluation
"""

import os
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import (
    CheckpointCallback, EvalCallback, BaseCallback
)
from stable_baselines3.common.monitor import Monitor

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from env.cloud_env import CloudEnv, generate_google_trace_like


# ------------------------------------------------------------------ custom callback
class MetricsCallback(BaseCallback):
    """Logs cloud-specific metrics to TensorBoard at each rollout."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_sla_violations = []
        self.episode_energy         = []

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        for info in infos:
            if "sla_violated" in info:
                self.episode_sla_violations.append(int(info["sla_violated"]))
                self.episode_energy.append(info.get("energy_cost", 0))
        return True

    def _on_rollout_end(self):
        if self.episode_sla_violations:
            self.logger.record(
                "cloud/sla_violation_rate",
                np.mean(self.episode_sla_violations)
            )
            self.logger.record(
                "cloud/avg_energy_cost",
                np.mean(self.episode_energy)
            )
            self.episode_sla_violations.clear()
            self.episode_energy.clear()


# ------------------------------------------------------------------ agent class
class DRLAgent:
    def __init__(
        self,
        workload_trace=None,
        n_envs=4,
        log_dir="logs",
        checkpoint_dir="checkpoints",
        seed=42,
    ):
        self.log_dir        = log_dir
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(log_dir,        exist_ok=True)
        os.makedirs(checkpoint_dir, exist_ok=True)

        # vectorised envs for PPO
        def make_env():
            env = CloudEnv(workload_trace=workload_trace, max_steps=500, seed=seed)
            return Monitor(env)

        self.vec_env = make_vec_env(make_env, n_envs=n_envs, seed=seed)

        # eval env (single, deterministic)
        self.eval_env = Monitor(
            CloudEnv(workload_trace=workload_trace, max_steps=500, seed=seed + 99)
        )

        # PPO hyperparameters tuned for cloud autoscaling
        self.model = PPO(
            policy          = "MlpPolicy",
            env             = self.vec_env,
            learning_rate   = 3e-4,
            n_steps         = 1024,
            batch_size      = 64,
            n_epochs        = 10,
            gamma           = 0.99,
            gae_lambda      = 0.95,
            clip_range      = 0.2,
            ent_coef        = 0.01,     # encourages exploration
            verbose         = 0,
            tensorboard_log = log_dir,
            seed            = seed,
            policy_kwargs   = dict(net_arch=[128, 128]),
        )

    # ------------------------------------------------------------------ train
    def train(self, total_timesteps=200_000):
        checkpoint_cb = CheckpointCallback(
            save_freq   = 20_000,
            save_path   = self.checkpoint_dir,
            name_prefix = "ppo_cloud",
        )
        eval_cb = EvalCallback(
            eval_env            = self.eval_env,
            best_model_save_path= self.checkpoint_dir,
            log_path            = self.log_dir,
            eval_freq           = 10_000,
            deterministic       = True,
            render              = False,
        )
        metrics_cb = MetricsCallback()

        print(f"Training PPO for {total_timesteps:,} timesteps ...")
        self.model.learn(
            total_timesteps = total_timesteps,
            callback        = [checkpoint_cb, eval_cb, metrics_cb],
            tb_log_name     = "PPO_cloud",
        )
        self.save("final")
        print("Training complete.")

    # ------------------------------------------------------------------ predict
    def predict(self, obs, deterministic=True):
        action, _ = self.model.predict(obs, deterministic=deterministic)
        return action

    # ------------------------------------------------------------------ pretrain (Phase 5)
    def pretrain_from_demonstrations(self, demo_obs, demo_actions, epochs=50, lr=1e-3):
        """
        Supervised pretraining from GA-generated state-action pairs.
        Called by the knowledge-transfer module (Phase 5).
        """
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import TensorDataset, DataLoader

        X = torch.tensor(demo_obs,     dtype=torch.float32)
        y = torch.tensor(demo_actions, dtype=torch.long)
        loader = DataLoader(TensorDataset(X, y), batch_size=64, shuffle=True)

        policy    = self.model.policy
        optimizer = optim.Adam(policy.parameters(), lr=lr)
        loss_fn   = nn.CrossEntropyLoss()

        policy.train()
        for ep in range(epochs):
            epoch_loss = 0.0
            for xb, yb in loader:
                optimizer.zero_grad()
                logits = policy.action_net(policy.mlp_extractor(xb)[0])
                loss   = loss_fn(logits, yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            if (ep + 1) % 10 == 0:
                print(f"  Pretrain epoch {ep+1}/{epochs} | loss {epoch_loss/len(loader):.4f}")
        policy.eval()
        print("Pretraining complete.")

    # ------------------------------------------------------------------ save / load
    def save(self, tag="manual"):
        path = os.path.join(self.checkpoint_dir, f"ppo_cloud_{tag}")
        self.model.save(path)
        print(f"Model saved → {path}.zip")

    def load(self, path):
        self.model = PPO.load(path, env=self.vec_env)
        print(f"Model loaded ← {path}")

    # ------------------------------------------------------------------ rollout
    def evaluate(self, n_episodes=10):
        """Run n episodes, return dict of aggregate metrics."""
        env = CloudEnv(max_steps=500)
        metrics = dict(
            total_reward=[], sla_violations=[], avg_latency=[],
            avg_energy=[], avg_vms=[]
        )
        for _ in range(n_episodes):
            obs, _ = env.reset()
            done = False
            ep_reward = ep_latency = ep_energy = ep_vms = 0.0
            ep_sla = ep_steps = 0
            while not done:
                action = self.predict(obs)
                obs, reward, terminated, truncated, info = env.step(int(action))
                done = terminated or truncated
                ep_reward  += reward
                ep_latency += info["latency_ms"]
                ep_energy  += info["energy_cost"]
                ep_vms     += info["active_vms"]
                ep_sla     += int(info["sla_violated"])
                ep_steps   += 1
            metrics["total_reward"].append(ep_reward)
            metrics["sla_violations"].append(ep_sla)
            metrics["avg_latency"].append(ep_latency / ep_steps)
            metrics["avg_energy"].append(ep_energy / ep_steps)
            metrics["avg_vms"].append(ep_vms / ep_steps)

        return {k: float(np.mean(v)) for k, v in metrics.items()}


# ------------------------------------------------------------------ quick test
if __name__ == "__main__":
    trace = generate_google_trace_like(n_steps=2000)
    agent = DRLAgent(workload_trace=trace, n_envs=2)
    agent.train(total_timesteps=50_000)
    results = agent.evaluate(n_episodes=5)
    print("\nEvaluation results:")
    for k, v in results.items():
        print(f"  {k}: {v:.4f}")
