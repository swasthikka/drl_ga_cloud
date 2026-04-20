"""
Phase 5: GA-to-DRL Knowledge Transfer
----------------------------------------
Collects environment snapshots, runs the GA, converts its best placement
into (obs, action) demonstration pairs, and pretrains the DRL agent.
"""

import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from env.cloud_env import CloudEnv, generate_google_trace_like
from optimizer.ga_optimizer import GAOptimizer


class KnowledgeTransfer:
    """
    Orchestrates GA → DRL pretraining pipeline.

    Usage
    -----
    kt = KnowledgeTransfer()
    obs_arr, act_arr = kt.collect_demonstrations(n_snapshots=1000)
    kt.pretrain_agent(agent, obs_arr, act_arr)
    """

    def __init__(self, workload_trace=None, ga_pop=80, ga_gen=40, seed=42):
        self.workload_trace = workload_trace
        self.ga_pop  = ga_pop
        self.ga_gen  = ga_gen
        self.seed    = seed

    # ------------------------------------------------------------------ step 1: collect snapshots
    def collect_env_snapshots(self, n_snapshots=1000):
        """Run a random-policy rollout to collect diverse observations."""
        env  = CloudEnv(workload_trace=self.workload_trace, max_steps=n_snapshots, seed=self.seed)
        obs, _ = env.reset()
        snapshots = [obs.copy()]
        rng = np.random.default_rng(self.seed)

        for _ in range(n_snapshots - 1):
            action = rng.integers(0, 3)   # random action
            obs, _, terminated, truncated, _ = env.step(int(action))
            snapshots.append(obs.copy())
            if terminated or truncated:
                obs, _ = env.reset()

        print(f"Collected {len(snapshots)} environment snapshots.")
        return snapshots

    # ------------------------------------------------------------------ step 2: run GA
    def run_ga(self, verbose=True):
        print("Running GA optimiser …")
        ga = GAOptimizer(pop_size=self.ga_pop, n_gen=self.ga_gen, seed=self.seed)
        best = ga.run(verbose=verbose)
        return ga, best

    # ------------------------------------------------------------------ step 3: build demo pairs
    def collect_demonstrations(self, n_snapshots=1000):
        """
        Full pipeline: snapshots → GA → (obs, action) pairs.
        Returns numpy arrays ready for DRL pretraining.
        """
        snapshots   = self.collect_env_snapshots(n_snapshots)
        ga, best    = self.run_ga(verbose=False)
        obs_arr, act_arr = ga.extract_state_action_pairs(snapshots, chromosome=best)

        # enrich: also add high-cpu snapshots labelled scale-out
        #         and low-cpu snapshots labelled scale-in
        obs_np = np.array(snapshots, dtype=np.float32)
        cpu_vals = obs_np[:, 0]   # index 0 = cpu_util

        mask_out = cpu_vals > 0.75
        mask_in  = cpu_vals < 0.25
        mask_nop = ~mask_out & ~mask_in

        extra_obs = np.concatenate([obs_np[mask_out], obs_np[mask_in], obs_np[mask_nop]])
        extra_act = np.concatenate([
            np.full(mask_out.sum(), 2, dtype=np.int64),   # scale-out
            np.full(mask_in.sum(),  0, dtype=np.int64),   # scale-in
            np.full(mask_nop.sum(), 1, dtype=np.int64),   # no-op
        ])

        final_obs = np.concatenate([obs_arr, extra_obs])
        final_act = np.concatenate([act_arr, extra_act])

        # shuffle
        idx = np.random.default_rng(self.seed).permutation(len(final_obs))
        final_obs = final_obs[idx]
        final_act = final_act[idx]

        print(f"Demonstration pairs: {len(final_obs)}  "
              f"(scale-in={np.sum(final_act==0)}, "
              f"no-op={np.sum(final_act==1)}, "
              f"scale-out={np.sum(final_act==2)})")
        return final_obs, final_act

    # ------------------------------------------------------------------ step 4: pretrain
    def pretrain_agent(self, agent, obs_arr, act_arr, epochs=50):
        """Call the DRL agent's supervised pretraining method."""
        print("Pretraining DRL agent from GA demonstrations …")
        agent.pretrain_from_demonstrations(obs_arr, act_arr, epochs=epochs)
        print("Knowledge transfer complete.\n")


# ------------------------------------------------------------------ quick test
if __name__ == "__main__":
    from agents.drl_agent import DRLAgent

    trace = generate_google_trace_like(n_steps=2000)
    kt    = KnowledgeTransfer(workload_trace=trace, ga_pop=60, ga_gen=20)

    obs_arr, act_arr = kt.collect_demonstrations(n_snapshots=500)

    agent = DRLAgent(workload_trace=trace, n_envs=2)
    kt.pretrain_agent(agent, obs_arr, act_arr, epochs=30)

    print("Evaluating pretrained agent …")
    results = agent.evaluate(n_episodes=5)
    for k, v in results.items():
        print(f"  {k}: {v:.4f}")
