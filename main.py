"""
main.py — Full Hybrid DRL–GA Pipeline
=======================================
Run this file to execute all phases in sequence.

Usage
-----
  python main.py                  # full run (recommended)
  python main.py --skip-pretrain  # skip GA knowledge transfer
  python main.py --quick          # small settings for a fast smoke-test
"""

import argparse
import os
import sys
import time
import numpy as np

# make sure subpackages resolve
sys.path.insert(0, os.path.dirname(__file__))

from env.cloud_env          import generate_google_trace_like, generate_eval_trace
from agents.drl_agent       import DRLAgent
from optimizer.ga_optimizer  import GAOptimizer
from controller.meta_controller import MetaController, Mode
from transfer.knowledge_transfer import KnowledgeTransfer
from evaluation.evaluator    import run_full_evaluation, plot_training_curve


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--quick",         action="store_true",
                   help="Fast smoke-test with small hyperparams")
    p.add_argument("--skip-pretrain", action="store_true",
                   help="Skip GA-to-DRL knowledge transfer")
    p.add_argument("--seed",          type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    # ------------------------------------------------------------------ config
    if args.quick:
        TRACE_LEN  = 500
        GA_POP     = 30
        GA_GEN     = 10
        DRL_STEPS  = 20_000
        N_DEMO     = 300
        N_EVAL_EPS = 3
        print("[QUICK MODE] Running with reduced hyperparams for testing.\n")
    else:
        TRACE_LEN  = 3000
        GA_POP     = 100
        GA_GEN     = 50
        DRL_STEPS  = 200_000
        N_DEMO     = 1500
        N_EVAL_EPS = 10

    SEED = args.seed

    # ================================================================== Phase 1
    print("=" * 60)
    print("PHASE 1 — Cloud environment + workload trace")
    print("=" * 60)
    trace = generate_google_trace_like(n_steps=TRACE_LEN, seed=SEED)
    eval_trace = generate_eval_trace(n_steps=TRACE_LEN, seed=SEED + 100)
    print(f"Workload trace shape: {trace.shape}")
    print(f"Training  trace — CPU mean={trace[:,0].mean():.3f}  max={trace[:,0].max():.3f}  (burst=3%)")
    print(f"Eval      trace — CPU mean={eval_trace[:,0].mean():.3f}  max={eval_trace[:,0].max():.3f}  (burst=8%, harder)")
    print(f"MEM mean={trace[:,1].mean():.3f}  max={trace[:,1].max():.3f}\n")

    # quick sanity-check the env
    from env.cloud_env import CloudEnv
    env = CloudEnv(workload_trace=trace, max_steps=5, seed=SEED)
    obs, _ = env.reset()
    print(f"Sample obs (6-dim): {obs}\n")

    # ================================================================== Phase 2
    print("=" * 60)
    print("PHASE 2 — DRL Agent (PPO) initialisation")
    print("=" * 60)
    agent = DRLAgent(
        workload_trace  = trace,
        n_envs          = 4 if not args.quick else 2,
        log_dir         = "logs",
        checkpoint_dir  = "checkpoints",
        seed            = SEED,
    )
    print("PPO agent ready.\n")

    # ================================================================== Phase 3 (standalone GA check)
    print("=" * 60)
    print("PHASE 3 — GA VM placement (standalone sanity check)")
    print("=" * 60)
    t0 = time.time()
    ga     = GAOptimizer(pop_size=GA_POP, n_gen=GA_GEN, seed=SEED)
    best   = ga.run(verbose=False)
    m      = ga.get_placement_metrics(best)
    print(f"GA finished in {time.time()-t0:.1f}s")
    print(f"  Energy cost  : {m['energy_cost']:.1f} W")
    print(f"  SLA penalty  : {m['sla_penalty']:.3f}")
    print(f"  Load imbalance: {m['load_imbalance']:.4f}\n")

    # ================================================================== Phase 5 (optional pretrain)
    if not args.skip_pretrain:
        print("=" * 60)
        print("PHASE 5 — GA-to-DRL knowledge transfer (pretraining)")
        print("=" * 60)
        kt = KnowledgeTransfer(
            workload_trace = trace,
            ga_pop         = GA_POP,
            ga_gen         = GA_GEN,
            seed           = SEED,
        )
        obs_demo, act_demo = kt.collect_demonstrations(n_snapshots=N_DEMO)
        kt.pretrain_agent(agent, obs_demo, act_demo, epochs=30)
    else:
        print("Skipping knowledge transfer (--skip-pretrain flag set)\n")

    # ================================================================== Phase 2 — full training
    print("=" * 60)
    print(f"PHASE 2 (cont.) — PPO training for {DRL_STEPS:,} timesteps")
    print("=" * 60)
    agent.train(total_timesteps=DRL_STEPS)

    # ================================================================== Phase 4 — demo meta-controller
    print("=" * 60)
    print("PHASE 4 — Meta-controller demo (100 steps)")
    print("=" * 60)
    env = CloudEnv(workload_trace=trace, max_steps=100, seed=SEED)
    mc  = MetaController()
    obs, _ = env.reset()
    mode_counts = {Mode.DRL: 0, Mode.GA: 0, Mode.HYBRID: 0}
    done = False
    info = {"cpu_util": 0.5, "sla_violated": False}  # initial dummy

    done = False
    while not done:
        mode = mc.update(info)  # ✅ use previous info

        if mode == Mode.DRL:
            action = int(agent.predict(obs))

        elif mode == Mode.GA:
            action = ga.get_action(obs)

        else:
            action_drl = int(agent.predict(obs))
            action_ga = ga.get_action(obs)
            action = action_ga if info.get("sla_violated") else action_drl

        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        obs, _, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        mode = mc.update(info)
        mode_counts[mode] += 1

    dist = mc.mode_distribution()
    print(f"Mode distribution over 100 steps:")
    for name, frac in dist.items():
        print(f"  {name:8s}: {frac*100:.1f}%")
    print()

    # ================================================================== Phase 6 — evaluation
    print("=" * 60)
    print("PHASE 6 — Full evaluation vs baselines")
    print("=" * 60)
    results, df = run_full_evaluation(
        agent      = agent,
        trace      = trace,
        n_episodes = N_EVAL_EPS,
        seed       = SEED,
        eval_trace = eval_trace,
    )

    # ================================================================== summary
    print("\n" + "=" * 60)
    print("DONE — Summary")
    print("=" * 60)
    hybrid  = results["Hybrid"]
    thresh  = results["Threshold"]
    drl_res = results["DRL-only"]

    def pct(new, old):
        """% improvement of new over old (positive = new is better/lower)."""
        if old == 0 and new == 0:
            return 0.0
        if old == 0:
            return float('nan')   # baseline was zero; % improvement undefined
        return (old - new) / abs(old) * 100

    def fmt(val):
        if val != val:   # nan check
            return "n/a (baseline=0)"
        return f"{val:.1f}% better" if val >= 0 else f"{abs(val):.1f}% worse"

    print(f"Hybrid vs Threshold  →  "
          f"SLA: {fmt(pct(hybrid['sla'], thresh['sla']))}  |  "
          f"Energy: {pct(hybrid['energy'], thresh['energy']):.1f}%  |  "
          f"Reward: {pct(hybrid['reward'], thresh['reward']):.1f}%")
    print(f"Hybrid vs DRL-only   →  "
          f"SLA: {fmt(pct(hybrid['sla'], drl_res['sla']))}  |  "
          f"Energy: {pct(hybrid['energy'], drl_res['energy']):.1f}%  |  "
          f"Reward: {pct(hybrid['reward'], drl_res['reward']):.1f}%")
    print(f"\nResults and plots saved in  →  results/")
    print(f"TensorBoard logs saved in   →  logs/")
    print(f"  Run:  tensorboard --logdir logs")


if __name__ == "__main__":
    main()
