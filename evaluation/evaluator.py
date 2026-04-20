"""
Phase 6: Evaluation and Baselines
-----------------------------------
Compares 4 policies over identical workload traces:
  1. Threshold-based (rule baseline)
  2. GA-only          (periodic, no DRL)
  3. DRL-only PPO     (no GA)
  4. Hybrid DRL-GA    (proposed framework)

Outputs results/ CSV + publication-ready plots.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from env.cloud_env import CloudEnv, generate_google_trace_like, generate_eval_trace
from controller.meta_controller import MetaController, Mode
from optimizer.ga_optimizer import GAOptimizer

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.1)


# ================================================================== baselines
def run_threshold_policy(trace, n_episodes=10, seed=42):
    """
    Rule: scale-out if cpu > 0.70, scale-in if cpu < 0.30, else no-op.
    """
    metrics = _empty_metrics()
    for ep in range(n_episodes):
        env = CloudEnv(workload_trace=trace, max_steps=500, seed=seed + ep)
        obs, _ = env.reset()
        done = False
        ep_m  = _empty_ep()
        while not done:
            cpu = float(obs[0])
            action = 2 if cpu > 0.70 else (0 if cpu < 0.30 else 1)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            _accum(ep_m, reward, info)
        _append(metrics, ep_m)
    return _aggregate(metrics)


def run_ga_only_policy(trace, ga_interval=50, n_episodes=10, seed=42):
    """
    GA re-optimises every ga_interval steps; scales out if sla_penalty > 5.
    """
    metrics = _empty_metrics()
    for ep in range(n_episodes):
        env = CloudEnv(workload_trace=trace, max_steps=500, seed=seed + ep)
        obs, _ = env.reset()
        done   = False
        ep_m   = _empty_ep()
        step   = 0
        action = 1  # start with no-op
        while not done:
            if step % ga_interval == 0:
                ga   = GAOptimizer(pop_size=40, n_gen=15, seed=seed + ep + step)
                best = ga.run(verbose=False)
                m    = ga.get_placement_metrics(best)
                action = 2 if m["sla_penalty"] > 5 else (0 if m["load_imbalance"] < 0.05 else 1)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            _accum(ep_m, reward, info)
            step += 1
        _append(metrics, ep_m)
    return _aggregate(metrics)


def run_drl_only_policy(agent, trace, n_episodes=10, seed=42):
    """Evaluate the trained PPO agent without GA."""
    metrics = _empty_metrics()
    for ep in range(n_episodes):
        env = CloudEnv(workload_trace=trace, max_steps=500, seed=seed + ep)
        obs, _ = env.reset()
        done   = False
        ep_m   = _empty_ep()
        while not done:
            action = int(agent.predict(obs))
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            _accum(ep_m, reward, info)
        _append(metrics, ep_m)
    return _aggregate(metrics)


def run_hybrid_policy(agent, trace, n_episodes=10, seed=42):
    """
    Full hybrid: meta-controller routes between DRL, GA, and combined.
    """
    metrics = _empty_metrics()
    for ep in range(n_episodes):
        env  = CloudEnv(workload_trace=trace, max_steps=500, seed=seed + ep)
        mc   = MetaController()
        obs, _ = env.reset()
        done   = False
        ep_m   = _empty_ep()
        ga_action = 1  # cached GA action between GA invocations

        while not done:
            # dummy info needed by meta-controller before first real step
            dummy_info = {"cpu_util": float(obs[0]), "sla_violated": False}
            mode = mc.update(dummy_info)

            if mode == Mode.DRL:
                action = int(agent.predict(obs))
            elif mode == Mode.GA:
                ga    = GAOptimizer(pop_size=30, n_gen=10, seed=seed + ep)
                best  = ga.run(verbose=False)
                m     = ga.get_placement_metrics(best)
                ga_action = 2 if m["sla_penalty"] > 5 else (0 if m["load_imbalance"] < 0.05 else 1)
                action = ga_action
            else:  # HYBRID
                drl_act = int(agent.predict(obs))
                # simple blend: if both agree use that; else prefer scale-out for safety
                action = drl_act if drl_act == ga_action else 2

            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            _accum(ep_m, reward, info)

        _append(metrics, ep_m)
    return _aggregate(metrics)


# ================================================================== helpers
def _empty_metrics():
    return dict(reward=[], sla=[], latency=[], energy=[], vms=[])

def _empty_ep():
    return dict(reward=0.0, sla=0, latency=[], energy=[], vms=[], steps=0)

def _accum(ep, reward, info):
    ep["reward"]  += reward
    ep["sla"]     += int(info.get("sla_violated", False))
    ep["latency"].append(info.get("latency_ms", 0))
    ep["energy"].append(info.get("energy_cost", 0))
    ep["vms"].append(info.get("active_vms", 0))
    ep["steps"]   += 1

def _append(metrics, ep):
    metrics["reward"].append(ep["reward"])
    metrics["sla"].append(ep["sla"])
    metrics["latency"].append(float(np.mean(ep["latency"])))
    metrics["energy"].append(float(np.mean(ep["energy"])))
    metrics["vms"].append(float(np.mean(ep["vms"])))

def _aggregate(metrics):
    return {k: float(np.mean(v)) for k, v in metrics.items()}


# ================================================================== plotting
def plot_comparison(results: dict, save=True):
    """
    results = {"Threshold": {...}, "GA-only": {...}, "DRL-only": {...}, "Hybrid": {...}}
    """
    methods = list(results.keys())
    kpis    = ["sla", "energy", "latency", "reward"]
    labels  = ["SLA violations", "Energy cost (W·step)", "Avg latency (ms)", "Total reward"]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    palette   = sns.color_palette("muted", len(methods))

    for ax, kpi, label in zip(axes, kpis, labels):
        vals   = [results[m][kpi] for m in methods]
        colors = palette
        bars   = ax.bar(methods, vals, color=colors, edgecolor="white", linewidth=0.8)
        ax.set_title(label, fontsize=12, fontweight="bold")
        ax.set_ylabel(label)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=15, ha="right", fontsize=9)
        # annotate bars
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() * 1.01,
                f"{val:.2f}", ha="center", va="bottom", fontsize=8
            )

    fig.suptitle("Hybrid DRL–GA vs Baselines", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()

    if save:
        path = os.path.join(RESULTS_DIR, "comparison_bar.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Plot saved → {path}")
    plt.close(fig)


def plot_training_curve(rewards: list, label="PPO", save=True):
    fig, ax = plt.subplots(figsize=(9, 4))
    window  = max(1, len(rewards) // 20)
    smooth  = pd.Series(rewards).rolling(window, min_periods=1).mean()
    ax.plot(rewards, alpha=0.3, label="raw", linewidth=0.8)
    ax.plot(smooth,  label=f"smoothed (w={window})", linewidth=2)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Total reward")
    ax.set_title(f"Training curve — {label}")
    ax.legend()
    fig.tight_layout()
    if save:
        path = os.path.join(RESULTS_DIR, "training_curve.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Plot saved → {path}")
    plt.close(fig)


def save_results_csv(results: dict):
    df   = pd.DataFrame(results).T
    path = os.path.join(RESULTS_DIR, "comparison_results.csv")
    df.to_csv(path)
    print(f"Results CSV saved → {path}")
    print(df.round(4).to_string())
    return df


# ================================================================== main entry
def run_full_evaluation(agent, trace, n_episodes=10, seed=42, eval_trace=None):
    """
    eval_trace : optional separate trace used for evaluation.
                 If None, the training trace is reused (same distribution).
                 Pass a harder trace to test out-of-distribution generalisation.
    """
    et = eval_trace if eval_trace is not None else trace
    if eval_trace is not None:
        print(f"  [Eval trace] CPU mean={et[:,0].mean():.3f}  "
              f"max={et[:,0].max():.3f}  (harder than training trace)")

    print("=" * 55)
    print("Running Threshold baseline …")
    r_thresh = run_threshold_policy(et, n_episodes=n_episodes, seed=seed)

    print("Running GA-only baseline …")
    r_ga     = run_ga_only_policy(et, n_episodes=n_episodes, seed=seed)

    print("Running DRL-only baseline …")
    r_drl    = run_drl_only_policy(agent, et, n_episodes=n_episodes, seed=seed)

    print("Running Hybrid DRL-GA (proposed) …")
    r_hybrid = run_hybrid_policy(agent, et, n_episodes=n_episodes, seed=seed)

    results = {
        "Threshold": r_thresh,
        "GA-only":   r_ga,
        "DRL-only":  r_drl,
        "Hybrid":    r_hybrid,
    }

    df = save_results_csv(results)
    plot_comparison(results)
    print("=" * 55)
    return results, df


if __name__ == "__main__":
    from agents.drl_agent import DRLAgent
    trace = generate_google_trace_like(n_steps=1000)

    agent = DRLAgent(workload_trace=trace, n_envs=2)
    agent.train(total_timesteps=20_000)

    run_full_evaluation(agent, trace, n_episodes=5)
