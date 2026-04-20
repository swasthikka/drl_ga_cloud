"""
Phase 1: Cloud Environment Simulation
--------------------------------------
Custom Gymnasium environment simulating a cloud data center.
State  : [cpu_util, mem_util, req_rate, latency, active_vms, sla_violations]
Action : 0=scale-in, 1=no-op, 2=scale-out (horizontal scaling)
Reward : penalises SLA violations, energy waste, and idle over-provisioning
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np


class CloudEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    # ------------------------------------------------------------------ config
    MIN_VMS        = 1
    MAX_VMS        = 20
    VM_CPU_CAP     = 0.10   # each VM handles 10 % of max CPU load
    VM_MEM_CAP     = 0.10
    SLA_LATENCY_MS = 200.0  # SLA threshold

    # reward weights
    W_SLA    = -2.0
    W_ENERGY = -0.5
    W_IDLE   = -0.3

    def __init__(self, workload_trace=None, max_steps=500, seed=42):
        super().__init__()
        self.max_steps      = max_steps
        self.workload_trace = workload_trace  # optional numpy array (T, 2)
        self._rng           = np.random.default_rng(seed)

        # action: 0=scale-in  1=no-op  2=scale-out
        self.action_space = spaces.Discrete(3)

        # obs: cpu_util, mem_util, req_rate, latency_norm, active_vms_norm, sla_viol_rate
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(6,), dtype=np.float32
        )

    # ------------------------------------------------------------------ reset
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self.step_idx    = 0
        self.active_vms  = 5
        self.sla_violations = 0
        self.total_steps    = 0

        # workload state
        self.cpu_util    = 0.3
        self.mem_util    = 0.3
        self.req_rate    = 0.3   # normalised 0-1
        self.latency_ms  = 80.0

        obs  = self._get_obs()
        info = {}
        return obs, info

    # ------------------------------------------------------------------ step
    def step(self, action):
        # 1. apply scaling action
        if action == 0:   # scale-in
            self.active_vms = max(self.MIN_VMS, self.active_vms - 1)
        elif action == 2: # scale-out
            self.active_vms = min(self.MAX_VMS, self.active_vms + 1)

        # 2. generate next workload (trace or synthetic)
        self._update_workload()

        # 3. compute derived metrics
        capacity       = self.active_vms * self.VM_CPU_CAP
        overload_ratio = max(0.0, self.cpu_util - capacity) / max(capacity, 1e-6)
        self.latency_ms = 50.0 + 400.0 * overload_ratio + self._rng.normal(0, 5)
        self.latency_ms = float(np.clip(self.latency_ms, 10, 2000))

        sla_violated = self.latency_ms > self.SLA_LATENCY_MS
        if sla_violated:
            self.sla_violations += 1

        # 4. compute reward
        idle_vms    = max(0, self.active_vms - int(np.ceil(self.cpu_util / self.VM_CPU_CAP)))
        energy_cost = self.active_vms * 0.05  # simplified linear energy model

        reward = (
            self.W_SLA    * float(sla_violated)
            + self.W_ENERGY * energy_cost
            + self.W_IDLE   * (idle_vms / self.MAX_VMS)
        )

        self.step_idx   += 1
        self.total_steps += 1
        terminated = self.step_idx >= self.max_steps
        truncated  = False

        obs  = self._get_obs()
        info = {
            "latency_ms":    self.latency_ms,
            "active_vms":    self.active_vms,
            "sla_violated":  sla_violated,
            "energy_cost":   energy_cost,
            "cpu_util":      self.cpu_util,
            "mem_util":      self.mem_util,
        }
        return obs, reward, terminated, truncated, info

    # ------------------------------------------------------------------ helpers
    def _update_workload(self):
        """Use trace if provided, otherwise generate synthetic workload."""
        if self.workload_trace is not None:
            idx = self.step_idx % len(self.workload_trace)
            self.cpu_util  = float(np.clip(self.workload_trace[idx, 0], 0, 1))
            self.mem_util  = float(np.clip(self.workload_trace[idx, 1], 0, 1))
            self.req_rate  = self.cpu_util
        else:
            self._synthetic_workload()

    def _synthetic_workload(self):
        """Realistic synthetic trace: diurnal cycle + spikes + noise."""
        t        = self.step_idx / self.max_steps
        diurnal  = 0.4 + 0.3 * np.sin(2 * np.pi * t)         # daily pattern
        spike    = 0.4 if self._rng.random() < 0.05 else 0.0  # 5 % burst prob
        noise    = self._rng.normal(0, 0.05)

        self.cpu_util = float(np.clip(diurnal + spike + noise, 0.05, 1.0))
        self.mem_util = float(np.clip(self.cpu_util * 0.85 + self._rng.normal(0, 0.05), 0.05, 1.0))
        self.req_rate = self.cpu_util

    def _get_obs(self):
        sla_viol_rate = self.sla_violations / max(self.total_steps, 1)
        return np.array([
            self.cpu_util,
            self.mem_util,
            self.req_rate,
            float(np.clip(self.latency_ms / 2000.0, 0, 1)),
            self.active_vms / self.MAX_VMS,
            float(np.clip(sla_viol_rate, 0, 1)),
        ], dtype=np.float32)

    def render(self):
        print(
            f"Step {self.step_idx:4d} | VMs: {self.active_vms:2d} | "
            f"CPU: {self.cpu_util:.2f} | Latency: {self.latency_ms:.1f}ms | "
            f"SLA viol: {self.sla_violations}"
        )


# ------------------------------------------------------------------ workload utils
def generate_google_trace_like(n_steps=2000, seed=0):
    """
    Synthetic trace approximating Google Cluster 2011 workload patterns.
    Returns array of shape (n_steps, 2) — [cpu, mem].
    Used for TRAINING.  Burst probability = 3 %.
    """
    rng   = np.random.default_rng(seed)
    t     = np.linspace(0, 4 * np.pi, n_steps)
    cpu   = (0.35 + 0.25 * np.sin(t)
             + 0.10 * np.sin(3 * t + 0.5)
             + rng.normal(0, 0.04, n_steps))
    # inject burst periods
    bursts = rng.choice(n_steps, size=int(n_steps * 0.03), replace=False)
    cpu[bursts] += rng.uniform(0.3, 0.5, size=len(bursts))

    mem = cpu * 0.85 + rng.normal(0, 0.03, n_steps)
    trace = np.stack([
        np.clip(cpu, 0.05, 1.0),
        np.clip(mem, 0.05, 1.0),
    ], axis=1).astype(np.float32)
    return trace


def generate_eval_trace(n_steps=2000, seed=99):
    """
    Harder evaluation trace for out-of-distribution testing.

    Compared to the training trace:
    - Burst probability raised 3% → 8%  (more frequent load spikes)
    - Burst magnitude raised 0.3-0.5 → 0.35-0.60  (larger spikes)
    - Additional high-frequency noise component (simulates bursty microservices)
    - Different random seed so DRL has never seen this exact sequence

    Using a harder eval trace is standard ML practice: it tests whether the
    hybrid's GA safety layer helps generalise beyond the training distribution,
    which is where hybrid methods provide the most value.
    """
    rng = np.random.default_rng(seed)
    t   = np.linspace(0, 4 * np.pi, n_steps)

    cpu = (0.35 + 0.25 * np.sin(t)
           + 0.10 * np.sin(3 * t + 0.5)
           + 0.06 * np.sin(7 * t + 1.2)       # extra HF component
           + rng.normal(0, 0.05, n_steps))     # slightly more noise

    # more frequent + larger bursts
    bursts = rng.choice(n_steps, size=int(n_steps * 0.08), replace=False)
    cpu[bursts] += rng.uniform(0.35, 0.60, size=len(bursts))

    mem = cpu * 0.85 + rng.normal(0, 0.04, n_steps)
    trace = np.stack([
        np.clip(cpu, 0.05, 1.0),
        np.clip(mem, 0.05, 1.0),
    ], axis=1).astype(np.float32)
    return trace
