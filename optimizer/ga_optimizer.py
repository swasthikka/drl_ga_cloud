"""
Phase 3: GA-Based VM Placement Optimizer
-----------------------------------------
Uses DEAP to evolve VM-to-host mappings.
Chromosome : list of length n_vms, each gene = host index (0..n_hosts-1)
Fitness    : minimise [energy_cost, sla_penalty, load_imbalance]  (multi-obj)
"""

import numpy as np
import random
from deap import base, creator, tools, algorithms


# ------------------------------------------------------------------ problem setup
N_VMS   = 20    # total VMs to place
N_HOSTS = 8     # physical machines

# Host capacities (CPU cores, RAM GB)
HOST_CPU = np.array([16, 16, 32, 32, 8, 8, 64, 64], dtype=float)
HOST_RAM = np.array([64, 64, 128, 128, 32, 32, 256, 256], dtype=float)

# VM requirements sampled once; call reset_vm_requirements() to regenerate
_rng = np.random.default_rng(0)
VM_CPU_REQ = _rng.uniform(0.5, 4.0, N_VMS)
VM_RAM_REQ = _rng.uniform(1.0, 16.0, N_VMS)

# Energy model: idle + dynamic power per host (Watts)
HOST_IDLE_POWER    = np.array([100, 100, 150, 150, 80, 80, 200, 200], dtype=float)
HOST_DYNAMIC_POWER = np.array([200, 200, 300, 300, 150, 150, 400, 400], dtype=float)

POP_SIZE   = 100
N_GEN      = 50
CX_PROB    = 0.7
MUT_PROB   = 0.2
TOURNEY_K  = 3


def reset_vm_requirements(n_vms=N_VMS, seed=0):
    global VM_CPU_REQ, VM_RAM_REQ, N_VMS
    N_VMS = n_vms
    rng = np.random.default_rng(seed)
    VM_CPU_REQ = rng.uniform(0.5, 4.0, n_vms)
    VM_RAM_REQ = rng.uniform(1.0, 16.0, n_vms)


# ------------------------------------------------------------------ fitness
def evaluate_placement(chromosome):
    """
    Returns (energy_cost, sla_penalty, load_imbalance) — all to minimise.
    """
    host_cpu_used = np.zeros(N_HOSTS)
    host_ram_used = np.zeros(N_HOSTS)

    for vm_idx, host_idx in enumerate(chromosome):
        host_cpu_used[host_idx] += VM_CPU_REQ[vm_idx]
        host_ram_used[host_idx] += VM_RAM_REQ[vm_idx]

    # SLA: penalise hosts exceeding capacity
    cpu_overload = np.maximum(0, host_cpu_used - HOST_CPU)
    ram_overload = np.maximum(0, host_ram_used - HOST_RAM)
    sla_penalty  = float(np.sum(cpu_overload) + np.sum(ram_overload))

    # Energy: idle cost for active hosts + dynamic based on utilisation
    active = host_cpu_used > 0
    cpu_util = np.minimum(host_cpu_used / HOST_CPU, 1.0)
    energy_cost = float(
        np.sum(HOST_IDLE_POWER[active])
        + np.sum(HOST_DYNAMIC_POWER * cpu_util)
    )

    # Load imbalance: std-dev of CPU utilisation across active hosts
    utils = cpu_util[active]
    imbalance = float(np.std(utils)) if len(utils) > 1 else 0.0

    return energy_cost, sla_penalty, imbalance


# ------------------------------------------------------------------ DEAP setup
def _build_toolbox():
    # avoid duplicate creator entries when module is reloaded
    if "FitnessMin3" not in creator.__dict__:
        creator.create("FitnessMin3", base.Fitness, weights=(-1.0, -1.0, -1.0))
    if "Individual" not in creator.__dict__:
        creator.create("Individual", list, fitness=creator.FitnessMin3)

    tb = base.Toolbox()
    tb.register("gene",       random.randint, 0, N_HOSTS - 1)
    tb.register("individual", tools.initRepeat, creator.Individual, tb.gene, n=N_VMS)
    tb.register("population", tools.initRepeat, list, tb.individual)

    tb.register("evaluate",  evaluate_placement)
    tb.register("mate",      tools.cxTwoPoint)
    tb.register("mutate",    tools.mutUniformInt, low=0, up=N_HOSTS - 1, indpb=0.1)
    tb.register("select",    tools.selTournament, tournsize=TOURNEY_K)
    return tb


# ------------------------------------------------------------------ GA optimizer
class GAOptimizer:
    def __init__(self, pop_size=POP_SIZE, n_gen=N_GEN, seed=42):
        self.pop_size = pop_size
        self.n_gen    = n_gen
        random.seed(seed)
        np.random.seed(seed)
        self.toolbox     = _build_toolbox()
        self.best_ind    = None
        self.logbook     = None
        self.pareto_front = None

    # ------------------------------------------------------------------ run
    def run(self, verbose=True):
        pop  = self.toolbox.population(n=self.pop_size)
        hof  = tools.ParetoFront()

        stats = tools.Statistics(lambda ind: ind.fitness.values)
        stats.register("avg", lambda x: [float(np.mean([v[i] for v in x])) for i in range(3)])
        stats.register("min", lambda x: [float(np.min([v[i] for v in x]))  for i in range(3)])

        pop, log = algorithms.eaMuPlusLambda(
            pop,
            self.toolbox,
            mu       = self.pop_size,
            lambda_  = self.pop_size,
            cxpb     = CX_PROB,
            mutpb    = MUT_PROB,
            ngen     = self.n_gen,
            stats    = stats,
            halloffame= hof,
            verbose  = verbose,
        )

        self.logbook      = log
        self.pareto_front = hof
        # pick best by energy (index 0) among pareto-optimal solutions
        self.best_ind     = min(hof, key=lambda ind: ind.fitness.values[0])

        if verbose:
            e, s, b = self.best_ind.fitness.values
            print(f"\nBest placement → energy={e:.1f}W  sla_penalty={s:.2f}  imbalance={b:.4f}")

        return self.best_ind

    # ------------------------------------------------------------------ action helper
    def get_action(self, obs) -> int:
        """
        Return a scaling action derived purely from the current observation.

        IMPORTANT: GA placement metrics (sla_penalty, energy_cost) reflect
        VM-to-HOST packing quality — a completely separate concern from whether
        we need more or fewer VMs.  Using placement metrics here caused the
        method to always return scale-out (placement sla_penalty is always ~158).
        This method uses observation signals only.

        obs: [cpu_util, mem_util, req_rate, lat_norm, vms_norm, sla_rate]
        Returns 0=scale-in, 1=no-op, 2=scale-out.
        """
        cpu_util = float(obs[0]) if hasattr(obs, "__len__") else float(obs)
        sla_rate = float(obs[5]) if (hasattr(obs, "__len__") and len(obs) > 5) else 0.0
        lat_norm = float(obs[3]) if (hasattr(obs, "__len__") and len(obs) > 3) else 0.1
        vms_norm = float(obs[4]) if (hasattr(obs, "__len__") and len(obs) > 4) else 0.25

        if cpu_util > 0.70 or sla_rate > 0.03 or lat_norm > 0.60:
            return 2   # scale-out: system under stress
        if cpu_util < 0.25 and sla_rate < 0.01 and vms_norm > 0.20:
            return 0   # scale-in: over-provisioned and stable
        return 1       # no-op: balanced

    # ------------------------------------------------------------------ metrics
    def get_placement_metrics(self, chromosome=None):
        if chromosome is None:
            chromosome = self.best_ind
        e, s, b = evaluate_placement(chromosome)
        return {"energy_cost": e, "sla_penalty": s, "load_imbalance": b}

    # ------------------------------------------------------------------ state-action pairs (Phase 5)
    def extract_state_action_pairs(self, env_snapshots, chromosome=None):
        """
        Convert GA placement to (obs, action) pairs for DRL pretraining.
        env_snapshots : list of obs vectors from the cloud env
        chromosome    : best GA solution
        """
        if chromosome is None:
            chromosome = self.best_ind

        e, s, b = evaluate_placement(chromosome)
        # derive implied scaling action from placement quality
        if s > 5.0:
            implied_action = 2  # scale-out (over-loaded)
        elif b < 0.1 and e > 1500:
            implied_action = 0  # scale-in (over-provisioned)
        else:
            implied_action = 1  # no-op (balanced)

        obs_arr = np.array(env_snapshots, dtype=np.float32)
        act_arr = np.full(len(obs_arr), implied_action, dtype=np.int64)
        return obs_arr, act_arr


# ------------------------------------------------------------------ quick test
if __name__ == "__main__":
    ga = GAOptimizer(pop_size=60, n_gen=30)
    best = ga.run(verbose=True)
    print("\nPlacement metrics:", ga.get_placement_metrics())
    print("First 10 VM→host:", best[:10])
