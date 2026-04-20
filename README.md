# Hybrid DRL–GA Cloud Autoscaling Framework

Implementation of the paper:  
**"A Hybrid DRL–GA Framework for Adaptive Autoscaling and Energy-Efficient VM Placement in Cloud Systems"**

---

## Project Structure

```
drl_ga_cloud/
│
├── env/
│   └── cloud_env.py          # Phase 1 — Gymnasium cloud simulation
│
├── agents/
│   └── drl_agent.py          # Phase 2 — PPO DRL autoscaling agent
│
├── optimizer/
│   └── ga_optimizer.py       # Phase 3 — DEAP Genetic Algorithm (VM placement)
│
├── controller/
│   └── meta_controller.py    # Phase 4 — Dynamic arbitration logic
│
├── transfer/
│   └── knowledge_transfer.py # Phase 5 — GA-to-DRL pretraining pipeline
│
├── evaluation/
│   └── evaluator.py          # Phase 6 — Baselines + plots + CSV export
│
├── results/                  # Auto-generated plots and CSV
├── logs/                     # TensorBoard logs
├── checkpoints/              # Saved model weights
│
├── main.py                   # Master runner (all phases)
├── requirements.txt
└── setup_windows.bat         # One-click Windows setup
```

---

## Setup (Windows)

### Option A — One-click (recommended)
```
Double-click setup_windows.bat
```

### Option B — Manual
```bash
# 1. Open Command Prompt or PowerShell in this folder
python -m venv venv
venv\Scripts\activate

# 2. Install packages
pip install -r requirements.txt

# 3. Verify
python -c "import gymnasium, stable_baselines3, torch, deap; print('OK')"
```

**Requires Python 3.10 or 3.11.** Download from https://python.org

---

## Running

Always activate the virtual environment first:
```bash
venv\Scripts\activate
```

### Quick smoke-test (~3 min)
```bash
python main.py --quick
```
Use this to verify everything works before the full run.

### Full research run (~30–60 min depending on CPU)
```bash
python main.py
```

### Skip GA pretraining (faster iteration)
```bash
python main.py --skip-pretrain
```

### Run individual phases
```bash
python env/cloud_env.py          # test environment only
python optimizer/ga_optimizer.py  # test GA only
python agents/drl_agent.py        # train DRL only (50k steps)
python evaluation/evaluator.py    # run evaluation with a quick-trained agent
```

---

## Monitor Training (TensorBoard)

In a second terminal (with venv activated):
```bash
tensorboard --logdir logs
```
Open **http://localhost:6006** in your browser.

You will see:
- `rollout/ep_rew_mean` — reward over training
- `cloud/sla_violation_rate` — SLA violations per rollout
- `cloud/avg_energy_cost` — energy usage

---

## Outputs

After a full run, check:

| File | Description |
|------|-------------|
| `results/comparison_bar.png` | Bar chart: Hybrid vs 3 baselines |
| `results/comparison_results.csv` | Raw numbers for your paper table |
| `checkpoints/best_model.zip` | Best PPO weights (by eval reward) |
| `logs/` | TensorBoard event files |

---

## Key Hyperparameters

| Parameter | Default | Where to change |
|-----------|---------|-----------------|
| DRL timesteps | 200,000 | `main.py` → `DRL_STEPS` |
| GA population | 100 | `main.py` → `GA_POP` |
| GA generations | 50 | `main.py` → `GA_GEN` |
| PPO learning rate | 3e-4 | `agents/drl_agent.py` |
| SLA latency threshold | 200ms | `env/cloud_env.py` |
| Meta-controller variance threshold | 0.015 | `controller/meta_controller.py` |

---

## Citation

If you use this code, please cite the paper this is based on.
