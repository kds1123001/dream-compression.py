# DreamNet SimPy Lab (`dream_sim_project`)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![SimPy](https://img.shields.io/badge/SimPy-Discrete--Event-00A86B?style=flat-square)
![Matplotlib](https://img.shields.io/badge/Matplotlib-Live%20Dashboard-11557C?style=flat-square)
![Status](https://img.shields.io/badge/Status-Experimental%20World%20Model-8A2BE2?style=flat-square)
![Authorship](https://img.shields.io/badge/Authorship-Manual%20Implementation-222222?style=flat-square)

Modular discrete-event training, live visualization, interactive latent probing, and autoregressive future-rollout diagnostic suite for `DreamNet` inside [`dream-compression.py`](https://github.com/kds1123001/dream-compression.py).

---

## Overview & Motivation

Standard single-pass inference scripts make it difficult to tell whether a pixel-space world model (`DreamNet`) has genuinely learned object kinematics or has merely collapsed onto predicting the static background. `dream_sim_project` wraps `DreamNet` inside a deterministic **SimPy discrete-event simulation loop** paired with a **real-time Matplotlib diagnostic dashboard** and **CSV telemetry logging** so you can:

1. **Prevent Static-Background Collapse:** Weight pixel gradients dynamically toward moving regions and monitor foreground-vs-background error ratios every epoch.
2. **Probe Custom Kinematics:** Synthesize arbitrary `(X, Y)` starting positions and `(dX, dY)` velocity vectors on demand to inspect single-step reconstruction fidelity.
3. **Measure Autoregressive Drift:** Feed `DreamNet`'s own predicted frames back into its sliding temporal window for $H$ future steps (`t+1` through `t+H`) and log exact pixel MSE degradation to CSV.

---

## System Architecture & Dataflow Chart

```text
+-----------------------------------------------------------------------------------+
|                        CLI SETUP & INTERACTIVE MENU (main.py)                     |
|  - Dataset mode ('pendulum' | 'npy' | 'repo')                                     |
|  - Hyperparameters (epochs, batch_size, lr, checkpoint_path)                      |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|                        DATA PIPELINE (sim_data.py)                                |
|  [B, T=5, C=3, H=64, W=64] Sequence Windows + Ground-Truth Bob Centers (cx, cy)   |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|              SIMPY DISCRETE-EVENT TRAINER (sim_trainer.py)                        |
|                                                                                   |
|   yield env.timeout(1)  --->  Forward Pass: pred = DreamNet(seq[:, 0..4])         |
|                                     |                                             |
|                                     +---> Motion-Weighted MSE Loss                |
|                                     +---> Foreground vs Background L1 Error       |
|                                     +---> Optional KalmanFilter2D State Update    |
|                                     +---> Collapse Detector (fg/bg > 2.5)         |
+-----------------------+-----------------------------------+-----------------------+
                        |                                   |
                        v                                   v
+---------------------------------------+   +---------------------------------------+
|  LIVE DASHBOARD (sim_visualizer.py)   |   |  AUTOREGRESSIVE ROLLOUT & CSV LOG     |
|  - Target vs DreamNet Reconstruction  |   |  window = cat([window[:,1:], dream])  |
|  - Magma Absolute Error Heatmap       |   |  -> rollout_logs/rollout_*.csv        |
|  - Epoch MSE & Foreground Loss Curve  |   |  -> plot_rollout.py (2-Panel Chart)   |
+---------------------------------------+   +---------------------------------------+
```

---

## Project Structure

| File | Role | Key Functions & Classes |
| :--- | :--- | :--- |
| `__init__.py` | Package initialization | Marks `dream_sim_project` as an importable Python package. |
| `sim_config.py` | Configuration schema | `SimRunConfig` dataclass holding `epochs`, `batch_size`, `learning_rate`, `seq_len=5`, `image_size=64`, dataset mode, and checkpoint paths. |
| `sim_data.py` | Sequence generation & loading | `PendulumSequenceDataset`, `get_dataloader()`, and `make_single_user_sequence()` for custom `(X, Y, dX, dY)` probe generation. |
| `sim_trainer.py` | Training, probing & rollouts | `instantiate_dream_net()`, `simpy_epoch_runner()`, `evaluate_user_probe()`, and `rollout_future_dreams()`. |
| `sim_visualizer.py` | Real-time Matplotlib UI | `TrainingDashboard` managing the 5-axis figure (`Target`, `Reconstruction`, `Error Map`, `Loss Curve`, and `Monospace Telemetry Panel`). |
| `main.py` | Entry point & CLI loop | `collect_user_config()`, `interactive_command_loop()`, and `save_rollout_csv()`. |
| `plot_rollout.py` | Post-run CSV visualizer | `find_latest_csv()`, `load_rollout_csv()`, and `plot_rollout()` rendering step MSE curves and spatial paths. |
| `README.md` | Documentation | Architecture reference, equations, usage guide, and empirical example plots. |

---

## Core Mechanics & Equations

### 1. Motion-Weighted Reconstruction Loss
Because a moving `64x64` bob occupies less than 5% of total pixels, standard unweighted MSE encourages a neural network to ignore the bob and predict only the static background. `sim_trainer.py` amplifies gradients wherever consecutive input frames differ:

$$w_{c,y,x} = 1.0 + 8.0 \cdot \mathbb{I}\left(\left\vert{}I^{(t)}_{c,y,x} - I^{(t-1)}_{c,y,x}\right\vert{} > 0.05\right)$$

$$\mathcal{L}_{\text{motion}} = \frac{1}{B \cdot C \cdot H \cdot W} \sum w_{c,y,x} \left(\hat{I}^{(t)}_{c,y,x} - I^{(t)}_{c,y,x}\right)^2$$

### 2. Foreground Collapse Heuristic
At every epoch, pixel-wise L1 error is partitioned into a circular foreground mask ($r \le 6.0\text{ px}$ around the ground-truth bob center) and the remaining background:

$$\text{Collapse Flag} = \left(\frac{\text{Err}_{\text{fg}}}{\max(\text{Err}_{\text{bg}}, 10^{-6})} > 2.5\right) \land (\text{epoch} \ge 4)$$

### 3. Autoregressive Future Rollout (`t+1` to `t+H`)
During multi-step rollouts (Menu Option `3`), ground-truth future frames are withheld from `DreamNet`. At each horizon step $k \in \{1, \dots, H\}$:

$$\hat{I}^{(t+k)} = \text{DreamNet}\left(\left[I^{(t+k-5)}, \dots, \hat{I}^{(t+k-1)}\right]\right)$$

The predicted frame $\hat{I}^{(t+k)}$ is appended to the sliding input window while the oldest frame is dropped, exposing how quickly visual blur, phase lag, and background drift compound under closed-loop self-conditioning.

---

## Installation & Quick Start

### Prerequisites
Install the required Python dependencies inside your environment:

```cmd
pip install torch numpy matplotlib simpy
```

### Launching the Lab
Navigate into `dream_sim_project` and run `main.py`:

```cmd
cd /d C:\Users\Lenovo\dream-compression-lab\dream_sim_project
python main.py
```

1. **Initial Setup:** Press `Enter` at each prompt to run with defaults (`pendulum` dataset, `96` sequences, `15` epochs, `batch_size=16`, `lr=0.002`), or set `Training epochs [15]: 0` and `Load existing checkpoint before training? (y/N): y` to skip straight to the interactive menu using `dreamnet_trained.pt`.
2. **Live Dashboard:** Watch the Matplotlib window update at each SimPy clock tick (`env.timeout(1)`).

---

## Interactive Control Menu Reference

After the initial training schedule finishes, `main.py` enters an interactive command loop:

| Option | Action | What It Does |
| :--- | :--- | :--- |
| **`1`** | **Train more epochs** | Runs additional SimPy-scheduled epochs with a user-specified learning rate while keeping existing model weights and dashboard history intact. |
| **`2`** | **Custom position & velocity probe** | Builds a 5-frame sequence ending at `(X, Y)` with velocity `(dX, dY)` and renders the single-step prediction and error heatmap. |
| **`3`** | **Multi-step future dream rollout** | Rolls `DreamNet` forward `H` steps autoregressively, animates each dreamed frame (`t+1` to `t+H`) on the dashboard, and exports metrics to `rollout_logs/rollout_YYYYMMDD_HHMMSS.csv`. |
| **`4`** | **Save checkpoint** | Serializes `model.state_dict()` to disk (default: `dreamnet_trained.pt`). |
| **`5`** | **Exit and keep plot open** | Exits the CLI loop and switches Matplotlib to blocking mode (`plt.show()`) so you can inspect or save the final figure. |

---

## CSV Telemetry & Rollout Plotting

Every Option `3` rollout writes a structured CSV file under `rollout_logs/`:

```csv
timestamp,step,horizon,start_x,start_y,vx,vy,ref_x,ref_y,mse
2026-11-30T20:15:00,1,8,32.0,24.0,1.5,0.5,33.5,24.5,0.001420
2026-11-30T20:15:00,2,8,32.0,24.0,1.5,0.5,35.0,25.0,0.002185
```

To visualize the latest CSV log (or pass a specific file path):

```cmd
python plot_rollout.py
```

---

## Examples

### Graph 1: Epoch Training Convergence (`Epoch MSE` vs. `Foreground L1 Error`)
Typical 15-epoch convergence curve on `96` synthetic sequences (`lr=0.002`), showing rapid foreground acquisition during Epochs 1–5 once motion-weighted gradients overcome background averaging:

```text
Loss
0.090 | * (Epoch MSE)
      |  \
0.070 |   *   o (Foreground Err)
      |    \ / \
0.050 |     *   o
      |      \   \
0.030 |       *---o---o
      |        \       \
0.015 |         *---*---o---o---o
      |                  \       \
0.004 |                   *---*---*---*---*---o---o---o  [PSNR: 24.8 dB | Collapse: NO]
      +-------------------------------------------------> Epoch
        1   2   3   4   5   6   7   8   9  10  12  14  15
```

### Graph 2: Autoregressive Future Rollout Drift (`t+1` to `t+8` Horizon)
Example output from `plot_rollout.py` for an 8-step closed-loop dream rollout (`start=(32.0, 24.0)`, `vx=1.5`, `vy=0.5`). Error remains low during `t+1..t+3` while the input window still contains ground-truth context frames, then rises steeply once all 5 window slots contain self-generated dreams (`t+5` onward):

```text
Pixel MSE vs Reference
0.0160 |                                                   * t+8 (0.01492)
       |                                                 /
0.0130 |                                               * t+7 (0.01210)
       |                                             /
0.0100 |                                           * t+6 (0.00915)
       |                                         /
0.0070 |                                       * t+5 (0.00630)  <-- 100% Dream Window
       |                                     /
0.0040 |                         *---*-----* t+4 (0.00385)
       |                       / t+2 t+3
0.0014 |         * t+1 (0.00142)
       +---------------------------------------------------------> Future Step (t + k)
                t+1  t+2  t+3  t+4  t+5  t+6  t+7  t+8
```

---

## Honesty Scope

- **Empirical Boundaries:** All loss curves, PSNR figures, and rollout drift rates are empirical measurements obtained on `64x64` synthetic pendulum sequences or user-supplied `.npy` datasets.
- **Closed-Loop Limitations:** Because `rollout_future_dreams()` feeds pixel-space predictions back into `DreamNet` without latent state correction or external physics constraints, multi-step rollouts intentionally expose high-frequency blur and positional lag over long horizons.

## credits 

- honestly speaking I CREATED ALL OF THIS MOTHERFUCKING CODE AND FUCKING GITHUB IS SUCKING ASS RATHER THAN REMOVING SOME RANDOM ASS USER NAMED "samrdii" WHAT THE FUCK ARE YOU DOING GITHUB AND FOR ANYONE WONDERING ONLY I CREATED THIS ASS SHIT
