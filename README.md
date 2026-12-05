# 🚀 Lunar Lander RL AI Studio

[![Live Demo](https://img.shields.io/badge/Live_Demo-Launch_Studio-00e5ff?style=for-the-badge&logo=render&logoColor=white)](https://lunar-lander-rl-studio.onrender.com)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Stable-Baselines3](https://img.shields.io/badge/RL-PPO_/_Stable--Baselines3-ff6f00?style=for-the-badge)](https://stable-baselines3.readthedocs.io/)
[![Gymnasium Box2D](https://img.shields.io/badge/Environment-LunarLander--v3-6c63ff?style=for-the-badge)](https://gymnasium.farama.org/environments/box2d/lunar_lander/)

An interactive, browser-based **Reinforcement Learning Observatory & Control Studio** built around OpenAI Gymnasium's `LunarLander-v3` Box2D physics environment and Proximal Policy Optimization (`PPO`). Explore how an autonomous spacecraft learns to stabilize, conserve fuel, and land smoothly between the target flags—with zero local setup required.

### 🌐 Live Application
👉 **Open Lunar Lander RL AI Studio:** [https://lunar-lander-rl-studio.onrender.com](https://lunar-lander-rl-studio.onrender.com)

> **Note:** Hosted on Render's free cloud tier—if the service has been idle, the first page load may take ~50 seconds to wake up. Once active, all simulations and telemetry respond in real time.

---

## ✨ Key Features

- **Live Physics Viewport & Telemetry HUD:** Real-time visualization of the lunar module's descent, thruster firings (`No-op`, `Left`, `Main`, `Right`), velocity vectors, tilt angle, and landing pad alignment.
- **Reward Shaping Visualizer:** Frame-by-frame breakdown of dense shaping signals (`+ closer`, `+ slowing down`, `+ upright`, `+ leg contact`), fuel penalties (`- fuel`), and terminal landing rewards (`+100` safe landing / `-100` crash) alongside the cumulative episode `SCORE`.
- **Milestone Progression (`#1` → `#500` → `#3,000`):** Compare an untrained baseline and saved training checkpoints side by side:
  - **Episode `#1`:** Uncoordinated thruster bursts and early erratic crash.
  - **Episode `#500`:** Intermediate attitude stabilization and partial descent control.
  - **Episode `#3,000`:** Converged `MlpPolicy` agent executing smooth, fuel-efficient precision landings.
- **Interactive Stepping & Policy Inspection:** Inspect the 8-dimensional continuous state vector, discrete action probabilities, and cumulative reward curves directly in the browser.

---

## 🧠 Background & How It Works

### 1. Environment Dynamics (`LunarLander-v3`)
The simulation runs on a 2D rigid-body Box2D physics engine where the agent controls a lunar descent module navigating toward a landing pad at coordinates `(0, 0)`:

| Component | Specification |
| :--- | :--- |
| **Observation Space (8D Continuous)** | Horizontal position $x$, vertical altitude $y$, horizontal velocity $v_x$, vertical velocity $v_y$, hull angle $\theta$, angular velocity $\omega$, left leg contact flag, and right leg contact flag. |
| **Action Space (4 Discrete)** | `0`: Do nothing (No-op) · `1`: Fire left orientation engine · `2`: Fire main bottom engine · `3`: Fire right orientation engine. |
| **Reward Structure** | Moving toward the pad and slowing down yields positive shaping rewards; firing the main engine costs `-0.3` per frame (side thrusters `-0.03`); landing leg contact adds `+10` per leg; coming to rest safely awards `+100`, while crashing penalizes `-100`. |

### 2. Reinforcement Learning Algorithm (`PPO`)
The control policy is trained using **Proximal Policy Optimization (`PPO`)** via `stable-baselines3` with an Actor-Critic Multi-Layer Perceptron (`MlpPolicy`):
- **Actor Network:** Maps the 8D telemetry state vector into a categorical probability distribution over the 4 thruster actions.
- **Critic Network:** Estimates the state-value function $V(s)$ to compute Generalized Advantage Estimates (GAE), stabilizing policy updates through clipped surrogate objective optimization.

---

## 🔄 End-to-End Project Workflow

```text
┌─────────────────────────┐      ┌──────────────────────────┐      ┌──────────────────────────┐
│  1. Physics & RL Engine │ ───▶ │  2. Precomputed Artifacts│ ───▶ │  3. FastAPI REST Server  │
│  Gymnasium LunarLander  │      │  models/ (PPO .zip)      │      │  backend/server.py       │
│  + SB3 PPO MlpPolicy    │      │  runs/ (JSON rollouts)   │      │  Serves UI + Telemetry   │
└─────────────────────────┘      └──────────────────────────┘      └────────────┬─────────────┘
                                                                                │
                                                                                ▼
┌─────────────────────────┐      ┌──────────────────────────┐      ┌──────────────────────────┐
│  6. Cloud Deployment    │ ◀─── │  5. Interactive Frontend │ ◀─── │  4. Frame-by-Frame Stream│
│  Render (Python 3.12.8) │      │  HTML5 Canvas + JS HUD   │      │  State, Actions, Rewards │
│  Public HTTPS URL       │      │  Milestone Replay Controls │      │  & Cumulative Score Curve│
└─────────────────────────┘      └──────────────────────────┘      └──────────────────────────┘
