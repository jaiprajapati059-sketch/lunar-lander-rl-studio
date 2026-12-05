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

## 📸 Studio Preview

### Live Simulation Viewport & Telemetry HUD
![Lunar Lander RL AI Studio Viewport](https://raw.githubusercontent.com/jaiprajapati059-sketch/lunar-lander-rl-studio/main/studio-viewport.png.png)

### Convergence Milestones (`#1` → `#500` → `#3,000`) & PPO Score Progression
![Convergence Milestones and PPO Training Progression](https://raw.githubusercontent.com/jaiprajapati059-sketch/lunar-lander-rl-studio/main/studio-milestones.png.png)

---

## ✨ Key Features

- **Live Physics Viewport & Telemetry HUD:** Real-time visualization of the lunar module's descent, thruster firings (`No-op`, `Left`, `Main`, `Right`), velocity vectors, tilt angle, and landing pad alignment.
- **Reward Shaping Visualizer:** Frame-by-frame breakdown of dense shaping signals (`+ closer`, `+ slowing down`, `+ upright`, `+ leg contact`), fuel penalties (`- fuel`), and terminal landing rewards (`+100` safe landing / `-100` crash) alongside the cumulative episode `SCORE`.
- **Milestone Progression (`#1` → `#500` → `#3,000`):** Compare saved training checkpoints side by side:
  - **Episode `#1` (`-107.1`):** Erratic early crash from uncoordinated random initial weights.
  - **Episode `#500` (`+21.0`):** Attitude stabilization and descent braking near the pad.
  - **Episode `#3,000` (`+240.8`):** Converged `MlpPolicy` agent executing smooth, fuel-efficient precision landings (`≥ +200` solved threshold).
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
```

1. **Simulation & Policy Execution (`backend/rl_engine.py`):** Initializes `LunarLander-v3` in headless mode, loads trained `PPO` checkpoints from `models/`, steps through environment physics, and extracts per-frame telemetry and decomposed reward signals.
2. **Milestone Artifact Persistence (`models/` & `runs/`):** Stores serialized `PPO` policy checkpoints alongside pre-generated JSON rollout trajectories (`milestone_1.json`, `milestone_500.json`, `milestone_3000.json`, and `training_history.json`) for instant playback without GPU overhead.
3. **API & Static Asset Serving (`backend/server.py`):** Exposes FastAPI endpoints to fetch milestone rollouts, run live policy steps, and serve the frontend application over HTTP.
4. **Interactive Studio UI (`frontend/`):** Renders the lander physics canvas, thruster plumes, live state gauges, reward-shaping breakdown bars, and episode score chart in a dark-slate mission-control interface.
5. **Cloud Hosting (`Render`):** Deployed continuously from `main` using Python `3.12.8` (`.python-version`) and Uvicorn (`uvicorn backend.server:app --host 0.0.0.0 --port $PORT`) so anyone can test the model directly online.

---

## 📁 Repository Structure

```text
lunar-lander-rl-studio/
├── backend/
│   ├── __init__.py
│   ├── rl_engine.py          # Gymnasium LunarLander-v3 wrapper, PPO inference & reward decomposition
│   └── server.py             # FastAPI backend serving API routes and frontend assets
├── frontend/
│   ├── index.html            # Mission-control studio layout
│   ├── styles.css            # Dark-slate telemetry UI styling
│   └── app.js                # Canvas renderer, playback engine & live score/reward charts
├── models/                   # Saved Stable-Baselines3 PPO milestone checkpoints
├── runs/                     # Pre-generated rollout trajectories (#1, #500, #3,000) & training curve
├── .python-version           # Pins Python 3.12.8 for cloud wheel compatibility
├── requirements.txt          # Python dependencies (Gymnasium Box2D, SB3, FastAPI, Uvicorn)
├── studio-viewport.png       # Live simulation canvas & telemetry HUD preview
├── studio-milestones.png     # Convergence milestones & PPO training score progression preview
└── README.md                 # Project documentation
```

---

## 🛠️ Tech Stack

- **Reinforcement Learning & Physics:** Python 3.12, Gymnasium (`LunarLander-v3`, Box2D), Stable-Baselines3 (`PPO`), NumPy
- **Backend & API:** FastAPI, Uvicorn, Jinja2
- **Frontend:** Vanilla JavaScript (ES6+), HTML5 Canvas, CSS3
- **Deployment:** GitHub + Render Cloud Web Service

---

## 💻 Optional Local Setup

No local installation is needed—use the [live hosted studio](https://lunar-lander-rl-studio.onrender.com) directly in your browser. If you ever wish to run or extend it locally:

```bash
git clone [https://github.com/jaiprajapati059-sketch/lunar-lander-rl-studio.git](https://github.com/jaiprajapati059-sketch/lunar-lander-rl-studio.git)
cd lunar-lander-rl-studio
python -m venv .venv
# Windows: .\.venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

---

Built by **[Jai Prajapati](https://github.com/jaiprajapati059-sketch)**
