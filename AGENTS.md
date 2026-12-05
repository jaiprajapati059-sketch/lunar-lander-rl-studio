# Lunar Lander RL AI Studio — Project Conventions & Architecture

## Overview
Local interactive Reinforcement Learning studio that trains and visualizes an autonomous `PPO` (`MlpPolicy`) policy on Farama Gymnasium's `LunarLander-v3` environment without hardcoded flight rules.

## Repository Layout
- `backend/rl_engine.py`: Wraps `gymnasium.make("LunarLander-v3")`, exposes configurable gravity/main-engine thrust parameters, computes exact step-level reward-shaping decomposition, captures neural network layer activations from `PPO("MlpPolicy", env)`, manages background training runs, and records/loads `#1`, `#500`, `#3,000`, and custom checkpoints + JSON episode rollouts.
- `backend/server.py`: FastAPI application serving the static frontend, REST APIs for simulation step/reset/checkpoint/training control, and Server-Sent Events (SSE) / WebSocket telemetry streams.
- `frontend/index.html`, `frontend/styles.css`, `frontend/app.js`: Dark-slate telemetry & motion-sketch UI with live canvas physics renderer (thruster plumes, gravity/thrust vectors, terrain & pad markers), `MlpPolicy` neural network activation flow diagram, frame-by-frame reward-shaping breakdown inspector, milestone playback (`#1`, `#500`, `#3,000`), live score progression chart, and Quick-Start setup modal.
- `models/`: Saved Stable-Baselines3 `.zip` checkpoints (`milestone_1.zip`, `milestone_500.zip`, `milestone_3000.zip`, and custom saves).
- `runs/`: Persisted JSON episode rollouts, telemetry histories, and training score curves.

## RL & Physics Conventions (`LunarLander-v3`)
- **Observation vector (8 floats):**
  `[x, y, vx, vy, angle, angular_velocity, left_leg_contact, right_leg_contact]`
  - Position `(x, y)` normalized relative to landing pad `(0, 0)`
  - Velocity `(vx, vy)`
  - Tilt `angle` (radians) and `angular_velocity`
  - Leg ground-contact flags (`0.0` or `1.0`)
- **Discrete actions (4):**
  - `0`: Do nothing (coast)
  - `1`: Fire left orientation engine
  - `2`: Fire main bottom engine
  - `3`: Fire right orientation engine
- **Reward Shaping Decomposition (per Gymnasium `LunarLander-v3`):**
  - Shaping potential `Phi(s) = -100 * sqrt(x^2 + y^2) - 100 * sqrt(vx^2 + vy^2) - 100 * abs(angle) + 10 * left_leg + 10 * right_leg`
  - Step shaping delta `Delta Phi = Phi(s_t) - Phi(s_{t-1})` decomposed into:
    - `closer` (`-100 * delta(sqrt(x^2 + y^2))`)
    - `slowing_down` (`-100 * delta(sqrt(vx^2 + vy^2))`)
    - `upright` (`-100 * delta(abs(angle))`)
    - `leg_contact` (`+10 * delta(left_leg + right_leg)`)
  - `fuel_penalty`: `-0.30` per main engine firing, `-0.03` per side orientation thruster firing
  - `terminal_reward`: `+100` safe rest/landing (or `+200` full stop bonus / `-100` crash)

## Local Commands (Windows PowerShell)
```powershell
# Activate / use local venv
.\.venv\Scripts\python.exe -m uvicorn backend.server:app --host 127.0.0.1 --port 8000 --reload

# Generate or refresh baseline milestone checkpoints & rollouts (#1, #500, #3,000)
.\.venv\Scripts\python.exe -m backend.rl_engine --bootstrap
```

## Verification Rules
- Always verify with the `.venv` interpreter (`.\.venv\Scripts\python.exe`).
- Keep simulation step APIs deterministic when seeded and safe against concurrent training/playback access via locks.
- Verify backend REST + SSE endpoints and inspect the live UI in the browser for console errors, overflow issues, and interactive controls.
