# Lunar Lander RL AI Studio

A local, interactive **Reinforcement Learning Studio & Physics Simulation App** that trains and visualizes an autonomous neural network policy (`PPO` with `MlpPolicy`) on Farama Gymnasium's **`LunarLander-v3`** environment.

## Features
- **Live Box2D Physics Simulation (`LunarLander-v3`):** Play/Pause, Step Frame, `1x` / `2x` / `5x` playback speed, adjustable gravity (`-12.0` to `-2.0` m/s²) and thrust inspection, and real-time thruster plumes + gravity/thrust vector overlays.
- **Autonomous `PPO` (`MlpPolicy`) Engine:** Start, pause, resume, and stop PPO training in the background, save/load `.zip` checkpoints, and inspect live layer activations mapping `[Position, Speed, Tilt, Contact]` inputs to `[No-op, Left, Main, Right]` thruster actions.
- **Reward Shaping Visualizer:** Frame-by-frame breakdown of shaping signals (`+ closer`, `+ slowing down`, `+ upright`, `+ leg contact`), fuel penalties (`- fuel`), and terminal events (`+100` safe landing / `-100` crash) alongside cumulative episode `SCORE`.
- **Milestone Progression (`#1` -> `#500` -> `#3,000`):** Compare Episode `#1` (early erratic crash), Episode `#500` (intermediate stabilization), and Episode `#3,000` (smooth controlled landing) with instant replay and a live cumulative score curve.
- **Quick-Start Drawer:** Copyable Python snippets (`gymnasium`, `stable-baselines3`) and setup commands directly inside the app.

## Quick Start (Standard Laptop)

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Start the Studio Server
```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.server:app --host 127.0.0.1 --port 8000
```

Then open **http://127.0.0.1:8000** in your browser.

> On first launch, pre-generated milestone rollouts and checkpoints (`#1`, `#500`, `#3,000`) load automatically from `models/` and `runs/` so you can explore replays, reward shaping, and live PPO stepping right away—or train a fresh policy from scratch in the UI.
