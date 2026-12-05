"""FastAPI server for Lunar Lander RL AI Studio.

Serves the static frontend dashboard, REST APIs for simulation & training
control, milestone rollouts (#1, #500, #3,000), and real-time SSE telemetry.
"""

from __future__ import annotations

import asyncio
import json
import queue
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.rl_engine import LunarLanderStudio, PhysicsConfig

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"

app = FastAPI(title="Lunar Lander RL AI Studio", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def add_no_cache_headers(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, max-age=0"
    return response


studio = LunarLanderStudio()


class ResetRequest(BaseModel):
    gravity: Optional[float] = None
    thrust_scale: Optional[float] = None
    enable_wind: Optional[bool] = None
    wind_power: Optional[float] = None
    turbulence_power: Optional[float] = None
    seed: Optional[int] = None


class StepRequest(BaseModel):
    action_override: Optional[int] = Field(default=None, ge=0, le=3)
    deterministic: Optional[bool] = None
    steps: int = Field(default=1, ge=1, le=10)


class LoadCheckpointRequest(BaseModel):
    checkpoint_id: str
    reset_env: bool = True


class SaveCheckpointRequest(BaseModel):
    name: str = Field(min_length=1, max_length=64)


class TrainStartRequest(BaseModel):
    total_timesteps: int = Field(default=30000, ge=2048, le=500000)
    learning_rate: float = Field(default=3e-4, ge=1e-5, le=1e-2)
    gamma: float = Field(default=0.99, ge=0.9, le=0.9999)
    n_steps: int = Field(default=1024, ge=256, le=4096)
    from_scratch: bool = False


@app.get("/api/health")
def health() -> Dict[str, Any]:
    milestones = studio.get_milestones_summary()
    return {
        "status": "ok",
        "policy_id": studio.active_policy_id,
        "policy_label": studio.active_policy_label,
        "milestones_ready": all(m["available"] for m in milestones.values()),
    }


@app.get("/api/studio/bootstrap")
def get_bootstrap_state() -> Dict[str, Any]:
    return {
        "sim": studio.get_simulation_snapshot(),
        "episode_frames": studio.episode_frames,
        "training": studio.get_training_state(),
        "milestones": studio.get_milestones_summary(),
        "checkpoints": studio.list_checkpoints(),
    }


@app.get("/api/sim/state")
def get_sim_state() -> Dict[str, Any]:
    return studio.get_simulation_snapshot()


@app.get("/api/sim/episode")
def get_sim_episode() -> Dict[str, Any]:
    return {
        "geometry": studio.geometry,
        "frames": studio.episode_frames,
    }


@app.post("/api/sim/reset")
def reset_sim(req: ResetRequest) -> Dict[str, Any]:
    cfg = PhysicsConfig(
        gravity=req.gravity if req.gravity is not None else studio.physics.gravity,
        thrust_scale=req.thrust_scale if req.thrust_scale is not None else studio.physics.thrust_scale,
        enable_wind=req.enable_wind if req.enable_wind is not None else studio.physics.enable_wind,
        wind_power=req.wind_power if req.wind_power is not None else studio.physics.wind_power,
        turbulence_power=(
            req.turbulence_power
            if req.turbulence_power is not None
            else studio.physics.turbulence_power
        ),
        seed=req.seed if req.seed is not None else studio.physics.seed,
    )
    return studio.reset_simulation(cfg)


@app.post("/api/sim/step")
def step_sim(req: StepRequest) -> Dict[str, Any]:
    stepped_frames: List[Dict[str, Any]] = []
    snapshot = studio.get_simulation_snapshot()
    already_ended = bool(studio.terminated or studio.truncated)
    for _ in range(req.steps):
        if studio.terminated or studio.truncated:
            break
        snapshot = studio.step_simulation(
            action_override=req.action_override,
            deterministic=req.deterministic,
        )
        stepped_frames.append(snapshot["frame"])
    return {
        "snapshot": snapshot,
        "stepped_frames": stepped_frames,
        "already_ended": already_ended,
    }


@app.get("/api/checkpoints")
def list_checkpoints() -> Dict[str, Any]:
    return {"checkpoints": studio.list_checkpoints()}


@app.post("/api/checkpoints/load")
def load_checkpoint(req: LoadCheckpointRequest) -> Dict[str, Any]:
    try:
        snapshot = studio.load_checkpoint(req.checkpoint_id, reset_env=req.reset_env)
        return {
            "snapshot": snapshot,
            "checkpoints": studio.list_checkpoints(),
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/checkpoints/save")
def save_checkpoint(req: SaveCheckpointRequest) -> Dict[str, Any]:
    saved = studio.save_checkpoint(req.name)
    return {
        "saved": saved,
        "checkpoints": studio.list_checkpoints(),
    }


@app.get("/api/milestones")
def get_milestones() -> Dict[str, Any]:
    return {"milestones": studio.get_milestones_summary()}


@app.get("/api/milestones/{milestone_id}")
def get_milestone_rollout(milestone_id: str) -> Dict[str, Any]:
    try:
        return studio.get_milestone_rollout(milestone_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/train/status")
def get_train_status() -> Dict[str, Any]:
    return studio.get_training_state()


@app.post("/api/train/start")
def start_training(req: TrainStartRequest) -> Dict[str, Any]:
    status = studio.start_training(
        total_timesteps=req.total_timesteps,
        learning_rate=req.learning_rate,
        gamma=req.gamma,
        n_steps=req.n_steps,
        from_scratch=req.from_scratch,
    )
    return {"status": status}


@app.post("/api/train/pause")
def pause_training() -> Dict[str, Any]:
    return {"status": studio.pause_training()}


@app.post("/api/train/stop")
def stop_training() -> Dict[str, Any]:
    return {"status": studio.stop_training()}


@app.get("/api/events")
async def sse_events() -> StreamingResponse:
    sub_queue = studio.subscribe()

    async def event_generator():
        idle_ticks = 0
        try:
            yield f"event: init\ndata: {json.dumps(studio.get_training_state())}\n\n"
            while True:
                try:
                    msg = sub_queue.get_nowait()
                    idle_ticks = 0
                    ev_type = msg.get("type", "message")
                    payload = json.dumps(msg.get("data", {}))
                    yield f"event: {ev_type}\ndata: {payload}\n\n"
                except queue.Empty:
                    idle_ticks += 1
                    if idle_ticks % 16 == 0:
                        yield ": keepalive\n\n"
                    await asyncio.sleep(0.25)
        finally:
            studio.unsubscribe(sub_queue)

    return StreamingResponse(event_generator(), media_type="text/event-stream")


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not built yet")
    return FileResponse(str(index_path))
