/* Lunar Lander RL AI Studio — Frontend Controller & Renderers */

const state = {
  mode: "live", // "live" | "replay"
  activeMilestone: null,
  playing: false,
  speed: 1,
  geometry: null,
  frames: [],
  frameIndex: 0,
  milestones: {},
  checkpoints: [],
  trainingHistory: [],
  trainStatus: null,
  stepPending: false,
  rafTimer: null,
  lastTickMs: 0,
  chartPoints: [],
};

const el = (id) => document.getElementById(id);

function showToast(msg) {
  const t = el("toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(showToast._tid);
  showToast._tid = setTimeout(() => t.classList.add("hidden"), 2600);
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`${res.status}: ${errText}`);
  }
  return res.json();
}

/* ---------------- Canvas 1: Box2D Physics & Lander Renderer ---------------- */

function renderLanderCanvas(frame) {
  const canvas = el("landerCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  const geom = state.geometry || {
    world_width: 20,
    world_height: 13.3333,
    helipad: { x1: 9.0, x2: 11.0, y: 3.3333 },
    terrain: [],
  };

  const viewHeight = geom.world_height + 2.4;
  const sx = W / geom.world_width;
  const sy = H / viewHeight;
  const toCx = (wx) => wx * sx;
  const toCy = (wy) => H - wy * sy;

  ctx.clearRect(0, 0, W, H);

  // Deep space gradient
  const skyGrad = ctx.createLinearGradient(0, 0, 0, H);
  skyGrad.addColorStop(0, "#090C12");
  skyGrad.addColorStop(1, "#111827");
  ctx.fillStyle = skyGrad;
  ctx.fillRect(0, 0, W, H);

  // Technical telemetry grid
  ctx.strokeStyle = "rgba(43, 52, 70, 0.35)";
  ctx.lineWidth = 1;
  for (let gx = 0; gx <= geom.world_width; gx += 2) {
    const px = toCx(gx);
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, H);
    ctx.stroke();
  }
  for (let gy = 0; gy <= viewHeight; gy += 2) {
    const py = toCy(gy);
    ctx.beginPath();
    ctx.moveTo(0, py);
    ctx.lineTo(W, py);
    ctx.stroke();
  }

  // Deterministic subtle stars
  ctx.fillStyle = "rgba(230, 237, 243, 0.35)";
  for (let i = 0; i < 36; i++) {
    const starX = ((i * 197 + 53) % W);
    const starY = ((i * 113 + 29) % (H * 0.58));
    const r = (i % 3 === 0) ? 1.4 : 0.9;
    ctx.fillRect(starX, starY, r, r);
  }

  // Flight trajectory breadcrumb trail
  if (state.frames.length > 1) {
    ctx.beginPath();
    const limit = Math.min(state.frameIndex, state.frames.length - 1);
    for (let i = 0; i <= limit; i++) {
      const f = state.frames[i];
      const px = toCx(f.telemetry.world_x);
      const py = toCy(f.telemetry.world_y);
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = "rgba(56, 189, 248, 0.38)";
    ctx.lineWidth = 2;
    ctx.setLineDash([4, 4]);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Lunar terrain surface from Box2D sky_polys
  if (geom.terrain && geom.terrain.length >= 2) {
    ctx.beginPath();
    ctx.moveTo(toCx(geom.terrain[0][0]), H);
    for (const [tx, ty] of geom.terrain) {
      ctx.lineTo(toCx(tx), toCy(ty));
    }
    ctx.lineTo(toCx(geom.terrain[geom.terrain.length - 1][0]), H);
    ctx.closePath();

    const moonGrad = ctx.createLinearGradient(0, H * 0.55, 0, H);
    moonGrad.addColorStop(0, "#232B3B");
    moonGrad.addColorStop(1, "#141923");
    ctx.fillStyle = moonGrad;
    ctx.fill();

    ctx.beginPath();
    geom.terrain.forEach(([tx, ty], idx) => {
      if (idx === 0) ctx.moveTo(toCx(tx), toCy(ty));
      else ctx.lineTo(toCx(tx), toCy(ty));
    });
    ctx.strokeStyle = "#4A5873";
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  // Landing Pad + Flags
  const padX1 = toCx(geom.helipad.x1);
  const padX2 = toCx(geom.helipad.x2);
  const padY = toCy(geom.helipad.y);

  ctx.strokeStyle = "#22C55E";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(padX1, padY);
  ctx.lineTo(padX2, padY);
  ctx.stroke();

  // Pad guide beam
  const beamGrad = ctx.createLinearGradient(0, padY - 75, 0, padY);
  beamGrad.addColorStop(0, "rgba(34, 197, 94, 0)");
  beamGrad.addColorStop(1, "rgba(34, 197, 94, 0.14)");
  ctx.fillStyle = beamGrad;
  ctx.fillRect(padX1, padY - 75, padX2 - padX1, 75);

  // Pad flags
  [padX1, padX2].forEach((fx, idx) => {
    ctx.strokeStyle = "#E6EDF3";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(fx, padY);
    ctx.lineTo(fx, padY - 28);
    ctx.stroke();

    ctx.fillStyle = "#F59E0B";
    ctx.beginPath();
    ctx.moveTo(fx, padY - 28);
    ctx.lineTo(fx + (idx === 0 ? 14 : -14), padY - 22);
    ctx.lineTo(fx, padY - 16);
    ctx.closePath();
    ctx.fill();
  });

  if (!frame) return;

  const lx = toCx(frame.telemetry.world_x);
  const ly = toCy(frame.telemetry.world_y);
  const angle = -frame.telemetry.angle_rad; // invert for canvas +Y down

  // Gravity & Thrust Vectors around lander
  const gravVec = frame.vectors.gravity;
  drawVectorArrow(ctx, lx, ly, lx + gravVec[0] * 4, ly - gravVec[1] * 3.4, "#F59E0B", "G");

  const thrustVec = frame.vectors.thrust;
  if (Math.hypot(thrustVec[0], thrustVec[1]) > 0.1) {
    drawVectorArrow(
      ctx,
      lx,
      ly,
      lx + thrustVec[0] * 4.5,
      ly - thrustVec[1] * 4.5,
      "#38BDF8",
      "T"
    );
  }

  // Lander Chassis + Legs + Thruster Plumes
  ctx.save();
  ctx.translate(lx, ly);
  ctx.rotate(angle);

  // Main engine flame
  if (frame.thrusters.main) {
    const jitter = 18 + Math.random() * 14;
    const flameGrad = ctx.createLinearGradient(0, 14, 0, 14 + jitter);
    flameGrad.addColorStop(0, "#E0F2FE");
    flameGrad.addColorStop(0.35, "#38BDF8");
    flameGrad.addColorStop(1, "rgba(245, 158, 11, 0)");
    ctx.fillStyle = flameGrad;
    ctx.beginPath();
    ctx.moveTo(-7, 13);
    ctx.lineTo(0, 16 + jitter);
    ctx.lineTo(7, 13);
    ctx.closePath();
    ctx.fill();
  }

  // Side orientation engine flames
  if (frame.thrusters.left) {
    const jitter = 10 + Math.random() * 8;
    ctx.fillStyle = "#F59E0B";
    ctx.beginPath();
    ctx.moveTo(-14, -6);
    ctx.lineTo(-14 - jitter, -3);
    ctx.lineTo(-14, 0);
    ctx.closePath();
    ctx.fill();
  }
  if (frame.thrusters.right) {
    const jitter = 10 + Math.random() * 8;
    ctx.fillStyle = "#F59E0B";
    ctx.beginPath();
    ctx.moveTo(14, -6);
    ctx.lineTo(14 + jitter, -3);
    ctx.lineTo(14, 0);
    ctx.closePath();
    ctx.fill();
  }

  // Legs
  ctx.lineWidth = 3;
  ctx.strokeStyle = frame.telemetry.left_leg ? "#22C55E" : "#9BA7B8";
  ctx.beginPath();
  ctx.moveTo(-10, 7);
  ctx.lineTo(-18, 20);
  ctx.lineTo(-22, 20);
  ctx.stroke();

  ctx.strokeStyle = frame.telemetry.right_leg ? "#22C55E" : "#9BA7B8";
  ctx.beginPath();
  ctx.moveTo(10, 7);
  ctx.lineTo(18, 20);
  ctx.lineTo(22, 20);
  ctx.stroke();

  // Lander polygonal body
  ctx.beginPath();
  ctx.moveTo(-11, -12);
  ctx.lineTo(11, -12);
  ctx.lineTo(14, 2);
  ctx.lineTo(9, 12);
  ctx.lineTo(-9, 12);
  ctx.lineTo(-14, 2);
  ctx.closePath();
  ctx.fillStyle = frame.outcome === "crashed" ? "#7F1D1D" : "#1E293B";
  ctx.fill();
  ctx.strokeStyle = frame.outcome === "landed" ? "#22C55E" : "#E6EDF3";
  ctx.lineWidth = 2;
  ctx.stroke();

  // Viewport / Sensor dome
  ctx.beginPath();
  ctx.arc(0, -3, 4.5, 0, Math.PI * 2);
  ctx.fillStyle = "#38BDF8";
  ctx.fill();

  ctx.restore();
}

function drawVectorArrow(ctx, x1, y1, x2, y2, color, label) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const len = Math.hypot(dx, dy);
  if (len < 4) return;

  const angle = Math.atan2(dy, dx);
  ctx.save();
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - 8 * Math.cos(angle - 0.45), y2 - 8 * Math.sin(angle - 0.45));
  ctx.lineTo(x2 - 8 * Math.cos(angle + 0.45), y2 - 8 * Math.sin(angle + 0.45));
  ctx.closePath();
  ctx.fill();

  ctx.font = "600 11px JetBrains Mono, monospace";
  ctx.fillText(label, x2 + 6, y2 + 4);
  ctx.restore();
}

/* ---------------- Canvas 2: Neural Network Activation Flow ---------------- */

function renderNnCanvas(nn, action) {
  const canvas = el("nnCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#0B0E14";
  ctx.fillRect(0, 0, W, H);

  if (!nn) return;

  const inputLabels = ["X", "Y", "Vx", "Vy", "θ", "ω", "LegL", "LegR"];
  const outputLabels = ["COAST", "LEFT", "MAIN", "RIGHT"];

  const layers = [
    { x: 58, vals: nn.inputs || new Array(8).fill(0), labels: inputLabels, r: 6 },
    { x: 175, vals: (nn.hidden1 || new Array(16).fill(0)).slice(0, 12), r: 4.5 },
    { x: 292, vals: (nn.hidden2 || new Array(16).fill(0)).slice(0, 12), r: 4.5 },
    { x: 402, vals: nn.action_probs || [0.25, 0.25, 0.25, 0.25], labels: outputLabels, r: 8, isOutput: true },
  ];

  const coords = layers.map((layer) => {
    const n = layer.vals.length;
    const topPad = 24;
    const span = H - topPad * 2;
    return layer.vals.map((val, idx) => ({
      x: layer.x,
      y: n === 1 ? H / 2 : topPad + (idx / (n - 1)) * span,
      val,
    }));
  });

  // Draw sparse weighted activation connections
  for (let l = 0; l < coords.length - 1; l++) {
    const src = coords[l];
    const dst = coords[l + 1];
    for (let i = 0; i < src.length; i++) {
      for (let j = 0; j < dst.length; j++) {
        if ((i + j) % 2 !== 0 && l < 2) continue; // keep visual clean
        const strength = Math.min(1, (Math.abs(src[i].val) + Math.abs(dst[j].val)) * 0.45);
        const positive = src[i].val * dst[j].val >= 0;
        ctx.strokeStyle = positive
          ? `rgba(56, 189, 248, ${0.06 + strength * 0.34})`
          : `rgba(245, 158, 11, ${0.05 + strength * 0.25})`;
        ctx.lineWidth = 0.7 + strength * 1.1;
        ctx.beginPath();
        ctx.moveTo(src[i].x, src[i].y);
        ctx.lineTo(dst[j].x, dst[j].y);
        ctx.stroke();
      }
    }
  }

  // Draw nodes & labels
  ctx.font = "600 10px JetBrains Mono, monospace";
  coords.forEach((nodes, lIdx) => {
    const meta = layers[lIdx];
    nodes.forEach((pt, idx) => {
      const mag = Math.min(1, Math.abs(pt.val));
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, meta.r, 0, Math.PI * 2);

      if (meta.isOutput) {
        const chosen = idx === action;
        ctx.fillStyle = chosen ? "#38BDF8" : `rgba(30, 37, 51, ${0.6 + mag * 0.4})`;
        ctx.fill();
        ctx.strokeStyle = chosen ? "#E0F2FE" : "#475569";
        ctx.lineWidth = chosen ? 2 : 1.2;
        ctx.stroke();
        ctx.fillStyle = chosen ? "#38BDF8" : "#9BA7B8";
        ctx.textAlign = "left";
        ctx.fillText(meta.labels[idx], pt.x + 13, pt.y + 3.5);
      } else {
        ctx.fillStyle =
          pt.val >= 0
            ? `rgba(56, 189, 248, ${0.22 + mag * 0.78})`
            : `rgba(245, 158, 11, ${0.22 + mag * 0.78})`;
        ctx.fill();
        ctx.strokeStyle = "rgba(230, 237, 243, 0.4)";
        ctx.lineWidth = 1;
        ctx.stroke();

        if (meta.labels) {
          ctx.fillStyle = "#9BA7B8";
          ctx.textAlign = "right";
          ctx.fillText(meta.labels[idx], pt.x - 10, pt.y + 3.5);
        }
      }
    });
  });

  // Layer headers
  ctx.fillStyle = "#64748B";
  ctx.textAlign = "center";
  ctx.font = "600 9.5px Inter, sans-serif";
  ctx.fillText("STATE (8)", 58, 13);
  ctx.fillText("HIDDEN 1 (64)", 175, 13);
  ctx.fillText("HIDDEN 2 (64)", 292, 13);
  ctx.fillText("POLICY π(a|s)", 402, 13);
}

/* ---------------- Canvas 3: Score Progression Chart ---------------- */

function renderScoreChart() {
  const canvas = el("scoreChartCanvas");
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = "#0B0E14";
  ctx.fillRect(0, 0, W, H);

  const hist = state.trainingHistory;
  const pad = { top: 16, right: 18, bottom: 26, left: 46 };
  const plotW = W - pad.left - pad.right;
  const plotH = H - pad.top - pad.bottom;

  if (!hist || hist.length === 0) {
    ctx.fillStyle = "#9BA7B8";
    ctx.font = "12px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("Start PPO training or bootstrap milestones to plot score progression", W / 2, H / 2);
    return;
  }

  const scores = hist.map((d) => d.score);
  const minY = Math.min(-180, ...scores);
  const maxY = Math.max(260, ...scores);
  const minEp = hist[0].episode;
  const maxEp = Math.max(minEp + 1, hist[hist.length - 1].episode);

  const xOf = (ep) => pad.left + ((ep - minEp) / (maxEp - minEp)) * plotW;
  const yOf = (sc) => pad.top + (1 - (sc - minY) / (maxY - minY)) * plotH;

  // Horizontal grid + reference lines (0 and +200 solved)
  ctx.font = "10.5px JetBrains Mono, monospace";
  [-100, 0, 100, 200].forEach((val) => {
    if (val < minY || val > maxY) return;
    const py = yOf(val);
    ctx.strokeStyle = val === 200
      ? "rgba(34, 197, 94, 0.35)"
      : val === 0
      ? "rgba(155, 167, 184, 0.35)"
      : "rgba(43, 52, 70, 0.5)";
    ctx.lineWidth = val === 200 || val === 0 ? 1.2 : 1;
    ctx.setLineDash(val === 200 ? [5, 4] : []);
    ctx.beginPath();
    ctx.moveTo(pad.left, py);
    ctx.lineTo(W - pad.right, py);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = val === 200 ? "#22C55E" : "#9BA7B8";
    ctx.textAlign = "right";
    ctx.fillText(val > 0 ? `+${val}` : `${val}`, pad.left - 6, py + 3.5);
  });

  // Raw scores trace
  ctx.beginPath();
  state.chartPoints = [];
  hist.forEach((d, idx) => {
    const px = xOf(d.episode);
    const py = yOf(d.score);
    state.chartPoints.push({ px, py, data: d });
    if (idx === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  });
  ctx.strokeStyle = "rgba(56, 189, 248, 0.35)";
  ctx.lineWidth = 1.5;
  ctx.stroke();

  // Rolling average curve (window 8)
  ctx.beginPath();
  for (let i = 0; i < hist.length; i++) {
    const start = Math.max(0, i - 7);
    const slice = hist.slice(start, i + 1);
    const avg = slice.reduce((acc, v) => acc + v.score, 0) / slice.length;
    const px = xOf(hist[i].episode);
    const py = yOf(avg);
    if (i === 0) ctx.moveTo(px, py);
    else ctx.lineTo(px, py);
  }
  ctx.strokeStyle = "#38BDF8";
  ctx.lineWidth = 2.4;
  ctx.stroke();

  // Milestone markers (#1, #500, #3,000) if inside range
  [1, 500, 3000].forEach((mEp) => {
    if (mEp < minEp || mEp > maxEp) return;
    const px = xOf(mEp);
    ctx.strokeStyle = "rgba(245, 158, 11, 0.35)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(px, pad.top);
    ctx.lineTo(px, H - pad.bottom);
    ctx.stroke();
    ctx.setLineDash([]);

    ctx.fillStyle = "#F59E0B";
    ctx.textAlign = "center";
    ctx.fillText(`#${mEp}`, px, H - 8);
  });

  // X axis endpoints
  ctx.fillStyle = "#9BA7B8";
  ctx.textAlign = "left";
  ctx.fillText(`Ep ${minEp}`, pad.left, H - 8);
  ctx.textAlign = "right";
  ctx.fillText(`Ep ${maxEp}`, W - pad.right, H - 8);
}

/* ---------------- UI Telemetry & Inspector Updates ---------------- */

function updateShapingBar(barId, valId, value, scaleMax, forceAmber = false) {
  const bar = el(barId);
  const lbl = el(valId);
  const clamped = Math.max(-scaleMax, Math.min(scaleMax, value));
  const pct = (Math.abs(clamped) / scaleMax) * 50;

  bar.classList.remove("pos", "neg", "amber");
  if (forceAmber && value < 0) bar.classList.add("amber");
  else bar.classList.add(value >= 0 ? "pos" : "neg");

  if (value >= 0) {
    bar.style.left = "50%";
    bar.style.width = `${pct}%`;
  } else {
    bar.style.left = `${50 - pct}%`;
    bar.style.width = `${pct}%`;
  }
  lbl.textContent = (value > 0 ? "+" : "") + value.toFixed(2);
  lbl.style.color = value > 0.01 ? "var(--green)" : value < -0.01 ? (forceAmber ? "var(--amber)" : "var(--red)") : "var(--text-secondary)";
}

function renderStepLog() {
  const container = el("stepLog");
  const start = Math.max(0, state.frames.length - 80);
  const slice = state.frames.slice(start);
  container.innerHTML = slice
    .map((f, i) => {
      const idx = start + i;
      const rb = f.reward_breakdown;
      const activeCls = idx === state.frameIndex ? "active" : "";
      const shSign = rb.shaping_delta >= 0 ? "+" : "";
      const scSign = rb.cumulative_score >= 0 ? "+" : "";
      return `<div class="step-log-row ${activeCls}" data-idx="${idx}">
        <span>#${f.step}</span>
        <span>${f.action_label}</span>
        <span>${shSign}${rb.shaping_delta.toFixed(2)}</span>
        <span>${rb.fuel_penalty.toFixed(2)}</span>
        <span>${scSign}${rb.cumulative_score.toFixed(1)}</span>
      </div>`;
    })
    .join("");

  container.querySelectorAll(".step-log-row").forEach((row) => {
    row.addEventListener("click", () => {
      state.playing = false;
      updatePlayPauseButton();
      selectFrame(Number(row.dataset.idx));
    });
  });

  if (state.frameIndex >= state.frames.length - 1) {
    container.scrollTop = container.scrollHeight;
  } else {
    const activeRow = container.querySelector(".step-log-row.active");
    if (activeRow) activeRow.scrollIntoView({ block: "nearest" });
  }
}

function selectFrame(idx) {
  if (!state.frames.length) return;
  state.frameIndex = Math.max(0, Math.min(state.frames.length - 1, idx));
  const frame = state.frames[state.frameIndex];
  const rb = frame.reward_breakdown;
  const tel = frame.telemetry;

  // Header SCORE & status
  const scoreEl = el("liveScore");
  const scoreVal = rb.cumulative_score;
  scoreEl.textContent = `${scoreVal >= 0 ? "+" : ""}${scoreVal.toFixed(1)}`;
  scoreEl.classList.toggle("pos", scoreVal >= 0);
  scoreEl.classList.toggle("neg", scoreVal < 0);
  el("liveStep").textContent = String(frame.step);

  const badge = el("outcomeBadge");
  badge.className = `outcome-badge ${frame.outcome}`;
  badge.textContent =
    frame.outcome === "landed"
      ? "LANDED +100"
      : frame.outcome === "crashed"
      ? "CRASHED -100"
      : frame.outcome === "timeout"
      ? "TIMEOUT"
      : frame.step === 0
      ? "READY"
      : "FLYING";

  // HUD & Telemetry
  el("hudY").textContent = tel.y.toFixed(2);
  el("hudVy").textContent = `${tel.vy >= 0 ? "+" : ""}${tel.vy.toFixed(2)}`;
  el("hudAngle").textContent = `${tel.angle_deg.toFixed(1)}°`;
  el("hudLegs").textContent = `${(tel.left_leg ? 1 : 0) + (tel.right_leg ? 1 : 0)} / 2`;

  el("telePos").textContent = `${tel.x >= 0 ? "+" : ""}${tel.x.toFixed(2)}, ${tel.y >= 0 ? "+" : ""}${tel.y.toFixed(2)}`;
  el("teleVel").textContent = `${tel.vx >= 0 ? "+" : ""}${tel.vx.toFixed(2)}, ${tel.vy >= 0 ? "+" : ""}${tel.vy.toFixed(2)}`;
  el("teleTilt").textContent = `${tel.angle_deg >= 0 ? "+" : ""}${tel.angle_deg.toFixed(1)}°, ${tel.angular_vel >= 0 ? "+" : ""}${tel.angular_vel.toFixed(2)}`;
  const tMag = Math.hypot(frame.vectors.thrust[0], frame.vectors.thrust[1]);
  el("teleForces").textContent = `${frame.vectors.gravity[1].toFixed(1)} / ${tMag.toFixed(1)}`;

  // Thruster pills
  el("pillLeft").className = `thruster-pill ${frame.thrusters.left ? "active-side" : ""}`;
  el("pillMain").className = `thruster-pill ${frame.thrusters.main ? "active-main" : ""}`;
  el("pillRight").className = `thruster-pill ${frame.thrusters.right ? "active-side" : ""}`;

  // Scrubber
  const maxIdx = Math.max(0, state.frames.length - 1);
  el("frameScrubber").max = String(maxIdx);
  el("frameScrubber").value = String(state.frameIndex);
  el("scrubberIndex").textContent = String(state.frameIndex);
  el("scrubberMax").textContent = String(maxIdx);

  // Neural Network
  const nn = frame.nn;
  el("nnArchLabel").textContent = nn.architecture || "PPO MlpPolicy (8 -> 64 -> 64 -> 4)";
  el("nnValueEst").textContent = `${nn.value_estimate >= 0 ? "+" : ""}${nn.value_estimate.toFixed(1)}`;
  const probs = nn.action_probs || [0.25, 0.25, 0.25, 0.25];
  el("actionProbsRow")
    .querySelectorAll(".prob-item")
    .forEach((node) => {
      const act = Number(node.dataset.act);
      const pct = Math.round((probs[act] || 0) * 100);
      node.classList.toggle("chosen", frame.step > 0 && act === frame.action);
      node.querySelector("i").style.width = `${pct}%`;
      node.querySelector("em").textContent = `${pct}%`;
    });

  // Reward Shaping bars
  el("stepDeltaReward").textContent = `${rb.step_reward >= 0 ? "+" : ""}${rb.step_reward.toFixed(2)}`;
  updateShapingBar("barCloser", "valCloser", rb.closer, 6.0);
  updateShapingBar("barSlowing", "valSlowing", rb.slowing_down, 6.0);
  updateShapingBar("barUpright", "valUpright", rb.upright, 4.0);
  updateShapingBar("barLegs", "valLegs", rb.leg_contact, 12.0);
  updateShapingBar("barFuel", "valFuel", rb.fuel_penalty, 0.5, true);
  updateShapingBar("barTerminal", "valTerminal", rb.terminal_reward, 100.0);

  renderLanderCanvas(frame);
  renderNnCanvas(nn, frame.step > 0 ? frame.action : -1);
  renderStepLog();
}

function updatePlayPauseButton() {
  el("playPauseLabel").textContent = state.playing ? "Pause" : "Play";
}

function updateModeBadge() {
  const b = el("modeBadge");
  if (state.mode === "replay") {
    b.className = "pill pill-green";
    b.textContent = `REPLAY #${state.activeMilestone}`;
  } else {
    b.className = "pill pill-amber";
    b.textContent = "LIVE ENV";
  }

  document.querySelectorAll(".milestone-card").forEach((card) => {
    card.classList.toggle("active-replay", state.mode === "replay" && card.dataset.milestone === state.activeMilestone);
  });
}

function renderCheckpointsSelect(checkpoints, activePolicyId) {
  const sel = el("checkpointSelect");
  const options = checkpoints.map(
    (c) => `<option value="${c.id}" ${c.id === activePolicyId ? "selected" : ""}>${c.label}</option>`
  );
  options.push(`<option value="random" ${activePolicyId === "random" ? "selected" : ""}>Untrained Baseline</option>`);
  sel.innerHTML = options.join("");
}

function renderMilestoneCards(milestones) {
  const map = { "1": "scoreM1", "500": "scoreM500", "3000": "scoreM3000" };
  Object.entries(map).forEach(([mid, elemId]) => {
    const m = milestones[mid];
    const node = el(elemId);
    if (!m || !m.available) {
      node.textContent = "--";
      return;
    }
    const sc = Number(m.final_score);
    node.textContent = `${sc >= 0 ? "+" : ""}${sc.toFixed(1)}`;
    node.className = `m-score mono ${sc >= 140 ? "positive" : sc >= 0 ? "amber" : "negative"}`;
  });
}

function updateTrainingUi(status) {
  if (!status) return;
  state.trainStatus = status;
  const st = status.state || "idle";
  const badge = el("trainStateBadge");
  badge.textContent = st.toUpperCase();
  badge.className =
    st === "running"
      ? "pill pill-cyan"
      : st === "completed"
      ? "pill pill-green"
      : st === "error" || st === "paused"
      ? "pill pill-amber"
      : "pill pill-slate";

  el("trainMean20").textContent = status.mean_score_20 !== null && status.mean_score_20 !== undefined ? status.mean_score_20.toFixed(1) : "--";
  el("trainStepsProgress").textContent = `${status.current_timesteps || 0} / ${status.target_timesteps || 0}`;

  const pct =
    status.target_timesteps > 0
      ? Math.min(100, Math.round(((status.current_timesteps || 0) / status.target_timesteps) * 100))
      : 0;
  el("trainProgressBar").style.width = `${pct}%`;

  const isRunning = st === "running";
  const isPaused = st === "paused";
  el("btnTrainStart").textContent = isPaused ? "Resume" : "Start Training";
  el("btnTrainStart").disabled = isRunning;
  el("btnTrainPause").disabled = !isRunning;
  el("btnTrainStop").disabled = !isRunning && !isPaused;
}

/* ---------------- Simulation & Playback Loop ---------------- */

async function stepLiveEnv(stepsCount = 1, actionOverride = null) {
  if (state.stepPending) return;
  state.stepPending = true;
  try {
    const res = await apiJson("/api/sim/step", {
      method: "POST",
      body: JSON.stringify({
        steps: stepsCount,
        deterministic: null,
        action_override: actionOverride,
      }),
    });
    const newFrames = res.stepped_frames || [];
    if (newFrames.length > 0) {
      state.frames.push(...newFrames);
      selectFrame(state.frames.length - 1);
    } else if (res.already_ended && res.snapshot && res.snapshot.frame) {
      // Sync terminal frame if backend episode had already ended
      if (state.frames.length <= 1) {
        state.frames = [res.snapshot.frame];
      }
      selectFrame(state.frames.length - 1);
      state.playing = false;
      updatePlayPauseButton();
      return;
    }
    const lastFrame = state.frames[state.frames.length - 1];
    if (lastFrame && (lastFrame.terminated || lastFrame.truncated)) {
      state.playing = false;
      updatePlayPauseButton();
    }
  } catch (err) {
    state.playing = false;
    updatePlayPauseButton();
    showToast(`Step failed: ${err.message}`);
  } finally {
    state.stepPending = false;
  }
}

async function resetLiveEnv() {
  state.playing = false;
  state.mode = "live";
  state.activeMilestone = null;
  updatePlayPauseButton();
  updateModeBadge();

  const payload = {
    gravity: Number(el("inputGravity").value),
    thrust_scale: Number(el("inputThrust").value),
    enable_wind: el("inputWind").checked,
    seed: Number(el("inputSeed").value || 42),
  };
  const snap = await apiJson("/api/sim/reset", {
    method: "POST",
    body: JSON.stringify(payload),
  });
  state.geometry = snap.geometry;
  state.frames = [snap.frame];
  el("activePolicyBadge").textContent = snap.policy_label;
  selectFrame(0);
}

async function replayMilestone(mid) {
  try {
    state.playing = false;
    updatePlayPauseButton();
    const rollout = await apiJson(`/api/milestones/${mid}`);
    state.mode = "replay";
    state.activeMilestone = String(mid);
    state.geometry = rollout.geometry;
    state.frames = rollout.frames || [];
    el("activePolicyBadge").textContent = rollout.policy_label;
    updateModeBadge();
    selectFrame(0);
    state.playing = true;
    updatePlayPauseButton();
  } catch (err) {
    showToast(`Could not load #${mid}: ${err.message}`);
  }
}

function tickLoop(nowMs) {
  state.rafTimer = requestAnimationFrame(tickLoop);
  if (!state.playing) return;

  const intervalMs = state.mode === "replay" ? 36 / state.speed : 65;
  if (nowMs - state.lastTickMs < intervalMs) return;
  state.lastTickMs = nowMs;

  if (state.mode === "replay") {
    if (state.frameIndex < state.frames.length - 1) {
      selectFrame(state.frameIndex + 1);
    } else {
      state.playing = false;
      updatePlayPauseButton();
    }
  } else {
    // Live env: batch step multiplier for smooth 2x/5x playback
    const batch = state.speed;
    stepLiveEnv(batch);
  }
}

/* ---------------- SSE Real-time Training Stream ---------------- */

function connectEventStream() {
  const ev = new EventSource("/api/events");
  ev.addEventListener("train_episode", (e) => {
    const payload = JSON.parse(e.data);
    if (payload.episode_entry) {
      state.trainingHistory.push(payload.episode_entry);
      if (state.trainingHistory.length > 600) {
        state.trainingHistory = state.trainingHistory.slice(-600);
      }
      renderScoreChart();
    }
    if (payload.status) {
      updateTrainingUi(payload.status);
    }
  });
  ev.addEventListener("train_status", async (e) => {
    const st = JSON.parse(e.data);
    updateTrainingUi(st);
    if (st.state === "completed") {
      showToast("PPO training completed! Policy updated.");
      const ck = await apiJson("/api/checkpoints");
      renderCheckpointsSelect(ck.checkpoints, "live_trained");
      el("activePolicyBadge").textContent = "Live Trained PPO Policy";
    }
  });
}

/* ---------------- Wire Events & Bootstrap ---------------- */

function bindEvents() {
  el("btnPlayPause").addEventListener("click", async () => {
    if (state.mode === "replay") {
      if (state.frameIndex >= state.frames.length - 1) {
        selectFrame(0);
      }
    } else if (state.mode === "live") {
      const last = state.frames[state.frames.length - 1];
      if (!last || last.terminated || last.truncated) {
        await resetLiveEnv();
        state.playing = true;
        updatePlayPauseButton();
        return;
      }
    }
    state.playing = !state.playing;
    updatePlayPauseButton();
  });

  el("btnStep").addEventListener("click", async () => {
    state.playing = false;
    updatePlayPauseButton();
    if (state.mode === "replay") {
      const nextIdx = state.frameIndex >= state.frames.length - 1 ? 0 : state.frameIndex + 1;
      selectFrame(nextIdx);
    } else {
      const last = state.frames[state.frames.length - 1];
      if (!last || last.terminated || last.truncated) {
        await resetLiveEnv();
      }
      await stepLiveEnv(1);
    }
  });

  el("btnReset").addEventListener("click", () => {
    if (state.mode === "replay") {
      state.playing = false;
      updatePlayPauseButton();
      selectFrame(0);
    } else {
      resetLiveEnv();
    }
  });

  document.querySelectorAll(".speed-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.speed = Number(btn.dataset.speed);
      document.querySelectorAll(".speed-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
    });
  });

  el("frameScrubber").addEventListener("input", (e) => {
    state.playing = false;
    updatePlayPauseButton();
    selectFrame(Number(e.target.value));
  });

  document.querySelectorAll(".mini-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (state.mode === "replay") {
        await resetLiveEnv();
      }
      state.playing = false;
      updatePlayPauseButton();
      await stepLiveEnv(1, Number(btn.dataset.manual));
    });
  });

  el("inputGravity").addEventListener("input", (e) => {
    el("valGravity").textContent = Number(e.target.value).toFixed(1);
  });
  el("inputThrust").addEventListener("input", (e) => {
    el("valThrust").textContent = `${Number(e.target.value).toFixed(2)}x`;
  });

  el("physicsForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    await resetLiveEnv();
    showToast("Physics parameters applied & environment reset.");
  });

  el("checkpointSelect").addEventListener("change", async (e) => {
    try {
      state.playing = false;
      updatePlayPauseButton();
      const res = await apiJson("/api/checkpoints/load", {
        method: "POST",
        body: JSON.stringify({ checkpoint_id: e.target.value, reset_env: true }),
      });
      state.mode = "live";
      state.activeMilestone = null;
      updateModeBadge();
      state.geometry = res.snapshot.geometry;
      state.frames = [res.snapshot.frame];
      el("activePolicyBadge").textContent = res.snapshot.policy_label;
      selectFrame(0);
      showToast(`Loaded ${res.snapshot.policy_label}`);
    } catch (err) {
      showToast(`Failed to load policy: ${err.message}`);
    }
  });

  el("btnSaveCheckpoint").addEventListener("click", async () => {
    const name = prompt("Checkpoint name:", `custom_ppo_${Date.now().toString().slice(-4)}`);
    if (!name) return;
    try {
      const res = await apiJson("/api/checkpoints/save", {
        method: "POST",
        body: JSON.stringify({ name }),
      });
      renderCheckpointsSelect(res.checkpoints, res.saved.id);
      showToast(`Saved checkpoint ${res.saved.id}.zip`);
    } catch (err) {
      showToast(`Save failed: ${err.message}`);
    }
  });

  document.querySelectorAll(".replay-milestone").forEach((btn) => {
    btn.addEventListener("click", () => replayMilestone(btn.dataset.milestone));
  });

  document.querySelectorAll(".load-milestone").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const cid = `milestone_${btn.dataset.milestone}`;
      el("checkpointSelect").value = cid;
      el("checkpointSelect").dispatchEvent(new Event("change"));
    });
  });

  el("btnBackToLive").addEventListener("click", () => resetLiveEnv());

  el("btnTrainStart").addEventListener("click", async () => {
    const res = await apiJson("/api/train/start", {
      method: "POST",
      body: JSON.stringify({
        total_timesteps: Number(el("trainTimesteps").value),
        learning_rate: Number(el("trainLr").value),
        from_scratch: el("trainFromScratch").checked,
      }),
    });
    if (el("trainFromScratch").checked) {
      state.trainingHistory = [];
      renderScoreChart();
    }
    updateTrainingUi(res.status);
  });

  el("btnTrainPause").addEventListener("click", async () => {
    const res = await apiJson("/api/train/pause", { method: "POST" });
    updateTrainingUi(res.status);
  });

  el("btnTrainStop").addEventListener("click", async () => {
    const res = await apiJson("/api/train/stop", { method: "POST" });
    updateTrainingUi(res.status);
  });

  // Chart hover tooltip
  el("scoreChartCanvas").addEventListener("mousemove", (e) => {
    const canvas = el("scoreChartCanvas");
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const mx = (e.clientX - rect.left) * scaleX;
    let closest = null;
    let bestDist = 24;
    for (const pt of state.chartPoints) {
      const d = Math.abs(pt.px - mx);
      if (d < bestDist) {
        bestDist = d;
        closest = pt;
      }
    }
    const tip = el("chartTooltip");
    if (!closest) {
      tip.classList.add("hidden");
      return;
    }
    const d = closest.data;
    tip.textContent = `Ep #${d.episode} · Score ${d.score >= 0 ? "+" : ""}${d.score.toFixed(1)} · ${d.outcome}`;
    tip.style.left = `${Math.min(rect.width - 190, Math.max(8, e.clientX - rect.left + 10))}px`;
    tip.style.top = `${Math.max(8, e.clientY - rect.top - 28)}px`;
    tip.classList.remove("hidden");
  });

  el("scoreChartCanvas").addEventListener("mouseleave", () => {
    el("chartTooltip").classList.add("hidden");
  });

  // Quick-Start Modal
  el("btnQuickStart").addEventListener("click", () => el("quickStartModal").classList.remove("hidden"));
  el("btnCloseModal").addEventListener("click", () => el("quickStartModal").classList.add("hidden"));
  el("quickStartModal").addEventListener("click", (e) => {
    if (e.target === el("quickStartModal")) el("quickStartModal").classList.add("hidden");
  });

  el("btnCopyPython").addEventListener("click", async () => {
    await navigator.clipboard.writeText(el("pythonSnippet").textContent);
    showToast("Python PPO snippet copied!");
  });
  el("btnCopySetup").addEventListener("click", async () => {
    await navigator.clipboard.writeText(el("setupSnippet").textContent);
    showToast("Setup commands copied!");
  });
}

async function init() {
  bindEvents();
  try {
    const data = await apiJson("/api/studio/bootstrap");
    state.geometry = data.sim.geometry;
    state.frames = data.episode_frames && data.episode_frames.length ? data.episode_frames : [data.sim.frame];
    state.milestones = data.milestones || {};
    state.checkpoints = data.checkpoints || [];
    state.trainingHistory = (data.training && data.training.history) || [];

    el("activePolicyBadge").textContent = data.sim.policy_label;
    renderCheckpointsSelect(state.checkpoints, data.sim.policy_id);
    renderMilestoneCards(state.milestones);
    updateTrainingUi(data.training && data.training.status);
    updateModeBadge();
    selectFrame(state.frames.length - 1);
    renderScoreChart();
    connectEventStream();
    requestAnimationFrame(tickLoop);
  } catch (err) {
    showToast(`Failed to connect to RL backend: ${err.message}`);
  }
}

init();
