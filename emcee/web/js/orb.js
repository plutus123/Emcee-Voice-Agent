// Emcee's on-stage visual: an audio-reactive orb with aurora, ripples and sparkles.
// Pure canvas, no dependencies. Drive it with setState(), setAgentLevel() and setHostLevel().

const PALETTE = {
  gold: [255, 200, 87],
  coral: [255, 122, 89],
  magenta: [255, 77, 141],
  violet: [123, 92, 255],
  cyan: [72, 214, 255],
};

const rgba = (c, a) => `rgba(${c[0]},${c[1]},${c[2]},${a})`;
const lerp = (a, b, t) => a + (b - a) * t;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

export class EmceeOrb {
  constructor(canvas, { reducedMotion = false } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext('2d');
    this.state = 'offline';
    this.agentLevel = 0; // raw 0..1 from analyser
    this.hostLevel = 0;
    this.smoothAgent = 0;
    this.smoothHost = 0;
    this.energy = 0; // eased "how alive" factor per state
    this.thinkPhase = 0;
    this.ripples = [];
    this.sparkles = [];
    this.lastRipple = 0;
    this.reducedMotion = reducedMotion;
    this.t0 = performance.now();
    this._resize = this._resize.bind(this);
    this._frame = this._frame.bind(this);
    window.addEventListener('resize', this._resize);
    this._resize();
    for (let i = 0; i < 70; i++) this.sparkles.push(this._newSparkle(true));
    requestAnimationFrame(this._frame);
  }

  setState(state) { this.state = state || 'offline'; }
  setAgentLevel(v) { this.agentLevel = clamp(Number(v) || 0, 0, 1); }
  setHostLevel(v) { this.hostLevel = clamp(Number(v) || 0, 0, 1); }

  _resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const { clientWidth: w, clientHeight: h } = this.canvas;
    this.canvas.width = Math.max(1, Math.floor(w * dpr));
    this.canvas.height = Math.max(1, Math.floor(h * dpr));
    this.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.w = w; this.h = h;
  }

  _newSparkle(anywhere = false) {
    return {
      x: Math.random(),
      y: anywhere ? Math.random() : 1.05,
      r: 0.6 + Math.random() * 1.8,
      v: 0.00025 + Math.random() * 0.0009,
      tw: Math.random() * Math.PI * 2,
      hue: Math.random() < 0.6 ? PALETTE.gold : (Math.random() < 0.5 ? PALETTE.magenta : PALETTE.cyan),
    };
  }

  _frame(now) {
    const t = (now - this.t0) / 1000;
    const { ctx, w, h } = this;
    const speaking = this.state === 'speaking';
    const thinking = this.state === 'thinking';
    const listening = this.state === 'listening' || this.state === 'idle';
    const offline = this.state === 'offline' || this.state === 'disconnected';

    // smoothing: fast attack, slower release so the orb "breathes" with syllables
    const a = this.agentLevel;
    this.smoothAgent += (a - this.smoothAgent) * (a > this.smoothAgent ? 0.45 : 0.12);
    this.smoothHost += (this.hostLevel - this.smoothHost) * 0.15;
    const targetEnergy = offline ? 0.15 : speaking ? 1 : thinking ? 0.75 : 0.55;
    this.energy += (targetEnergy - this.energy) * 0.05;

    ctx.clearRect(0, 0, w, h);

    // ---- aurora backdrop ------------------------------------------------------------------
    const blobs = [
      [PALETTE.violet, 0.22 + 0.06 * Math.sin(t * 0.13), 0.30 + 0.05 * Math.cos(t * 0.11), 0.55],
      [PALETTE.magenta, 0.80 + 0.05 * Math.cos(t * 0.09), 0.25 + 0.06 * Math.sin(t * 0.12), 0.45],
      [PALETTE.gold, 0.55 + 0.07 * Math.sin(t * 0.07), 0.85 + 0.04 * Math.cos(t * 0.1), 0.5],
    ];
    for (const [c, bx, by, br] of blobs) {
      const R = Math.max(w, h) * br;
      const g = ctx.createRadialGradient(bx * w, by * h, 0, bx * w, by * h, R);
      g.addColorStop(0, rgba(c, 0.10 * this.energy + 0.03));
      g.addColorStop(1, rgba(c, 0));
      ctx.fillStyle = g;
      ctx.fillRect(0, 0, w, h);
    }

    // ---- sparkles ---------------------------------------------------------------------------
    const motion = this.reducedMotion ? 0.3 : 1;
    for (let i = 0; i < this.sparkles.length; i++) {
      const s = this.sparkles[i];
      s.y -= s.v * (1 + this.smoothAgent * 3) * motion;
      s.tw += 0.05;
      if (s.y < -0.05) this.sparkles[i] = this._newSparkle();
      const alpha = (0.25 + 0.55 * (0.5 + 0.5 * Math.sin(s.tw))) * (offline ? 0.25 : 0.4 + this.energy * 0.6);
      ctx.fillStyle = rgba(s.hue, alpha);
      ctx.beginPath();
      ctx.arc(s.x * w, s.y * h, s.r, 0, Math.PI * 2);
      ctx.fill();
    }

    // ---- orb geometry -------------------------------------------------------------------
    const cx = w / 2;
    const cy = h * 0.42;
    const base = Math.min(w, h) * 0.17;
    const breathe = 1 + 0.025 * Math.sin(t * (listening ? 1.4 : 2.2));
    const hostPulse = listening ? this.smoothHost * 0.08 : 0;
    const voice = speaking ? this.smoothAgent : 0;
    const radius = base * (breathe + voice * 0.35 + hostPulse);

    // ripples while speaking
    if (speaking && voice > 0.18 && now - this.lastRipple > 260 && !this.reducedMotion) {
      this.ripples.push({ r: radius, a: 0.35 + voice * 0.4 });
      this.lastRipple = now;
    }
    this.ripples = this.ripples.filter((rp) => rp.a > 0.01);
    for (const rp of this.ripples) {
      rp.r += 2.2 + voice * 3;
      rp.a *= 0.965;
      ctx.strokeStyle = rgba(PALETTE.gold, rp.a * 0.6);
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(cx, cy, rp.r, 0, Math.PI * 2);
      ctx.stroke();
    }

    // outer glow
    const glowR = radius * (2.4 + voice * 0.8);
    const glow = ctx.createRadialGradient(cx, cy, radius * 0.4, cx, cy, glowR);
    glow.addColorStop(0, rgba(PALETTE.magenta, offline ? 0.08 : 0.30 * this.energy + voice * 0.2));
    glow.addColorStop(0.5, rgba(PALETTE.violet, offline ? 0.04 : 0.14 * this.energy));
    glow.addColorStop(1, rgba(PALETTE.violet, 0));
    ctx.fillStyle = glow;
    ctx.beginPath();
    ctx.arc(cx, cy, glowR, 0, Math.PI * 2);
    ctx.fill();

    // blobby body
    const points = 96;
    const wobble = (offline ? 0.01 : 0.03) + voice * 0.12 + hostPulse * 0.6 + (thinking ? 0.02 : 0);
    ctx.beginPath();
    for (let i = 0; i <= points; i++) {
      const ang = (i / points) * Math.PI * 2;
      const n =
        Math.sin(ang * 3 + t * 1.7) * 0.5 +
        Math.sin(ang * 5 - t * 2.3) * 0.3 +
        Math.sin(ang * 7 + t * 3.1) * 0.2;
      const r = radius * (1 + wobble * n);
      const x = cx + Math.cos(ang) * r;
      const y = cy + Math.sin(ang) * r;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    }
    ctx.closePath();
    const body = ctx.createRadialGradient(cx - radius * 0.35, cy - radius * 0.4, radius * 0.1, cx, cy, radius * 1.15);
    if (offline) {
      body.addColorStop(0, 'rgba(120,120,140,0.55)');
      body.addColorStop(1, 'rgba(40,40,60,0.6)');
    } else {
      body.addColorStop(0, rgba([255, 244, 214], 0.95));
      body.addColorStop(0.25, rgba(PALETTE.gold, 0.95));
      body.addColorStop(0.6, rgba(PALETTE.magenta, 0.92));
      body.addColorStop(1, rgba(PALETTE.violet, 0.95));
    }
    ctx.fillStyle = body;
    ctx.fill();

    // specular highlight
    const hl = ctx.createRadialGradient(cx - radius * 0.35, cy - radius * 0.45, 0, cx - radius * 0.35, cy - radius * 0.45, radius * 0.6);
    hl.addColorStop(0, `rgba(255,255,255,${offline ? 0.12 : 0.45})`);
    hl.addColorStop(1, 'rgba(255,255,255,0)');
    ctx.fillStyle = hl;
    ctx.beginPath();
    ctx.arc(cx, cy, radius, 0, Math.PI * 2);
    ctx.fill();

    // thinking comet
    if (thinking) {
      this.thinkPhase += 0.06;
      const orbitR = radius * 1.35;
      for (let k = 0; k < 18; k++) {
        const ang = this.thinkPhase - k * 0.07;
        const x = cx + Math.cos(ang) * orbitR;
        const y = cy + Math.sin(ang) * orbitR;
        ctx.fillStyle = rgba(PALETTE.cyan, (1 - k / 18) * 0.8);
        ctx.beginPath();
        ctx.arc(x, y, Math.max(0.5, 4.5 - k * 0.22), 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // listening ring reacts to the host's voice
    if (listening && !offline) {
      ctx.strokeStyle = rgba(PALETTE.cyan, 0.15 + this.smoothHost * 0.6);
      ctx.lineWidth = 1.5 + this.smoothHost * 3;
      ctx.beginPath();
      ctx.arc(cx, cy, radius * 1.28, 0, Math.PI * 2);
      ctx.stroke();
    }

    requestAnimationFrame(this._frame);
  }
}
