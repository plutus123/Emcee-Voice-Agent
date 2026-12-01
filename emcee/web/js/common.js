// Shared helpers for the Emcee pages. Vanilla JS on top of the vendored livekit-client UMD build
// (global `LivekitClient`), so the show laptop needs no CDN and no build step.

const LK = window.LivekitClient;
if (!LK) throw new Error('livekit-client failed to load (web/vendor/livekit-client-*.umd.js)');

export const {
  Room,
  RoomEvent,
  Track,
  ConnectionState,
  DisconnectReason,
  ParticipantKind,
  AudioPresets,
  LocalAudioTrack,
  createAudioAnalyser,
} = LK;

export const RPC_METHOD = 'emcee.command';
export const EVENTS_TOPIC = 'emcee.events';
export const TRANSCRIPTION_TOPIC = 'lk.transcription';

export const params = new URLSearchParams(location.search);

/**
 * Access key for the hosted (Vercel) pages and LAN mode, from `#key=…` (preferred: never sent to
 * the server, so never in its logs) or `?key=…`. It is saved in this browser and removed from
 * the address bar at once, so later visits need no key. `#key=` (empty) forgets it.
 *
 * One slot per page: opening the stage link in the console's browser must not replace the
 * operator key the console needs. The stage display falls back to the console's key (the
 * operator key opens it too); 'emcee.key' is what the start page (index.html) stores.
 */
const PAGE = location.pathname.replace(/\/+$/, '').split('/').pop() || 'index';
const KEY_SLOT = PAGE === 'console' ? 'emcee.key.console' : 'emcee.key.stage';
const KEY_FALLBACKS = PAGE === 'console' ? ['emcee.key'] : ['emcee.key.console', 'emcee.key'];

function takeAccessKey() {
  const hash = new URLSearchParams(location.hash.slice(1));
  const fromUrl = hash.has('key') ? hash.get('key') : params.get('key');
  if (fromUrl !== null) {
    hash.delete('key');
    params.delete('key');
    const query = params.toString();
    const frag = hash.toString();
    history.replaceState(history.state, '', `${location.pathname}${query ? `?${query}` : ''}${frag ? `#${frag}` : ''}`);
    try {
      if (fromUrl) localStorage.setItem(KEY_SLOT, fromUrl);
      else localStorage.removeItem(KEY_SLOT);
    } catch {
      /* private mode: the key still works for this page load */
    }
    if (fromUrl) return fromUrl;
  }
  try {
    for (const slot of [KEY_SLOT, ...KEY_FALLBACKS]) {
      const key = localStorage.getItem(slot);
      if (key) return key;
    }
  } catch {
    /* storage blocked */
  }
  return '';
}
let accessKey = takeAccessKey();
// A #key= link pasted into a tab that is already open only changes the fragment (no reload):
// take the key now (and out of the address bar), then let the page decide what to do.
addEventListener('hashchange', () => {
  if (!new URLSearchParams(location.hash.slice(1)).has('key')) return;
  accessKey = takeAccessKey();
  dispatchEvent(new Event('emcee:key'));
});

/** The server accepted this page's key: keep it in the page's own slot (it may have come from
 * a fallback slot), so a key opened later on another page can't take its place. */
export function keepAccessKey() {
  try {
    if (accessKey && localStorage.getItem(KEY_SLOT) !== accessKey) localStorage.setItem(KEY_SLOT, accessKey);
  } catch {
    /* storage blocked */
  }
}

/** This tab's console seat: a random id kept for the life of the tab (sessionStorage survives a
 * reload, also of a crashed tab). The hosted API lets a console take back a seat its own tab still
 * holds: LiveKit lists a crashed or cut-off console for about 20 s. A duplicated tab (Duplicate
 * tab, window.open) starts with a copy of sessionStorage, seat included, so each page holds a Web
 * Lock on its seat while it is open: a copy finds the lock taken, picks a new seat and is asked
 * like any other console. (Pages without Web Locks, plain http on the LAN, keep the copied seat;
 * the laptop's own server never asks anyway.) */
const newSeat = () =>
  Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, '0')).join('');
const seatsHeld = new Map(); // seat -> Promise<boolean>: does this page hold that seat's lock?

function holdSeat(seat) {
  const locks = globalThis.navigator?.locks;
  if (!locks) return Promise.resolve(true);
  return new Promise((resolve) => {
    locks
      .request(`emcee.seat.${seat}`, { ifAvailable: true }, (lock) => {
        resolve(!!lock);
        return lock ? new Promise(() => {}) : undefined; // held until this page goes away
      })
      .catch(() => resolve(true));
  });
}

async function tabSeat() {
  try {
    let seat = sessionStorage.getItem('emcee.seat');
    if (seat) {
      if (!seatsHeld.has(seat)) seatsHeld.set(seat, holdSeat(seat));
      if (!(await seatsHeld.get(seat))) seat = null; // the open tab this one was copied from holds it
    }
    if (!seat) {
      seat = newSeat();
      sessionStorage.setItem('emcee.seat', seat);
      seatsHeld.set(seat, holdSeat(seat));
      await seatsHeld.get(seat);
    }
    return seat;
  } catch {
    return ''; // storage blocked: this tab is asked like any other console
  }
}

/** GET (no body) or POST JSON to the stage server / hosted API, with the access key if any. */
export async function api(path, body) {
  const headers = { 'Content-Type': 'application/json' };
  if (accessKey) headers['X-Emcee-Key'] = accessKey;
  const init = body === undefined ? { headers } : { method: 'POST', headers, body: JSON.stringify(body) };
  const res = await fetch(path, init);
  if (!res.ok) {
    const err = new Error(`${path} → HTTP ${res.status}: ${(await res.text()).slice(0, 200)}`);
    err.status = res.status;
    throw err;
  }
  return res.json();
}

export const getConfig = () => api('/api/config');

/** The Emcee agent participant in the room, if it is there. */
export function findEmcee(room, agentName) {
  if (!room) return null;
  for (const p of room.remoteParticipants.values()) {
    if (p.kind !== ParticipantKind.AGENT) continue;
    const name = p.attributes?.['lk.agent.name'];
    if (!agentName || !name || name === agentName) return p;
  }
  return null;
}

/** Call an operator command on Emcee (see cohost/emcee.py `_commands`). */
export async function emceeCommand(room, agentName, action, args = {}) {
  const agent = findEmcee(room, agentName);
  if (!agent) throw new Error('Emcee is not in the room yet');
  const reply = await room.localParticipant.performRpc({
    destinationIdentity: agent.identity,
    method: RPC_METHOD,
    payload: JSON.stringify({ action, ...args }),
    responseTimeout: 8000,
  });
  return JSON.parse(reply || '{}');
}

export function safeJson(text, fallback = null) {
  try {
    return JSON.parse(text);
  } catch {
    return fallback;
  }
}

export const store = {
  get(key, fallback = null) {
    try {
      const v = localStorage.getItem(`emcee.${key}`);
      return v === null ? fallback : JSON.parse(v);
    } catch {
      return fallback;
    }
  },
  set(key, value) {
    try {
      localStorage.setItem(`emcee.${key}`, JSON.stringify(value));
    } catch {
      /* private mode / blocked storage: settings just won't persist */
    }
  },
};

/**
 * A LiveKit connection that keeps itself alive for a whole show.
 *
 * - LiveKit's own reconnect handles short blips (ICE restart / resume).
 * - If that gives up, or the room was closed, we build a fresh Room with a fresh token and
 *   join again (with back-off), forever, unless the page asked to disconnect or another tab
 *   took over the same identity.
 *
 * `setup(room)` must attach all handlers to a new Room; `onConnected(room)` runs after every
 * (re)join; `onStatus(text, kind)` reports progress for the UI.
 *
 * A console that finds another console already running the show (the hosted API answers 409:
 * both would join as the mic bridge, and LiveKit drops the older one) asks
 * `confirmTakeover()` first, and joins only on a clear yes. Once it has joined, the seat is its
 * own: rejoining after a drop never asks again, and neither does a reload of the same tab (its
 * `seat` id matches the connection LiveKit may still list for about 20 s).
 */
export class ShowConnection {
  constructor({ role, room: roomName, roomOptions = {}, connectOptions = {}, setup, onConnected, onStatus, confirmTakeover }) {
    this.role = role;
    this.roomName = roomName;
    this.roomOptions = roomOptions;
    this.connectOptions = connectOptions;
    this.setup = setup;
    this.onConnected = onConnected;
    this.onStatus = onStatus || (() => {});
    this.confirmTakeover = confirmTakeover || (async () => false);
    this.takeover = false;
    this.room = null;
    this.stopped = true;
    this.attempt = 0;
    this.timer = null;
  }

  async start() {
    this.stopped = false;
    clearTimeout(this.timer);
    await this._join();
  }

  async stop() {
    this.stopped = true;
    clearTimeout(this.timer);
    const room = this.room;
    this.room = null;
    if (room) await room.disconnect();
    this.onStatus('Disconnected', 'offline');
  }

  async _join() {
    if (this.stopped) return;
    this.onStatus(this.attempt ? `Reconnecting (try ${this.attempt + 1})…` : 'Connecting…', 'reconnecting');
    let room;
    try {
      const request = { role: this.role, room: this.roomName };
      if (this.role === 'console') request.seat = await tabSeat();
      if (this.takeover) request.takeover = true;
      const { url, token } = await api('/api/token', request);
      room = new Room({
        adaptiveStream: false,
        dynacast: false,
        // LiveKit retries quick blips itself for ~1 minute; after that we start over ourselves.
        reconnectPolicy: {
          nextRetryDelayInMs: ({ elapsedMs, retryCount }) =>
            elapsedMs > 60_000 ? null : Math.min(300 + retryCount * 700, 4000),
        },
        ...this.roomOptions,
      });
      room.on(RoomEvent.Disconnected, (reason) => this._onDisconnected(room, reason));
      room.on(RoomEvent.Reconnecting, () => this.onStatus('Reconnecting…', 'reconnecting'));
      room.on(RoomEvent.SignalReconnecting, () => this.onStatus('Reconnecting…', 'reconnecting'));
      room.on(RoomEvent.Reconnected, () => this.onStatus('Connected', 'connected'));
      this.setup?.(room);
      this.room = room;
      await room.connect(url, token, this.connectOptions);
      if (this.stopped) {
        await room.disconnect();
        return;
      }
      this.attempt = 0;
      this.takeover = true; // this page's own seat now: rejoining after a drop must not ask again
      this.onStatus('Connected', 'connected');
      await this.onConnected?.(room);
    } catch (err) {
      console.warn('[emcee] connect failed', err);
      if (room && this.room === room) this.room = null;
      try {
        await room?.disconnect();
      } catch {
        /* ignore */
      }
      if (err?.status === 409 && !this.takeover) {
        this.onStatus('Another console is running this show', 'reconnecting');
        const yes = await this.confirmTakeover();
        if (this.stopped) return;
        if (yes) {
          this.takeover = true;
          await this._join();
          return;
        }
        this.stopped = true;
        this.onStatus('Not connected: another console is running this show', 'offline');
        return;
      }
      if (err?.status === 403) {
        // a wrong or missing key: retrying forever would only hide the real problem
        this.stopped = true;
        this.onStatus(`Access denied: ${err.message.split(': ').slice(1).join(': ') || 'wrong key'}`, 'offline');
        return;
      }
      this._retry(`Connection failed: ${err?.message || err}`);
    }
  }

  _onDisconnected(room, reason) {
    if (room !== this.room) return; // an old Room we already replaced
    this.room = null;
    if (this.stopped) return;
    if (reason === DisconnectReason.DUPLICATE_IDENTITY) {
      this.stopped = true;
      this.onStatus('Another tab or laptop took over this connection', 'offline');
      return;
    }
    this._retry('Connection lost');
  }

  _retry(message) {
    if (this.stopped) return;
    this.attempt += 1;
    const delay = Math.min(1000 * 2 ** Math.min(this.attempt, 4), 15_000);
    this.onStatus(`${message} · retrying in ${Math.round(delay / 1000)}s`, 'reconnecting');
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this._join(), delay);
  }
}

/** Reads a 0..1 voice level from an audio track (works muted, at volume 0, or before playback). */
export class LevelMeter {
  constructor(track, { local = false } = {}) {
    this.track = track;
    this.analyser = null;
    try {
      this.analyser = createAudioAnalyser(track, {
        cloneTrack: local,
        fftSize: 512,
        smoothingTimeConstant: 0.5,
        minDecibels: -95,
        maxDecibels: -15,
      });
      this.analyser.analyser.context.resume?.().catch(() => {});
    } catch (err) {
      console.warn('[emcee] level meter unavailable', err);
    }
  }

  get running() {
    return this.analyser?.analyser.context.state === 'running';
  }

  resume() {
    this.analyser?.analyser.context.resume?.().catch(() => {});
  }

  level() {
    if (!this.analyser) return 0;
    return Math.min(1, this.analyser.calculateVolume() * 2.2);
  }

  async cleanup() {
    try {
      await this.analyser?.cleanup();
    } catch {
      /* ignore */
    }
    this.analyser = null;
  }
}

export function escapeHtml(s) {
  return String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c]);
}
