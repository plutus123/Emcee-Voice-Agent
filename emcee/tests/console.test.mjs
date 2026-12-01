// The console page's takeover question, against the real web/js/common.js (ShowConnection) and
// api/token.js, with a fake LiveKit and fake browser globals (no network, no browser). A "crash"
// leaves the mic-bridge participant listed, as LiveKit Cloud does for about 20 s.

import assert from 'node:assert/strict';
import { test } from 'node:test';

Object.assign(process.env, {
  LIVEKIT_URL: 'wss://example.livekit.cloud',
  LIVEKIT_API_KEY: 'APItestkey',
  LIVEKIT_API_SECRET: 'test-secret-test-secret-test-secret-1234',
  EMCEE_OPERATOR_KEY: 'operator-key-0123456789abcdef',
  EMCEE_ACCESS_KEY: 'stage-key-0123456789abcdefgh',
  EMCEE_OPEN_ACCESS: '1',
  EMCEE_ROOM: 'shineon-stage',
});

const claims = (jwt) => JSON.parse(Buffer.from(jwt.split('.')[1], 'base64url').toString('utf8'));

// The LiveKit room, by identity. Joining with a taken identity replaces the older participant
// (LiveKit's DUPLICATE_IDENTITY); a crash removes nothing (the ghost stays listed).
const lkRoom = new Map();
const tokenApi = await import('../api/token.js');
tokenApi.livekit.listParticipants = async () => [...lkRoom.values()];

class MemStorage {
  #m = new Map();
  getItem(k) { return this.#m.has(k) ? this.#m.get(k) : null; }
  setItem(k, v) { this.#m.set(k, String(v)); }
  removeItem(k) { this.#m.delete(k); }
  clear() { this.#m.clear(); }
}
class FakeRoom {
  on() { return this; }
  async connect(_url, jwt) {
    const c = claims(jwt);
    lkRoom.set(c.sub, { identity: c.sub, attributes: c.attributes ?? {} });
  }
  async disconnect() {}
}
Object.assign(globalThis, {
  window: globalThis,
  LivekitClient: {
    Room: FakeRoom,
    RoomEvent: { Disconnected: 'disconnected', Reconnecting: 'reconnecting', SignalReconnecting: 'signalReconnecting', Reconnected: 'reconnected' },
    DisconnectReason: { DUPLICATE_IDENTITY: 2 },
    ParticipantKind: { AGENT: 4 },
    Track: {}, ConnectionState: {}, AudioPresets: {}, LocalAudioTrack: class {}, createAudioAnalyser: () => ({}),
  },
  location: { pathname: '/console', search: '', hash: '' },
  history: { state: null, replaceState() {} },
  localStorage: new MemStorage(),
  sessionStorage: new MemStorage(),
  addEventListener() {},
  dispatchEvent() {},
  async fetch(_path, init) {
    const body = init?.body ? JSON.parse(init.body) : undefined;
    const headers = Object.fromEntries(Object.entries(init?.headers ?? {}).map(([k, v]) => [k.toLowerCase(), v]));
    const out = await new Promise((resolve) => {
      const res = { statusCode: 200, setHeader() {}, end(d) { resolve({ status: this.statusCode, text: String(d ?? '') }); } };
      tokenApi.default({ method: init?.method ?? 'GET', headers, body }, res);
    });
    return { ok: out.status < 400, status: out.status, text: async () => out.text, json: async () => JSON.parse(out.text) };
  },
});
console.warn = () => {}; // ShowConnection logs the 409 it handles
const { ShowConnection } = await import('../web/js/common.js');

/** One load of the console page (a reload is a new one, with the same tab's sessionStorage). */
function pageLoad() {
  const asked = [];
  const conn = new ShowConnection({
    role: 'console',
    room: 'shineon-stage',
    onConnected: async () => {},
    confirmTakeover: async () => {
      asked.push(true);
      return false; // Enter: "No, leave it running"
    },
  });
  return { conn, asked };
}

test('a console that crashed and is reloaded in its tab takes its seat back without asking', async () => {
  lkRoom.clear();
  sessionStorage.clear();
  const before = pageLoad();
  await before.conn.start();
  assert.ok(before.conn.room, 'first load connects');
  // crash: the page dies without leaving, LiveKit still lists the mic bridge; the tab is reloaded
  const after = pageLoad();
  await after.conn.start();
  assert.deepEqual(after.asked, [], 'asked "Another console is running this show" about its own old connection');
  assert.equal(after.conn.stopped, false);
  assert.ok(after.conn.room, 'the reloaded console is connected again');
});

test('a console in another tab is still asked before it takes over, and No leaves it out', async () => {
  lkRoom.clear();
  sessionStorage.clear();
  const running = pageLoad();
  await running.conn.start();
  sessionStorage.clear(); // a different tab has its own sessionStorage
  const other = pageLoad();
  await other.conn.start();
  assert.equal(other.asked.length, 1);
  assert.equal(other.conn.stopped, true);
  assert.equal(other.conn.room, null);
});
