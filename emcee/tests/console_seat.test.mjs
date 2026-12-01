// The console's seat across browser tabs, against the real web/js/common.js (ShowConnection, one
// module instance per page) and api/token.js, with a fake LiveKit, fake per-tab sessionStorage and
// a fake Web Locks manager shared by the tabs (no network, no browser).
//   * A duplicated tab (Duplicate tab, window.open) starts with a copy of the tab's sessionStorage,
//     seat included: it must still be asked before it pushes the running console out.
//   * A crashed console reloaded in its own tab takes its seat back without being asked.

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

// The LiveKit room, by identity: a join with a taken identity replaces the older participant
// (LiveKit's DUPLICATE_IDENTITY, which the test records as a kick).
const lkRoom = new Map();
const kicked = [];
const tokenApi = await import('../api/token.js');
tokenApi.livekit.listParticipants = async () => [...lkRoom.values()];

class MemStorage {
  #m = new Map();
  constructor(from) {
    if (from) for (const [k, v] of from.entries()) this.#m.set(k, v);
  }
  entries() { return this.#m.entries(); }
  getItem(k) { return this.#m.has(k) ? this.#m.get(k) : null; }
  setItem(k, v) { this.#m.set(k, String(v)); }
  removeItem(k) { this.#m.delete(k); }
  clear() { this.#m.clear(); }
}

/** The browser's lock manager: a lock is held until its page goes away. */
class FakeLocks {
  held = new Map(); // name -> page
  page = null; // the page whose script runs now
  async request(name, opts, callback) {
    if (this.held.has(name)) return callback(null); // { ifAvailable: true }: not granted
    this.held.set(name, this.page);
    return callback({ name, mode: opts?.mode ?? 'exclusive' });
  }
  pageGone(page) {
    for (const [name, holder] of this.held) if (holder === page) this.held.delete(name);
  }
}
const locks = new FakeLocks();

let current = null; // the page whose script runs now
class FakeRoom {
  on() { return this; }
  async connect(_url, jwt) {
    const c = claims(jwt);
    if (lkRoom.has(c.sub)) kicked.push(lkRoom.get(c.sub).page);
    lkRoom.set(c.sub, { identity: c.sub, attributes: c.attributes ?? {}, page: current });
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
Object.defineProperty(globalThis, 'navigator', { value: { locks }, configurable: true, writable: true });
console.warn = () => {}; // ShowConnection logs the 409 it handles

let loads = 0;

/** One page load of the console in a tab (its own module instance; the tab's sessionStorage). */
async function openConsole(tabStorage) {
  const page = { name: `page ${++loads}`, storage: tabStorage, asked: [] };
  const { ShowConnection } = await import(`../web/js/common.js?${page.name.replace(' ', '=')}`);
  page.conn = new ShowConnection({
    role: 'console',
    room: 'shineon-stage',
    onConnected: async () => {},
    confirmTakeover: async () => {
      page.asked.push(true);
      return false; // "No, leave it running"
    },
  });
  page.connect = async () => {
    current = page;
    locks.page = page;
    globalThis.sessionStorage = page.storage;
    await page.conn.start();
  };
  return page;
}

test('a duplicated console tab is asked before it pushes the running console out', async () => {
  lkRoom.clear();
  kicked.length = 0;
  const tab = new MemStorage();
  const running = await openConsole(tab);
  await running.connect();
  assert.ok(running.conn.room, 'the console connects');

  const copy = await openConsole(new MemStorage(tab)); // Duplicate tab: sessionStorage copied, seat included
  assert.equal(copy.storage.getItem('emcee.seat'), tab.getItem('emcee.seat'));
  await copy.connect();
  assert.deepEqual(copy.asked, [true], 'the copy took the seat over without asking');
  assert.equal(copy.conn.stopped, true, 'No leaves the copy out');
  assert.deepEqual(kicked, [], 'the running console was pushed out');
  assert.notEqual(copy.storage.getItem('emcee.seat'), tab.getItem('emcee.seat'), 'the copy has a seat of its own');
});

test('a crashed console reloaded in its own tab still takes its seat back without asking', async () => {
  lkRoom.clear();
  kicked.length = 0;
  const tab = new MemStorage();
  const before = await openConsole(tab);
  await before.connect();
  // crash: the page dies without leaving the room (LiveKit still lists it), its locks go with it
  locks.pageGone(before);
  const after = await openConsole(tab); // reload: the same tab, the same sessionStorage
  await after.connect();
  assert.deepEqual(after.asked, []);
  assert.ok(after.conn.room, 'the reloaded console is connected again');
  assert.equal(lkRoom.get('mic-bridge').page, after);
});
