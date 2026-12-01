// The stage display page (web/js/stage.js + common.js) and the key a browser already holds: on
// open pages it must not copy the console's operator key into its own slot (B4), on locked pages
// it keeps the key the server accepted. Runs the real page scripts with fake browser globals and
// the real api/config.js and api/token.js handlers in-process (no network, no browser). Each case
// runs in a child process: the page scripts run once, when imported.

import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

const OPERATOR = 'operator-key-0123456789abcdef';

async function loadStagePage(open) {
  Object.assign(process.env, {
    LIVEKIT_URL: 'wss://example.livekit.cloud', LIVEKIT_API_KEY: 'APItestkey',
    LIVEKIT_API_SECRET: 'test-secret-test-secret-test-secret-1234', EMCEE_OPERATOR_KEY: OPERATOR,
    EMCEE_ACCESS_KEY: 'stage-key-0123456789abcdefgh', EMCEE_OPEN_ACCESS: open, EMCEE_ROOM: 'shineon-stage',
    EMCEE_AGENT_NAME: 'emcee-cloud',
  });
  const tokenApi = await import('../api/token.js');
  tokenApi.livekit.listParticipants = async () => [];
  const configApi = (await import('../api/config.js')).default;
  class MemStorage {
    #m = new Map();
    getItem(k) { return this.#m.has(k) ? this.#m.get(k) : null; }
    setItem(k, v) { this.#m.set(k, String(v)); }
    removeItem(k) { this.#m.delete(k); }
    dump() { return Object.fromEntries(this.#m); }
  }
  const noop = new Proxy(function () {}, { get: (_t, p) => (p === Symbol.toPrimitive ? () => 0 : noop), apply: () => noop });
  const el = () => ({ textContent: '', hidden: false, style: {}, width: 0, height: 0, clientWidth: 100, clientHeight: 100,
    classList: { add() {}, remove() {}, toggle() {} }, addEventListener() {}, appendChild() {}, getContext: () => noop });
  const els = new Map();
  class FakeRoom {
    remoteParticipants = new Map();
    on() { return this; }
    registerTextStreamHandler() {}
    async connect() {}
    async disconnect() {}
  }
  const localStorage = new MemStorage();
  localStorage.setItem('emcee.key.console', OPERATOR); // the console page already ran in this browser
  Object.assign(globalThis, {
    window: globalThis, devicePixelRatio: 1,
    LivekitClient: { Room: FakeRoom, RoomEvent: {}, DisconnectReason: {}, ParticipantKind: { AGENT: 4 }, Track: { Kind: {} },
      ConnectionState: {}, AudioPresets: {}, LocalAudioTrack: class {}, createAudioAnalyser: () => ({}) },
    location: { pathname: '/stage', search: '', hash: '' },
    history: { state: null, replaceState() {} },
    localStorage, sessionStorage: new MemStorage(),
    addEventListener() {}, dispatchEvent() {}, matchMedia: () => ({ matches: false }), requestAnimationFrame() {},
    document: { getElementById: (id) => els.get(id) ?? (els.set(id, el()), els.get(id)), createElement: el,
      body: el(), documentElement: el(), addEventListener() {}, title: '' },
    async fetch(path, init) {
      const headers = Object.fromEntries(Object.entries(init?.headers ?? {}).map(([k, v]) => [k.toLowerCase(), v]));
      const handler = path === '/api/config' ? configApi : tokenApi.default;
      const out = await new Promise((resolve) => {
        const res = { statusCode: 200, setHeader() {}, end(d) { resolve({ status: this.statusCode, text: String(d ?? '') }); } };
        handler({ method: init?.method ?? 'GET', headers, body: init?.body ? JSON.parse(init.body) : undefined }, res);
      });
      return { ok: out.status < 400, status: out.status, text: async () => out.text, json: async () => JSON.parse(out.text) };
    },
  });
  console.warn = () => {};
  await import('../web/js/stage.js');
  for (let i = 0; i < 50; i++) await new Promise((r) => setTimeout(r, 2));
  return { storage: localStorage.dump(), status: els.get('conn')?.textContent };
}

if (process.env.STAGE_PAGE_CASE !== undefined) {
  console.log(JSON.stringify(await loadStagePage(process.env.STAGE_PAGE_CASE)));
  process.exit(0);
}

function run(open) {
  const out = spawnSync(process.execPath, [fileURLToPath(import.meta.url)], {
    env: { ...process.env, STAGE_PAGE_CASE: open, NODE_TEST_CONTEXT: '' }, encoding: 'utf8', timeout: 30_000,
  });
  assert.equal(out.status, 0, out.stderr);
  return JSON.parse(out.stdout.trim().split('\n').pop());
}

test('open pages: the stage display leaves the console\'s operator key where it is', () => {
  const page = run('1');
  assert.deepEqual(page.storage, { 'emcee.key.console': OPERATOR }); // nothing copied into the stage slot
});

test('locked pages: the stage display keeps the key the server accepted in its own slot', () => {
  const page = run('');
  assert.equal(page.storage['emcee.key.stage'], OPERATOR); // (the operator key opens the stage display too)
});
