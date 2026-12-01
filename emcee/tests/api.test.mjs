// Tests for the Vercel API (api/): who gets which token. Run with `npm test` (no network).

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const OPERATOR = 'operator-key-0123456789abcdef';
const STAGE = 'stage-key-0123456789abcdefgh';
Object.assign(process.env, {
  LIVEKIT_URL: 'wss://example.livekit.cloud',
  LIVEKIT_API_KEY: 'APItestkey',
  LIVEKIT_API_SECRET: 'test-secret-test-secret-test-secret-1234',
  EMCEE_OPERATOR_KEY: OPERATOR,
  EMCEE_ACCESS_KEY: STAGE,
  EMCEE_AGENT_NAME: 'emcee-cloud',
  EMCEE_ROOM: 'shineon-stage',
  EMCEE_OPEN_ACCESS: '',
});

const token = (await import('../api/token.js')).default;
const { livekit } = await import('../api/token.js');
const { requireAccess, settings } = await import('../api/_lib.js');
// No network in these tests: the room is empty unless a test says otherwise.
let inRoom = [];
livekit.listParticipants = async () => inRoom;
const config = (await import('../api/config.js')).default;
const ensureAgent = (await import('../api/ensure-agent.js')).default;
const healthz = (await import('../api/healthz.js')).default;
const { publicEvent } = await import('../api/config.js');

function call(handler, { method = 'POST', key, type = 'application/json', body } = {}) {
  const headers = {};
  if (key) headers['x-emcee-key'] = key;
  if (type) headers['content-type'] = type;
  return new Promise((resolve, reject) => {
    const res = {
      statusCode: 200,
      headers: {},
      setHeader(name, value) {
        this.headers[name.toLowerCase()] = value;
      },
      end(data) {
        const text = String(data ?? '');
        let json = null;
        try {
          json = JSON.parse(text);
        } catch {}
        resolve({ status: this.statusCode, headers: this.headers, text, json });
      },
    };
    Promise.resolve(handler({ method, headers, body }, res)).catch(reject);
  });
}

const claims = (jwt) => JSON.parse(Buffer.from(jwt.split('.')[1], 'base64url').toString('utf8'));

test('no key, wrong key: 403 everywhere that needs one', async () => {
  for (const [handler, method] of [[token, 'POST'], [config, 'GET'], [ensureAgent, 'POST']]) {
    assert.equal((await call(handler, { method, body: { role: 'stage' } })).status, 403);
    assert.equal((await call(handler, { method, key: 'x'.repeat(30), body: { role: 'stage' } })).status, 403);
  }
});

test('stage key: watch-only token for the show room, no agent dispatch', async () => {
  const r = await call(token, { key: STAGE, body: { role: 'stage', room: 'other-room' } });
  assert.equal(r.status, 200);
  assert.equal(r.json.room, 'shineon-stage'); // cannot pick a room
  assert.match(r.json.identity, /^stage-[0-9a-f]{6}$/);
  const c = claims(r.json.token);
  assert.equal(c.video.room, 'shineon-stage');
  assert.equal(c.video.canPublish, false);
  assert.equal(c.video.canPublishData, false);
  assert.equal(c.video.canUpdateOwnMetadata, false);
  assert.equal(c.attributes['emcee.role'], 'stage');
  assert.deepEqual(c.roomConfig.agents ?? [], []); // never brings Emcee...
  assert.equal(c.roomConfig.departureTimeout, 180); // ...but a room it creates outlives a reload
  assert.equal(r.headers['cache-control'], 'no-store');
});

test('stage key cannot get operator roles or summon Emcee', async () => {
  for (const role of ['console', 'control']) {
    assert.equal((await call(token, { key: STAGE, body: { role } })).status, 403);
  }
  assert.equal((await call(ensureAgent, { key: STAGE, body: {} })).status, 403);
});

test('operator key: mic bridge token that brings Emcee (emcee-cloud) along', async () => {
  const r = await call(token, { key: OPERATOR, body: { role: 'console', room: 'rehearsal-1' } });
  assert.equal(r.status, 200);
  assert.equal(r.json.identity, 'mic-bridge');
  assert.equal(r.json.room, 'rehearsal-1');
  const c = claims(r.json.token);
  assert.equal(c.video.canPublish, true);
  assert.deepEqual(c.video.canPublishSources, ['microphone']);
  assert.equal(c.video.canPublishData, true);
  assert.equal(c.video.canUpdateOwnMetadata, false);
  assert.equal(c.attributes['emcee.role'], 'console');
  assert.equal(c.roomConfig.agents[0].agentName, 'emcee-cloud');
  // 10 minutes: enough to join (LiveKit renews a connected page's token), and a kept token soon expires
  assert.ok(Math.abs(c.exp - c.nbf - 600) <= 5, String(c.exp - c.nbf));
});

test('bad input is rejected', async () => {
  assert.equal((await call(token, { key: OPERATOR, body: { role: 'admin' } })).status, 400);
  assert.equal((await call(token, { key: OPERATOR, body: { role: 'console', room: 'no spaces!' } })).status, 400);
  assert.equal((await call(token, { key: OPERATOR, body: '{not json' })).status, 400);
  assert.equal((await call(token, { key: OPERATOR, body: [1, 2] })).status, 400);
  assert.equal((await call(token, { key: OPERATOR, type: 'text/plain', body: '{}' })).status, 415);
  const get = await call(token, { method: 'GET', key: OPERATOR });
  assert.equal(get.status, 405);
  assert.equal(get.headers.allow, 'POST');
  assert.equal((await call(token, { method: 'OPTIONS', key: OPERATOR })).status, 405);
});

test('config: either key, public event fields only', async () => {
  const r = await call(config, { method: 'GET', key: STAGE });
  assert.equal(r.status, 200);
  assert.equal(r.json.agent_name, 'emcee-cloud');
  assert.equal(r.json.hosted, true);
  assert.equal(r.json.access, 'stage');
  assert.equal((await call(config, { method: 'GET', key: OPERATOR })).json.access, 'operator');
  assert.deepEqual(Object.keys(r.json.event).sort(), ['cohost_name', 'date', 'host_name', 'lineup', 'name', 'tagline', 'venue']);
  const text = readFileSync(new URL('../event.yaml', import.meta.url), 'utf8');
  assert.ok(!JSON.stringify(r.json).includes('voice_style'));
  assert.equal(r.json.event.lineup.length, publicEvent(text).lineup.length);
});

test('publicEvent mirrors cohost/config.py', () => {
  const e = publicEvent('event: {name: " Gala "}\nlineup: ["Solo", {name: Duo, act: dance}, {act: nameless}, 7]\n');
  assert.equal(e.name, 'Gala');
  assert.equal(e.cohost_name, 'Emcee');
  assert.deepEqual(e.lineup, [
    { name: 'Solo', act: '', notes: '' },
    { name: 'Duo', act: 'dance', notes: '' },
  ]);
  assert.equal(publicEvent('').name, 'Shine-on');
});

test('misconfigured server fails closed', async () => {
  const saved = { ...process.env };
  try {
    process.env.EMCEE_ACCESS_KEY = OPERATOR; // same key for both: refuse
    assert.equal((await call(token, { key: OPERATOR, body: { role: 'stage' } })).status, 500);
    process.env.EMCEE_ACCESS_KEY = STAGE;
    process.env.EMCEE_OPERATOR_KEY = 'short';
    assert.equal((await call(token, { key: 'short', body: { role: 'console' } })).status, 500);
    delete process.env.EMCEE_OPERATOR_KEY;
    assert.equal((await call(config, { method: 'GET', key: STAGE })).status, 500);
  } finally {
    Object.assign(process.env, saved);
  }
});

/** Run fn with EMCEE_OPEN_ACCESS set to value, then put it back. */
async function withOpenAccess(value, fn) {
  const saved = process.env.EMCEE_OPEN_ACCESS;
  process.env.EMCEE_OPEN_ACCESS = value;
  try {
    await fn();
  } finally {
    process.env.EMCEE_OPEN_ACCESS = saved;
  }
}

test('open pages (EMCEE_OPEN_ACCESS=1): no key needed, and a key a browser still holds is ignored', async () => {
  await withOpenAccess('1', async () => {
    const cfg = await call(config, { method: 'GET' });
    assert.equal(cfg.status, 200);
    assert.equal(cfg.json.access, 'open');
    for (const key of [undefined, STAGE, OPERATOR, 'an-old-rotated-key-0123456789']) {
      const r = await call(token, { key, body: { role: 'console' } });
      assert.equal(r.status, 200, String(key));
      assert.equal(r.json.identity, 'mic-bridge');
      assert.equal(r.json.room, 'shineon-stage');
      const c = claims(r.json.token);
      assert.equal(c.video.canPublish, true);
      assert.equal(c.attributes['emcee.role'], 'console');
      assert.equal(c.roomConfig.agents[0].agentName, 'emcee-cloud');
    }
    assert.equal(requireAccess({ headers: { 'x-emcee-key': 'x'.repeat(30) } }, settings()), 'open');
  });
});

test('open pages: a stage display stays watch-only and never brings Emcee', async () => {
  await withOpenAccess('1', async () => {
    const r = await call(token, { body: { role: 'stage' } });
    assert.equal(r.status, 200);
    assert.match(r.json.identity, /^stage-[0-9a-f]{6}$/);
    const c = claims(r.json.token);
    assert.equal(c.video.room, 'shineon-stage');
    assert.equal(c.video.canPublish, false);
    assert.deepEqual(c.video.canPublishSources ?? [], []);
    assert.equal(c.video.canPublishData, false);
    assert.equal(c.video.canUpdateOwnMetadata, false);
    assert.deepEqual(c.roomConfig.agents ?? [], []);
    // pinned to the show room, whatever it asks for
    assert.equal((await call(token, { body: { role: 'stage', room: 'rehearsal-1' } })).json.room, 'shineon-stage');
  });
});

test('open pages only run the show room: another room is refused, never switched', async () => {
  const saved = livekit.listParticipants;
  const looked = [];
  livekit.listParticipants = async (room) => looked.push(room) && [];
  try {
    await withOpenAccess('1', async () => {
      // any page can send takeover or a seat, and a room name differs from the show room in casing alone
      for (const room of ['rehearsal-1', 'SHINEON-STAGE', 'Shineon-Stage']) {
        for (const extra of [{}, { takeover: true }, { seat: 'a'.repeat(32) }]) {
          for (const role of ['console', 'control']) {
            const r = await call(token, { body: { role, room, ...extra } });
            assert.equal(r.status, 403, `${role} ${room} ${JSON.stringify(extra)}`);
            assert.match(r.text, /open pages only run the show room \(shineon-stage\); lock the pages to use another room/);
          }
        }
        assert.equal((await call(ensureAgent, { body: { room } })).status, 403, room);
      }
      assert.deepEqual(looked, [], 'a refused room was looked up in LiveKit first');
      for (const role of ['console', 'control']) {
        assert.equal((await call(token, { body: { role, room: 'shineon-stage' } })).status, 200, role);
      }
    });
  } finally {
    livekit.listParticipants = saved;
  }
  // the operator key, on locked pages, still picks any room
  assert.equal((await call(token, { key: OPERATOR, body: { role: 'console', room: 'rehearsal-1' } })).json.room, 'rehearsal-1');
});

for (const [label, open, key, role, bringsEmcee] of [
  ['open stage display', '1', undefined, 'stage', false],
  ['open console', '1', undefined, 'console', true],
  ['open control', '1', undefined, 'control', true],
  ['locked stage key', '', STAGE, 'stage', false],
  ['locked operator console', '', OPERATOR, 'console', true],
  ['locked operator key on a stage display', '', OPERATOR, 'stage', false],
]) {
  test(`${label}: a room this page creates outlives a drop by 3 min${bringsEmcee ? ' and brings Emcee' : ', without Emcee'}`, async () => {
    await withOpenAccess(open, async () => {
      const r = await call(token, { key, body: { role } });
      assert.equal(r.status, 200);
      const rc = claims(r.json.token).roomConfig;
      assert.ok(rc, "no roomConfig: a room this page creates gets LiveKit's 20 s default");
      assert.equal(rc.departureTimeout, 180);
      assert.equal(rc.emptyTimeout, 900);
      assert.deepEqual((rc.agents ?? []).map((a) => a.agentName), bringsEmcee ? ['emcee-cloud'] : []);
      const c = claims(r.json.token);
      assert.equal(c.exp - c.nbf, 600, 'every token is good for 10 minutes'); // (a connected page renews its own)
    });
  });
}

test('only EMCEE_OPEN_ACCESS=1 opens the pages', async () => {
  for (const value of ['0', 'true', 'yes', 'on', ' ', '11', '']) {
    await withOpenAccess(value, async () => {
      assert.equal((await call(config, { method: 'GET' })).status, 403, JSON.stringify(value));
      assert.equal((await call(token, { body: { role: 'console' } })).status, 403, JSON.stringify(value));
    });
  }
});

test('a second console must ask before taking over the one running the show', async () => {
  try {
    inRoom = [{ identity: 'Emcee' }, { identity: 'mic-bridge' }];
    const r = await call(token, { key: OPERATOR, body: { role: 'console', room: 'rehearsal-1' } });
    assert.equal(r.status, 409);
    assert.equal(r.json.error, 'console_in_use');
    const yes = await call(token, { key: OPERATOR, body: { role: 'console', room: 'rehearsal-1', takeover: true } });
    assert.equal(yes.status, 200);
    assert.equal(yes.json.identity, 'mic-bridge');
    assert.equal((await call(token, { key: OPERATOR, body: { role: 'console', takeover: 'yes' } })).status, 409);
    // other roles join under their own identities: nobody is pushed out
    assert.equal((await call(token, { key: OPERATOR, body: { role: 'control' } })).status, 200);
    assert.equal((await call(token, { key: STAGE, body: { role: 'stage' } })).status, 200);
    await withOpenAccess('1', async () => {
      assert.equal((await call(token, { body: { role: 'console' } })).status, 409);
    });
    inRoom = [{ identity: 'Emcee' }, { identity: 'stage-abc123' }];
    assert.equal((await call(token, { key: OPERATOR, body: { role: 'console' } })).status, 200);
  } finally {
    inRoom = [];
  }
});

test('open pages: the console can summon Emcee without a key, into the show room', async () => {
  const { livekit: lk } = await import('../api/ensure-agent.js');
  const saved = { ...lk };
  const made = [];
  lk.rooms = () => ({ listParticipants: async () => [] });
  lk.dispatches = () => ({ listDispatch: async () => [], createDispatch: async (room, agent) => made.push([room, agent]) });
  try {
    await withOpenAccess('1', async () => {
      const r = await call(ensureAgent, { body: { room: 'shineon-stage' } });
      assert.equal(r.status, 200);
      assert.equal(r.json.dispatched, true);
      assert.equal((await call(ensureAgent, { body: { room: 'rehearsal-1' } })).status, 403);
      assert.equal((await call(ensureAgent, { body: { room: 'SHINEON-STAGE' } })).status, 403);
    });
    assert.deepEqual(made, [['shineon-stage', 'emcee-cloud']]);
    assert.equal((await call(ensureAgent, { body: {} })).status, 403); // locked: no key, no summon
  } finally {
    Object.assign(lk, saved);
  }
});

test('a summon that LiveKit refuses tells the page nothing about the project', async () => {
  const { livekit: lk } = await import('../api/ensure-agent.js');
  const saved = { ...lk };
  lk.rooms = () => ({
    listParticipants: async () => {
      throw new Error('twirp error unauthenticated: project p_secretproject123 over quota');
    },
  });
  try {
    await withOpenAccess('1', async () => {
      const r = await call(ensureAgent, { body: {} });
      assert.equal(r.status, 502);
      assert.equal(r.json.ok, false);
      assert.ok(!r.text.includes('p_secretproject123') && !r.text.includes('twirp'), r.text);
    });
  } finally {
    Object.assign(lk, saved);
  }
});

test('a console tab takes back its own seat that LiveKit still lists, and is asked about any other', async () => {
  const seat = 'a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6';
  try {
    const first = await call(token, { key: OPERATOR, body: { role: 'console', seat } });
    assert.equal(first.status, 200);
    assert.equal(claims(first.json.token).attributes['emcee.seat'], seat);
    // the tab crashed, or reloaded while the Wi-Fi was down: LiveKit lists its old connection ~20 s
    inRoom = [{ identity: 'mic-bridge', attributes: { 'emcee.role': 'console', 'emcee.seat': seat } }];
    assert.equal((await call(token, { key: OPERATOR, body: { role: 'console', seat } })).status, 200);
    await withOpenAccess('1', async () => {
      assert.equal((await call(token, { body: { role: 'console', seat } })).status, 200);
    });
    // another tab, no seat, or a malformed one: asked first
    for (const other of [undefined, '', 'b'.repeat(32), 'short', `${seat}!`, 42]) {
      assert.equal((await call(token, { key: OPERATOR, body: { role: 'console', seat: other } })).status, 409, String(other));
    }
    // a console that joined without a seat can never be claimed
    inRoom = [{ identity: 'mic-bridge', attributes: { 'emcee.role': 'console' } }];
    assert.equal((await call(token, { key: OPERATOR, body: { role: 'console', seat } })).status, 409);
    // only the console token carries a seat, and only a well-formed one
    const control = await call(token, { key: OPERATOR, body: { role: 'control', seat } });
    assert.equal(claims(control.json.token).attributes['emcee.seat'], undefined);
    inRoom = [];
    for (const bad of ['short', `${seat}!`, 'x'.repeat(65), 42, { seat }]) {
      const r = await call(token, { key: OPERATOR, body: { role: 'console', seat: bad } });
      assert.equal(r.status, 200, String(bad));
      assert.equal(claims(r.json.token).attributes['emcee.seat'], undefined, String(bad));
    }
  } finally {
    inRoom = [];
  }
});

test('a console can always connect when LiveKit cannot say who is in the room', async () => {
  const saved = { list: livekit.listParticipants, timeout: livekit.checkTimeoutMs };
  try {
    livekit.listParticipants = async () => {
      throw new Error('twirp error not_found: requested room does not exist');
    };
    assert.equal((await call(token, { key: OPERATOR, body: { role: 'console' } })).status, 200);
    livekit.listParticipants = () => new Promise(() => {}); // LiveKit not answering
    livekit.checkTimeoutMs = 50;
    assert.equal((await call(token, { key: OPERATOR, body: { role: 'console' } })).status, 200);
  } finally {
    livekit.listParticipants = saved.list;
    livekit.checkTimeoutMs = saved.timeout;
  }
});

test('healthz needs nothing', async () => {
  const r = await call(healthz, { method: 'GET', type: null });
  assert.equal(r.status, 200);
  assert.deepEqual(r.json, { ok: true });
});

test('ensure-agent: a dispatch made moments ago still counts as on its way (cold start)', async () => {
  const { ageMs } = await import('../api/ensure-agent.js');
  const now = Date.now();
  assert.ok(Math.abs(ageMs(BigInt(now - 5000) * 1000000n, now) - 5000) < 2); // LiveKit sends nanoseconds
  assert.ok(Math.abs(ageMs(now - 5000, now) - 5000) < 2);
  assert.equal(ageMs(0n, now), Infinity);
});
