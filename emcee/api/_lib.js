// Shared by the Vercel functions in api/ (a file starting with "_" is not a route).
//
// Security model of the hosted pages (stage_server.py instead trusts the show laptop itself):
//   * Nothing secret reaches a browser: the pages only ever get short-lived LiveKit room tokens
//     (token.js TOKEN_TTL: enough to join; LiveKit renews a connected page's token by itself).
//   * EMCEE_OPEN_ACCESS=1 (only "1") opens the pages to anyone with the address: no key needed,
//     and any key a browser still sends is ignored. Anyone with the address can then
//       - listen in unseen: the host mic, Emcee's voice and the captions;
//       - read Emcee's show memory in the room metadata (recent lines, show notes);
//       - take the console over on purpose (the takeover question only prevents accidents) or
//         steer Emcee from a control page (a stage display itself is watch-only);
//       - use up the free ElevenLabs, LiveKit and model allowances before the show.
//     Open pages only run the show room (EMCEE_ROOM): a console, control or summon request for
//     another room is refused and a stage display is always given the show room, so they can't
//     start more cloud Emcees. A laptop-run show in that room is exposed the same way.
//     Any other value, or none, keeps the keys below. Locking again stops only new connections:
//     pages already connected stay connected, and a token handed out works until it expires
//     (README, "Who can open Emcee").
//   * Locked (the default): EMCEE_OPERATOR_KEY unlocks the operator console: publishing the mixer
//     input, steering Emcee, choosing a room, summoning the agent. EMCEE_ACCESS_KEY unlocks stage
//     displays: watch and listen in the show room, nothing else.
//   * Keys arrive in the X-Emcee-Key header (the pages keep them out of the address bar) and
//     are compared in constant time. Missing, weak or identical keys fail closed.
//   * No CORS headers: other sites' pages cannot call this API.

import { createHash, timingSafeEqual } from 'node:crypto';

export const MIN_KEY_LEN = 20;
const ROOM_RE = /^[A-Za-z0-9_-]{1,64}$/;
const PRINTABLE_ASCII = /^[\x21-\x7e]+$/;

export class HttpError extends Error {
  /** @param {number} status @param {string | object} payload text, or a JSON body */
  constructor(status, payload) {
    super(typeof payload === 'string' ? payload : JSON.stringify(payload));
    this.status = status;
    this.payload = payload;
  }
}

function env(name, fallback = '') {
  const value = (process.env[name] ?? '').trim();
  return value || fallback;
}

function misconfigured(what) {
  return new HttpError(500, `server not configured: ${what} (see README, Cloud deployment)`);
}

function accessKey(name) {
  const value = env(name);
  if (value && (value.length < MIN_KEY_LEN || !PRINTABLE_ASCII.test(value))) {
    throw misconfigured(`${name} must be at least ${MIN_KEY_LEN} printable ASCII characters`);
  }
  return value || null;
}

/** Server configuration from the Vercel project's environment variables. */
export function settings() {
  for (const name of ['LIVEKIT_URL', 'LIVEKIT_API_KEY', 'LIVEKIT_API_SECRET']) {
    if (!env(name)) throw misconfigured(`${name} is missing`);
  }
  const operatorKey = accessKey('EMCEE_OPERATOR_KEY');
  const stageKey = accessKey('EMCEE_ACCESS_KEY');
  if (!operatorKey) throw misconfigured('EMCEE_OPERATOR_KEY is missing');
  if (stageKey && stageKey === operatorKey) throw misconfigured('EMCEE_ACCESS_KEY must differ from EMCEE_OPERATOR_KEY');
  const room = env('EMCEE_ROOM', 'shineon-stage');
  if (!ROOM_RE.test(room)) throw misconfigured('EMCEE_ROOM must be 1-64 letters, digits, - or _');
  return {
    lkUrl: env('LIVEKIT_URL'),
    lkKey: env('LIVEKIT_API_KEY'),
    lkSecret: env('LIVEKIT_API_SECRET'),
    operatorKey,
    stageKey,
    agentName: env('EMCEE_AGENT_NAME', 'emcee-cloud'),
    room,
    micIdentity: env('EMCEE_MIC_IDENTITY', 'mic-bridge'),
    openAccess: env('EMCEE_OPEN_ACCESS') === '1',
  };
}

const digest = (value) => createHash('sha256').update(String(value), 'utf8').digest();
const same = (a, b) => timingSafeEqual(digest(a), digest(b));

/** 'open' when the pages are open (EMCEE_OPEN_ACCESS=1), else 'operator' | 'stage' for a valid
 * X-Emcee-Key header; throws 403 otherwise. */
export function requireAccess(req, s) {
  if (s.openAccess) return 'open'; // a key a browser still holds is not even looked at
  const raw = req.headers?.['x-emcee-key'];
  const supplied = Array.isArray(raw) ? raw[0] : raw;
  if (supplied) {
    if (same(supplied, s.operatorKey)) return 'operator';
    if (s.stageKey && same(supplied, s.stageKey)) return 'stage';
  }
  throw new HttpError(403, 'Forbidden: open the page with its link, ending in #key=… (to get it, run in Terminal on the laptop: cd ~/Desktop/Voice_Agent/emcee && python3 scripts/deploy_cloud.py --links)');
}

/** May this caller run the console: steer Emcee, pick a room, summon the agent? */
export const canOperate = (access) => access === 'operator' || access === 'open';

/** A room name from the request (or the default), validated like the local stage server. */
export function roomName(value, fallback) {
  const room = (value === undefined || value === null || value === '' ? fallback : String(value)).trim();
  if (!ROOM_RE.test(room)) throw new HttpError(400, 'room must be 1-64 chars of letters, digits, - or _');
  return room;
}

/** The JSON object body of a POST. Requiring application/json forces a CORS preflight for any
 * cross-site request, which this API never approves. */
export function jsonBody(req) {
  const type = String(req.headers?.['content-type'] || '').split(';')[0].trim().toLowerCase();
  if (type !== 'application/json') throw new HttpError(415, 'Content-Type must be application/json');
  let body;
  try {
    body = req.body; // Vercel parses JSON lazily and throws on invalid input
  } catch {
    throw new HttpError(400, 'body must be JSON');
  }
  if (body === undefined || body === null || body === '') return {};
  if (Buffer.isBuffer(body)) body = body.toString('utf8');
  if (typeof body === 'string') {
    try {
      body = JSON.parse(body);
    } catch {
      throw new HttpError(400, 'body must be JSON');
    }
  }
  if (typeof body !== 'object' || body === null || Array.isArray(body)) {
    throw new HttpError(400, 'body must be a JSON object');
  }
  return body;
}

function send(res, status, payload) {
  res.statusCode = status;
  res.setHeader('Cache-Control', 'no-store');
  if (typeof payload === 'string') {
    res.setHeader('Content-Type', 'text/plain; charset=utf-8');
    res.end(payload);
  } else {
    res.setHeader('Content-Type', 'application/json; charset=utf-8');
    res.end(JSON.stringify(payload));
  }
}

/** Wrap a handler: method check, JSON response, HttpError → status, anything else → 500
 * (logged without request data, so keys and tokens never land in the logs). */
export function route(methods, handler) {
  return async function vercelHandler(req, res) {
    try {
      if (!methods.includes(req.method)) {
        res.setHeader('Allow', methods.join(', '));
        throw new HttpError(405, 'method not allowed');
      }
      send(res, 200, await handler(req));
    } catch (err) {
      if (err instanceof HttpError) {
        send(res, err.status, err.payload);
        return;
      }
      console.error('[emcee api] unexpected error:', err?.name, err?.message);
      send(res, 500, 'server error');
    }
  };
}
