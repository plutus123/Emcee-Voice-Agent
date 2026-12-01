// POST /api/token {role, room?, seat?, takeover?} → {url, token, identity, room}: a LiveKit room
// token for a page. Same roles and grants as stage_server.py; see _lib.js for who may ask for what.
//
// Every console joins as the same participant (EMCEE_MIC_IDENTITY, the mic bridge), and LiveKit
// drops the older of two participants with one identity. So a console token for a room where
// that participant is already present is refused with 409 {error: "console_in_use"}, unless the
// page sends takeover: true (the console does only after the operator said Yes), or the one there
// is this same browser tab's earlier connection: its `seat` (a random id the tab keeps) matches.
// LiveKit keeps a crashed or cut-off console listed for about 20 s, and a reload must not be asked
// about its own ghost. This prevents accidents only; it is not a lock. Anyone can send
// takeover: true, and two consoles that connect within about a second both get in (the later one
// keeps the seat).

import { randomBytes } from 'node:crypto';
import { AccessToken, RoomAgentDispatch, RoomConfiguration, RoomServiceClient, TrackSource } from 'livekit-server-sdk';
import { HttpError, canOperate, jsonBody, requireAccess, roomName, route, settings } from './_lib.js';

/** LiveKit calls, replaceable in tests. */
export const livekit = {
  checkTimeoutMs: 3000,
  listParticipants: (s, room) =>
    new RoomServiceClient(s.lkUrl.replace(/^ws(s?):\/\//, 'http$1://'), s.lkKey, s.lkSecret).listParticipants(room),
};

/** The console (mic-bridge participant) already in the room, or null. No room yet, or LiveKit not
 * answering in time, counts as none: a console must always be able to connect. */
export async function consoleInRoom(s, room) {
  let timer;
  try {
    const timeout = new Promise((resolve) => {
      timer = setTimeout(() => resolve(null), livekit.checkTimeoutMs);
    });
    const participants = await Promise.race([livekit.listParticipants(s, room), timeout]);
    if (participants === null) console.warn('[emcee api] listing the room timed out');
    return (participants ?? []).find((p) => p.identity === s.micIdentity) ?? null;
  } catch (err) {
    if (!/not.?found|does not exist/i.test(String(err?.message))) {
      console.warn('[emcee api] could not list the room:', err?.message);
    }
    return null;
  } finally {
    clearTimeout(timer);
  }
}

// A console page's seat: a random id its browser tab keeps (web/js/common.js tabSeat()).
const SEAT_RE = /^[A-Za-z0-9_-]{16,64}$/;
// Only needed to join: LiveKit renews a connected page's token by itself, and a page fetches a new
// one before every connect. So a token kept after the pages are locked again soon stops working.
export const TOKEN_TTL = '10m';

/** The room a page may join. The operator key picks any room; a stage key always gets the show
 * room. Open pages run the show room only: another room name would start another cloud Emcee
 * (cost, and the plan's limit on sessions at once) or reach a laptop-run show in that room. */
function pageRoom(access, role, requested, s) {
  if (access === 'operator') return roomName(requested, s.room);
  if (access === 'open' && role !== 'stage' && roomName(requested, s.room) !== s.room) {
    throw new HttpError(403, `open pages only run the show room (${s.room}); lock the pages to use another room`);
  }
  return s.room; // a stage display: the show room, whatever it asked for
}

const ROLES = {
  console: { publish: true, data: true, name: 'Mic bridge' }, // mixer input + operator
  control: { publish: false, data: true, name: 'Operator' }, // operator without the mic
  stage: { publish: false, data: false, name: 'Stage display' }, // watch and listen only
};

export default route(['POST'], async (req) => {
  const s = settings();
  const access = requireAccess(req, s);
  const body = jsonBody(req);
  const role = String(body.role ?? 'stage');
  if (!Object.hasOwn(ROLES, role)) {
    throw new HttpError(400, `role must be one of ${Object.keys(ROLES).sort().join(', ')}`);
  }
  if (role !== 'stage' && !canOperate(access)) {
    throw new HttpError(403, 'the operator console needs the operator key');
  }
  const room = pageRoom(access, role, body.room, s);
  const seat = role === 'console' && SEAT_RE.test(String(body.seat ?? '')) ? String(body.seat) : '';
  if (role === 'console' && body.takeover !== true) {
    const holder = await consoleInRoom(s, room);
    if (holder && !(seat && holder.attributes?.['emcee.seat'] === seat)) {
      throw new HttpError(409, { error: 'console_in_use', message: 'Another console is running this show.' });
    }
  }
  const { publish, data, name } = ROLES[role];
  const identity = role === 'console' ? s.micIdentity : `${role}-${randomBytes(3).toString('hex')}`;

  const token = new AccessToken(s.lkKey, s.lkSecret, {
    identity,
    name,
    ttl: TOKEN_TTL,
    // emcee.role: what Emcee checks before obeying an operator command; emcee.seat: see above
    attributes: { 'emcee.role': role, ...(seat ? { 'emcee.seat': seat } : {}) },
  });
  token.addGrant({
    roomJoin: true,
    room,
    canPublish: publish,
    canPublishSources: publish ? [TrackSource.MICROPHONE] : [],
    canSubscribe: true,
    canPublishData: data,
    canUpdateOwnMetadata: false, // so the emcee.role attribute cannot be forged
  });
  // LiveKit applies a room configuration only when a join creates the room, so every page's token
  // carries the timeouts (a room a stage display opened first used to close 20 s after the last
  // page left, Emcee still in it). Only operator pages bring Emcee along; a stage display never
  // does (the console's auto-summon dispatches Emcee into a room that is already open).
  token.roomConfig = new RoomConfiguration({
    agents: role === 'stage' ? [] : [new RoomAgentDispatch({ agentName: s.agentName })],
    departureTimeout: 180, // survive a console reload or a short Wi-Fi drop
    emptyTimeout: 900,
  });
  return { url: s.lkUrl, token: await token.toJwt(), identity, room };
});
