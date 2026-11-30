// POST /api/token {role, room?, takeover?} → {url, token, identity, room}: a LiveKit room token
// for a page. Same roles and grants as stage_server.py; see _lib.js for who may ask for what.
//
// Every console joins as the same participant (EMCEE_MIC_IDENTITY, the mic bridge), and LiveKit
// drops the older of two participants with one identity. So a console token for a room where
// that participant is already present is refused with 409 {error: "console_in_use"} unless the
// page sends takeover: true, which the console does only after the operator said Yes.

import { randomBytes } from 'node:crypto';
import { AccessToken, RoomAgentDispatch, RoomConfiguration, RoomServiceClient, TrackSource } from 'livekit-server-sdk';
import { HttpError, canOperate, jsonBody, requireAccess, roomName, route, settings } from './_lib.js';

/** LiveKit calls, replaceable in tests. */
export const livekit = {
  checkTimeoutMs: 3000,
  listParticipants: (s, room) =>
    new RoomServiceClient(s.lkUrl.replace(/^ws(s?):\/\//, 'http$1://'), s.lkKey, s.lkSecret).listParticipants(room),
};

/** Is a console (the mic-bridge participant) already in the room? No room yet, or LiveKit not
 * answering in time, counts as no: a console must always be able to connect. */
export async function consoleInRoom(s, room) {
  let timer;
  try {
    const timeout = new Promise((resolve) => {
      timer = setTimeout(() => resolve(null), livekit.checkTimeoutMs);
    });
    const participants = await Promise.race([livekit.listParticipants(s, room), timeout]);
    if (participants === null) console.warn('[emcee api] listing the room timed out');
    return (participants ?? []).some((p) => p.identity === s.micIdentity);
  } catch (err) {
    if (!/not.?found|does not exist/i.test(String(err?.message))) {
      console.warn('[emcee api] could not list the room:', err?.message);
    }
    return false;
  } finally {
    clearTimeout(timer);
  }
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
  const operator = canOperate(access);
  if (role !== 'stage' && !operator) {
    throw new HttpError(403, 'the operator console needs the operator key');
  }
  // A stage-key display may only watch the show room, and never brings an agent into a room.
  const room = operator ? roomName(body.room, s.room) : s.room;
  if (role === 'console' && body.takeover !== true && (await consoleInRoom(s, room))) {
    throw new HttpError(409, { error: 'console_in_use', message: 'Another console is running this show.' });
  }
  const { publish, data, name } = ROLES[role];
  const identity = role === 'console' ? s.micIdentity : `${role}-${randomBytes(3).toString('hex')}`;

  const token = new AccessToken(s.lkKey, s.lkSecret, {
    identity,
    name,
    ttl: '2h', // only needed to join: LiveKit refreshes a connected page's token by itself, and a
    //            page that drops out fetches a new one, so a rotated key stops working sooner
    attributes: { 'emcee.role': role }, // what Emcee checks before obeying an operator command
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
  // On open pages only the console and control pages bring Emcee along, never a stage display.
  if (access === 'operator' || (access === 'open' && role !== 'stage')) {
    // Whichever operator page creates the room brings Emcee along (LiveKit applies this only
    // when a join creates the room); otherwise the console's auto-summon dispatches it.
    token.roomConfig = new RoomConfiguration({
      agents: [new RoomAgentDispatch({ agentName: s.agentName })],
      departureTimeout: 180, // survive a console reload or a short Wi-Fi drop
      emptyTimeout: 900,
    });
  }
  return { url: s.lkUrl, token: await token.toJwt(), identity, room };
});
