// POST /api/ensure-agent {room?}: dispatch Emcee (LiveKit Cloud agent) into the room unless an
// agent is already there or a dispatch is still on its way. Operator key only, or open pages,
// which may summon Emcee into the show room (EMCEE_ROOM) only.

import { JobStatus, ParticipantInfo_Kind } from '@livekit/protocol';
import { AgentDispatchClient, RoomServiceClient } from 'livekit-server-sdk';
import { HttpError, canOperate, jsonBody, requireAccess, roomName, route, settings } from './_lib.js';

const LIVE_JOB = new Set([JobStatus.JS_PENDING, JobStatus.JS_RUNNING]);

/** LiveKit clients, replaceable in tests. */
export const livekit = {
  rooms: (host, s) => new RoomServiceClient(host, s.lkKey, s.lkSecret),
  dispatches: (host, s) => new AgentDispatchClient(host, s.lkKey, s.lkSecret),
};
const RECENT_DISPATCH_MS = 45_000;

/** Age of a protocol timestamp (int64; seconds, ms, µs or ns since the epoch), in ms. */
export function ageMs(ts, now = Date.now()) {
  const t = Number(ts ?? 0);
  if (!t) return Infinity;
  const ms = t > 1e17 ? t / 1e6 : t > 1e14 ? t / 1e3 : t > 1e11 ? t : t * 1e3;
  return now - ms;
}

export default route(['POST'], async (req) => {
  const s = settings();
  const access = requireAccess(req, s);
  if (!canOperate(access)) throw new HttpError(403, 'only the operator console can summon Emcee');
  const room = roomName(jsonBody(req).room, s.room);
  if (access === 'open' && room !== s.room) {
    throw new HttpError(403, `open pages only run the show room (${s.room}); lock the pages to use another room`);
  }
  const host = s.lkUrl.replace(/^ws(s?):\/\//, 'http$1://');
  try {
    const participants = await livekit.rooms(host, s).listParticipants(room);
    const agents = participants.filter((p) => p.kind === ParticipantInfo_Kind.AGENT).map((p) => p.identity);
    if (agents.length) return { ok: true, agent_present: true, agents, dispatched: false };
    const dispatch = livekit.dispatches(host, s);
    const mine = (await dispatch.listDispatch(room)).filter((d) => d.agentName === s.agentName);
    // Emcee is on its way if a dispatch has a pending/running job, or was made moments ago and
    // has no job yet (a LiveKit Cloud cold start takes 10-20 s): never send a second Emcee.
    const onItsWay = (d) => {
      const jobs = d.state?.jobs ?? [];
      if (jobs.some((j) => LIVE_JOB.has(j.state?.status))) return true;
      return jobs.length === 0 && ageMs(d.state?.createdAt) < RECENT_DISPATCH_MS;
    };
    if (mine.some(onItsWay)) {
      return { ok: true, agent_present: false, dispatched: false, pending: true };
    }
    await dispatch.createDispatch(room, s.agentName);
    return { ok: true, agent_present: false, dispatched: true };
  } catch (err) {
    // the detail stays in the server log: it can name the LiveKit project, and open pages are anonymous
    console.warn('[emcee api] ensure-agent failed:', err?.name, err?.message);
    throw new HttpError(502, { ok: false, error: 'LiveKit did not take the request to start Emcee; try again' });
  }
});
