// GET /api/config: what the pages need to start (room, agent name, the public part of
// event.yaml). Either access key, or none when the pages are open.

import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { parse } from 'yaml';
import { requireAccess, route, settings } from './_lib.js';

const str = (v) => (v === undefined || v === null ? '' : String(v).trim());
const obj = (v) => (v && typeof v === 'object' && !Array.isArray(v) ? v : {});

/** Same fields as EventConfig.public_dict() in cohost/config.py (no prompts, no voices). */
export function publicEvent(yamlText) {
  const raw = obj(yamlText ? parse(yamlText) : {});
  const event = obj(raw.event);
  const host = obj(raw.host);
  const cohost = obj(raw.cohost);
  const lineup = [];
  for (const item of Array.isArray(raw.lineup) ? raw.lineup : []) {
    if (typeof item === 'string') {
      if (str(item)) lineup.push({ name: str(item), act: '', notes: '' });
    } else if (str(obj(item).name)) {
      lineup.push({ name: str(item.name), act: str(item.act), notes: str(item.notes) });
    }
  }
  return {
    name: str(event.name) || 'Shine-on',
    tagline: str(event.tagline),
    venue: str(event.venue),
    date: str(event.date),
    host_name: str(host.name),
    cohost_name: str(cohost.name) || 'Emcee',
    lineup,
  };
}

function readEventYaml() {
  try {
    return readFileSync(join(process.cwd(), 'event.yaml'), 'utf8');
  } catch (err) {
    if (err?.code === 'ENOENT') return '';
    throw err;
  }
}

export default route(['GET'], (req) => {
  const s = settings();
  const access = requireAccess(req, s);
  return {
    room: s.room,
    agent_name: s.agentName,
    mic_identity: s.micIdentity,
    event: publicEvent(readEventYaml()),
    local: false,
    hosted: true, // Emcee runs on LiveKit Cloud: the console words its hints accordingly
    access, // 'open' | 'operator' | 'stage': the console says so at once if it got the stage key
  };
});
