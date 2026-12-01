// Stage display: Emcee's audio-reactive orb + live captions for the audience.
//   /stage            visuals only (Emcee's voice is played by the operator console)
//   /stage?audio=1    also play Emcee's voice from this machine
//   /stage?host=1     also caption the host
//   /stage?lowerthird=0  hide the "Now on stage" label

import { EmceeOrb } from './orb.js';
import {
  LevelMeter,
  ParticipantKind,
  RoomEvent,
  ShowConnection,
  TRANSCRIPTION_TOPIC,
  Track,
  findEmcee,
  getConfig,
  keepAccessKey,
  params,
  safeJson,
} from './common.js';

const $ = (id) => document.getElementById(id);
const PLAY_AUDIO = params.get('audio') === '1';
const SHOW_HOST = params.get('host') === '1';
const SHOW_LOWER_THIRD = params.get('lowerthird') !== '0';
const MAX_HOST_WORDS = 22;
const CAPTION_LINGER_MS = 5500;

const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
const orb = new EmceeOrb($('orb'), { reducedMotion });

const state = {
  config: null,
  conn: null,
  agentState: 'offline',
  agentMeter: null,
  agentTrack: null,
  thinkingTimer: null,
  captionTimer: null,
  hostTimer: null,
  segment: null,
};

// ------------------------------------------------------------------------------------------
// status + agent
// ------------------------------------------------------------------------------------------
const STATUS = { listening: 'listening', idle: 'listening', thinking: 'thinking…', initializing: 'warming up…', speaking: '', offline: '' };

function setAgentState(st) {
  // brief "thinking" blips (a host line Emcee decides not to answer) shouldn't flash on stage
  clearTimeout(state.thinkingTimer);
  if (st === 'thinking') {
    state.thinkingTimer = setTimeout(() => applyAgentState('thinking'), 300);
    return;
  }
  applyAgentState(st);
}

function applyAgentState(st) {
  state.agentState = st;
  orb.setState(st);
  $('status').textContent = STATUS[st] ?? '';
}

function onAgentAttributes(p) {
  const a = p.attributes || {};
  setAgentState(a['lk.agent.state'] || 'initializing');
  if (a['emcee.cohost']) $('cohost-name').textContent = a['emcee.cohost'];
  const show = safeJson(a['emcee.show'] || '{}', {});
  const lt = $('lowerthird');
  if (SHOW_LOWER_THIRD && show.now_on_stage) {
    $('lt-label').textContent = 'Now on stage';
    $('lt-value').textContent = show.now_on_stage;
    lt.classList.remove('faded');
  } else {
    lt.classList.add('faded');
  }
}

function attachAgentAudio(track) {
  state.agentMeter?.cleanup();
  const el = track.attach();
  el.dataset.emcee = '1';
  document.body.appendChild(el);
  track.setVolume(PLAY_AUDIO ? 1 : 0); // still attached, so the level meter keeps working
  state.agentTrack = track;
  state.agentMeter = new LevelMeter(track);
}

function detachAgentAudio(track) {
  track.detach().forEach((el) => el.remove());
  if (state.agentTrack === track) {
    state.agentMeter?.cleanup();
    state.agentMeter = null;
    state.agentTrack = null;
  }
}

// ------------------------------------------------------------------------------------------
// captions
// ------------------------------------------------------------------------------------------
function renderWords(el, text, complete) {
  // Words fade in as Emcee says them (the agent paces captions to its audio). Only whole words
  // are shown while streaming. When the caption outgrows its box, the oldest words drop off.
  const words = text.split(/\s+/).filter(Boolean);
  const ready = complete || /\s$/.test(text) ? words.length : Math.max(0, words.length - 1);
  let count = Number(el.dataset.count || 0);
  for (; count < ready; count++) {
    const span = document.createElement('span');
    span.className = 'w';
    span.textContent = `${words[count]} `;
    el.append(span);
  }
  el.dataset.count = String(count);
  while (el.scrollHeight > el.clientHeight + 2 && el.childElementCount > 1) el.firstElementChild.remove();
}

async function readEmceeCaption(reader) {
  const el = $('cap-emcee');
  const segment = reader.info.attributes?.['lk.segment_id'] || reader.info.id;
  if (state.segment !== segment) {
    state.segment = segment;
    el.textContent = '';
    el.dataset.count = '0';
  }
  clearTimeout(state.captionTimer);
  el.classList.remove('faded');
  document.body.classList.add('captioning');
  let text = '';
  try {
    for await (const chunk of reader) {
      text += chunk;
      if (state.segment === segment) renderWords(el, text, false);
    }
  } catch {
    /* cut by a reconnect */
  }
  if (state.segment !== segment) return;
  renderWords(el, text, true);
  state.captionTimer = setTimeout(() => {
    el.classList.add('faded');
    document.body.classList.remove('captioning');
  }, CAPTION_LINGER_MS);
}

async function readHostCaption(reader) {
  const el = $('cap-host');
  let text = '';
  try {
    for await (const chunk of reader) text += chunk; // each update carries the full text so far
  } catch {
    return;
  }
  el.textContent = text.split(/\s+/).filter(Boolean).slice(-MAX_HOST_WORDS).join(' ');
  el.classList.toggle('faded', !text);
  clearTimeout(state.hostTimer);
  state.hostTimer = setTimeout(() => el.classList.add('faded'), CAPTION_LINGER_MS);
}

function onTranscription(reader, info) {
  const room = state.conn?.room;
  const sender = info?.identity;
  const agent = findEmcee(room, state.config?.agent_name);
  if (agent && sender === agent.identity) return readEmceeCaption(reader);
  if (SHOW_HOST && sender === state.config?.mic_identity) return readHostCaption(reader);
  (async () => {
    try {
      for await (const _ of reader) {
        /* drain */
      }
    } catch {
      /* ignore */
    }
  })();
}

// ------------------------------------------------------------------------------------------
// connection
// ------------------------------------------------------------------------------------------
function setup(room) {
  room.on(RoomEvent.ParticipantConnected, (p) => p.kind === ParticipantKind.AGENT && onAgentAttributes(p));
  room.on(RoomEvent.ParticipantDisconnected, (p) => {
    if (p.kind === ParticipantKind.AGENT && !findEmcee(room, state.config?.agent_name)) setAgentState('offline');
  });
  room.on(RoomEvent.ParticipantAttributesChanged, (_c, p) => p.kind === ParticipantKind.AGENT && onAgentAttributes(p));
  room.on(RoomEvent.TrackSubscribed, (track, _pub, p) => {
    if (track.kind === Track.Kind.Audio && p.kind === ParticipantKind.AGENT) attachAgentAudio(track);
  });
  room.on(RoomEvent.TrackUnsubscribed, (track) => detachAgentAudio(track));
  room.on(RoomEvent.AudioPlaybackStatusChanged, () => {
    $('unlock').hidden = !PLAY_AUDIO || room.canPlaybackAudio;
  });
  room.registerTextStreamHandler(TRANSCRIPTION_TOPIC, onTranscription);
}

async function onConnected(room) {
  const agent = findEmcee(room, state.config?.agent_name);
  if (agent) onAgentAttributes(agent);
  else setAgentState('offline');
  if (PLAY_AUDIO) {
    try {
      await room.startAudio();
    } catch {
      /* needs a click */
    }
    $('unlock').hidden = room.canPlaybackAudio;
  }
}

function setConn(text, kind) {
  const el = $('conn');
  el.textContent = text;
  el.classList.toggle('ok', kind === 'connected');
  if (kind === 'connected') {
    // also after a quick signal resume, when no attribute event will come to refresh the orb
    const agent = findEmcee(state.conn?.room, state.config?.agent_name);
    if (agent) onAgentAttributes(agent);
  } else if (kind === 'offline') {
    setAgentState('offline');
  }
}

// ------------------------------------------------------------------------------------------
// animation + kiosk behaviour
// ------------------------------------------------------------------------------------------
function frame() {
  const room = state.conn?.room;
  let level = 0;
  if (state.agentMeter?.running) level = state.agentMeter.level();
  else level = findEmcee(room, state.config?.agent_name)?.audioLevel || 0; // before any click
  orb.setAgentLevel(state.agentState === 'speaking' ? level : 0);
  const host = room?.remoteParticipants.get(state.config?.mic_identity);
  orb.setHostLevel(host?.isSpeaking ? Math.max(0.25, host.audioLevel || 0) : 0);
  requestAnimationFrame(frame);
}

function kiosk() {
  let idle = null;
  const wake = () => {
    document.body.classList.remove('hide-cursor');
    clearTimeout(idle);
    idle = setTimeout(() => document.body.classList.add('hide-cursor'), 2500);
    state.agentMeter?.resume();
  };
  document.addEventListener('mousemove', wake);
  document.addEventListener('click', wake);
  const toggleFullscreen = () => {
    if (document.fullscreenElement) document.exitFullscreen?.();
    else document.documentElement.requestFullscreen?.().catch(() => {});
  };
  document.addEventListener('dblclick', toggleFullscreen);
  document.addEventListener('keydown', (e) => {
    state.agentMeter?.resume();
    if (e.key === 'f' || e.key === 'F') toggleFullscreen();
  });
  $('btn-unlock').addEventListener('click', async () => {
    await state.conn?.room?.startAudio();
    state.agentMeter?.resume();
    $('unlock').hidden = true;
  });
  wake();
}

// A #key= link pasted into this open tab: common.js saved it; reload to use it.
addEventListener('emcee:key', () => location.reload());

// Where the private links come from (when the pages are locked: no EMCEE_OPEN_ACCESS=1).
const LINKS_HINT = 'to get it, run this in Terminal on the laptop: cd ~/Desktop/Voice_Agent/emcee && python3 scripts/deploy_cloud.py --links';

/** The show settings, retried until the server answers (a wrong key is not retried). */
async function loadConfig() {
  for (;;) {
    try {
      return await getConfig();
    } catch (err) {
      if (err?.status === 403) {
        setConn(`No valid access key on this screen: open the stage display link once (${LINKS_HINT})`, 'offline');
        return null;
      }
      setConn(`Could not load the show settings: ${err?.message || err} · retrying`, 'offline');
      await new Promise((resolve) => setTimeout(resolve, 5000));
    }
  }
}

async function main() {
  kiosk(); // once: listeners and the animation loop must not pile up on retries
  requestAnimationFrame(frame);
  state.config = await loadConfig();
  if (!state.config) return;
  if (state.config.access === 'stage' || state.config.access === 'operator') keepAccessKey(); // not on open pages
  const ev = state.config.event || {};
  $('event-name').textContent = ev.name || 'Shine-on';
  $('event-tagline').textContent = ev.tagline || '';
  $('cohost-name').textContent = ev.cohost_name || 'Emcee';
  document.title = `${ev.cohost_name || 'Emcee'} · ${ev.name || 'Shine-on'}`;
  state.conn = new ShowConnection({
    role: 'stage',
    room: params.get('room') || state.config.room,
    setup,
    onConnected,
    onStatus: setConn,
  });
  await state.conn.start();
}

main();
