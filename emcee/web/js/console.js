// Operator console + mic bridge: feeds the mixer input to Emcee, plays Emcee's voice back to the
// mixer, and steers Emcee live over RPC (cohost/emcee.py `_commands`).

import {
  AudioPresets,
  EVENTS_TOPIC,
  LevelMeter,
  LocalAudioTrack,
  ParticipantKind,
  Room,
  RoomEvent,
  ShowConnection,
  TRANSCRIPTION_TOPIC,
  Track,
  api,
  emceeCommand,
  escapeHtml,
  findEmcee,
  getConfig,
  keepAccessKey,
  params,
  safeJson,
  store,
} from './common.js';

const $ = (id) => document.getElementById(id);
const ui = {
  conn: $('pill-conn'), agent: $('pill-agent'), latency: $('pill-latency'), roomPill: $('pill-room'),
  banner: $('banner'), takeover: $('takeover-dialog'),
  connect: $('btn-connect'), input: $('sel-input'), output: $('sel-output'),
  aec: $('chk-aec'), ns: $('chk-ns'), agc: $('chk-agc'), ears: $('btn-ears'),
  play: $('chk-play'), volume: $('rng-volume'), unlock: $('btn-unlock-audio'),
  hostMeter: $('meter-host'), agentMeter: $('meter-agent'),
  summon: $('btn-summon'), reload: $('btn-reload'), clear: $('btn-clear'), sysMsg: $('system-msg'),
  newShow: $('btn-new-show'), saveLog: $('btn-save-log'),
  modeBox: $('mode'), respond: $('btn-respond'), stop: $('btn-stop'), respondMsg: $('respond-msg'),
  sayText: $('txt-say'), sayExact: $('btn-say-exact'), sayOwn: $('btn-say-own'), cues: $('cues'),
  now: $('in-now'), next: $('in-next'), segment: $('in-segment'), notes: $('in-notes'),
  names: $('lineup-names'), showBtn: $('btn-show'), showMsg: $('show-msg'), lineup: $('lineup'),
  feed: $('feed'), interim: $('interim'), toast: $('toast'),
};

const PREF_KEYS = ['inputId', 'outputId', 'aec', 'ns', 'agc', 'play', 'volume'];
const prefs = {
  inputId: store.get('inputId', ''),
  outputId: store.get('outputId', ''),
  aec: store.get('aec', true),
  ns: store.get('ns', false),
  agc: store.get('agc', false),
  play: store.get('play', true),
  volume: store.get('volume', 1),
};

const state = {
  config: null,
  conn: null,
  connected: false,
  mic: null, // LocalAudioTrack wrapping the mixer feed (user-provided: never swapped to another mic)
  micMeter: null,
  emcee: new Map(), // track sid -> { track, meter, room }
  earsOn: true,
  mode: 'addressed',
  show: {},
  showDirty: false,
  seen: new Set(),
  summonTimer: null,
  summonMsg: '', // the "on its way" hint shown until Emcee joins
  lastSummon: 0,
  warnings: new Map(),
  log: [], // every host / Emcee / system line this console received, for "Save transcript"
  lineupSentTo: new Set(), // hosted: Emcee identities that have the running order deployed with these pages
  lineupPushing: new Set(),
};

const STATE_LABEL = {
  initializing: 'warming up', idle: 'listening', listening: 'listening', thinking: 'thinking', speaking: 'speaking',
};

// ------------------------------------------------------------------------------------------
// small UI helpers
// ------------------------------------------------------------------------------------------
let toastTimer = null;
function toast(message, isError = false) {
  ui.toast.textContent = message;
  ui.toast.classList.toggle('error', isError);
  ui.toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => ui.toast.classList.remove('show'), isError ? 6000 : 2500);
}

/** Warnings that must stay on screen until the problem is fixed (not a 6 s toast). */
function setWarning(key, message) {
  if (message) state.warnings.set(key, message);
  else state.warnings.delete(key);
  ui.banner.hidden = state.warnings.size === 0;
  ui.banner.innerHTML = [...state.warnings.values()].map((m) => `<div>${escapeHtml(m)}</div>`).join('');
}

function setPill(el, text, kind) {
  el.textContent = text;
  el.dataset.state = kind;
}

function setControlsEnabled(on) {
  for (const el of [ui.respond, ui.stop, ui.sayExact, ui.sayOwn, ui.showBtn, ui.ears]) el.disabled = !on;
  for (const b of ui.cues.querySelectorAll('button')) b.disabled = !on;
}

function setConnectButton(connected) {
  ui.connect.textContent = connected ? 'Disconnect' : 'Connect';
  ui.connect.classList.toggle('primary', !connected);
  ui.connect.disabled = false;
}

const agentName = () => state.config?.agent_name;
const room = () => state.conn?.room || null;
const isLive = () => !!state.conn && !state.conn.stopped;

async function command(action, args = {}, okMessage = '') {
  try {
    const res = await emceeCommand(room(), agentName(), action, args);
    if (okMessage) toast(okMessage);
    return res;
  } catch (err) {
    toast(`${action.replace('_', ' ')} failed: ${err?.message || err}`, true);
    throw err;
  }
}

function savePrefs() {
  for (const k of PREF_KEYS) store.set(k, prefs[k]);
}

function showPrefs() {
  ui.input.value = [...ui.input.options].some((o) => o.value === prefs.inputId) ? prefs.inputId : '';
  ui.output.value = [...ui.output.options].some((o) => o.value === prefs.outputId) ? prefs.outputId : '';
  ui.aec.checked = prefs.aec;
  ui.ns.checked = prefs.ns;
  ui.agc.checked = prefs.agc;
}

// ------------------------------------------------------------------------------------------
// devices
// ------------------------------------------------------------------------------------------
let devices = { inputs: [], outputs: [] };

function fillSelect(sel, list, selected, defaultLabel) {
  sel.innerHTML = '';
  sel.append(new Option(defaultLabel, ''));
  list.forEach((d, i) => {
    if (!d.deviceId) return;
    sel.append(new Option(d.label || `${defaultLabel} ${i + 1}`, d.deviceId));
  });
  if (selected && ![...sel.options].some((o) => o.value === selected)) {
    sel.append(new Option('(saved device not connected)', selected)); // keep the operator's choice visible
  }
  sel.value = selected || '';
}

async function refreshDevices() {
  try {
    devices.inputs = await Room.getLocalDevices('audioinput', true);
    fillSelect(ui.input, devices.inputs, prefs.inputId, 'Default microphone');
  } catch (err) {
    toast(`Microphone access is needed to pick the mixer input (${err?.message || err})`, true);
  }
  try {
    devices.outputs = await Room.getLocalDevices('audiooutput', false);
    fillSelect(ui.output, devices.outputs, prefs.outputId, 'System default');
  } catch {
    /* output selection unsupported */
  }
  if (!('setSinkId' in HTMLMediaElement.prototype)) {
    ui.output.disabled = true;
    ui.output.title = 'This browser cannot choose an output device; use Chrome or Edge.';
  }
  checkInputPresent();
  checkOutputPresent();
}

const inputListed = () => !prefs.inputId || devices.inputs.some((d) => d.deviceId === prefs.inputId);
const outputListed = () => !prefs.outputId || devices.outputs.some((d) => d.deviceId === prefs.outputId);

function checkInputPresent() {
  setWarning('input-missing', inputListed() ? '' : 'The selected mixer input is not connected. Plug in the audio interface or pick another input.');
}

function checkOutputPresent() {
  const missing = devices.outputs.length && !outputListed();
  setWarning('output-missing', missing ? "The selected output device is missing: Emcee's voice may be playing on the laptop instead of the PA." : '');
}

function captureConstraints() {
  const c = {
    echoCancellation: prefs.aec,
    noiseSuppression: prefs.ns,
    autoGainControl: prefs.agc,
    voiceIsolation: false,
    channelCount: { ideal: 1 },
  };
  if (prefs.inputId) c.deviceId = { exact: prefs.inputId }; // never silently fall back to the laptop mic
  return c;
}

// ------------------------------------------------------------------------------------------
// mic bridge (mixer feed)
// We open the device ourselves and give LiveKit a user-provided track: if the interface drops,
// LiveKit mutes the stream instead of quietly switching Emcee to the laptop's built-in mic.
// ------------------------------------------------------------------------------------------
async function openMixer() {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: captureConstraints() });
  const mst = stream.getAudioTracks()[0];
  mst.addEventListener('ended', () => {
    if (state.mic?.mediaStreamTrack === mst) {
      setWarning('mixer-lost', 'Mixer input lost: Emcee cannot hear the host. Check the USB interface; it reconnects automatically when the device is back.');
    }
  });
  return mst;
}

function rebuildMicMeter() {
  state.micMeter?.cleanup();
  state.micMeter = state.mic ? new LevelMeter(state.mic, { local: true }) : null;
}

/** (Re)open the mixer with the current settings. Swaps the audio in place when the mic is
 *  published in this Room; otherwise starts a fresh track (a track from a previous Room has no
 *  sender and cannot be swapped). */
async function openAndAttach() {
  const mst = await openMixer();
  try {
    if (state.mic && state.mic.sender) {
      const old = state.mic.mediaStreamTrack;
      await state.mic.replaceTrack(mst, true);
      if (old && old !== mst) old.stop();
    } else {
      if (state.mic) {
        state.mic.mediaStreamTrack?.stop();
        await state.mic.stop();
      }
      state.mic = new LocalAudioTrack(mst, undefined, true);
    }
  } catch (err) {
    mst.stop();
    throw err;
  }
  rebuildMicMeter();
  setWarning('mixer-lost', '');
  setWarning('mixer-open', '');
  return state.mic;
}

async function ensureLiveMic() {
  if (state.mic && state.mic.mediaStreamTrack?.readyState === 'live') return state.mic;
  return openAndAttach();
}

function micPublished(r) {
  return [...r.localParticipant.audioTrackPublications.values()].some((p) => p.source === Track.Source.Microphone);
}

async function publishMic(r) {
  try {
    const track = await ensureLiveMic();
    if (room() !== r) {
      // This Room ended while the input was opening: let go of the input if the console stopped
      // (taken over, refused, Disconnect); a Room that replaced it publishes the input itself.
      if (!isLive()) await releaseMic();
      return;
    }
    if (!micPublished(r)) {
      await r.localParticipant.publishTrack(track, {
        source: Track.Source.Microphone,
        name: 'stage-mic',
        dtx: false, // keep a continuous stream for voice detection
        red: true,
        audioPreset: AudioPresets.music,
      });
    }
    if (!state.earsOn) await track.mute();
    else if (track.isMuted) await track.unmute();
  } catch (err) {
    setWarning('mixer-open', `Could not open the mixer input (${err?.message || err}). Pick the right input above.`);
  }
}

/** Device or processing toggles changed: reopen the input, keeping the old one if that fails. */
async function applyInputChange(previous) {
  savePrefs();
  checkInputPresent();
  const r = room();
  if (!r || !state.connected) return; // opened with these settings on Connect
  try {
    await openAndAttach();
    await publishMic(r); // publishes it if this Room doesn't have it yet; applies the ears state
    toast('Input updated');
  } catch (err) {
    Object.assign(prefs, previous);
    savePrefs();
    showPrefs();
    checkInputPresent();
    toast(`Could not switch input (${err?.message || err}). Still using the previous input.`, true);
  }
}

async function setEars(on) {
  state.earsOn = on;
  ui.ears.dataset.on = String(on);
  ui.ears.textContent = on ? 'Emcee is listening · click to mute' : 'Emcee is NOT listening · click to unmute';
  try {
    if (state.mic) await (on ? state.mic.unmute() : state.mic.mute());
  } catch (err) {
    toast(`Could not ${on ? 'unmute' : 'mute'}: ${err?.message || err}`, true);
  }
}

/** A device came back (or changed): re-open the mixer input / re-select the PA output. */
async function recoverDevices() {
  await refreshDevices();
  const r = room();
  if (!r || !state.connected) return;
  const micDown = !state.mic || state.mic.mediaStreamTrack?.readyState !== 'live' || !micPublished(r);
  if (micDown && inputListed()) {
    const wasLost = state.warnings.has('mixer-lost') || state.warnings.has('mixer-open');
    await publishMic(r); // reopens + publishes; sets a warning again if it still fails
    if (wasLost && !state.warnings.has('mixer-open')) toast('Mixer input is back');
  }
  if (outputListed()) applyOutput(); // idempotent: re-points Emcee's audio at the chosen device
}

// ------------------------------------------------------------------------------------------
// Emcee's voice
// ------------------------------------------------------------------------------------------
function attachEmcee(track, r) {
  if (state.emcee.has(track.sid)) return;
  const el = track.attach();
  el.dataset.emcee = '1';
  document.body.appendChild(el);
  track.setVolume(prefs.play ? Number(prefs.volume) : 0);
  state.emcee.set(track.sid, { track, meter: new LevelMeter(track), room: r });
  // attach() applies the remembered sink but only logs a failure: make sure it really landed
  if ((el.sinkId || 'default') !== (prefs.outputId || 'default') && outputListed()) applyOutput();
}

function detachEmcee(track) {
  const entry = state.emcee.get(track.sid);
  if (!entry) return;
  track.detach().forEach((el) => el.remove());
  entry.meter.cleanup();
  state.emcee.delete(track.sid);
}

function applyVolume() {
  for (const { track } of state.emcee.values()) track.setVolume(prefs.play ? Number(prefs.volume) : 0);
}

async function applyOutput() {
  const r = room();
  if (!r) return;
  try {
    await r.switchActiveDevice('audiooutput', prefs.outputId || 'default'); // '' = system default
  } catch (err) {
    toast(`Could not switch output: ${err?.message || err}`, true);
  }
}

// ------------------------------------------------------------------------------------------
// Emcee presence + state
// ------------------------------------------------------------------------------------------
function onAgent(p) {
  clearTimeout(state.summonTimer);
  if (state.summonMsg && ui.sysMsg.textContent === state.summonMsg) ui.sysMsg.textContent = ''; // Emcee is here
  state.summonMsg = '';
  applyAgentAttributes(p);
  syncState();
}

function onAgentGone() {
  if (findEmcee(room(), agentName())) return;
  setPill(ui.agent, 'Emcee offline', 'offline');
  scheduleSummon(4000);
}

function applyAgentAttributes(p) {
  const a = p.attributes || {};
  const st = a['lk.agent.state'] || 'initializing';
  setPill(ui.agent, `Emcee ${STATE_LABEL[st] || st}`, st);
  if (a['emcee.mode']) setModeUI(a['emcee.mode']);
  if (a['emcee.show']) applyShow(safeJson(a['emcee.show'], {}));
  maybePushLineup(p);
}

// ------------------------------------------------------------------------------------------
// hosted: the running order
// ------------------------------------------------------------------------------------------
// A cloud Emcee's own event.yaml is the copy baked in at its last deploy, so every Emcee that
// joins (a new session, a restart, the comeback after an idle exit) gets the running order
// deployed with these pages (python3 scripts/deploy_cloud.py --web).
const LINEUP_RPC_BUDGET = 12_000; // bytes; LiveKit RPC payloads are limited to 15 KiB
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function lineupPayload(lineup) {
  const size = (acts) => new TextEncoder().encode(JSON.stringify({ action: 'reload_event', lineup: acts })).length;
  let acts = (lineup || []).map((x) => ({ name: x.name, act: x.act || '', notes: x.notes || '' }));
  if (size(acts) > LINEUP_RPC_BUDGET) acts = acts.map(({ name, act }) => ({ name, act })); // notes go first
  let dropped = 0;
  while (acts.length && size(acts) > LINEUP_RPC_BUDGET) {
    acts.pop();
    dropped += 1;
  }
  return { acts, dropped };
}

/** Fetch the deployed running order, show it, and send it to Emcee (throws on failure). */
async function pushLineup(agentIdentity) {
  const cfg = await getConfig();
  state.config.event = cfg.event;
  renderLineup();
  const { acts, dropped } = lineupPayload(cfg.event?.lineup);
  await emceeCommand(room(), agentName(), 'reload_event', { lineup: acts });
  state.lineupSentTo.add(agentIdentity);
  if (dropped) toast(`The running order is too long to send in full: the last ${dropped} act(s) were left out`, true);
}

async function maybePushLineup(p) {
  if (!state.config?.hosted || state.lineupSentTo.has(p.identity) || state.lineupPushing.has(p.identity)) return;
  if (!p.attributes?.['emcee.mode']) return; // Emcee takes commands once it has published its mode
  state.lineupPushing.add(p.identity);
  try {
    for (let attempt = 0; attempt < 5 && !state.lineupSentTo.has(p.identity); attempt += 1) {
      try {
        await pushLineup(p.identity);
      } catch (err) {
        console.warn('[emcee] sending the running order failed', err);
        await sleep(3000);
      }
    }
    if (!state.lineupSentTo.has(p.identity)) {
      setWarning('lineup', 'Emcee may have an old running order: press "Reload show notes".');
    } else {
      setWarning('lineup', '');
    }
  } finally {
    state.lineupPushing.delete(p.identity);
  }
}

async function syncState() {
  try {
    const { state: s } = await emceeCommand(room(), agentName(), 'get_state');
    setModeUI(s.mode);
    applyShow(s.show, true);
    for (const evt of s.feed || []) handleEvent(evt);
  } catch (err) {
    console.warn('[emcee] get_state failed', err);
  }
}

/** Keep trying to bring Emcee back while we're connected and it isn't there. */
function scheduleSummon(delay) {
  clearTimeout(state.summonTimer);
  state.summonTimer = setTimeout(async () => {
    if (!state.connected || findEmcee(room(), agentName())) return;
    const wait = 30_000 - (Date.now() - state.lastSummon);
    if (wait > 0) {
      scheduleSummon(wait);
      return;
    }
    await summon(true);
    if (state.connected && !findEmcee(room(), agentName())) scheduleSummon(15_000);
  }, delay);
}

async function summon(auto = false) {
  try {
    const res = await api('/api/ensure-agent', { room: room()?.name || params.get('room') || state.config.room });
    if (!res.agent_present) state.lastSummon = Date.now(); // only real dispatches count toward the throttle
    const msg = res.agent_present
      ? 'Emcee is already in the room.'
      : res.pending
        ? 'Emcee is on its way…'
        : state.config.hosted
          ? 'Asked LiveKit Cloud to start Emcee (its first start can take about 20 s)…'
          : 'Asked LiveKit to send Emcee. Is the agent (run_show.py / agent.py) running on this laptop?';
    const here = !res.agent_present && findEmcee(room(), agentName()); // joined while we asked
    ui.sysMsg.textContent = here ? '' : msg;
    state.summonMsg = res.agent_present || here ? '' : msg; // cleared when Emcee joins
    if (!auto) toast(msg);
    return res;
  } catch (err) {
    ui.sysMsg.textContent = findEmcee(room(), agentName()) ? '' : `Summon failed: ${err?.message || err}`;
    state.summonMsg = ui.sysMsg.textContent; // moot once Emcee joins after all
    if (!auto) toast(`Summon failed: ${err?.message || err}`, true);
    return null;
  }
}

// ------------------------------------------------------------------------------------------
// transcript feed
// ------------------------------------------------------------------------------------------
const TAGS = {
  reply: ['reply', 'replying'], listen: ['listen', 'listening only'], echo: ['echo', 'own voice, ignored'],
  hold: ['classifier', 'waiting for the rest'], interrupted: ['echo', 'cut off'],
};

function handleEvent(evt) {
  if (!evt || typeof evt !== 'object') return;
  const key = `${evt.type}|${evt.id || ''}|${evt.verdict || ''}|${evt.ts}`;
  if (state.seen.has(key)) return;
  state.seen.add(key);
  if (state.seen.size > 2000) state.seen = new Set([...state.seen].slice(-500));
  if (['host_line', 'emcee_line', 'notice'].includes(evt.type) && evt.verdict !== 'hold') {
    state.log.push(evt);
    if (state.log.length > 20_000) state.log.splice(0, 1000);
  }
  if (evt.type === 'host_line') addLine('host', evt.text, evt.verdict, evt.reason, evt.ts);
  else if (evt.type === 'emcee_line') {
    addLine('emcee', evt.text, evt.interrupted ? 'interrupted' : '', '', evt.ts);
    const e2e = evt.timing?.e2e_s ?? evt.latency_s;
    if (typeof e2e === 'number') ui.latency.textContent = `Latency ${e2e.toFixed(1)}s`;
  } else if (evt.type === 'notice') addLine('system', evt.text, '', '', evt.ts);
  else if (evt.type === 'respond_now' && evt.status === 'answering') {
    // a waiting Respond now ended (a passing status: not a feed line, not in the saved transcript)
    respondSays(evt.why === 'cap' ? 'The host kept talking: Emcee answers what it heard so far' : RESPOND_SAYS.answering);
  }
}

function addLine(kind, text, verdict, reason, ts) {
  const nearBottom = ui.feed.scrollHeight - ui.feed.scrollTop - ui.feed.clientHeight < 60;
  const who = kind === 'host' ? 'Host' : kind === 'emcee' ? (state.config?.event?.cohost_name || 'Emcee') : 'System';
  const time = new Date((ts || Date.now() / 1000) * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
  const [cls, label] = TAGS[verdict] || [];
  const div = document.createElement('div');
  div.className = `line ${kind}`;
  div.innerHTML =
    `<div class="meta"><span class="who">${escapeHtml(who)}</span><span>${time}</span>` +
    (cls ? `<span class="tag ${cls}" title="${escapeHtml(reason || '')}">${escapeHtml(label)}</span>` : '') +
    `</div><div class="text">${escapeHtml(text)}</div>`;
  if (reason && kind === 'host') div.title = reason;
  ui.feed.append(div);
  while (ui.feed.children.length > 250) ui.feed.firstElementChild.remove();
  if (nearBottom) ui.feed.scrollTop = ui.feed.scrollHeight;
}

async function readTranscription(reader, info) {
  const isHost = info?.identity === state.config?.mic_identity;
  let text = '';
  try {
    for await (const chunk of reader) {
      if (!isHost) continue; // Emcee's own lines arrive through emcee.events
      text += chunk;
      ui.interim.textContent = text;
    }
  } catch {
    /* stream cut by a reconnect */
  }
  if (isHost && (reader.info.attributes || {})['lk.transcription_final'] !== 'false') {
    setTimeout(() => {
      if (ui.interim.textContent === text) ui.interim.textContent = '';
    }, 1200);
  }
}

// ------------------------------------------------------------------------------------------
// show state
// ------------------------------------------------------------------------------------------
function setModeUI(mode) {
  state.mode = mode;
  for (const b of ui.modeBox.querySelectorAll('button[data-mode]')) {
    b.setAttribute('aria-checked', String(b.dataset.mode === mode));
  }
}

function applyShow(show, force = false) {
  if (!show) return;
  state.show = show;
  if (!state.showDirty || force) {
    ui.now.value = show.now_on_stage || '';
    ui.next.value = show.up_next || '';
    ui.segment.value = show.segment || '';
    ui.notes.value = show.notes || '';
    state.showDirty = false;
  }
  for (const li of ui.lineup.children) {
    li.classList.toggle('on', li.dataset.name === show.now_on_stage);
  }
}

function renderLineup() {
  const lineup = state.config?.event?.lineup || [];
  ui.lineup.innerHTML = '';
  ui.names.innerHTML = '';
  lineup.forEach((p, i) => {
    ui.names.append(new Option(p.name));
    const li = document.createElement('li');
    li.dataset.name = p.name;
    li.innerHTML =
      `<div class="who"><b>${escapeHtml(p.name)}</b><span>${escapeHtml(p.act || '')}</span></div>` +
      `<button class="btn" data-act="now">On stage</button><button class="btn" data-act="next">Next</button>`;
    li.addEventListener('click', async (e) => {
      const act = e.target.closest('button')?.dataset.act;
      if (!act) return;
      const update = act === 'now'
        ? { now_on_stage: p.name, up_next: lineup[i + 1]?.name || '' }
        : { up_next: p.name };
      state.showDirty = false;
      const res = await command('set_show', update, act === 'now' ? `Now on stage: ${p.name}` : `Up next: ${p.name}`).catch(() => null);
      if (res?.show) applyShow(res.show, true);
    });
    ui.lineup.append(li);
  });
}

// ------------------------------------------------------------------------------------------
// connection
// ------------------------------------------------------------------------------------------
function setupRoom(r) {
  // Tracks of a previous Room (already unsubscribed when it disconnected; this is a safety net).
  for (const { track, room: owner } of [...state.emcee.values()]) if (owner !== r) detachEmcee(track);

  r.on(RoomEvent.ParticipantConnected, (p) => p.kind === ParticipantKind.AGENT && onAgent(p));
  r.on(RoomEvent.ParticipantDisconnected, (p) => p.kind === ParticipantKind.AGENT && onAgentGone());
  r.on(RoomEvent.ParticipantAttributesChanged, (_changed, p) => p.kind === ParticipantKind.AGENT && applyAgentAttributes(p));
  r.on(RoomEvent.TrackSubscribed, (track, _pub, p) => {
    if (track.kind === Track.Kind.Audio && p.kind === ParticipantKind.AGENT) attachEmcee(track, r);
  });
  r.on(RoomEvent.TrackUnsubscribed, (track) => detachEmcee(track));
  r.on(RoomEvent.AudioPlaybackStatusChanged, () => {
    ui.unlock.hidden = r.canPlaybackAudio;
  });
  r.on(RoomEvent.ActiveDeviceChanged, (kind, deviceId) => {
    if (kind !== 'audiooutput') return;
    if (prefs.outputId && deviceId !== prefs.outputId) {
      setWarning('output-missing', "Emcee's voice moved off the selected output device (is the interface unplugged?).");
    } else {
      checkOutputPresent(); // only clear the warning if the device is really there
    }
  });
  r.on(RoomEvent.MediaDevicesChanged, () => recoverDevices());
  r.registerTextStreamHandler(EVENTS_TOPIC, async (reader) => {
    try {
      handleEvent(safeJson(await reader.readAll()));
    } catch {
      /* ignore */
    }
  });
  r.registerTextStreamHandler(TRANSCRIPTION_TOPIC, (reader, info) => readTranscription(reader, info));
}

async function onConnected(r) {
  state.connected = true;
  ui.roomPill.textContent = `room ${r.name}`;
  setConnectButton(true);
  try {
    await r.startAudio();
  } catch {
    /* needs a click: the unlock button appears */
  }
  ui.unlock.hidden = r.canPlaybackAudio;
  await applyOutput();
  await publishMic(r);
  setControlsEnabled(true);
  const agent = findEmcee(r, agentName());
  if (agent) onAgent(agent);
  else {
    setPill(ui.agent, 'Waiting for Emcee…', 'initializing');
    // Ask right away: if a stage display created the room first, the console token's own
    // dispatch never applied. /api/ensure-agent never dispatches twice.
    scheduleSummon(1500);
  }
}

/** "Another console is running this show. Take it over?" Yes only on a click on Yes: Enter (No
 * has the focus) and Esc both answer No. */
function askTakeover() {
  setConnectButton(false); // not connected (yet): the button behind the question says Connect
  ui.connect.disabled = true;
  return new Promise((resolve) => {
    ui.takeover.returnValue = 'no';
    ui.takeover.addEventListener('close', () => {
      const yes = ui.takeover.returnValue === 'yes';
      setConnectButton(yes); // Yes: connecting (Disconnect cancels it); No: Connect again
      resolve(yes);
    }, { once: true });
    ui.takeover.showModal();
  });
}

async function connect() {
  ui.connect.disabled = true;
  if (state.conn) await state.conn.stop(); // a stopped connection (e.g. after a takeover)
  const roomOptions = {
    stopLocalTrackOnUnpublish: false, // keep the mixer input open across reconnects
    publishDefaults: { dtx: false, red: true, audioPreset: AudioPresets.music, stopMicTrackOnMute: false },
    audioOutput: { deviceId: prefs.outputId || 'default' },
  };
  state.conn = new ShowConnection({
    role: 'console',
    room: params.get('room') || state.config.room,
    roomOptions,
    setup: setupRoom,
    onConnected,
    confirmTakeover: askTakeover,
    onStatus: (text, kind) => {
      setPill(ui.conn, text, kind);
      if (kind === 'offline') {
        state.connected = false;
        clearTimeout(state.summonTimer);
        setControlsEnabled(false);
        setPill(ui.agent, 'Emcee offline', 'offline');
        setConnectButton(false);
        // Stopped for good (taken over by another console, refused, or disconnected): let go of
        // the mixer input too, or this laptop's mic indicator stays on.
        if (state.conn?.stopped) releaseMic();
      }
    },
  });
  setConnectButton(true); // "Disconnect" also cancels pending retries
  await state.conn.start();
}

async function releaseMic() {
  const { mic, micMeter } = state;
  state.mic = null;
  state.micMeter = null;
  await micMeter?.cleanup();
  mic?.mediaStreamTrack?.stop();
  await mic?.stop();
}

async function disconnect() {
  clearTimeout(state.summonTimer);
  state.connected = false;
  await state.conn?.stop();
  state.conn = null;
  for (const { track } of [...state.emcee.values()]) detachEmcee(track);
  await releaseMic();
  setControlsEnabled(false);
  setPill(ui.agent, 'Emcee offline', 'offline');
  setConnectButton(false);
}

// ------------------------------------------------------------------------------------------
// wiring
// ------------------------------------------------------------------------------------------
function meterLoop() {
  ui.hostMeter.style.width = `${Math.round((state.micMeter?.level() || 0) * 100)}%`;
  let lvl = 0;
  for (const { meter } of state.emcee.values()) lvl = Math.max(lvl, meter.level());
  ui.agentMeter.style.width = `${Math.round(lvl * 100)}%`;
  requestAnimationFrame(meterLoop);
}

const RESPOND_SAYS = {
  answering: 'Emcee is answering…',
  queued: "Emcee answers right after the line it's saying",
  waiting: 'Waiting for the host to finish the line…',
  already_answering: 'Emcee is already answering that line',
};
let respondTimer = null;

/** The short note under Respond now / Stop (empty clears it). */
function respondSays(text, ms = 5000) {
  clearTimeout(respondTimer);
  ui.respondMsg.textContent = text;
  if (text) respondTimer = setTimeout(() => (ui.respondMsg.textContent = ''), ms);
}

function respondNow() {
  if (ui.respond.disabled) return;
  command('respond_now')
    .then((res) => {
      const status = res?.status;
      // (an older Emcee returns no status)
      respondSays(RESPOND_SAYS[status] || 'Emcee is responding…', status === 'waiting' ? 12_000 : 5000);
    })
    .catch(() => respondSays(''));
}

function stopTalking() {
  if (ui.stop.disabled) return;
  respondSays(''); // a Respond now that was waiting is cancelled too
  command('stop', {}, 'Stopped').catch(() => {});
}

function say(verbatim) {
  const text = ui.sayText.value.trim();
  if (!text) return toast('Type what Emcee should say first', true);
  respondSays(''); // a Say replaces a waiting Respond now
  command('say', { text, verbatim }, verbatim ? 'Emcee will say it' : 'Emcee will say it in its own words')
    .then(() => {
      ui.sayText.value = '';
    })
    .catch(() => {});
}

/** Download everything this console received: host lines with Emcee's decision, Emcee's lines
 * with timing, system notices. (A cloud Emcee's own log lives only as long as its session.) */
function saveTranscript() {
  if (!state.log.length) {
    toast('Nothing to save yet');
    return;
  }
  const cohost = state.config?.event?.cohost_name || 'Emcee';
  const pad = (n) => String(n).padStart(2, '0');
  const lines = state.log.map((e) => {
    const d = new Date((e.ts || 0) * 1000);
    const time = `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
    if (e.type === 'host_line') return `${time}  Host [${e.verdict}${e.reason ? `: ${e.reason}` : ''}]  ${e.text}`;
    if (e.type === 'emcee_line') {
      const t = e.timing?.e2e_s ?? e.latency_s;
      return `${time}  ${cohost}${typeof t === 'number' ? ` [${t.toFixed(2)} s]` : ''}  ${e.text}`;
    }
    return `${time}  (system)  ${e.text}`;
  });
  const now = new Date();
  const stamp = `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}`;
  const blob = new Blob([lines.join('\n') + '\n'], { type: 'text/plain;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = `${(state.config?.event?.name || 'show').replace(/[^\w-]+/g, '-')}-transcript-${stamp}.txt`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10_000);
}

function bind() {
  ui.connect.addEventListener('click', () => (isLive() ? disconnect() : connect()));
  ui.input.addEventListener('change', () => {
    const previous = { ...prefs };
    prefs.inputId = ui.input.value;
    applyInputChange(previous);
  });
  ui.output.addEventListener('change', () => {
    prefs.outputId = ui.output.value;
    savePrefs();
    checkOutputPresent();
    applyOutput();
  });
  for (const [el, key] of [[ui.aec, 'aec'], [ui.ns, 'ns'], [ui.agc, 'agc']]) {
    el.addEventListener('change', () => {
      const previous = { ...prefs };
      prefs[key] = el.checked;
      applyInputChange(previous);
    });
  }
  ui.play.checked = prefs.play;
  ui.play.addEventListener('change', () => {
    prefs.play = ui.play.checked;
    savePrefs();
    applyVolume();
  });
  ui.volume.value = prefs.volume;
  ui.volume.addEventListener('input', () => {
    prefs.volume = Number(ui.volume.value);
    savePrefs();
    applyVolume();
  });
  ui.unlock.addEventListener('click', async () => {
    await room()?.startAudio();
    ui.unlock.hidden = room()?.canPlaybackAudio ?? true;
  });
  ui.ears.addEventListener('click', () => setEars(!state.earsOn));
  ui.modeBox.addEventListener('click', async (e) => {
    const b = e.target.closest('button[data-mode]');
    if (!b || !state.connected) return;
    const res = await command('set_mode', { mode: b.dataset.mode }).catch(() => null);
    if (res?.mode) setModeUI(res.mode);
  });
  ui.respond.addEventListener('click', respondNow);
  ui.stop.addEventListener('click', stopTalking);
  ui.sayExact.addEventListener('click', () => say(true));
  ui.sayOwn.addEventListener('click', () => say(false));
  ui.cues.addEventListener('click', (e) => {
    const b = e.target.closest('button[data-cue]');
    if (b) {
      respondSays(''); // a cue replaces a waiting Respond now
      command('cue', { cue: b.dataset.cue }, `Cue sent: ${b.textContent.trim()}`).catch(() => {});
    }
  });
  for (const el of [ui.now, ui.next, ui.segment, ui.notes]) {
    el.addEventListener('input', () => {
      state.showDirty = true;
      ui.showMsg.textContent = 'unsaved';
    });
    el.addEventListener('keydown', (e) => e.key === 'Enter' && ui.showBtn.click());
  }
  ui.showBtn.addEventListener('click', async () => {
    const res = await command('set_show', {
      now_on_stage: ui.now.value.trim(), up_next: ui.next.value.trim(),
      segment: ui.segment.value.trim(), notes: ui.notes.value.trim(),
    }).catch(() => null);
    if (res?.show) {
      state.showDirty = false;
      applyShow(res.show, true);
      ui.showMsg.textContent = 'Emcee updated';
    }
  });
  ui.summon.addEventListener('click', () => summon(false));
  ui.reload.addEventListener('click', async () => {
    if (state.config.hosted) {
      const agent = findEmcee(room(), agentName());
      if (!agent) {
        toast('Emcee is not in the room yet', true);
        return;
      }
      try {
        await pushLineup(agent.identity);
        setWarning('lineup', '');
        toast('Show notes reloaded');
        applyShow(state.show);
      } catch (err) {
        toast(`Reload show notes failed: ${err?.message || err}`, true);
      }
      return;
    }
    const res = await command('reload_event', {}, 'Show notes reloaded').catch(() => null);
    if (res?.event) {
      state.config.event = res.event;
      renderLineup();
      applyShow(state.show);
    }
  });
  ui.newShow.addEventListener('click', async () => {
    const ok = confirm(
      'Start the show fresh?\n\nEmcee forgets the rehearsal: the conversation, the mode and the ' +
        '"now on stage" notes. The running order is kept.',
    );
    if (!ok) return;
    const res = await command('new_show', {}, 'New show: Emcee starts fresh').catch(() => null);
    if (res) {
      setModeUI(res.mode);
      state.showDirty = false;
      applyShow(res.show, true);
    }
  });
  ui.saveLog.addEventListener('click', saveTranscript);
  ui.clear.addEventListener('click', () => {
    if (confirm("Clear Emcee's memory of the conversation so far? The show notes are kept.")) {
      command('clear_memory', {}, 'Memory cleared').catch(() => {});
    }
  });
  document.addEventListener('keydown', (e) => {
    if (ui.takeover.open) return; // the takeover question has the keyboard: Esc and Enter mean No
    if (e.key === 'Escape') {
      e.preventDefault();
      stopTalking();
      return;
    }
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test(document.activeElement?.tagName || '');
    if (typing || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.key === 'r' || e.key === 'R') respondNow();
  });
  // Audio level meters need a running AudioContext, which needs a click.
  document.addEventListener('click', () => {
    state.micMeter?.resume();
    for (const { meter } of state.emcee.values()) meter.resume();
  });
  navigator.mediaDevices?.addEventListener?.('devicechange', () => {
    if (!room()) refreshDevices(); // while connected, RoomEvent.MediaDevicesChanged handles it
  });
}

// Where the private links come from (when the pages are locked: no EMCEE_OPEN_ACCESS=1).
const LINKS_HINT = 'to get it, run this in Terminal on the laptop: cd ~/Desktop/Voice_Agent/emcee && python3 scripts/deploy_cloud.py --links';

// A #key= link pasted into this open tab: common.js saved it; a connected console keeps running
// (it uses the new key on its next reconnect), an idle one reloads to use it now.
addEventListener('emcee:key', () => (isLive() ? toast('New key saved; it applies on the next reconnect') : location.reload()));

/** The show settings, retried while the server is unreachable; null if the key is refused. */
async function loadConfig() {
  for (let attempt = 0; ; attempt += 1) {
    try {
      return await getConfig();
    } catch (err) {
      if (err?.status === 403) {
        setWarning('config', `This browser has no valid operator key. Open the operator console link once (${LINKS_HINT}).`);
        return null; // retrying cannot fix a missing key
      }
      setWarning('config', `Could not load the show settings (${err?.message || err}); retrying…`);
      await new Promise((resolve) => setTimeout(resolve, Math.min(2000 * 2 ** attempt, 15_000)));
    }
  }
}

async function main() {
  setControlsEnabled(false);
  ui.connect.disabled = true; // until the show settings are loaded
  bind();
  meterLoop();
  const config = await loadConfig();
  if (!config) return;
  setWarning('config', '');
  state.config = config;
  if (config.access === 'stage') {
    // the stage-display key opens /stage only; the console needs the operator key
    setWarning('config', `This browser holds the stage-display key, which can't run the console. Open the operator console link (${LINKS_HINT}).`);
    return;
  }
  if (config.access === 'operator') keepAccessKey();
  ui.connect.disabled = false;
  ui.roomPill.textContent = `room ${params.get('room') || state.config.room}`;
  document.title = `Emcee Console · ${state.config.event?.name || 'Shine-on'}`;
  renderLineup();
  await refreshDevices();
  showPrefs();
}

main();
