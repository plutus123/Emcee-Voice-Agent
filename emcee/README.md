# Emcee — the AI co-host for Shine-on

Emcee is a live voice agent that shares the stage with your host. The host talks into the stage mic as usual. When the host turns to Emcee — *"That performance was phenomenal, don't you think, Emcee?"* — Emcee answers out loud through the PA (*"Absolutely! The Starlight Movers lit up the stage…"*), and its words appear as live captions on the stage display. When the host is talking to the audience, Emcee stays quiet but remembers everything, so *"Emcee, remind everyone who opened the show?"* gets the right answer an hour later.

Built on [LiveKit Agents](https://github.com/livekit/agents) 1.9 + LiveKit Cloud, with OpenAI **gpt-4o-mini** as the brain and an **ElevenLabs** voice (eleven_v4_turbo, voice "Liam"). Cartesia and OpenAI voices back it up.

The project lives in `~/Desktop/Voice_Agent/emcee`; run every command below from that folder. Every script switches to the project's own Python (`.venv`) by itself, so plain `python3` works in any Terminal, even one where an old `.venv` is still activated.

It runs two ways, with the same code:

* **Hosted (default for the show):** the pages are on Vercel (the address is `EMCEE_WEB_URL` in `.env.local`) and Emcee runs on LiveKit Cloud. The show laptop only needs Chrome. See [Cloud deployment](#cloud-deployment-vercel--livekit-cloud).
* **On the laptop:** `python3 run_show.py` runs the agent and the pages locally. Use it as a backup, or for rehearsing code changes.

```
 stage mic ─► mixer ─(aux send, mix-minus)─► laptop ─► Operator console (browser) ─► LiveKit Cloud ─► Emcee agent (Python)
                ▲                                         │  ▲                                          │
                └──────── Emcee's voice ◄── laptop out ◄──┘  └────────── voice + captions ◄─────────────┘
                                                                                   │
                                                      Stage display (browser, big screen) ◄─ captions + orb
```

## What Emcee does

| Behaviour | How |
|---|---|
| **Talks only when spoken to** | Replies when its name is said (*Emcee*, *MC*, *M.C.*, *co-host*, plus near-miss transcriptions like *Emcey*). Right after Emcee speaks, an un-named follow-up (*"What was your favourite part?"*) is checked by a fast gpt-4o-mini yes/no call, while the answer is drafted in parallel. |
| **Knows the host is the MC too** | *"I'll be your MC tonight"*, *"the emcee"* and *"both emcees"* may be about the host. Those go to the same quick check instead of triggering Emcee. |
| **Remembers everything** | Every host line is kept as context even when Emcee stays quiet. Memory survives agent restarts mid-show, even on another machine: it is saved to `logs/<room>/state.json` and to the LiveKit room itself, and the newer copy wins. State older than 45 min, such as an afternoon rehearsal, is archived instead of restored. |
| **Waits for the whole question** | *"Emcee, … [pause] … who opened the show?"* is held and answered as one line instead of Emcee jumping in after its name. |
| **Backs the host up** | Agrees warmly and builds on it in a sentence or two (hard cap: three sentences, about 40 words, so the host gets the floor back fast). Never contradicts the host. Never describes performances it didn't hear about, and never invents lineup facts. |
| **Doesn't hear itself** | While Emcee talks, its speech-to-text hears silence; an echo guard drops any leftover PA bleed that sounds like Emcee's own words. |
| **Keeps going when a provider hiccups** | Speech-to-text, LLM and voice each have an automatic fallback (below). |
| **Operator in control** | Switch modes, force a reply, stop Emcee mid-sentence, make it say an exact line, fire quick cues (intro, applause, intermission…), update *now on stage / up next*. |

## Quick start

```bash
cd ~/Desktop/Voice_Agent/emcee
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt -c constraints.txt
[ -e .env.local ] || cp .env.example .env.local
python3 scripts/check_setup.py
```

The fourth line copies the key template only if there is no `.env.local` yet (this laptop already has one with its keys); fill in your keys there. The last line is the pre-flight: keys, LiveKit Cloud, OpenAI, the ElevenLabs key and its characters left, the local models. It is safe to paste the block again on a laptop that is already set up.

Run the tests (the npm line installs the exact versions in `package-lock.json` first):

```bash
.venv/bin/python -m pytest
```

```bash
npm ci && npm test
```

Run the show: agent worker + stage server, auto-restart on crash, keeps the Mac awake. Use `--fresh` when the show begins, so rehearsal memory and show notes are archived rather than carried into the live show:

```bash
python3 run_show.py --fresh --open
```

If you restart it mid-show, leave out `--fresh`, and Emcee comes back remembering the show so far. Ctrl+C stops everything cleanly.

Or run the two processes yourself in two terminals:

```bash
python3 agent.py dev
```

```bash
python3 stage_server.py
```

Then open:

* **http://localhost:8080/console** on the laptop screen: pick the mixer input, click **Connect**.
* **http://localhost:8080/stage** on the stage display: drag the window to the HDMI screen, press **F** for full screen, and click once so the orb can react to Emcee's voice.

Use Chrome or Edge, since Safari can't pick an audio output device.

### Rehearse without a human

A synthetic host talks to Emcee through LiveKit and checks every reply and every silence. It runs 14 scenario steps:

* un-addressed lines
* "I'm your MC tonight"
* a named question
* follow-up yes/no
* name, pause, question
* "Emcee, you there?"
* named lines that reuse Emcee's own words
* memory
* manual mode
* operator commands

```bash
python3 scripts/simulate_host.py
```

```bash
python3 scripts/simulate_host.py --bleed 0.35
```

`--bleed` feeds Emcee's own voice back into the "mic", like a PA leaking into the stage mic.

To rehearse against the hosted agent instead of one on this laptop, add `EMCEE_AGENT_NAME=emcee-cloud` in front of the command.

Latency, measured against the hosted agent from a laptop in India (with the ElevenLabs voice, 30 Nov and 1 Dec):
* When the host names Emcee, Emcee starts speaking **1.1–1.6 s** after the host stops (2.3 s twice, when gpt-4o-mini took 1.6 s for its first word). That is speech-to-text 0.17–0.29 s, turn decision 0.42 s, gpt-4o-mini 0.5–1.0 s and the ElevenLabs voice 0.10–0.13 s.
* An un-named follow-up takes about 1.9 s, because it waits for the "was that for me?" check.
* Heard in the browser on the laptop, after the network both ways, Emcee's voice arrived 1.7–2.7 s after the host's line ended (2.3–3.2 s in the same test with the Cartesia voice).
* Emcee asks for its voice one sentence at a time, so that a failing voice hands the rest of a line to the backup. On the ElevenLabs voice this changed nothing you can hear: the first audio came 0.22 s after the first word either way, each next sentence was ready 1.5 s or more before the previous one finished playing, and the pauses between sentences differed by at most 20 ms.
* Now and then the turn detector judges that the host may not be finished and waits up to `EMCEE_MAX_ENDPOINTING` (1.5 s) before Emcee answers.

## Cloud deployment (Vercel + LiveKit Cloud)

```
 show laptop (Chrome)                    Vercel                                  LiveKit Cloud (us-east)
  /console ── mixer input ──►        pages + token API (api/)  ── tokens ──►  room "shineon-stage"
  stage PC  /stage                                                             └─ Emcee agent "emcee-cloud"
                                                                                  (Deepgram STT, gpt-4o-mini, ElevenLabs voice)
```

* **First-time setup** (once per laptop; this one is set up). Install the LiveKit CLI and the Vercel CLI, sign in to Vercel, then deploy both:

  ```bash
  brew install livekit-cli
  ```

  ```bash
  npm i -g vercel && vercel login
  ```

  ```bash
  python3 scripts/deploy_cloud.py --all
  ```

  The first `--all` creates the LiveKit Cloud agent (writing `livekit.toml`), the Vercel project (linked in `.vercel/`) and the access keys in `.env.local`. All three are git-ignored, so **deploying from another checkout** needs `.vercel/` and `livekit.toml` copied along with `.env.local`. Without them the script stops instead of creating a second agent or site beside the live ones, and says how to link the existing ones (`lk agent config --id <agent>`, or `--project <name>`). The `lk` CLI uses the LiveKit keys in `.env.local`; it needs no login.
* **Why two services.** Vercel serves the pages and mints short-lived LiveKit tokens; it can't host the voice agent, which needs a long-running process holding live audio. That runs on LiveKit Cloud, in **us-east**, near the model providers (OpenAI, Deepgram, ElevenLabs, Cartesia). A reply makes three requests to those services, so putting the agent next to them saves more time than the trip to and from the venue costs.
* **Who can open the pages.** Anyone with the address, while `EMCEE_OPEN_ACCESS=1`: see [Who can open Emcee](#who-can-open-emcee). `python3 scripts/deploy_cloud.py --links` prints the console and stage addresses.
* **Starting the show.** Connect the console a few minutes before doors open, then press **New show**: Emcee forgets the rehearsal (conversation, mode, *now on stage*) and keeps the running order. This is the hosted equivalent of `run_show.py --fresh`.
* **Redeploy after changes, before the show.**
  * Lineup change: `python3 scripts/deploy_cloud.py --web` (about 30 seconds), then press **Reload show notes** in the console. Emcee takes the new running order right away. From then on the console also sends it to every Emcee that joins (a new session, a restart), because the agent's own `event.yaml` is the copy from its last `--agent` deploy.
  * Persona, voice, facts, `cohost/` code, `EMCEE_*` tuning or `ELEVEN_API_KEY` in `.env.local`: run `python3 scripts/deploy_cloud.py --agent` (about 3 minutes). The deploy lists the tuning it sends and the names of the agent's secrets; laptop-only settings (paths, ports, access keys) stay on the laptop.
  * `--all` does both. With no flag the script only prints its help: it never deploys by accident.
  * Changing `EMCEE_MIC_IDENTITY`: deploy both (`--all`), because the console and the agent must agree on it.
  * **Don't redeploy the agent during the show.** A running session keeps the old version for up to an hour. After that it is replaced, and Emcee comes back with its memory after a gap of 10–30 s. For changes mid-show, use *Now on stage / Up next* and the cues.
* **New keys** (they matter only while the pages are locked). `python3 scripts/deploy_cloud.py --rotate-keys` makes new keys and redeploys the pages. New tokens then need the new links. Pages that are already connected stay connected until they reload, and tokens handed out earlier are valid for up to 10 minutes. Older deployments, which still hold the old keys, are only reachable behind your Vercel login.
* **When the show is over.** Emcee leaves by itself 15 minutes after the last operator console disconnects (`EMCEE_IDLE_EXIT_MIN`), so a stage display left on overnight doesn't keep a cloud session running. Connecting the console brings Emcee back. It returns with its memory if that is less than 45 minutes old and the room stayed open: a connected stage display keeps it open. With nothing connected, LiveKit closes the room after 3 minutes, and the memory kept in it goes too.
* **Transcript.** A hosted Emcee's own log disappears with its session, so press **Save transcript** in the console after the show. You get every host line with Emcee's decision, and every Emcee line with its reply time.
* **Agent logs and status.** From `~/Desktop/Voice_Agent/emcee`, with the keys loaded (the parentheses keep them out of the Terminal afterwards; Ctrl+C stops the logs):

  ```bash
  (set -a; . ./.env.local; set +a; lk agent status; lk agent logs)
  ```

* **Cold start.** On LiveKit's free plan the agent sleeps when idle; the first Connect of the day takes 10–20 s before Emcee joins. Connect the console a few minutes before doors open.
* **ElevenLabs plan (check before the show).** The ElevenLabs key in `.env.local` is on the **free plan: 10,000 characters a month**. In testing, four replies used 174 of them (about 44 each; ElevenLabs counted fewer characters than were spoken), so a month lasts roughly 100–200 replies, fewer when replies or cues are long. Rehearsals and tests use them too. When they run out, Emcee switches by itself to its Cartesia voice "Blake" from the next sentence on, and the console says *Voice: the ElevenLabs characters for this month are used up (… left), so Emcee speaks with cartesia/sonic-3 from now on*: Emcee keeps talking, in a different voice. For the show, move to a paid ElevenLabs plan, and check the balance with `python3 scripts/check_setup.py`, which fails when the characters are used up or ElevenLabs rejects the key. The free plan also requires crediting ElevenLabs (for example "Voice by ElevenLabs") and doesn't allow commercial use, so check that it fits Shine-on.
* **LiveKit plan (check before the show).** The free LiveKit plan includes 1,000 agent minutes and **$2.50 of model usage a month, as a hard cap**. Deepgram speech-to-text costs about $0.0048 per minute and runs for the whole show, roughly $0.90 for three hours. Cartesia, now the backup voice, costs about $0.03 per minute of speech, only while it speaks. If the credit runs out, Emcee switches to OpenAI for listening, and the console shows a notice. It keeps working but replies come slower. For show day, use the Ship plan, or watch usage in the LiveKit dashboard.
* **What is uploaded where.**
  * Vercel gets only `api/`, `web/`, `event.yaml` and the npm files (see `.vercelignore`).
  * LiveKit Cloud gets only the agent's files (see `AGENT_FILES` in the deploy script).
  * Your OpenAI and ElevenLabs keys are LiveKit agent secrets. The LiveKit key and secret are Vercel environment variables, marked sensitive.
  * Nothing secret is in the repository.

## Who can open Emcee

The hosted pages are **open**: `EMCEE_OPEN_ACCESS=1` is in `.env.local`, and `python3 scripts/deploy_cloud.py --web` sends it to Vercel. The console and the stage display open without a key. So share the address only inside your organization. It is kept in `.env.local` (`EMCEE_WEB_URL`), not in the code.

* **While the pages are open, anyone with the address can:**
  * listen in unseen: the host's mic, Emcee's voice and the captions;
  * read Emcee's show memory, which is kept in the LiveKit room: recent lines and the show notes;
  * take the console over on purpose (the takeover question below only prevents accidents), or steer Emcee from a second operator page;
  * use up the free ElevenLabs, LiveKit and model allowances before the show.

  A stage display itself stays watch-only. Open pages only run the show room (`EMCEE_ROOM`): a console or control page that asks for another room is refused, and a stage display always shows the show room, so nobody can start more cloud Emcees. A show run from this laptop (`run_show.py`) in that same room is exposed the same way while the hosted pages are open.
* **After a show,** press **Save transcript**, then **New show** (Emcee forgets the conversation and show notes kept in the room, and a console opened afterwards no longer gets the show's lines), then close every page.
* **Two consoles.** Every console connects as the show's mic bridge, so a second one would push the first out, mixer input included. Before it connects, it asks *Another console is running this show. Take it over?*, and only a click on **Yes** takes over; Enter and Esc mean no. A console that drops out, or is reloaded in the same tab, takes its own place back without asking; a copy of its tab (*Duplicate tab*) asks like any other console. This is not a lock: two consoles that click **Connect** within about a second both get in, and the later one keeps the seat.
* **To lock the pages again,** delete the `EMCEE_OPEN_ACCESS=1` line from `.env.local` (or set it to `0`) and run `python3 scripts/deploy_cloud.py --web`. The access keys are still in `.env.local` and on Vercel, so nothing else is needed. The pages then open only from their private links, which `python3 scripts/deploy_cloud.py --links` prints with their keys (run it on a screen that isn't mirrored to the projector):
  * **Operator console** (show laptop, keep it private) with `EMCEE_OPERATOR_KEY`.
  * **Stage display** (big screen, watch-only) with `EMCEE_ACCESS_KEY`.

  The key is in the `#key=…` part of the link, which never reaches the server. Open each link once per browser: it remembers its key and removes it from the address bar. A stage key can never open the console or summon Emcee. Without a key, a locked page says it needs one, or *Forbidden*.
* **Locking stops only new connections.** Pages that are already connected stay connected. To cut someone off now, remove them in the LiveKit dashboard (the room's participants), or from `~/Desktop/Voice_Agent/emcee` with `(set -a; . ./.env.local; set +a; lk room participants remove --room shineon-stage <their identity>)`. A token someone kept works until it expires, at most 10 minutes after it was handed out.

## Audio wiring (important)

1. **Mixer → laptop.** Send the host's mic to the laptop from an **aux / matrix send** through a USB audio interface (or a mixer with USB audio). Select it as *Input (mixer feed)* in the console. The console uses that exact device and will never silently fall back to the laptop mic. It warns you if the interface disappears. This is the same for the hosted console: the browser on the laptop captures the mixer input.
2. **Mix-minus.** That aux send must contain the host's mic **only**: not Emcee's own channel, and ideally not music or the band. The echo protections are a safety net, not a substitute.
3. **Laptop → mixer.** Route the laptop's output (headphone jack or the interface's output) back into a mixer channel for the PA and pick it under *Output device*. Keep **Play Emcee on this laptop** on in exactly **one** place (normally the console).
4. **During performances,** click **Emcee is listening** to mute Emcee's ears, so song lyrics and crowd noise don't flood its memory. Unmute when the host is back on the mic.
5. **Input processing.** Leave *Noise suppression* and *Auto gain* **off** for a clean mixer feed. Keep *Echo cancellation* on unless it makes the host sound watery. LiveKit Cloud's voice isolation (Krisp BVC) also runs on the agent side.

## Operator console cheat-sheet

| Control | What it does |
|---|---|
| **Addressed / Always / Manual** | When Emcee talks on its own: when named or followed up (default) · after every host line (rehearsals, a dialogue bit) · never, only on your cue. |
| **Respond now** (`R`) | Emcee answers the host's last line now; use it if Emcee missed its name. Press it as the host finishes, or while they talk: Emcee waits for the end of the line and answers that whole line, starting about 0.7 s after their last word (1.5 s when LiveKit expects them to go on). With nothing being said it answers at once; after applause or music without words, within 1.5 s of the sound starting. Pressed while Emcee is speaking, it answers right after that line (a line the host says meanwhile is lost). Pressed while Emcee is already answering the host's newest line, it does nothing. If the host keeps talking, it stops waiting after 8 s and answers what it has heard. A Say or a cue replaces a Respond now that is still waiting. The console shows what it does, under the button. |
| **Stop talking** (`Esc`) | Cuts Emcee off immediately, and cancels a Respond now that is still waiting. |
| **Say exactly / Say in own words** | Type a line for Emcee to read verbatim, or to say in its own style. |
| **Quick cues** | One tap: introduce yourself, welcome, hype next act, applause, thank performer, intermission, back from break, closing. |
| **Now on stage / Up next** | Click *On stage* or *Next* in the lineup, or type names. Emcee knows instantly, and the stage display shows *Now on stage*. |
| **Live transcript** | Every host line with Emcee's decision: `replying`, `listening only`, `waiting for the rest`, `own voice, ignored`. Hover a tag for the reason. |
| **Summon Emcee** | Re-dispatches the agent if it ever drops out of the room. This also happens automatically, right after connecting and 4 s after Emcee drops out. |
| **Reload show notes** | Re-reads the running order without restarting. On the laptop that is `event.yaml`; hosted, it is the lineup deployed with the pages (`--web`). |
| **Save transcript** | Downloads everything this console heard: host lines with Emcee's decision, and Emcee's lines with their reply time. |
| **New show** | Start fresh at doors: Emcee forgets the rehearsal's conversation, mode and *now on stage*. The running order is kept. |
| **Clear memory** | Forget the conversation so far. Mode and show notes are kept. |

## Make it yours

* **`event.yaml`**: event name, host name, Emcee's personality and voice, the running order, sponsors, facts Emcee may use, house rules. Put the real lineup here; the placeholder acts are only examples. For the hosted version, run `python3 scripts/deploy_cloud.py --all` afterwards so the agent and the pages both pick up the change.
* **`.env.local`**: keys plus optional tuning (`EMCEE_*`, all listed in `.env.example`).

## Models, latency and fallbacks

| Stage | Default | Automatic fallback |
|---|---|---|
| Speech-to-text | Deepgram Nova-3 via LiveKit Inference (`EMCEE_STT_MODEL=deepgram/nova-3`) | OpenAI gpt-4o-transcribe |
| Brain | **OpenAI gpt-4o-mini** with your OpenAI key | gpt-4o-mini via LiveKit Inference |
| Voice | **ElevenLabs eleven_v4_turbo** with your `ELEVEN_API_KEY`, voice "Liam" (`cohost.elevenlabs_voice` in `event.yaml`) | 1. Cartesia Sonic-3 via LiveKit Inference, voice "Blake" (`cohost.cartesia_voice`)<br>2. OpenAI gpt-4o-mini-tts, voice `ash` (`cohost.voice`) |
| Turn-taking | LiveKit turn detector (runs in the agent) + Silero VAD | n/a |

Why these defaults:

* **Speech-to-text.** Deepgram finalised the host's words in about **0.35 s**, against about **1.2 s** for OpenAI's realtime transcription. It runs through your LiveKit Cloud project: no extra key, usage billed by LiveKit. To use OpenAI only, set `EMCEE_STT_MODEL=gpt-4o-transcribe`.
* **Voice.** ElevenLabs eleven_v4_turbo sounded the most human of the voices tried, at a natural pace (about 170 words a minute; the faster Flash model rushed at about 243). From LiveKit Cloud its first audio comes in 0.10–0.13 s, about as fast as Cartesia (0.14 s); OpenAI gpt-4o-mini-tts takes about 1 s. Emcee asks for each sentence separately, so if ElevenLabs fails (characters used up, a dropped connection, an outage), the next sentence is spoken by Cartesia, and by OpenAI if Cartesia fails too; the console says so each time. Only the rest of a sentence that was already playing is lost. Without `ELEVEN_API_KEY` Cartesia is the voice, with OpenAI as its backup. To stop using ElevenLabs on the hosted Emcee, delete the key from `.env.local` and run `python3 scripts/deploy_cloud.py --agent`: the deploy then makes Cartesia the voice, even if `EMCEE_TTS_MODEL` names an ElevenLabs model. The old key stays in LiveKit Cloud's agent secrets, unused; the deploy prints a command that deletes it (it restarts the agent, so not during the show).
* **Changing the voice.** Listen to the samples in `~/Desktop/Voice_Agent/voice-samples/` (Liam, Chris and Charlie on eleven_v4_turbo; Chris on Flash for comparison). Put the voice ID under `cohost.elevenlabs_voice` in `event.yaml`: Liam `TX3LPaxmHKxFdv7VOQHJ` (energetic young American, the default), Chris `iP95p4xoKVk53GoZ742B` (charming, natural) or Charlie `IKne3meq5aSn9XLyUdCD` (Australian, hyped). Any voice ID from your ElevenLabs voice library works. Then deploy the agent with `python3 scripts/deploy_cloud.py --agent`. On the laptop version, press **Reload show notes** instead.
* **Another voice provider.** Set `EMCEE_TTS_MODEL` in `.env.local`: `cartesia/sonic-3` makes Cartesia the voice (OpenAI backs it up); `gpt-4o-mini-tts` makes it OpenAI. Then deploy with `--agent`.
* **Brain.** gpt-4o-mini answered faster on your own OpenAI key (0.7 s to the first word, from India) than through LiveKit's gateway (1.0 s), so the gateway is only the fallback.
* **Fallbacks.** Set `EMCEE_FALLBACKS=false` to use only the primaries.
* **Model retirement.** OpenAI lists **gpt-4o-mini-tts (now only the last backup voice) for retirement on 2027-01-06** and **gpt-4o-mini on 2027-01-14**. If Shine-on is after those dates, switch `EMCEE_LLM_MODEL` to its successor.
* **Interruptions are off by default** (`EMCEE_ALLOW_INTERRUPTIONS=false`). On a stage, PA bleed or the host chatting would otherwise cut Emcee off mid-sentence, because LiveKit interrupts *before* the "was that for me?" check runs. Emcee's lines are short, and **Stop talking** always works.

## Stage display options

* `/stage?audio=1` plays Emcee's voice on the display machine instead of the console.
* `?host=1` also captions the host.
* `?lowerthird=0` hides *Now on stage*.
* `?room=<name>` joins another room (on this laptop, or with the operator key; otherwise the hosted pages always show the show room).
* Double-click or press **F** for full screen.

**From another computer on the venue network** (for example, a PC driving the projector):

1. Set `EMCEE_ACCESS_KEY` in `.env.local`: at least 20 characters, such as the output of `python3 -c 'import secrets; print(secrets.token_urlsafe(24))'`.
2. Run `python3 run_show.py --lan`.
3. On the other computer, open `http://<laptop-ip>:8080/stage?key=<EMCEE_ACCESS_KEY>`.

Other machines can only get a *stage display*: they can watch and listen, but they can never steer Emcee or take over the mic bridge. The operator console and summoning Emcee work only on the show laptop itself.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Console says *Emcee offline* | Hosted: the first start of the day takes up to 20 s; then, from `~/Desktop/Voice_Agent/emcee`, check `(set -a; . ./.env.local; set +a; lk agent status; lk agent logs)` (see Cloud deployment). On the laptop: is `agent.py` (or `run_show.py`) running? Click **Summon Emcee**, and check the agent terminal for errors. |
| Page says *Forbidden*, or asks for a key | The pages are locked (`EMCEE_OPEN_ACCESS` isn't `1` on Vercel). Open the page from its private link once: in Terminal, `cd ~/Desktop/Voice_Agent/emcee`, then `python3 scripts/deploy_cloud.py --links`. The stage key can't open the console. To open the pages instead, see [Who can open Emcee](#who-can-open-emcee). |
| Console asks *Another console is running this show. Take it over?* | Another browser or tab is connected as this room's console. **No** leaves it running. **Yes** disconnects it, mixer input included. If it is this laptop's own console that just crashed or lost its connection, LiveKit drops that old connection within about 20 s: choose **Yes**, or wait and click **Connect** again. |
| Console says *Access denied: open pages only run the show room* | The address has `?room=` for another room. Open pages only run the show room: remove `?room=…`, or lock the pages and use the operator console's private link. |
| `run_show.py` says *Emcee's Python packages are missing* | Run the command it prints, once: it sets up `.venv` and installs `requirements.txt`. Then start `python3 run_show.py` again. |
| `run_show.py` says a process *is not restarted again* | It exited within seconds of starting, three times: its own lines just above say why (a setting in `.env.local`, or port 8080 already in use). Fix that and start again. |
| Console says *Voice: eleven_v4_turbo failed; switched to the backup* | Emcee now talks with Cartesia "Blake", from the next sentence. If the ElevenLabs characters ran out or the key was refused, the console says so a moment later (next row). Otherwise it was an outage or the network: after each line Emcee tries ElevenLabs again with a few words, and the console says *is working again* when it's back; it speaks again from the next line (only when every backup voice fails too in the middle of a line can ElevenLabs finish that line). The ElevenLabs error is in the agent log: `cd ~/Desktop/Voice_Agent/emcee && (set -a; . ./.env.local; set +a; lk agent logs)` shows `quota_exceeded`, or `detected_unusual_activity` when the free plan refuses requests from cloud servers. |
| Console says *Voice: the ElevenLabs characters for this month are used up* or *ElevenLabs rejected the key* | Emcee speaks with Cartesia "Blake" for the rest of the session and stops trying ElevenLabs. Characters: move to a paid ElevenLabs plan. Key: fix `ELEVEN_API_KEY` in `.env.local`, then run `python3 scripts/deploy_cloud.py --agent`. `python3 scripts/check_setup.py` checks both. Once it's fixed, Emcee's next session uses ElevenLabs again. |
| Emcee never replies | Check, in order: the mode isn't *Manual*; the ears aren't muted; the host level meter moves (wrong input device?). In the transcript panel, lines tagged `listening only` were heard but not addressed. Say the name clearly or press **Respond now**. |
| Emcee replies too often | Check the transcript panel's reason tags. If it's "named" lines (the host says "MC" a lot while talking *about* someone), remove `MC` / `M.C.` from `cohost.aliases` in `event.yaml`; "your MC" / "the emcee" are already double-checked. If it's follow-ups, lower `EMCEE_FOLLOWUP_WINDOW`. Manual mode is the hard stop. |
| Emcee remembers the rehearsal | Press **New show** in the console (hosted or laptop), or start the laptop version with `python3 run_show.py --fresh`. |
| Emcee answers itself | Fix the mix-minus: the laptop input must not contain Emcee's channel. Keep echo cancellation on. |
| No sound from Emcee | Click **enable audio playback** if it's shown. Check *Output device*, *Volume*, and that playback is on in the console (or `?audio=1` on the stage). |
| Orb doesn't react on the stage | Click once anywhere on the stage page; browsers only start audio analysis after a click. |
| Slow replies | Check the venue internet: everything goes through LiveKit Cloud and OpenAI. The console's latency pill shows host-stops → Emcee-speaks time, and the agent log breaks it down (stt / turn / llm / tts). A sudden jump of about 0.6 s usually means the LiveKit model credit ran out and Emcee switched to its OpenAI fallbacks. |

## Project layout

```
emcee/
  agent.py              LiveKit agent worker (entrypoint): python3 agent.py dev | start
  stage_server.py       serves /console + /stage, mints LiveKit tokens, re-dispatches Emcee
  run_show.py           show-day launcher (supervises both, keeps the Mac awake)
  api/                  the same token API as Vercel functions (hosted pages)
  vercel.json           Vercel config (pages from web/, security headers); .vercelignore = upload allowlist
  Dockerfile            the agent image LiveKit Cloud builds (constraints.txt = the tested versions)
  livekit.toml          which LiveKit Cloud agent `lk agent deploy` updates (no secrets; git-ignored, written by the first deploy)
  event.yaml            show notes: event, host, persona, voice, lineup, sponsors, facts
  cohost/               co-host brain
    emcee.py            the agent: turn gate, hold/merge, follow-up check, operator commands, memory
    addressing.py       name detection, echo guard, mode gate (pure logic, unit-tested)
    brevity.py          reply length guard (3 sentences / about 40 words; interjections don't count)
    classifier.py       "is the host still talking to Emcee?" yes/no
    persona.py          system prompt, show state, operator cues
    pipeline.py         STT / LLM / TTS / VAD / turn detector wiring with fallbacks
    store.py            crash-safe show memory + transcript log
  web/                  console + stage display (vanilla JS, vendored livekit-client 2.25)
  scripts/              simulate_host.py (rehearsal), check_setup.py (pre-flight), deploy_cloud.py
  tests/                tests: .venv/bin/python -m pytest (Python), npm ci && npm test (Vercel API, console)
```
