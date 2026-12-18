# Æthel Voice Recorder

A terminal voice recorder with built-in transcription and optional voice-energy analysis.
Brass instrument panel, verdigris LEDs, an engraved time counter, and an analogue-feel
VU meter — all in the terminal.

---

## What's included

| Component | What it does |
|---|---|
| **Recorder TUI** | Record to FLAC / WAV / OGG / MP3, live VU meter and waveform |
| **Transcriber** | Whisper-powered transcript → drafted reflection note |
| **Voice analysis** | Prosody + emotion arc: pitch, pace, energy, valence *(full install only)* |

---

## Requirements

- **Python 3.10+**
- **Linux or macOS** (Windows via WSL may work but is untested)
- **ffmpeg** — for MP3 encoding (`sudo apt install ffmpeg` / `brew install ffmpeg`)
- **PortAudio** — for audio capture (`sudo apt install libportaudio2 portaudio19-dev`)
- **Ollama** — for the drafting step in `aethel-transcribe` ([ollama.com](https://ollama.com))
  - Pull a model: `ollama pull qwen2.5:7b` (or any model you already have)
  - The `--no-draft` flag skips this step entirely if you just want the transcript

---

## Install

Clone the repo and run the installer:

```bash
git clone https://github.com/michaelwolfsdensigma/aethel-voice-recorder.git
cd aethel-voice-recorder
chmod +x install.sh
./install.sh
```

### Lite install (recorder + transcription, no analysis)

For machines without a dedicated GPU, or if you just want to record and transcribe:

```bash
./install.sh --lite
```

Lite mode has no torch dependency — much faster to install and lower on RAM.

### CPU-only full install

Full install but force CPU PyTorch (slower analysis, no NVIDIA GPU required):

```bash
./install.sh --cpu
```

---

## Recording

```bash
./aethel-recorder
```

| Key | Action |
|-----|--------|
| `Space` | Start recording / Pause–Resume |
| `S` | Stop and save |
| `X` | Discard current take |
| `D` | Cycle input device |
| `F` | Cycle format (FLAC / WAV / OGG / MP3) |
| `M` | Toggle mono / stereo |
| `O` | Open recordings folder |
| `Q` | Quit |

Recordings save to `~/Recordings/voice_YYYYMMDD_HHMMSS.<ext>`.

After each save, the full install automatically reads the prosody and shows a
one-line energy verdict in a notification ("Animated — high pace, bright valence").

---

## Transcription

```bash
./aethel-transcribe <recording.flac>
```

This runs three stages locally — nothing leaves your machine:

1. **Transcribe** — Whisper (small model by default) produces a timestamped transcript
2. **Read energy** — prosody analysis maps voice arc to words *(full install only)*
3. **Draft** — a local Ollama model writes a short reflection note in your voice

Output: `<recording>.reflection.md` beside the recording.

### Options

```
--whisper small|medium|large-v3   Whisper model size (default: small)
--model qwen2.5:7b                Ollama model to use for drafting
--speaker "Your Name"             Attribution in the output file
--context "After the club meetup" Background context for the drafter
--no-draft                        Transcript + energy only, skip the LLM step
```

### Example

```bash
./aethel-transcribe ~/Recordings/voice_20260612_143022.flac \
    --speaker "Sam" \
    --context "After the team retro" \
    --model qwen2.5:7b
```

---

## Phone voice notes for the steward

A one-tap Android widget records a voice note. The phone keeps it until your laptop
is awake, then the laptop transcribes it and drops it into the Æthel steward's inbox.

```
phone widget ──► Recordings/Aethel Inbox ──(Syncthing)──► ~/Sync/Aethel Inbox
                                                              │  aethel-inbox --watch
                                                              ▼
                                         ~/Aethel/steward/inbox/aethel_…/note.json
```

### 1. Install the app on the phone (Android 8+)

1. On GitHub, open **Actions → Android voice-note app**, choose the latest green run and
   download the **aethel-note-apk** artifact (a zip containing `aethel-note.apk`).
2. Copy `aethel-note.apk` to the phone, open it and allow installing from that source.
3. Open **Æthel Note** once and allow the microphone and notifications.
4. Long-press the Home Screen → **Widgets** → **Æthel voice note**, and drag it out.

Tap the widget to start recording (it turns red and shows a timer); tap again to
save. The notification also has **Save** and **Discard**. Tapping the app icon
does the same as the widget. Notes are saved as
`Recordings/Aethel Inbox/aethel_YYYYMMDD_HHMMSS.m4a` (Android 12 and later) or
`Music/Aethel Inbox/…` (Android 8–11).

### 2. Sync the folder to the laptop

Recommended: [Syncthing](https://syncthing.net) on the laptop and Syncthing-Fork on
the phone. Share the phone's `Aethel Inbox` folder to the laptop at
`~/Sync/Aethel Inbox`. It syncs directly whenever both are awake and on a network.
Any other folder-sync app that mirrors the folder to the laptop (for example FolderSync
to Google Drive or Dropbox, with the desktop client) works too: point `--phone-inbox` at
the synced copy.

### 3. Hand notes to the steward

```bash
./aethel-inbox                      # process everything new once
./aethel-inbox --watch              # keep watching
./aethel-inbox --install-service    # run --watch as a systemd user service
```

| Option | Default |
|---|---|
| `--phone-inbox DIR` / `$AETHEL_PHONE_INBOX` | `~/Sync/Aethel Inbox` |
| `--steward-inbox DIR` / `$AETHEL_STEWARD_INBOX` | `~/Aethel/steward/inbox` |
| `--no-draft` | transcript only, skip the Ollama draft |
| `--no-transcribe` | deliver the audio only |
| `--archive` | move handled notes into `processed/` in the phone inbox |

Each note arrives as its own folder, renamed into place in one step so the steward
never sees half a note:

```
~/Aethel/steward/inbox/aethel_20261218_041300/
    note.json                                manifest (status "new", transcript, times)
    aethel_20261218_041300.m4a               original from the phone
    aethel_20261218_041300.flac              converted audio
    aethel_20261218_041300.reflection.md     transcript, energy read, drafted note
```

If transcription fails the note is still delivered, with `"transcript": null` and the
error in `note.json`. Handled notes are recorded in `~/.local/state/aethel/inbox-ledger.json`,
so each one is delivered once.

---

## Install modes at a glance

| Feature | Lite | Full |
|---|---|---|
| Recorder TUI | ✓ | ✓ |
| Whisper transcription | ✓ | ✓ |
| Drafted reflection note | ✓ (needs Ollama) | ✓ (needs Ollama) |
| Prosody / pitch / pace | — | ✓ |
| Emotion arc (arousal/valence) | — | ✓ |
| Energy verdict in TUI | — | ✓ |
| Approx. extra disk (torch + models) | — | ~3–5 GB |
| GPU required | No | No (CPU works, slower) |

---

## Folder layout

```
aethel-voice-recorder/
├── app.py                      TUI
├── recorder.py                 Audio engine
├── digits.py                   Seven-segment clock
├── aethel.tcss                 Æthel palette stylesheet
├── reflect.py                  Transcription + draft tool
├── paralinguistics/
│   └── prosody_probe.py        Prosody + emotion analysis
├── aethel-recorder             Launcher → TUI
├── aethel-transcribe           Launcher → transcriber
├── inbox.py                    Phone voice notes → steward inbox
├── aethel-inbox                Launcher → inbox watcher
├── android/                    Æthel Note: one-tap voice-note widget (Android)
├── install.sh                  Installer (--lite / --cpu flags)
├── requirements-lite.txt
└── requirements-full.txt
```

---

## Licence

AGPL-3.0
