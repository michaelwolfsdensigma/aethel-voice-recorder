#!/usr/bin/env python3
"""
THE STEWARD'S POST
==================

Picks up voice notes recorded on the phone (the Æthel Note widget) and hands
them to the Æthel steward.

The phone saves each note as  aethel_YYYYMMDD_HHMMSS.m4a  in its
"Recordings/Aethel Inbox" folder. A folder-sync app (Syncthing recommended)
mirrors that folder onto this machine whenever both are awake. This tool
watches the synced copy and, for every new note:

  1. converts it to FLAC (ffmpeg)
  2. runs it through reflect.py: Whisper transcript, energy read, drafted note
  3. delivers a folder per note into the steward inbox:

       <steward-inbox>/aethel_20261218_041300/
           note.json                       manifest the steward reads
           aethel_20261218_041300.m4a      original audio from the phone
           aethel_20261218_041300.flac     converted audio
           aethel_20261218_041300.reflection.md

     The folder is assembled under a hidden name and renamed into place in one
     step, so the steward never sees half a note. note.json has
     "status": "new"; the steward may change it or move the folder when done.

A note that cannot be transcribed is still delivered, with "transcript": null
and the error, so nothing said into the phone is lost.

  aethel-inbox                 process everything new, then exit
  aethel-inbox --watch         keep watching (e.g. as a systemd user service)
  aethel-inbox --install-service   write a systemd user unit for --watch

Folders come from flags, else the environment, else the defaults:
  --phone-inbox    $AETHEL_PHONE_INBOX    ~/Sync/Aethel Inbox
  --steward-inbox  $AETHEL_STEWARD_INBOX  ~/Aethel/steward/inbox

Licence: AGPL-3.0.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REFLECT = os.environ.get("AETHEL_REFLECT", os.path.join(HERE, "reflect.py"))
AUDIO_EXT = {".m4a", ".mp4", ".aac", ".ogg", ".opus", ".flac", ".wav", ".mp3", ".3gp", ".amr", ".webm"}
NAME_RX = re.compile(r"(\d{8})_(\d{6})")
STATE_DIR = os.path.join(os.environ.get("XDG_STATE_HOME", os.path.expanduser("~/.local/state")), "aethel")
LEDGER = os.path.join(STATE_DIR, "inbox-ledger.json")


def log(msg: str) -> None:
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


# --------------------------------------------------------------------- ledger
def load_ledger() -> dict:
    try:
        with open(LEDGER) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_ledger(ledger: dict) -> None:
    os.makedirs(STATE_DIR, exist_ok=True)
    tmp = LEDGER + ".tmp"
    with open(tmp, "w") as f:
        json.dump(ledger, f, indent=1, sort_keys=True)
    os.replace(tmp, LEDGER)


def ledger_key(path: str) -> str:
    return f"{os.path.basename(path)}:{os.path.getsize(path)}"


# --------------------------------------------------------------------- scan
def ready_notes(phone_inbox: str, ledger: dict, settle_s: float) -> list[str]:
    """New audio files that have stopped changing (sync finished)."""
    out = []
    now = time.time()
    for name in sorted(os.listdir(phone_inbox)):
        if name.startswith(".") or name.startswith("~") or name.endswith(".tmp"):
            continue  # Syncthing / sync-app partials
        path = os.path.join(phone_inbox, name)
        if not os.path.isfile(path) or os.path.splitext(name)[1].lower() not in AUDIO_EXT:
            continue
        try:
            st = os.stat(path)
        except FileNotFoundError:
            continue
        if st.st_size == 0 or now - st.st_mtime < settle_s:
            continue
        if ledger_key(path) in ledger:
            continue
        out.append(path)
    return out


def recorded_at(name: str) -> str | None:
    m = NAME_RX.search(name)
    if not m:
        return None
    try:
        return datetime.datetime.strptime("".join(m.groups()), "%Y%m%d%H%M%S").isoformat()
    except ValueError:
        return None


def duration_s(path: str) -> float | None:
    if not shutil.which("ffprobe"):
        return None
    try:
        r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "csv=p=0", path], capture_output=True, text=True, timeout=60)
        return round(float(r.stdout.strip()), 1)
    except (ValueError, subprocess.SubprocessError):
        return None


def transcript_from(reflection_md: str) -> str | None:
    try:
        text = open(reflection_md).read()
    except FileNotFoundError:
        return None
    if "## Transcript" not in text:
        return None
    return text.split("## Transcript", 1)[1].strip() or None


# ------------------------------------------------------------------ process
def process(src: str, steward_inbox: str, args) -> str:
    stem = os.path.splitext(os.path.basename(src))[0]
    final = os.path.join(steward_inbox, stem)
    n = 2
    while os.path.exists(final):
        final = os.path.join(steward_inbox, f"{stem}-{n}")
        n += 1
    work = tempfile.mkdtemp(prefix=f".incoming-{stem}-", dir=steward_inbox)
    try:
        return _assemble(src, stem, work, final, args)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise


def _assemble(src: str, stem: str, work: str, final: str, args) -> str:
    audio = os.path.join(work, os.path.basename(src))
    shutil.copy2(src, audio)
    manifest = {
        "kind": "aethel.voice_note",
        "id": os.path.basename(final),
        "source": "phone",
        "status": "new",
        "recorded_at": recorded_at(stem),
        "received_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "duration_s": duration_s(audio),
        "audio": os.path.basename(audio),
        "audio_flac": None,
        "reflection": None,
        "transcript": None,
        "error": None,
    }

    to_read = audio
    if shutil.which("ffmpeg") and not audio.lower().endswith(".flac"):
        flac = os.path.join(work, stem + ".flac")
        r = subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", audio,
                            "-ac", "1", flac], capture_output=True, text=True)
        if r.returncode == 0:
            manifest["audio_flac"] = os.path.basename(flac)
            to_read = flac
        else:
            log(f"    ffmpeg failed, using original audio: {r.stderr.strip()[:200]}")

    if not args.no_transcribe:
        cmd = [args.python, REFLECT, to_read, "--whisper", args.whisper,
               "--context", args.context]
        if args.model:
            cmd += ["--model", args.model]
        if args.speaker:
            cmd += ["--speaker", args.speaker]
        if args.no_draft:
            cmd.append("--no-draft")
        log(f"    transcribing ({'transcript only' if args.no_draft else 'with draft'})…")
        r = subprocess.run(cmd, capture_output=True, text=True)
        md = os.path.splitext(to_read)[0] + ".reflection.md"
        if os.path.isfile(md):
            manifest["reflection"] = os.path.basename(md)
            manifest["transcript"] = transcript_from(md)
        if r.returncode != 0 or not manifest["reflection"]:
            tail = (r.stderr or r.stdout).strip().splitlines()[-3:]
            manifest["error"] = "transcription failed: " + " | ".join(tail)
            log(f"    {manifest['error']}")

    with open(os.path.join(work, "note.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.chmod(work, 0o755)
    os.rename(work, final)

    if args.archive:
        done = os.path.join(os.path.dirname(src), "processed")
        os.makedirs(done, exist_ok=True)
        shutil.move(src, os.path.join(done, os.path.basename(src)))
    return final


def run_once(args) -> int:
    phone, steward = args.phone_inbox, args.steward_inbox
    if not os.path.isdir(phone):
        log(f"phone inbox not there yet: {phone}")
        return 0
    os.makedirs(steward, exist_ok=True)
    ledger = load_ledger()
    notes = ready_notes(phone, ledger, args.settle)
    for src in notes:
        log(f"new voice note: {os.path.basename(src)}")
        key = ledger_key(src)
        try:
            dest = process(src, steward, args)
        except Exception as e:  # keep watching; try this one again next pass
            log(f"    failed, will retry: {e.__class__.__name__}: {e}")
            continue
        ledger[key] = {"delivered_to": dest,
                       "at": datetime.datetime.now().isoformat(timespec="seconds")}
        save_ledger(ledger)
        log(f"    delivered to steward: {dest}")
    return len(notes)


# ------------------------------------------------------------------ service
UNIT = """[Unit]
Description=Aethel steward's post: phone voice notes to the steward inbox

[Service]
Type=simple
ExecStart={exec_start}
Restart=on-failure
RestartSec=30

[Install]
WantedBy=default.target
"""


def install_service(args) -> None:
    launcher = os.path.join(HERE, "aethel-inbox")
    parts = [launcher, "--watch", "--phone-inbox", args.phone_inbox,
             "--steward-inbox", args.steward_inbox, "--interval", str(args.interval)]
    if args.no_draft:
        parts.append("--no-draft")
    if args.speaker:
        parts += ["--speaker", args.speaker]
    exec_start = " ".join('"' + p.replace('"', '\\"') + '"' if re.search(r'\s', p) else p for p in parts)
    unit_dir = os.path.expanduser("~/.config/systemd/user")
    os.makedirs(unit_dir, exist_ok=True)
    path = os.path.join(unit_dir, "aethel-inbox.service")
    with open(path, "w") as f:
        f.write(UNIT.format(exec_start=exec_start))
    print(f"wrote {path}\nstart it with:\n  systemctl --user daemon-reload\n"
          f"  systemctl --user enable --now aethel-inbox\n"
          f"follow it with:\n  journalctl --user -u aethel-inbox -f")


def main() -> None:
    ap = argparse.ArgumentParser(description="Phone voice notes → Æthel steward inbox")
    ap.add_argument("--phone-inbox", default=os.environ.get(
        "AETHEL_PHONE_INBOX", os.path.expanduser("~/Sync/Aethel Inbox")),
        help="the synced copy of the phone's 'Recordings/Aethel Inbox' folder")
    ap.add_argument("--steward-inbox", default=os.environ.get(
        "AETHEL_STEWARD_INBOX", os.path.expanduser("~/Aethel/steward/inbox")),
        help="where delivered notes go, one folder each")
    ap.add_argument("--watch", action="store_true", help="keep watching instead of exiting")
    ap.add_argument("--interval", type=float, default=30, help="seconds between scans with --watch")
    ap.add_argument("--settle", type=float, default=10,
                    help="a file must be unchanged this many seconds before it's taken")
    ap.add_argument("--archive", action="store_true",
                    help="move handled notes into a processed/ subfolder of the phone inbox")
    ap.add_argument("--no-transcribe", action="store_true", help="deliver audio only")
    ap.add_argument("--no-draft", action="store_true", help="transcript only, skip the Ollama draft")
    ap.add_argument("--whisper", default="small", help="faster-whisper model size")
    ap.add_argument("--model", default="", help="Ollama model for the draft")
    ap.add_argument("--speaker", default="", help="who is speaking, for the draft")
    ap.add_argument("--context", default="Voice note recorded on the phone for the Aethel steward",
                    help="context line passed to the drafter")
    ap.add_argument("--python", default=sys.executable, help=argparse.SUPPRESS)
    ap.add_argument("--install-service", action="store_true",
                    help="write a systemd user unit that runs --watch, then exit")
    args = ap.parse_args()
    args.phone_inbox = os.path.abspath(os.path.expanduser(args.phone_inbox))
    args.steward_inbox = os.path.abspath(os.path.expanduser(args.steward_inbox))

    if args.install_service:
        install_service(args)
        return

    if not args.watch:
        n = run_once(args)
        log(f"{n} new note(s) handled" if n else "nothing new")
        return

    log(f"watching {args.phone_inbox} → {args.steward_inbox} every {args.interval:.0f}s")
    while True:
        try:
            run_once(args)
        except Exception as e:
            log(f"scan failed: {e.__class__.__name__}: {e}")
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
