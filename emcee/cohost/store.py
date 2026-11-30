"""Crash-safe show memory: if the agent restarts mid-show, Emcee comes back knowing what happened.

Files live in ``<state_dir>/<room>/``:
  * ``state.json``        mode, show state and the recent conversation (rewritten atomically)
  * ``transcript.jsonl``  append-only log of every host line (with Emcee's decision) and every
                          Emcee line, for post-show review

The same state is also kept in the LiveKit room's metadata (``pack_room_memory``), so an Emcee
that restarts on a *different* machine (a LiveKit Cloud replica, or the laptop taking over from
the cloud) still knows the show so far. Whichever copy is newer wins.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger("emcee.store")

_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")
ROOM_MEMORY_KEY = "emcee_memory"
ROOM_MEMORY_MAX_BYTES = 32_000  # room metadata is sent to every participant: keep it small


class ShowStore:
    def __init__(self, state_dir: Path, room: str, max_history: int = 80) -> None:
        self.dir = state_dir / (_SAFE.sub("_", room) or "room")
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:  # e.g. a read-only container: the room copy (EMCEE_ROOM_MEMORY) still works
            logger.warning("show memory on disk unavailable (%s): %s", self.dir, e)
        self.state_path = self.dir / "state.json"
        self.transcript_path = self.dir / "transcript.jsonl"
        self.max_history = max_history

    # -- state ---------------------------------------------------------------------------
    def load(self) -> dict[str, Any]:
        try:
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except FileNotFoundError:
            return {}
        except Exception as e:  # noqa: BLE001
            logger.warning("could not read %s (%s); starting fresh", self.state_path, e)
            return {}

    def snapshot(self, *, mode: str, show: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
        return {"saved_at": time.time(), "mode": mode, "show": show, "history": history[-self.max_history :]}

    def save(self, *, mode: str, show: dict[str, Any], history: list[dict[str, Any]]) -> dict[str, Any]:
        """Write state.json; returns what was saved (the room copy reuses it)."""
        payload = self.snapshot(mode=mode, show=show, history=history)
        tmp = self.state_path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, self.state_path)
        except Exception as e:  # noqa: BLE001 - persistence must never break the show
            logger.warning("could not save show state: %s", e)
        return payload

    def archive(self) -> Path | None:
        """Move state.json aside (kept for reference) so the next show starts fresh."""
        if not self.state_path.exists():
            return None
        dest = self.dir / f"state-{time.strftime('%Y%m%d-%H%M%S')}.json"
        try:
            os.replace(self.state_path, dest)
            return dest
        except OSError as e:
            logger.warning("could not archive %s: %s", self.state_path, e)
            return None

    # -- transcript ------------------------------------------------------------------------
    def log(self, kind: str, **fields: Any) -> None:
        entry = {"ts": time.time(), "kind": kind, **fields}
        try:
            with self.transcript_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception as e:  # noqa: BLE001
            logger.warning("could not append transcript: %s", e)


# -- the copy in the LiveKit room ----------------------------------------------------------
def pack_room_memory(existing: str, state: dict[str, Any], max_bytes: int = ROOM_MEMORY_MAX_BYTES) -> str | None:
    """Room metadata with ``state`` stored under ROOM_MEMORY_KEY, other keys kept. The oldest
    history is dropped until it fits. None if the metadata belongs to something else (not a
    JSON object): it is never overwritten."""
    try:
        doc = json.loads(existing) if existing and existing.strip() else {}
    except json.JSONDecodeError:
        return None
    if not isinstance(doc, dict):
        return None
    history = list(state.get("history") or [])
    while True:
        doc[ROOM_MEMORY_KEY] = {**state, "history": history}
        text = json.dumps(doc, ensure_ascii=False, separators=(",", ":"))
        if len(text.encode("utf-8")) <= max_bytes:
            return text
        if not history:
            return None
        history = history[max(1, len(history) // 8) :]


def unpack_room_memory(metadata: str | None) -> dict[str, Any]:
    """The state saved by pack_room_memory (shape-checked), or {}."""
    try:
        doc = json.loads(metadata) if metadata and metadata.strip() else {}
    except json.JSONDecodeError:
        return {}
    state = doc.get(ROOM_MEMORY_KEY) if isinstance(doc, dict) else None
    if not isinstance(state, dict):
        return {}
    saved_at = state.get("saved_at")
    if not isinstance(saved_at, (int, float)) or isinstance(saved_at, bool):
        return {}
    return {
        "saved_at": float(saved_at),
        "mode": state.get("mode") if isinstance(state.get("mode"), str) else None,
        "show": state.get("show") if isinstance(state.get("show"), dict) else {},
        "history": [h for h in state.get("history") or [] if isinstance(h, dict)]
        if isinstance(state.get("history"), list)
        else [],
    }


def saved_at(state: dict[str, Any]) -> float:
    """When a saved state was written (-1 for none, 0 if unreadable)."""
    if not state:
        return -1.0
    try:
        return float(state.get("saved_at") or 0)
    except (TypeError, ValueError):
        return 0.0


def choose_memory(
    disk: dict[str, Any], room: dict[str, Any], *, fresh_since: float = 0.0, room_newer_margin_s: float = 13.0
) -> tuple[dict[str, Any], bool]:
    """Which saved state to restore, and whether the disk copy is from before a fresh start.

    * Anything saved before ``fresh_since`` (run_show.py --fresh) is ignored.
    * The disk copy is complete; the room copy lags it and may be trimmed. On the same machine
      the disk copy wins; the room copy wins only when it is clearly newer, i.e. another machine
      (a LiveKit Cloud replica, or the laptop after the cloud) kept the show going.
    """
    stale_disk = bool(disk) and saved_at(disk) < fresh_since
    if stale_disk:
        disk = {}
    if room and saved_at(room) < fresh_since:
        room = {}
    if room and saved_at(room) > saved_at(disk) + room_newer_margin_s:
        return room, stale_disk
    return (disk or room), stale_disk
