"""The copy of Emcee's memory kept in the LiveKit room's metadata."""

import json

from cohost.store import ROOM_MEMORY_KEY, pack_room_memory, unpack_room_memory


def state(n: int, text: str = "x" * 100) -> dict:
    history = [{"role": "user" if i % 2 else "assistant", "text": f"{i} {text}", "created_at": i} for i in range(n)]
    return {"saved_at": 1000.0, "mode": "addressed", "show": {"now_on_stage": "Starlight Movers"}, "history": history}


def test_round_trip_keeps_other_metadata():
    packed = pack_room_memory('{"theme": "gold"}', state(3))
    doc = json.loads(packed)
    assert doc["theme"] == "gold"
    restored = unpack_room_memory(packed)
    assert restored["mode"] == "addressed" and restored["show"]["now_on_stage"] == "Starlight Movers"
    assert [h["text"][:1] for h in restored["history"]] == ["0", "1", "2"]


def test_drops_oldest_lines_to_fit():
    packed = pack_room_memory("", state(200), max_bytes=6000)
    assert len(packed.encode()) <= 6000
    history = unpack_room_memory(packed)["history"]
    assert 0 < len(history) < 200
    assert history[-1]["text"].startswith("199 ")  # the newest lines survive


def test_never_overwrites_foreign_metadata():
    assert pack_room_memory("not json", state(1)) is None
    assert pack_room_memory("[1, 2]", state(1)) is None
    assert pack_room_memory("", {"saved_at": 1.0, "history": [], "show": {"x": "y" * 9000}}, max_bytes=100) is None


def test_bad_or_missing_memory_reads_as_empty():
    for meta in (None, "", "garbage", "[]", json.dumps({ROOM_MEMORY_KEY: "x"}),
                 json.dumps({ROOM_MEMORY_KEY: {"saved_at": "soon"}})):
        assert unpack_room_memory(meta) == {}
    odd = unpack_room_memory(json.dumps({ROOM_MEMORY_KEY: {"saved_at": 5, "show": [1], "history": ["a", {"role": "user", "text": "hi"}]}}))
    assert odd["show"] == {} and odd["history"] == [{"role": "user", "text": "hi"}] and odd["mode"] is None


# -- which copy is restored -----------------------------------------------------------------
from cohost.store import choose_memory  # noqa: E402


def _mem(at: float, lines: int = 1) -> dict:
    return {"saved_at": at, "mode": "addressed", "show": {}, "history": [{"role": "user", "text": str(i)} for i in range(lines)]}


def test_same_machine_prefers_the_complete_disk_copy():
    disk, room = _mem(1000.0, 80), _mem(1008.0, 60)  # the room copy lags and may be trimmed
    assert choose_memory(disk, room) == (disk, False)


def test_room_copy_wins_when_another_machine_kept_going():
    disk, room = _mem(1000.0), _mem(1600.0)
    assert choose_memory(disk, room) == (room, False)
    assert choose_memory({}, room) == (room, False)  # a fresh LiveKit Cloud replica


def test_fresh_start_ignores_both_copies():
    disk, room = _mem(1000.0), _mem(1020.0)
    assert choose_memory(disk, room, fresh_since=1500.0) == ({}, True)
    # saved after the fresh start (a crash mid-show): restored
    later = _mem(1700.0)
    assert choose_memory(later, {}, fresh_since=1500.0) == (later, False)
    assert choose_memory({}, later, fresh_since=1500.0) == (later, False)


def test_nothing_saved():
    assert choose_memory({}, {}) == ({}, False)
