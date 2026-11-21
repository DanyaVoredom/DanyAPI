from __future__ import annotations

import asyncio
import gc
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from danyapi import store as store_mod
from danyapi.sessions import SessionRegistry
from danyapi.store import JsonStore
from danyapi.tokens import StreamBudget, estimate_tokens, trim_to_tokens


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(store_mod.settings, "cache_dir", str(tmp_path))
    monkeypatch.setattr(store_mod.settings, "cache_enabled", True)
    return tmp_path


def _no_background_flush(monkeypatch) -> None:
    loop = asyncio.get_running_loop()
    settled = loop.create_future()
    settled.set_result(None)
    monkeypatch.setattr(loop, "run_in_executor", lambda executor, func, *args: settled)


class _Client:
    def __init__(self) -> None:
        self.count = 0

    async def create_session(self, **kwargs):
        self.count += 1
        return SimpleNamespace(id=f"srv-{self.count}", title="", last_message_id=None, accumulated_tokens=0)


async def test_a_write_landing_inside_a_commit_is_reflushed(cache_dir, monkeypatch):
    monkeypatch.setattr(store_mod, "_FLUSH_DEBOUNCE", 0.0)
    store = JsonStore("reflush", "default")
    _no_background_flush(monkeypatch)
    store.set("a", 1)
    real_commit = store._commit
    injected: list[bool] = []

    def commit(data, generation=None):
        real_commit(data, generation)
        if not injected:
            injected.append(True)
            store.set("late", 2)

    monkeypatch.setattr(store, "_commit", commit)
    store._flush_background()
    assert injected == [True]
    assert store._pending is False
    assert store._dirty is False
    assert store._idle.is_set() is True
    assert sorted(store.items()) == [("a", 1), ("late", 2)]
    assert store._path is not None
    assert json.loads(store._path.read_text(encoding="utf-8")) == {"a": 1, "late": 2}


async def test_a_second_store_keeps_the_pending_snapshot(cache_dir, monkeypatch):
    monkeypatch.setattr(store_mod, "_FLUSH_DEBOUNCE", 0.0)
    store = JsonStore("snapshots", "default")
    _no_background_flush(monkeypatch)
    store.set("old", 1)
    store._flush_background()
    assert store._path is not None
    assert json.loads(store._path.read_text(encoding="utf-8")) == {"old": 1}
    store.set("new", 2)
    assert store._pending is True
    sibling = JsonStore("snapshots", "default")
    assert sibling._data is store._data
    assert sibling.get("new") == 2
    assert store.get("new") == 2
    store._flush_background()
    assert json.loads(store._path.read_text(encoding="utf-8")) == {"old": 1, "new": 2}


def test_a_second_store_reloads_disk_without_a_live_sibling(cache_dir):
    store = JsonStore("reload-late", "default")
    store.set("k", "v")
    store.flush()
    del store
    gc.collect()
    path = cache_dir / "reload-late-default.json"
    path.write_text(json.dumps({"k": "external"}), encoding="utf-8")
    fresh = JsonStore("reload-late", "default")
    assert fresh.get("k") == "external"


async def test_close_all_keeps_sibling_registry_keys(cache_dir):
    store = JsonStore("deepseek-sessions", "byok-scope")
    stale = SessionRegistry(_Client(), store=store, key_prefix="0:")
    fresh = SessionRegistry(_Client(), store=store, key_prefix="0:")
    session, key = await fresh.obtain("user-alias")
    assert key == "user-alias"
    assert "0:user-alias" in store
    assert "0:srv-1" in store
    stale.close_all()
    assert "0:user-alias" in store
    assert "0:srv-1" in store
    assert fresh.get(key) is session
    store.flush()
    assert store._path is not None
    persisted = json.loads(store._path.read_text(encoding="utf-8"))
    assert persisted["0:user-alias"]["id"] == "srv-1"
    assert persisted["0:srv-1"]["id"] == "srv-1"


def test_split_lock_writers_use_distinct_temp_files(cache_dir, monkeypatch):
    store = JsonStore("split-temp", "default")
    path = store._path
    assert path is not None
    replaced: list[str] = []
    real_replace = os.replace

    def replace(src, dst):
        replaced.append(Path(src).name)
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    store.set("a", 1)
    stale_lock = store_mod._path_write_lock(path)
    store.remove()
    assert store_mod._path_write_lock(path) is not stale_lock
    fresh = JsonStore("split-temp", "default")
    fresh.set("b", 2)
    assert len(replaced) == 2
    assert replaced[0] != replaced[1]
    assert all(name.endswith(".tmp") for name in replaced)
    assert json.loads(path.read_text(encoding="utf-8")) == {"b": 2}


def test_a_lock_held_during_registry_cleanup_stays_effective(cache_dir):
    store = JsonStore("kept-lock", "default")
    store.set("k", "v")
    path = store._path
    assert path is not None
    lock = store_mod._path_write_lock(path)
    lock.acquire()
    try:
        store_mod._forget_path_registries(path, store)
        assert store_mod._path_write_lock(path) is lock
    finally:
        lock.release()


def test_stream_budget_text_matches_the_streamed_prefix():
    budget = StreamBudget(1, trim_to_tokens)
    emitted = budget.feed("abc ") + budget.feed("def") + budget.feed("g")
    assert emitted == "abc def"
    assert budget.done is True
    assert budget.text == emitted
    assert estimate_tokens(budget.text) <= 1


def test_stream_budget_keeps_the_streamed_text_when_trim_retracts():
    budget = StreamBudget(2, trim_to_tokens)
    pieces = ["alpha beta ", "gamma ", "delta epsilon"]
    emitted = "".join(budget.feed(piece) for piece in pieces)
    assert budget.done is True
    assert budget.text == emitted
    assert budget.text.startswith("alpha beta")
    assert estimate_tokens(budget.text) <= 2
