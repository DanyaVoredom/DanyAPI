import contextlib
import logging
import os
import queue
import stat
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

import danyapi.logging as dlog
from danyapi import store as store_mod
from danyapi.config import MAX_MCP_SERVERS, Settings
from danyapi.pow import _run_solver
from danyapi.sessions import _as_float
from danyapi.sseutil import StreamStopFilter
from danyapi.store import JsonStore


@pytest.fixture
def settings_for():
    def _make(env):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(os, "environ", env, raising=False)
            return Settings()

    return _make


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(store_mod.settings, "cache_dir", str(tmp_path))
    return tmp_path


def test_disabled_providers_ignores_unknown_names(settings_for, caplog):
    with caplog.at_level(logging.WARNING, logger="danyapi.config"):
        s = settings_for({"DANYAPI_DISABLED_PROVIDERS": "deepseek, nope"})
    assert s.disabled_providers == frozenset({"deepseek"})
    assert not s.provider_enabled("deepseek")
    assert s.provider_enabled("qwen")
    assert any("unknown provider" in record.getMessage() for record in caplog.records)


def test_mcp_servers_parsing_skips_bad_entries(settings_for, caplog):
    with caplog.at_level(logging.WARNING, logger="danyapi.config"):
        s = settings_for({"MCP_SERVERS": "no-separator,=cmd, bad = ,good=python -m srv"})
    assert s.mcp_servers == [("good", "python -m srv")]
    messages = [record.getMessage() for record in caplog.records]
    assert any("no name=command form" in message for message in messages)
    assert sum("is empty" in message for message in messages) == 2


def test_mcp_servers_caps_the_list(settings_for, caplog):
    raw = ",".join(f"s{i}=cmd{i}" for i in range(MAX_MCP_SERVERS + 4))
    with caplog.at_level(logging.WARNING, logger="danyapi.config"):
        s = settings_for({"MCP_SERVERS": raw})
    assert s.mcp_servers == [(f"s{i}", f"cmd{i}") for i in range(MAX_MCP_SERVERS)]
    assert any("more than" in record.getMessage() for record in caplog.records)


def test_as_float_bool_and_non_finite_strings():
    assert _as_float(True) == 0.0
    assert _as_float(2.5) == 2.5
    assert _as_float(" 2.5 ") == 2.5
    assert _as_float("nan") == 0.0
    assert _as_float("inf") == 0.0
    assert _as_float("junk") == 0.0
    assert _as_float(None) == 0.0


def test_stream_stop_filter_exposes_its_markers():
    markers = ["stop", "END"]
    assert StreamStopFilter(markers).markers == markers


class _RecordingChildren:
    def __init__(self):
        self.events = []

    def add(self, proc):
        self.events.append("add")

    def discard(self, proc):
        self.events.append("discard")


def test_run_solver_registers_and_releases_its_child():
    proc = MagicMock()
    proc.communicate.return_value = ('{"answer":4}', "")
    proc.returncode = 0
    children = _RecordingChildren()
    with patch("danyapi.pow.subprocess.Popen", MagicMock(return_value=proc)):
        assert _run_solver(Path("x"), "c", "s", 1, 10, children=children) == 4
    assert children.events == ["add", "discard"]


class _StuckListener:
    def stop(self):
        raise queue.Full


class _StuckListenerWithQueue(_StuckListener):
    def __init__(self):
        self.queue = queue.Queue()


def test_stop_listener_returns_false_without_a_queue():
    assert dlog._stop_listener(_StuckListener(), attempts=2) is False


def test_stop_listener_returns_false_when_the_queue_stays_stuck():
    assert dlog._stop_listener(_StuckListenerWithQueue(), attempts=2) is False


class _FlakyListener(_StuckListenerWithQueue):
    def __init__(self, failures):
        super().__init__()
        self.calls = 0
        self.failures = failures

    def stop(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise queue.Full


def test_stop_listener_succeeds_after_the_retries():
    listener = _FlakyListener(2)
    assert dlog._stop_listener(listener, attempts=2) is True
    assert listener.calls == 3


def test_drop_file_handler_warns_when_the_listener_is_stuck(monkeypatch, caplog):
    root = logging.getLogger()
    handler = logging.StreamHandler()
    handler.name = dlog.FILE_HANDLER_NAME
    handler.queue = queue.Queue()
    root.addHandler(handler)
    monkeypatch.setattr(dlog, "_stop_listener", lambda listener, attempts=dlog._STOP_ATTEMPTS: False)
    monkeypatch.setitem(dlog._file_handler_state, "listener", object())
    try:
        with caplog.at_level(logging.WARNING, logger="danyapi.logging"):
            dlog._drop_file_handler(root)
    finally:
        if handler in root.handlers:
            root.removeHandler(handler)
    assert any("did not stop" in record.getMessage() for record in caplog.records)


def test_shutdown_warns_when_the_listener_is_stuck(monkeypatch, caplog):
    fake = object()
    real_stop = dlog._stop_listener

    def stop(listener, attempts=dlog._STOP_ATTEMPTS):
        return False if listener is fake else real_stop(listener, attempts)

    dlog._queue_listeners.append(fake)
    monkeypatch.setattr(dlog, "_stop_listener", stop)
    try:
        with caplog.at_level(logging.WARNING, logger="danyapi.logging"):
            dlog.shutdown()
    finally:
        dlog._queue_listeners.clear()
    assert any("did not stop" in record.getMessage() for record in caplog.records)


def test_root_rejection_reports_uninspectable_root(tmp_path, monkeypatch):
    def boom(path):
        raise OSError("denied")

    monkeypatch.setattr(store_mod.os, "lstat", boom)
    assert store_mod._root_rejection(tmp_path) == "cannot be inspected (denied)"


def test_root_rejection_flags_a_foreign_uid(tmp_path, monkeypatch):
    uid = store_mod.os.lstat(tmp_path).st_uid
    monkeypatch.setattr(store_mod.os, "getuid", lambda: uid + 1, raising=False)
    assert store_mod._root_rejection(tmp_path) == f"it belongs to uid {uid}"


def test_user_root_tag_prefers_the_uid(monkeypatch):
    monkeypatch.setattr(store_mod.os, "getuid", lambda: 4321, raising=False)
    assert store_mod._user_root_tag() == f"{store_mod.DEFAULT_CACHE_SUBDIR}-4321"


def test_user_root_tag_falls_back_when_the_user_is_unknown(monkeypatch):
    monkeypatch.delattr(store_mod.os, "getuid", raising=False)
    monkeypatch.setattr(store_mod.getpass, "getuser", MagicMock(side_effect=KeyError("no user")))
    assert store_mod._user_root_tag() == f"{store_mod.DEFAULT_CACHE_SUBDIR}-default"


def test_cache_root_reports_an_unsecurable_fallback(monkeypatch, tmp_path, caplog):
    symlink_stat = os.stat_result((stat.S_IFLNK | 0o777, 0, 0, 0, 0, 0, 0, 0, 0, 0))
    monkeypatch.setattr(store_mod.settings, "cache_dir", str(tmp_path / "cachedir"))
    monkeypatch.setattr(store_mod.os, "lstat", lambda path: symlink_stat)
    monkeypatch.setattr(store_mod.os, "chmod", MagicMock(side_effect=OSError("denied")))
    with caplog.at_level(logging.WARNING, logger="danyapi.store"):
        root = store_mod.cache_root()
    assert root.is_dir()
    messages = [record.getMessage() for record in caplog.records]
    assert any("cannot secure the fallback cache dir" in message for message in messages)
    assert any("cannot create cache dir" in message for message in messages)


def test_commit_returns_when_removed_inside_the_write_lock(cache_dir, monkeypatch):
    store = JsonStore("cov-race", "default")
    assert store._path is not None

    @contextlib.contextmanager
    def lock_and_remove(path):
        store._removed = True
        yield

    monkeypatch.setattr(store_mod, "_path_write_lock", lock_and_remove)
    store._commit({"x": 1})
    assert store._removed
    assert not store._path.exists()
