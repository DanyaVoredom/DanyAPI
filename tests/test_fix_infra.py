from __future__ import annotations

import importlib.util
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from danyapi import logging as dlog
from danyapi.config import settings
from danyapi.sseutil import MessageReconstructor, SSEEvent

REPO = Path(__file__).resolve().parents[1]


def _ready(fragments):
    return SSEEvent(None, {"o": "SET", "p": "response", "v": {"response": {"message_id": "m1", "status": "WIP", "fragments": fragments}}})


def _append_fragment(fragment):
    return SSEEvent(None, {"o": "APPEND", "p": "response/fragments", "v": [fragment]})


def _append_content(index, text):
    return SSEEvent(None, {"o": "APPEND", "p": f"response/fragments/{index}/content", "v": text})


def test_a_fragment_list_append_then_a_tail_append_emits_only_new_reasoning():
    rec = MessageReconstructor()
    rec.handle(_ready([{"type": "THINK", "content": ""}]))
    assert rec.take_diffs() == ("", "")
    rec.handle(_append_fragment({"type": "THINK", "content": "think "}))
    assert rec.take_diffs() == ("", "think ")
    rec.handle(_append_content(1, "more"))
    assert rec.take_diffs() == ("", "more")
    assert rec.reasoning == "think more"
    assert rec.take_diffs() == ("", "")


def test_a_fragment_list_append_then_a_tail_append_emits_only_new_content():
    rec = MessageReconstructor()
    rec.handle(_ready([{"type": "THINK", "content": "why"}]))
    assert rec.take_diffs() == ("", "why")
    rec.handle(_append_fragment({"type": "RESPONSE", "content": "answer"}))
    assert rec.take_diffs() == ("answer", "")
    rec.handle(_append_content(1, "!"))
    assert rec.take_diffs() == ("!", "")
    rec.handle(_append_content(1, "?"))
    assert rec.take_diffs() == ("?", "")
    assert rec.content == "answer!?"
    assert rec.take_diffs() == ("", "")


def test_two_fragments_in_one_append_then_tail_appends_narrow_to_new_text():
    rec = MessageReconstructor()
    rec.handle(_ready([{"type": "THINK", "content": ""}]))
    rec.take_diffs()
    rec.handle(
        SSEEvent(None, {"o": "APPEND", "p": "response/fragments", "v": [{"type": "RESPONSE", "content": "part1"}, {"type": "RESPONSE", "content": "part2"}]})
    )
    assert rec.take_diffs() == ("part1part2", "")
    rec.handle(_append_content(2, "!"))
    assert rec.take_diffs() == ("!", "")
    assert rec.content == "part1part2!"
    assert rec.take_diffs() == ("", "")


def test_extend_with_then_a_tail_append_emits_only_the_new_text():
    rec = MessageReconstructor()
    rec.handle(_ready([{"type": "RESPONSE", "content": ""}]))
    rec.handle(_append_content(0, "Hello"))
    assert rec.take_diffs() == ("Hello", "")
    cont = MessageReconstructor()
    cont.handle(_ready([{"type": "RESPONSE", "content": ""}]))
    cont.handle(_append_content(0, " world"))
    assert cont.take_diffs() == (" world", "")
    rec.extend_with(cont)
    assert rec.take_diffs() == (" world", "")
    rec.handle(_append_content(1, "!"))
    assert rec.take_diffs() == ("!", "")
    assert rec.content == "Hello world!"
    assert rec.take_diffs() == ("", "")


def test_a_content_read_between_a_list_append_and_a_tail_append_does_not_repeat_text():
    rec = MessageReconstructor()
    rec.handle(_ready([{"type": "RESPONSE", "content": ""}]))
    rec.handle(_append_content(0, "Hello"))
    assert rec.take_diffs() == ("Hello", "")
    rec.handle(_append_fragment({"type": "RESPONSE", "content": " world"}))
    assert rec.content == "Hello world"
    rec.handle(_append_content(1, "!"))
    assert rec.take_diffs() == (" world!", "")
    rec.handle(_append_content(1, "?"))
    assert rec.take_diffs() == ("?", "")
    assert rec.content == "Hello world!?"


def test_a_fragment_list_append_advances_the_reported_tail():
    rec = MessageReconstructor()
    rec.handle(_ready([{"type": "RESPONSE", "content": ""}]))
    rec.take_diffs()
    rec.handle(_append_fragment({"type": "RESPONSE", "content": "tail"}))
    assert rec.take_diffs() == ("tail", "")
    assert rec._reported_c == len(rec._content_parts)
    rec.handle(_append_content(1, "!"))
    assert rec.take_diffs() == ("!", "")


@pytest.fixture
def logging_state():
    root = logging.getLogger()
    handlers_before = list(root.handlers)
    level_before = root.level
    listeners_before = list(dlog._queue_listeners)
    saved = {key: getattr(settings, key) for key in ("log_level", "log_file", "log_max_bytes", "log_backup_count")}
    dlog._queue_listeners.clear()
    yield
    for handler in list(root.handlers):
        if getattr(handler, "name", None) in (dlog.CONSOLE_HANDLER_NAME, dlog.FILE_HANDLER_NAME):
            root.removeHandler(handler)
            handler.close()
    for handler in handlers_before:
        if handler not in root.handlers:
            root.addHandler(handler)
    root.setLevel(level_before)
    for key, value in saved.items():
        setattr(settings, key, value)
    for listener in dlog._queue_listeners:
        listener.stop()
    dlog._queue_listeners.clear()
    dlog._queue_listeners.extend(listeners_before)
    dlog._file_handler_state.clear()
    dlog._DroppingQueueHandler.dropped = 0


def _file_handler():
    return next(handler for handler in logging.getLogger().handlers if getattr(handler, "name", None) == dlog.FILE_HANDLER_NAME)


def test_shutdown_removes_the_file_handler_and_its_state(logging_state, tmp_path):
    settings.log_file = str(tmp_path / "gone.log")
    settings.log_max_bytes = 4096
    settings.log_backup_count = 1
    dlog.configure()
    root = logging.getLogger()
    handler = _file_handler()
    dlog.shutdown()
    assert handler not in root.handlers
    assert dlog._file_handler_state == {}
    assert dlog._queue_listeners == []


def test_configure_after_shutdown_installs_a_live_listener(logging_state, tmp_path):
    target = tmp_path / "revived.log"
    settings.log_level = "INFO"
    settings.log_file = str(target)
    settings.log_max_bytes = 4096
    settings.log_backup_count = 1
    dlog.configure()
    first = _file_handler()
    dlog.shutdown()
    dlog.configure()
    second = _file_handler()
    assert second is not first
    listener = dlog._file_handler_state["listener"]
    assert listener in dlog._queue_listeners
    assert listener._thread is not None and listener._thread.is_alive()
    logging.getLogger("danyapi.fixinfra").warning("after shutdown")
    second.queue.join()
    assert "after shutdown" in target.read_text(encoding="utf-8")


def test_shutdown_leaves_a_second_configure_writable(logging_state, tmp_path):
    target = tmp_path / "twice.log"
    settings.log_level = "INFO"
    settings.log_file = str(target)
    dlog.configure()
    dlog.shutdown()
    dlog.configure()
    dlog.shutdown()
    logging.getLogger("danyapi.fixinfra").warning("silent after final shutdown")
    assert "silent after final shutdown" not in target.read_text(encoding="utf-8")


def _git(args, cwd):
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=True).stdout.strip()


def _start_module():
    spec = importlib.util.spec_from_file_location("danyapi_start_fix_infra", REPO / "docs" / "start.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not available")
def test_git_update_ends_at_the_requested_tag_with_the_branch_moved(tmp_path, monkeypatch):
    origin = tmp_path / "origin.git"
    _git(["init", "--bare", "-b", "dev", str(origin)], tmp_path)
    source = tmp_path / "source"
    _git(["clone", str(origin), str(source)], tmp_path)
    _git(["config", "user.email", "test@example.invalid"], source)
    _git(["config", "user.name", "test"], source)
    (source / "app.py").write_text("VERSION = 'old'\n", encoding="utf-8")
    _git(["add", "."], source)
    _git(["commit", "-m", "old"], source)
    _git(["push", "-u", "origin", "dev"], source)
    work = tmp_path / "work"
    _git(["clone", str(origin), str(work)], tmp_path)
    (source / "app.py").write_text("VERSION = 'new'\n", encoding="utf-8")
    _git(["add", "."], source)
    _git(["commit", "-m", "new"], source)
    _git(["tag", "v9.9.9"], source)
    _git(["push", "origin", "dev", "v9.9.9"], source)
    module = _start_module()
    monkeypatch.setattr(module, "ROOT", work)
    assert module.git_update("v9.9.9") is True
    assert (work / "app.py").read_text(encoding="utf-8") == "VERSION = 'new'\n"
    tag_sha = _git(["rev-parse", "v9.9.9^{commit}"], work)
    assert _git(["rev-parse", "HEAD"], work) == tag_sha
    assert _git(["rev-parse", "--abbrev-ref", "HEAD"], work) == "dev"
