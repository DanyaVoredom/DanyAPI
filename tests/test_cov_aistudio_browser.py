from __future__ import annotations

import logging
import sys
import types

import pytest

from danyapi import config
from danyapi.aistudio import browser as browser_module
from danyapi.aistudio.browser import (
    ACCOUNTS_URL,
    HOOK_SCRIPT,
    LOGIN_TIMEOUT,
    MINT_SCRIPT,
    READY_SCRIPT,
    READY_TIMEOUT,
    STUDIO_URL,
    BrowserError,
    StudioBrowser,
    _stable_id,
    browser_settings,
    parse_login,
)


class _FakeLocator:
    def __init__(self, selector: str, events: list[tuple[object, ...]]) -> None:
        self.selector = selector
        self.events = events
        self.count_value = 0
        self.fail_on: str | None = None

    def _check(self, action: str) -> None:
        if self.fail_on == action:
            raise RuntimeError(f"{self.selector} {action} failed")

    async def fill(self, value: str) -> None:
        self._check("fill")
        self.events.append(("fill", self.selector, value))

    async def type(self, text: str) -> None:
        self._check("type")
        self.events.append(("type", self.selector, text))

    async def click(self, timeout: float | None = None) -> None:
        self._check("click")
        self.events.append(("click", self.selector, timeout))

    async def wait_for(self, state: str | None = None, timeout: float | None = None) -> None:
        self._check("wait_for")
        self.events.append(("wait_for", self.selector, state, timeout))

    async def count(self) -> int:
        self._check("count")
        return self.count_value


class _FakePage:
    def __init__(self, url: str = STUDIO_URL, ready: bool = True, token: object = "token-1") -> None:
        self.url = url
        self.ready = ready
        self.token = token
        self.events: list[tuple[object, ...]] = []
        self.locators: dict[str, _FakeLocator] = {}
        self.fail_evaluates = 0

    def locator(self, selector: str) -> _FakeLocator:
        if selector not in self.locators:
            self.locators[selector] = _FakeLocator(selector, self.events)
        return self.locators[selector]

    async def goto(self, url: str, wait_until: str | None = None, timeout: float | None = None) -> None:
        self.events.append(("goto", url, wait_until, timeout))

    async def evaluate(self, script: str, arg: object = None) -> object:
        self.events.append(("evaluate", script, arg))
        if self.fail_evaluates > 0:
            self.fail_evaluates -= 1
            raise RuntimeError("evaluate failed")
        if script == READY_SCRIPT:
            return self.ready
        return self.token

    async def wait_for_url(self, url: str, timeout: float | None = None) -> None:
        self.events.append(("wait_for_url", url, timeout))


class _FakeContext:
    def __init__(
        self,
        page: _FakePage,
        cookies_data: list[dict[str, str]] | None = None,
        cookies_error: Exception | None = None,
        storage_state_error: Exception | None = None,
    ) -> None:
        self.page = page
        self.cookies_data = cookies_data or []
        self.cookies_error = cookies_error
        self.storage_state_error = storage_state_error
        self.init_scripts: list[str] = []
        self.storage_states: list[str] = []
        self.page_count = 0

    async def add_init_script(self, script: str) -> None:
        self.init_scripts.append(script)

    async def new_page(self) -> _FakePage:
        self.page_count += 1
        return self.page

    async def storage_state(self, path: str | None = None) -> dict[str, object]:
        if self.storage_state_error is not None:
            raise self.storage_state_error
        self.storage_states.append(str(path))
        return {}

    async def cookies(self) -> list[dict[str, str]]:
        if self.cookies_error is not None:
            raise self.cookies_error
        return list(self.cookies_data)


class _FakeBrowser:
    def __init__(self, context: _FakeContext, context_errors: int = 0) -> None:
        self.context = context
        self.context_errors = context_errors
        self.contexts: list[dict[str, object]] = []
        self.closed = False
        self.close_error: Exception | None = None

    async def new_context(self, storage_state: str | None = None, locale: str | None = None) -> _FakeContext:
        self.contexts.append({"storage_state": storage_state, "locale": locale})
        if len(self.contexts) <= self.context_errors:
            raise RuntimeError("saved state is broken")
        return self.context

    async def close(self) -> None:
        self.closed = True
        if self.close_error is not None:
            raise self.close_error


class _FakeManager:
    def __init__(self, browser: object = None, kwargs: dict[str, object] | None = None) -> None:
        self.browser = browser
        self.kwargs = kwargs or {}
        self.entered = 0
        self.exited = 0
        self.enter_error: Exception | None = None
        self.exit_error: Exception | None = None

    async def __aenter__(self) -> object:
        self.entered += 1
        if self.enter_error is not None:
            raise self.enter_error
        return self.browser

    async def __aexit__(self, *exc: object) -> bool:
        self.exited += 1
        if self.exit_error is not None:
            raise self.exit_error
        return False


class _CamoufoxFactory:
    def __init__(self) -> None:
        self.attempts: list[dict[str, object]] = []
        self.instances: list[_FakeManager] = []
        self.browser: object = None
        self.type_error_on_prefs = False
        self.enter_error: Exception | None = None
        self.exit_error: Exception | None = None

    def __call__(self, **kwargs: object) -> _FakeManager:
        self.attempts.append(dict(kwargs))
        if self.type_error_on_prefs and "firefox_user_prefs" in kwargs:
            raise TypeError("unexpected keyword argument 'firefox_user_prefs'")
        manager = _FakeManager(self.browser, dict(kwargs))
        manager.enter_error = self.enter_error
        manager.exit_error = self.exit_error
        self.instances.append(manager)
        return manager


class _CamoufoxAsyncModule(types.ModuleType):
    AsyncCamoufox: object


class _CamoufoxPackage(types.ModuleType):
    async_api: types.ModuleType


def _install_camoufox(monkeypatch: pytest.MonkeyPatch, factory: _CamoufoxFactory) -> None:
    module = _CamoufoxAsyncModule("camoufox.async_api")
    module.AsyncCamoufox = factory
    package = _CamoufoxPackage("camoufox")
    package.async_api = module
    monkeypatch.setitem(sys.modules, "camoufox", package)
    monkeypatch.setitem(sys.modules, "camoufox.async_api", module)


def _patch_ready(monkeypatch: pytest.MonkeyPatch, *results: bool) -> list[float]:
    calls: list[float] = []

    async def fake_ready(self: StudioBrowser, timeout: float = 5.0) -> bool:
        calls.append(timeout)
        return results[min(len(calls) - 1, len(results) - 1)]

    monkeypatch.setattr(StudioBrowser, "_ready", fake_ready)
    return calls


def _started_browser() -> StudioBrowser:
    browser = StudioBrowser()
    browser._started = True
    return browser


def test_parse_login_rejects_malformed_pair():
    with pytest.raises(BrowserError, match="email:password pair"):
        parse_login("user@example.com")


def test_state_path_requires_login_and_state_dir(tmp_path):
    assert StudioBrowser()._state_path() is None
    assert StudioBrowser(login="u:p")._state_path() is None
    assert StudioBrowser(state_dir=str(tmp_path))._state_path() is None
    browser = StudioBrowser(login="u:p", state_dir=str(tmp_path / "state"))
    path = browser._state_path()
    assert path is not None
    assert path.name == f"{_stable_id('u:p')}.json"
    assert path.parent.is_dir()
    assert browser._state_path() == path


async def test_start_reports_missing_camoufox(monkeypatch):
    monkeypatch.setitem(sys.modules, "camoufox", None)
    monkeypatch.setitem(sys.modules, "camoufox.async_api", None)
    browser = StudioBrowser()
    with pytest.raises(BrowserError, match="camoufox is not installed"):
        await browser.start()
    assert browser._manager is None


async def test_start_builds_context_page_and_launch(monkeypatch):
    factory = _CamoufoxFactory()
    page = _FakePage()
    context = _FakeContext(page)
    fake_browser = _FakeBrowser(context)
    factory.browser = fake_browser
    _install_camoufox(monkeypatch, factory)
    browser = StudioBrowser()
    await browser.start()
    assert browser._started is True
    assert browser._browser is fake_browser
    assert browser._context is context
    assert browser._page is page
    assert browser._manager is factory.instances[0]
    assert factory.attempts == [{"headless": True, "main_world_eval": True, "enable_cache": True, "locale": "US"}]
    assert fake_browser.contexts == [{"storage_state": None, "locale": "US"}]
    assert context.init_scripts == [HOOK_SCRIPT]
    assert context.page_count == 1
    assert ("goto", STUDIO_URL, "domcontentloaded", LOGIN_TIMEOUT * 1000) in page.events
    assert ("evaluate", READY_SCRIPT, None) in page.events
    await browser.start()
    assert len(factory.attempts) == 1


async def test_start_passes_doh_prefs(monkeypatch):
    factory = _CamoufoxFactory()
    factory.browser = _FakeBrowser(_FakeContext(_FakePage()))
    _install_camoufox(monkeypatch, factory)
    browser = StudioBrowser(doh_url="https://dns.example/query")
    await browser.start()
    assert factory.attempts[0]["firefox_user_prefs"] == {
        "network.trr.mode": 3,
        "network.trr.uri": "https://dns.example/query",
        "network.trr.custom_uri": "https://dns.example/query",
    }


async def test_start_retries_without_prefs_after_type_error(monkeypatch):
    factory = _CamoufoxFactory()
    factory.type_error_on_prefs = True
    factory.browser = _FakeBrowser(_FakeContext(_FakePage()))
    _install_camoufox(monkeypatch, factory)
    browser = StudioBrowser(doh_url="https://dns.example/query")
    await browser.start()
    assert len(factory.attempts) == 2
    assert "firefox_user_prefs" in factory.attempts[0]
    assert "firefox_user_prefs" not in factory.attempts[1]
    assert browser._manager is factory.instances[0]


async def test_start_wraps_manager_failure(monkeypatch):
    factory = _CamoufoxFactory()
    factory.browser = _FakeBrowser(_FakeContext(_FakePage()))
    factory.enter_error = RuntimeError("boom")
    _install_camoufox(monkeypatch, factory)
    browser = StudioBrowser()
    with pytest.raises(BrowserError, match="camoufox failed to start: boom"):
        await browser.start()
    assert browser._manager is None
    assert browser._started is False


async def test_new_context_loads_saved_state(tmp_path):
    browser = StudioBrowser(login="u:p", state_dir=str(tmp_path))
    state = browser._state_path()
    assert state is not None
    state.write_text("{}")
    fake_browser = _FakeBrowser(_FakeContext(_FakePage()))
    context = await browser._new_context(fake_browser)
    assert context is fake_browser.context
    assert fake_browser.contexts == [{"storage_state": str(state), "locale": "US"}]


async def test_new_context_retries_clean_when_state_is_broken(tmp_path, caplog):
    browser = StudioBrowser(login="u:p", state_dir=str(tmp_path))
    state = browser._state_path()
    assert state is not None
    state.write_text("{}")
    fake_browser = _FakeBrowser(_FakeContext(_FakePage()), context_errors=1)
    caplog.set_level(logging.WARNING, logger="danyapi.aistudio.browser")
    context = await browser._new_context(fake_browser)
    assert context is fake_browser.context
    assert fake_browser.contexts == [{"storage_state": str(state), "locale": "US"}, {"storage_state": None, "locale": "US"}]
    assert "starting clean" in caplog.text


async def test_new_context_reraises_without_state():
    browser = StudioBrowser()
    fake_browser = _FakeBrowser(_FakeContext(_FakePage()), context_errors=99)
    with pytest.raises(RuntimeError, match="saved state is broken"):
        await browser._new_context(fake_browser)


async def test_ensure_login_returns_when_botguard_is_ready():
    browser = StudioBrowser()
    page = _FakePage(ready=True)
    browser._page = page
    await browser._ensure_login()
    assert page.events == [
        ("goto", STUDIO_URL, "domcontentloaded", LOGIN_TIMEOUT * 1000),
        ("evaluate", READY_SCRIPT, None),
    ]


async def test_ensure_login_requires_credentials(monkeypatch):
    browser = StudioBrowser()
    browser._page = _FakePage(ready=False)
    _patch_ready(monkeypatch, False)
    with pytest.raises(BrowserError, match="not logged in"):
        await browser._ensure_login()


async def test_ensure_login_rejects_unexpected_url(monkeypatch):
    browser = StudioBrowser(login="u:p")
    browser._page = _FakePage(url="https://example.com/", ready=False)
    _patch_ready(monkeypatch, False)
    with pytest.raises(BrowserError, match="unexpected url"):
        await browser._ensure_login()


async def test_ensure_login_fills_the_form(monkeypatch, tmp_path):
    browser = StudioBrowser(login="user@example.com:secret", state_dir=str(tmp_path))
    page = _FakePage(url=f"{ACCOUNTS_URL}v3/signin/identifier", ready=False)
    context = _FakeContext(page)
    browser._page = page
    browser._context = context
    calls = _patch_ready(monkeypatch, False, True)
    await browser._ensure_login()
    assert calls == [5.0, READY_TIMEOUT]
    assert ("fill", "input#identifierId", "") in page.events
    assert ("type", "input#identifierId", "user@example.com") in page.events
    assert ("click", "#identifierNext button", LOGIN_TIMEOUT * 1000) in page.events
    assert ("wait_for", 'input[name="Passwd"]', "visible", LOGIN_TIMEOUT * 1000) in page.events
    assert ("type", 'input[name="Passwd"]', "secret") in page.events
    assert ("click", "#passwordNext button", LOGIN_TIMEOUT * 1000) in page.events
    assert ("wait_for_url", f"{STUDIO_URL}*", LOGIN_TIMEOUT * 1000) in page.events
    expected = tmp_path / f"{_stable_id('user@example.com:secret')}.json"
    assert context.storage_states == [str(expected)]


async def test_ensure_login_clicks_welcome_dialog(monkeypatch):
    browser = StudioBrowser(login="u:p")
    page = _FakePage(url=ACCOUNTS_URL, ready=False)
    browser._page = page
    welcome = page.locator('mat-dialog-content .welcome-option button[aria-label="Try Gemini"]')
    welcome.count_value = 1
    _patch_ready(monkeypatch, False, True)
    await browser._ensure_login()
    assert ("click", welcome.selector, None) in page.events


async def test_ensure_login_wraps_form_errors(monkeypatch):
    browser = StudioBrowser(login="u:p")
    page = _FakePage(url=ACCOUNTS_URL, ready=False)
    page.locator("input#identifierId").fail_on = "fill"
    browser._page = page
    _patch_ready(monkeypatch, False)
    with pytest.raises(BrowserError, match="aistudio login failed"):
        await browser._ensure_login()


async def test_save_state_skips_without_path_or_context():
    browser = StudioBrowser(login="u:p")
    await browser._save_state()
    browser._context = _FakeContext(_FakePage())
    await browser._save_state()
    assert browser._context.storage_states == []


async def test_save_state_writes_session(tmp_path):
    browser = StudioBrowser(login="u:p", state_dir=str(tmp_path))
    context = _FakeContext(_FakePage())
    browser._context = context
    await browser._save_state()
    assert context.storage_states == [str(tmp_path / f"{_stable_id('u:p')}.json")]


async def test_save_state_logs_failures(tmp_path, caplog):
    browser = StudioBrowser(login="u:p", state_dir=str(tmp_path))
    browser._context = _FakeContext(_FakePage(), storage_state_error=RuntimeError("nope"))
    caplog.set_level(logging.WARNING, logger="danyapi.aistudio.browser")
    await browser._save_state()
    assert "cannot save aistudio state: nope" in caplog.text


async def test_ready_returns_true_on_first_probe():
    browser = StudioBrowser()
    browser._page = _FakePage(ready=True)
    assert await browser._ready(timeout=1.0) is True


async def test_ready_returns_false_after_deadline():
    browser = StudioBrowser()
    browser._page = _FakePage(ready=False)
    assert await browser._ready(timeout=0.0) is False


async def test_ready_retries_after_evaluate_error(monkeypatch):
    monkeypatch.setattr(browser_module, "READY_POLL_SEC", 0.0)
    page = _FakePage(ready=True)
    page.fail_evaluates = 1
    browser = StudioBrowser()
    browser._page = page
    assert await browser._ready(timeout=1.0) is True


async def test_ensure_ready_requires_page():
    with pytest.raises(BrowserError, match="browser is not started"):
        await StudioBrowser().ensure_ready()


async def test_ensure_ready_raises_when_not_ready():
    browser = StudioBrowser()
    browser._page = _FakePage(ready=False)
    with pytest.raises(BrowserError, match="did not initialize in time"):
        await browser.ensure_ready(timeout=0.0)


async def test_ensure_ready_returns_when_ready():
    browser = StudioBrowser()
    browser._page = _FakePage(ready=True)
    await browser.ensure_ready(timeout=1.0)


async def test_mint_token_evaluates_mint_script():
    browser = _started_browser()
    page = _FakePage(token="token-1")
    browser._page = page
    assert await browser.mint_token("binding") == "token-1"
    assert ("evaluate", MINT_SCRIPT, "binding") in page.events


@pytest.mark.parametrize("token", ["", None, 0])
async def test_mint_token_rejects_invalid_token(token):
    browser = _started_browser()
    browser._page = _FakePage(token=token)
    with pytest.raises(BrowserError, match="empty token"):
        await browser.mint_token("binding")


async def test_cookies_keeps_google_domains():
    browser = _started_browser()
    browser._context = _FakeContext(
        _FakePage(),
        cookies_data=[
            {"name": "SAPISID", "value": "a", "domain": ".google.com"},
            {"name": "OTHER", "value": "b", "domain": ".example.com"},
            {"name": "SID", "value": "c", "domain": "accounts.google.com"},
            {"name": "NODOMAIN", "value": "d"},
        ],
    )
    assert await browser.cookies() == "SAPISID=a; SID=c"


async def test_cookies_wraps_context_errors():
    browser = _started_browser()
    browser._context = _FakeContext(_FakePage(), cookies_error=RuntimeError("dead"))
    with pytest.raises(BrowserError, match="cannot read aistudio cookies: dead"):
        await browser.cookies()


async def test_stop_closes_browser_and_manager():
    browser = StudioBrowser()
    fake_browser = _FakeBrowser(_FakeContext(_FakePage()))
    manager = _FakeManager(fake_browser)
    browser._started = True
    browser._page = _FakePage()
    browser._context = _FakeContext(_FakePage())
    browser._browser = fake_browser
    browser._manager = manager
    await browser.stop()
    assert fake_browser.closed is True
    assert manager.exited == 1
    assert browser._started is False
    assert browser._page is None
    assert browser._context is None
    assert browser._browser is None
    assert browser._manager is None


async def test_stop_suppresses_close_errors():
    browser = StudioBrowser()
    fake_browser = _FakeBrowser(_FakeContext(_FakePage()))
    fake_browser.close_error = RuntimeError("close failed")
    manager = _FakeManager(fake_browser)
    manager.exit_error = RuntimeError("exit failed")
    browser._browser = fake_browser
    browser._manager = manager
    await browser.stop()
    assert browser._browser is None
    assert browser._manager is None


async def test_stop_without_browser_is_noop():
    browser = StudioBrowser()
    browser._started = True
    await browser.stop()
    assert browser._started is False


def test_browser_settings_reads_config(monkeypatch):
    monkeypatch.setattr(config.settings, "aistudio_headless", False)
    monkeypatch.setattr(config.settings, "aistudio_state_dir", "state-dir")
    monkeypatch.setattr(config.settings, "aistudio_doh_url", "https://dns.example")
    browser = browser_settings()
    assert isinstance(browser, StudioBrowser)
    assert browser.headless is False
    assert browser.state_dir == "state-dir"
    assert browser.doh_url == "https://dns.example"
    assert browser.login == ""
