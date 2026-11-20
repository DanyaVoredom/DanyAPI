import os

import pytest

os.environ["BYOK"] = "0"
for _key in (
    "DEEPSEEK_TOKENS",
    "DEEPSEEK_API_KEYS",
    "QWEN_TOKENS",
    "GIGACHAT_KEYS",
    "GIGACHAT_SCOPE",
    "DANYAPI_GIGACHAT_CA_FILE",
    "OPENCODE_KEYS",
    "OPENROUTER_API_KEYS",
    "AGENTROUTER_API_KEYS",
    "YUKINO_API_KEYS",
    "GEMINI_API_KEYS",
    "GLM_API_KEYS",
    "GROQ_API_KEYS",
    "ABLITERATION_API_KEYS",
    "REQUESTY_API_KEYS",
    "MISTRAL_API_KEYS",
    "ORCAROUTER_API_KEYS",
    "AIMLAPI_API_KEYS",
    "KODIKROUTER_FREE_API_KEYS",
    "POLLINATIONS_API_KEYS",
    "ALICE_ACCOUNTS",
    "DUCKAI_ACCOUNTS",
    "MISTRAL_LOGINS",
    "AISTUDIO_LOGINS",
    "AIHORDE_API_KEYS",
    "DANYAPI_DISABLED_PROVIDERS",
):
    os.environ[_key] = ""


@pytest.fixture(autouse=True)
def _admin_token(monkeypatch):
    from danyapi.config import settings

    monkeypatch.setattr(settings, "admin_token", "test-admin-token", raising=False)
