# Configure DanyAPI

Copy [`.env.example`](../.env.example) to `.env` at the repository root and restart DanyAPI after changing settings. Values already set in the process environment take precedence. The example file lists every default.

## Choose provider credentials

Set the variable for each provider you want to use. Credential lists accept comma-separated entries unless the table says otherwise.

| Provider          | Setting                                                       | Value                                                                                          |
| ----------------- | ------------------------------------------------------------- | ---------------------------------------------------------------------------------------------- |
| DeepSeek API      | `DEEPSEEK_API_KEYS`                                           | API keys                                                                                       |
| DeepSeek web      | `DEEPSEEK_TOKENS`                                             | Web session tokens                                                                             |
| Qwen web          | `QWEN_TOKENS`                                                 | Web session tokens                                                                             |
| GigaChat          | `GIGACHAT_KEYS`, `GIGACHAT_SCOPE`, `DANYAPI_GIGACHAT_CA_FILE` | Studio authorization keys (base64 of `client_id:client_secret`), API scope, optional CA bundle |
| OpenCode Zen      | `OPENCODE_KEYS`                                               | Zen keys; leaving this empty uses the keyless account and does not unlock the full catalog     |
| OpenRouter        | `OPENROUTER_API_KEYS`                                         | API keys                                                                                       |
| AgentRouter       | `AGENTROUTER_API_KEYS`                                        | API keys                                                                                       |
| Yukino            | `YUKINO_API_KEYS`                                             | API keys                                                                                       |
| Gemini API        | `GEMINI_API_KEYS`                                             | API keys, separate from AI Studio logins                                                       |
| GLM               | `GLM_API_KEYS`                                                | Credentials in `id.secret` format                                                              |
| Groq              | `GROQ_API_KEYS`                                               | API keys                                                                                       |
| Abliteration      | `ABLITERATION_API_KEYS`                                       | API keys                                                                                       |
| Requesty          | `REQUESTY_API_KEYS`                                           | API keys                                                                                       |
| Mistral API       | `MISTRAL_API_KEYS`                                            | API keys, separate from Le Chat logins                                                         |
| OrcaRouter        | `ORCAROUTER_API_KEYS`                                         | API keys                                                                                       |
| AI/ML API         | `AIMLAPI_API_KEYS`                                            | API keys                                                                                       |
| KodikRouter       | `KODIKROUTER_FREE_API_KEYS`                                   | Free-tier API keys                                                                             |
| Pollinations      | `POLLINATIONS_API_KEYS`                                       | API keys                                                                                       |
| Alice and Duck.ai | `ALICE_ACCOUNTS`, `DUCKAI_ACCOUNTS`                           | Connection counts from 1 to 4; no credentials; Duck.ai requires Node.js                        |
| Mistral Le Chat   | `MISTRAL_LOGINS`                                              | `email:password` pairs                                                                         |
| Google AI Studio  | `AISTUDIO_LOGINS`                                             | `email:password` pairs; see browser setup below                                                |
| AI Horde          | `AIHORDE_API_KEYS`                                            | API keys; leaving this empty uses the shared anonymous key                                     |

Use `DANYAPI_DISABLED_PROVIDERS` to turn off providers by name, including keyless providers. For example, `DANYAPI_DISABLED_PROVIDERS=alice,duckai` disables both.

Unofficial integrations depend on upstream web clients and can stop working when those clients change. Check `GET /v1/models` for the IDs exposed by your instance. A catalog entry does not guarantee that your upstream account can run the model. For Zen models whose bare IDs collide with another provider, use `opencode/<model_id>`.

### Set up AI Studio

The base requirements do not install Camoufox. Install it with `python -m pip install camoufox` and download its browser with `camoufox fetch`. If the first login needs interaction, set `AISTUDIO_HEADLESS` to `0` and sign in from the browser window. `AISTUDIO_STATE_DIR` changes where the session is saved. `AISTUDIO_DOH_URL` controls the DNS-over-HTTPS resolver for Google hosts; an empty value disables it.

### Accept credentials per request

Set `BYOK` to `1` to let callers supply an upstream key in `Authorization: Bearer ...` or `x-api-key`. Keyless providers still work without credentials. Le Chat and AI Studio expect their account login format in this mode. `DANYAPI_BYOK_AUTH_TTL_SECONDS` controls how long DanyAPI caches a credential check.

Set `DANYAPI_ADMIN_TOKEN` separately to control access to `/v1/tokens` and `/admin/state` and to retrieve detailed `/health` output. This setting does not protect the inference endpoints.

## Server and cache settings

| Setting                                                     | Effect                                                                                                      |
| ----------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| `DANYAPI_HOST`, `DANYAPI_PORT`                              | Bind address and port; use `127.0.0.1` for local-only access                                                |
| `DANYAPI_TIMEOUT`, `DANYAPI_ACQUIRE_TIMEOUT`                | Upstream timeout and wait for an available account, in seconds; an empty acquire timeout waits indefinitely |
| `DANYAPI_CORS_ORIGINS`                                      | Comma-separated additional browser origins                                                                  |
| `DANYAPI_AUTO_UPDATE`                                       | Set to `0` to disable updates from `docs/start.py`                                                          |
| `DANYAPI_SESSION_CACHE_SIZE`, `DANYAPI_SESSION_TTL_SECONDS` | Cached sessions per provider and idle lifetime; a zero TTL disables expiration                              |
| `DANYAPI_CACHE_DIR`, `DANYAPI_CACHE_DISABLED`               | Cache directory and memory-only mode                                                                        |
| `DANYAPI_RESPONSES_MAX_RECORDS`                             | Maximum retained Responses API records                                                                      |
| `DANYAPI_MODELS_REFRESH_SECONDS`                            | Background catalog refresh interval; set to `0` to disable it                                               |

## DeepSeek web settings

These settings apply to the web integration, not the direct API provider.

| Setting                                                                                   | Effect                                                                                                              |
| ----------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `DANYAPI_DEEPSEEK_MIN_INTERVAL`                                                           | Minimum time between requests on one account                                                                        |
| `DANYAPI_DEEPSEEK_WARMUP_REQUESTS`, `DANYAPI_DEEPSEEK_WARMUP_FACTOR`                      | Number of initial requests with a longer interval and its multiplier                                                |
| `DANYAPI_DEEPSEEK_MAX_PER_HOUR`, `DANYAPI_DEEPSEEK_MAX_PER_DAY`                           | Per-account rolling request ceilings; `0` disables the respective ceiling                                           |
| `DANYAPI_DEEPSEEK_RISK_COOLDOWN`, `DANYAPI_DEEPSEEK_THROTTLE_COOLDOWN`                    | Initial cooldown after an upstream risk or rate-limit response                                                      |
| `DANYAPI_DEEPSEEK_HTTP2`                                                                  | Set to `0` to force HTTP/1.1                                                                                        |
| `DANYAPI_DEEPSEEK_PROXIES`                                                                | Per-account proxies as `fingerprint=proxy_url` pairs                                                                |
| `DANYAPI_DEEPSEEK_LOCALE`, `DANYAPI_DEEPSEEK_TIMEZONE_OFFSET`, `DANYAPI_DEEPSEEK_LOCALES` | Default locale and time zone offset in seconds; optional per-account overrides as `fingerprint=locale:offset` pairs |
| `DANYAPI_DEEPSEEK_USER_AGENT`, `DANYAPI_DEEPSEEK_CLIENT_VERSION`                          | Client header overrides                                                                                             |

## Run server-side tools

Use `MCP_SERVERS` to configure Model Context Protocol (MCP) servers as comma-separated `name=command` or `name=url` entries. Escape commas within commands as `\,`. A command runs on the DanyAPI host; a URL connects to a streamable HTTP server. Set `DANYAPI_MCP_SEARCH_ENABLED` to `1` to add built-in web search. `DANYAPI_MCP_ITERATIONS` bounds the number of model rounds.

For `POST /v1/chat/completions`, set `"mcp": false` to skip configured tools for a request. The server-side loop requires `"stream": false`. Callers can trigger host-configured tools through inference requests, so configure only tools those callers should be able to use.

## Inspect requests

| Setting                                              | Effect                                                       |
| ---------------------------------------------------- | ------------------------------------------------------------ |
| `DANYAPI_USAGE_ENABLED`, `DANYAPI_USAGE_MAX_RECORDS` | Enable usage counters and set the number of retained records |
| `DANYAPI_LOG_LEVEL`, `DANYAPI_LOG_FILE`              | Logging verbosity and optional output file                   |
| `DANYAPI_LOG_MAX_BYTES`, `DANYAPI_LOG_BACKUP_COUNT`  | Log rotation size and backup count                           |
| `TOOL_CAPTURE_ON`, `DANYAPI_TOOL_TRACE`              | Enable tool traces and select file output or `stderr`        |
| `DANYAPI_TOOL_TRACE_DIR`, `DANYAPI_TOOL_TRACE_FILE`  | Override the trace directory or base file name               |

Use `GET /metrics` for Prometheus counters and `GET /v1/usage` for usage totals. Tool traces can include prompts, replies, and tool outputs. `python -m danyapi.tools.trace --help` lists commands for reading traces and replaying the parser.
