# DanyAPI

DanyAPI is a self-hosted gateway for AI providers. Point an OpenAI or Anthropic client at your own server and choose a model from its catalog. Credentials, pricing, and limits depend on the upstream provider.

[Documentation](https://danyavoredom.github.io/DanyAPI/) · [Configuration reference](docs/configuration.md) · [Telegram](https://t.me/DanyAPIFree)

## Run from source

Use Python 3.11 to match CI. From the repository root, install the dependencies and create `.env`:

```sh
python -m pip install -r requirements.txt
cp .env.example .env
```

In PowerShell, use `Copy-Item .env.example .env`. Set a credential for the provider you plan to use, such as `OPENROUTER_API_KEYS` for OpenRouter. For local-only access, set `DANYAPI_HOST=127.0.0.1` in `.env`.

```sh
python -m danyapi
```

Open the [local dashboard](http://127.0.0.1:8000/) or check the server from your terminal:

```sh
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/v1/models
```

Use a model `id` from that response to send your first request:

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"your_model_id","messages":[{"role":"user","content":"Hello"}]}'
```

See the [installation guide](https://danyavoredom.github.io/DanyAPI/#quickstart) for Windows and Unix installers or Docker, and the [endpoint list](https://danyavoredom.github.io/DanyAPI/#api) for Responses, Messages, images, and server diagnostics.

## Development

```sh
python -m pip install -r requirements-dev.txt
python tests.py --lean -j 2
```

[MIT license](LICENSE) · [Maintainer](https://t.me/DanyaVoredom)
