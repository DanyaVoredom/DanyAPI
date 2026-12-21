# AGENTS.md

## Запуск и проверки

- CI использует Python 3.11. Из корня: `python -m pip install -r requirements-dev.txt`, затем `python tests.py --lean -j 2` (проверки репозитория, компиляция Python, Ruff, mypy и pytest). `--full` добавляет статический анализ и аудит зависимостей.
- Для одного теста: `python -m pytest tests/test_file.py -k expression`. Аргументы pytest также можно передать в `tests.py`; `-j 1` отключает параллельный запуск. `tests/conftest.py` принудительно выключает BYOK, очищает переменные провайдеров и подставляет тестовый админ-токен.
- Локальный запуск: `python -m danyapi` (ASGI: `danyapi.api.openai:app`). `python app.py` при отсутствии `.env` создаёт его из `.env.example` и завершает первый запуск; при наличии компилятора пересобирает нативный компонент DeepSeek.
- `docs/start.py` может переключить чистый checkout на опубликованный GitHub-релиз; для запуска без обновления задайте `DANYAPI_AUTO_UPDATE=0`. Установщики и `deploy/autoreload.sh` используют `prod`; GitHub Pages публикует `/docs` из `main`.

## Где менять

- `danyapi/config.py` читает корневой `.env` при импорте; переменные процесса имеют приоритет. При изменении настроек синхронизируйте `.env.example` и `docs/configuration.md`: `tests.py` проверяет имена.
- Совместимые с OpenAI провайдеры объявляются в `danyapi/openai_compat.py`: общие реестры строятся из `OPENAI_COMPATIBLE_PROVIDERS`. Для отдельного адаптера проверьте настройки в `danyapi/config.py` и модули в `danyapi/api/`: `state.py` (реестры), `core.py` (жизненный цикл пулов), `models.py` (каталог и маршрутизация моделей), `chats.py` (диспетчер), `byok.py` (ключи клиентов). При добавлении провайдера обновите список на панели и добавьте целевой тест.
- Панель `/` берётся из `web/index.html`; статический сайт `docs/` работает на GitHub Pages и через локальный `/docs/`. Для новых ресурсов сайта обновите `DOCS_ASSETS` в `danyapi/api/core.py` и список `COPY` в `Dockerfile`. При изменении inline-скрипта панели обновите SHA-256 в `script-src`: `tests.py` выводит ожидаемый хеш.
- Заметки и артефакты реверса храните в игнорируемом `analysis/`.
