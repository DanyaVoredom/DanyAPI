(() => {
  "use strict";

  const ru = {
    skip: "Перейти к содержанию",
    language: "Язык документации",
    nav_title: "На этой странице",
    install: "Установка",
    configure: "Подключить провайдера",
    request: "Отправить запрос",
    models: "Каталог моделей",
    api: "HTTP-эндпоинты",
    faq: "Решение проблем",
    title: "Свой шлюз к моделям ИИ",
    intro:
      "Подключите клиент OpenAI или Anthropic к DanyAPI. Шлюз направит запрос провайдеру выбранной модели.",
    route: "Как проходит запрос",
    client: "Ваш клиент",
    provider: "Провайдер",
    source_intro:
      "Используйте Python 3.11, как в CI. Клонируйте репозиторий и установите зависимости.",
    terminal: "Терминал",
    copy: "Копировать",
    use_installers: "Использовать установщик для Windows или Unix",
    installer_intro:
      "Установщик клонирует ветку релиза, ставит зависимости и помогает настроить сервер.",
    use_docker: "Запустить в Docker",
    docker_intro:
      "Сначала настройте .env. В корне репозитория соберите образ и откройте порт на локальном интерфейсе.",
    env_intro:
      "Скопируйте .env.example в .env в корне репозитория. Укажите ключ выбранного провайдера и запустите DanyAPI.",
    config_link: "Все провайдеры и переменные окружения",
    loopback: "ограничивает доступ к серверу вне контейнера вашей машиной.",
    request_intro:
      "Проверьте сервер и подставьте в запрос id модели из каталога. В PowerShell используйте curl.exe для проверки сервера.",
    check_server: "Проверка сервера",
    chat_example: "Запрос чата (Bash)",
    client_note:
      "Для клиента OpenAI используйте базовый URL http://127.0.0.1:8000/v1. Для клиента Anthropic, который добавляет /v1/messages, используйте http://127.0.0.1:8000.",
    catalog_intro:
      "Вызовите GET /v1/models на запущенном сервере. Каталог зависит от подключённых провайдеров и может содержать модели, недоступные вашему аккаунту.",
    catalog_hosted:
      "Откройте /docs/ на своём сервере, чтобы посмотреть его каталог на этой странице.",
    load_models: "Загрузить модели с этого сервера",
    filter: "Фильтр по модели или провайдеру",
    endpoint: "Эндпоинт",
    purpose: "Назначение",
    api_models: "Узнать идентификаторы моделей.",
    api_chat: "Отправить запрос чата или текстового дополнения.",
    api_responses: "Отправить запрос в формате OpenAI Responses.",
    api_response_records:
      "Прочитать, удалить или отменить ответ либо посмотреть его входные данные.",
    api_messages:
      "Отправить запрос в формате Anthropic Messages или подсчитать входные токены.",
    api_images:
      "Создать, изменить изображение или получить варианты у подходящего провайдера.",
    api_health:
      "Проверить состояние сервера, метрики Prometheus или расход токенов.",
    api_admin:
      "Проверить состояние сервера или управлять ключами провайдеров с токеном администратора.",
    api_unsupported: "Эмбеддинги и модерация не поддерживаются.",
    faq_models: "Модели нет в каталоге",
    faq_models_answer:
      "Проверьте, включён ли провайдер и есть ли его ключи в корневом .env. Перезапустите DanyAPI. Чтобы обновить каталог, вызовите GET /v1/models?refresh=1.",
    faq_upstream: "Модель из каталога отклоняет запрос",
    faq_upstream_answer:
      "Проверьте ошибку провайдера, права аккаунта и квоту. Если ID совпадает у нескольких провайдеров, укажите префикс там, где он поддерживается, например opencode/.",
    faq_auth: "Клиент запрашивает ключ API",
    faq_auth_answer:
      "Когда ключ настроен на сервере, некоторым клиентам достаточно любого непустого значения. При BYOK=1 передайте ключ провайдера. Токен администратора не используется для запросов к моделям.",
    issue: "Сообщить о проблеме",
    page_title: "Документация DanyAPI",
    copied: "Команда скопирована.",
    copy_failed: "Выделите команду и скопируйте её вручную.",
    loading: "Загружаем каталог…",
    catalog_error:
      "Не удалось загрузить каталог. Проверьте, что DanyAPI запущен, или вызовите GET /v1/models.",
    catalog_empty: "Сервер не вернул модели. Проверьте настройки провайдеров.",
    no_match: "Совпадений нет. Измените фильтр.",
    result_count: "Найдено: {shown} из {total}.",
  };

  const statusText = {
    en: {
      page_title: "DanyAPI documentation",
      copied: "Command copied.",
      copy_failed: "Select the command and copy it manually.",
      loading: "Loading the catalog…",
      catalog_error:
        "Could not load the catalog. Check that DanyAPI is running or call GET /v1/models.",
      catalog_empty:
        "The server returned no models. Check your provider configuration.",
      no_match: "No matches. Change the filter.",
      result_count: "Showing {shown} of {total} models.",
    },
    ru,
  };

  const language = document.getElementById("language");
  const words = Array.from(
    document.querySelectorAll("[data-i18n], [data-i18n-aria]"),
    (node) => {
      const attribute = node.hasAttribute("data-i18n-aria")
        ? "aria-label"
        : null;
      const key = attribute ? node.dataset.i18nAria : node.dataset.i18n;
      const english = attribute
        ? node.getAttribute(attribute)
        : node.textContent;
      return { node, attribute, key, english };
    },
  );
  const loadButton = document.getElementById("load-models");
  const catalog = document.getElementById("catalog");
  const catalogStatus = document.getElementById("catalog-status");
  const filter = document.getElementById("model-filter");
  const results = document.getElementById("model-results");
  const clipboardStatus = document.getElementById("clipboard-status");
  let models = [];
  let currentLang;
  let catalogState = "";
  let shown = 0;

  function initialLanguage() {
    try {
      const saved = localStorage.getItem("danyapi-lang");
      if (saved === "en" || saved === "ru") return saved;
    } catch {
      // Language switching works with storage disabled.
    }
    return /^ru\b/i.test(navigator.language) ? "ru" : "en";
  }

  function updateCatalogStatus() {
    const text = statusText[currentLang];
    const format = new Intl.NumberFormat(currentLang);
    const count = text.result_count
      .replace("{shown}", format.format(shown))
      .replace("{total}", format.format(models.length));
    catalogStatus.textContent =
      catalogState === "results" ? count : text[catalogState] || "";
  }

  function applyLanguage(lang) {
    currentLang = lang;
    document.documentElement.lang = lang;
    document.title = statusText[lang].page_title;
    for (const { node, attribute, key, english } of words) {
      const value = lang === "ru" ? ru[key] : english;
      if (attribute) node.setAttribute(attribute, value);
      else node.textContent = value;
    }
    for (const button of language.querySelectorAll("[data-lang]")) {
      button.setAttribute("aria-pressed", String(button.dataset.lang === lang));
    }
    clipboardStatus.textContent = "";
    updateCatalogStatus();
  }

  for (const button of language.querySelectorAll("[data-lang]")) {
    button.addEventListener("click", () => {
      applyLanguage(button.dataset.lang);
      try {
        localStorage.setItem("danyapi-lang", currentLang);
      } catch {
        // This preference lasts for the current page if storage is unavailable.
      }
    });
  }

  for (const button of document.querySelectorAll("[data-copy]")) {
    button.hidden = false;
    let reset;
    button.addEventListener("click", async () => {
      const code = button.closest(".snippet").querySelector("code");
      let outcome = "copied";
      try {
        await navigator.clipboard.writeText(code.textContent);
      } catch {
        outcome = "copy_failed";
        const range = document.createRange();
        range.selectNodeContents(code);
        const selection = window.getSelection();
        selection.removeAllRanges();
        selection.addRange(range);
      }
      clearTimeout(reset);
      const { copied, copy_failed } = statusText[currentLang];
      clipboardStatus.textContent = statusText[currentLang][outcome];
      button.textContent = outcome === "copied" ? copied : copy_failed;
      reset = setTimeout(() => {
        button.textContent = currentLang === "ru" ? ru.copy : "Copy";
      }, 2000);
    });
  }

  function renderModels() {
    const query = filter.value.trim().toLowerCase();
    const rows = document.createDocumentFragment();
    shown = 0;
    for (const { id, provider } of models) {
      if (query && !`${provider} ${id}`.toLowerCase().includes(query)) continue;
      const row = document.createElement("li");
      const providerLabel = document.createElement("span");
      const idLabel = document.createElement("code");
      providerLabel.textContent = provider;
      idLabel.textContent = id;
      row.append(providerLabel, idLabel);
      rows.append(row);
      shown += 1;
    }
    results.replaceChildren(rows);
    catalogState = shown ? "results" : "no_match";
    updateCatalogStatus();
  }

  loadButton.addEventListener("click", async () => {
    loadButton.disabled = true;
    catalog.hidden = true;
    catalogState = "loading";
    updateCatalogStatus();
    try {
      const response = await fetch(new URL("../v1/models", location.href), {
        headers: { Accept: "application/json" },
        signal: AbortSignal.timeout(10000),
      });
      if (!response.ok) throw new Error("Model catalog request failed");
      const { data } = await response.json();
      if (!Array.isArray(data)) throw new Error("Invalid model catalog");
      models = data
        .filter((model) => typeof model?.id === "string")
        .map((model) => ({
          id: model.id,
          provider: typeof model.owned_by === "string" ? model.owned_by : "",
        }));
      models.sort(
        (a, b) =>
          a.provider.localeCompare(b.provider) || a.id.localeCompare(b.id),
      );
      if (models.length) {
        catalog.hidden = false;
        renderModels();
      } else {
        catalogState = "catalog_empty";
      }
    } catch {
      catalogState = "catalog_error";
    } finally {
      loadButton.disabled = false;
      updateCatalogStatus();
    }
  });
  filter.addEventListener("input", renderModels);
  applyLanguage(initialLanguage());
  language.hidden = false;
  if (location.hostname.endsWith(".github.io")) {
    document.getElementById("catalog-hosted").hidden = false;
  } else {
    loadButton.hidden = false;
  }
})();
