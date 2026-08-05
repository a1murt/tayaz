Аудит выполнен, изменений не вносил. Все находки воспроизведены на месте (Python 3.13.5, artefact `data/out/fit.npz` 3000×2836).

---

# 1. Секреты и учётные данные — чисто, с одной оговоркой

Проверено: `git log -p --all` по всем 6 коммитам (852 КБ дифа) с грепом по `private_key|PRIVATE KEY|api_key|secret|password|token|credential|gserviceaccount|service_account|AKIA|ya29\.|sk-…`, плюс рабочее дерево.

- Ключей, токенов, паролей нет ни в истории, ни в дереве. Единственные совпадения — имена переменных окружения (`GEE_SERVICE_ACCOUNT_EMAIL=` в `.env.example`, `README.md:122`, `pipeline/gee_common.py:76-81`), все со **пустыми значениями**.
- Путей к чужим service-account файлам нет: `gee_common.py:77` читает путь только из `GEE_KEY_JSON`.
- `.gitignore` закрывает `*.json.key`, `secrets/`, `.env` — корректно.
- Подписанных URL Earth Engine в логах нет (грепнул `https?://` по всем `data/raw/*.log` — пусто).

**Оговорка (см. M-2):** `data/raw/*.log` gitignored, но содержат `C:\Users\alnur` и попадают в Docker-образ.

---

# ВЫСОКИЙ РИСК

## H-1. Артефакт `fit.npz` ничем не заверен: подмена меняет все публикуемые числа молча

Самая тяжёлая находка — по последствиям, а не по технике. Продукт заявляет провенанс как гарантию («Продукт публикует числа, на которые кто-то будет ссылаться» — `pipeline/provenance.py:4`), и эта гарантия не работает:

1. `pipeline/provenance.py:92-103` — `fingerprint` считается по **входам** (маски + `level_annual.csv`). Хэша самого `fit.npz` нет нигде: ни в `manifest.json`, ни в `fit_meta.json`.
2. `pipeline/provenance.py:130` `verify_manifest()` определена и **не вызывается ни разу** — `grep -rn "verify_manifest" --include="*.py"` даёт одну строку, само определение.
3. `backend/app/main.py:97-100` `/api/provenance` и `/api/health` **пересказывают** поля манифеста, ничего не проверяя. Пользователь видит `fingerprint: 39e8b255…` и считает это подтверждением.
4. `backend/app/model.py:64-71` не сверяет форму массивов с `fit_meta.json` (`width: 2836`, `height: 3000`). `pixel_to_lonlat` (`model.py:337-339`) делит на `drying_level.shape` — при подменённой форме **геопривязка сдвигается без единой ошибки**.

Воспроизведение (реально выполнено):
```
# подменить массив на другую форму, метаданные и манифест оставить настоящими
np.savez_compressed('data/out/fit.npz', drying_level=..., …)   # 16384x16384
python -c "from backend.app.model import Tayaz; t=Tayaz(); print(t.drying_level.shape)"
→ SHAPE (16384, 16384)     # исключения нет
```
`/api/health` при этом продолжает отдавать `"status":"ok"` и прежний `fingerprint`, а `/api/probe`, `/api/state`, `/api/shift` — координаты из другой сетки.

Для продукта, чьи величины идут в обоснование водоохранных зон, «незаметно неправильно» хуже, чем «упало».

## H-2. Повреждённый `fit.npz` роняет процесс на импорте, а не деградирует

`backend/app/main.py:45-50` ловит **только** `FileNotFoundError`. Комментарий там же обещает: «Приложение должно подниматься даже без артефактов, чтобы `/api/health` честно сообщил, чего не хватает, вместо падения контейнера в рестарт-цикл». Обещание выполняется ровно в одном случае из четырёх:

| состояние `data/out/fit.npz` | результат импорта `backend.app.main` |
|---|---|
| файла нет | rc=0, `_load_error` заполнен — **работает как задумано** |
| обрезан наполовину | rc=1 `zipfile.BadZipFile: File is not a zip file` |
| валидный npz без нужных ключей | rc=1 `KeyError: 'drying_level is not a file in the archive'` |
| не-zip мусор (`b'hello world'`) | rc=1 `ValueError: This file contains pickled (object) data…` |

Воспроизведение:
```bash
head -c $(( $(stat -c%s data/out/fit.npz) / 2 )) data/out/fit.npz > /tmp/f && cp /tmp/f data/out/fit.npz
python -c "import backend.app.main"
```
`docker-compose.yml:15` `restart: unless-stopped` превращает это в бесконечный рестарт-цикл; `HEALTHCHECK` (`backend/Dockerfile:18`) не успевает отработать ни разу. Тест `test_app_starts_without_artefacts_and_says_why` (`backend/tests/test_api.py`) покрывает только строку 1 таблицы.

## H-3. `.npz` — сжатый zip: 1 МБ файла превращается в 1,4 ГБ RSS

Проверки размера/формы перед `np.load` (`model.py:64`) нет.

Измерено:
```
файл на диске 1.04 МБ  →  drying_level 1024 МБ  →  RSS процесса 1403 МБ
```
(массив нулей 16384×16384 float32; `np.savez_compressed` даёт коэффициент ~1000×). Файл в 4,17 МБ заявляет 4 ГиБ. Загрузка происходит на импорте модуля, до всякой аутентификации, — контейнер без `mem_limit` (см. M-5) уводит хост.

## H-4. `/api/island-timeline?steps=` — неограниченная работа на один GET

`backend/app/main.py:290` — `steps: int = Query(24)`, ни `ge`, ни `le`. Каждый шаг вызывает `tayaz.islands()` → `scipy.ndimage.label` по 8,5 млн пикселей.

Измерено:

| steps | время |
|---|---|
| 4 | 1,52 с |
| 12 | 3,70 с |
| 24 (по умолчанию) | 8,36 с |

Линейно, ≈0,35 с на шаг. `?steps=100000` → ≈10 часов CPU в одном запросе; `main.py:299` `np.linspace(top, bottom, steps)` выделяет 8 байт на шаг заранее, так что `?steps=1000000000` — это 8 ГБ до входа в цикл. Ни таймаута запроса, ни `--limit-concurrency` у uvicorn нет (`Dockerfile:21`).

Воспроизведение: `curl 'http://host:8000/api/island-timeline?steps=100000'`

## H-5. Тяжёлые растровые эндпоинты: кэш обходится, а два вообще не кэшируются

Измерено на реальном артефакте (пик по `tracemalloc` на один запрос):

| эндпоинт | время | пик памяти | кэш |
|---|---|---|---|
| `/api/uncertainty.png` | 1,79 с | 153,2 МБ | **нет** |
| `/api/bathymetry.png` | 1,61 с | 153,2 МБ | **нет** |
| `/api/isohypse` | 1,26 с | 53,4 МБ | нет |
| `/api/surface.png?level=…` | 0,82 с | 117,3 МБ | `lru_cache(128)`, ключ = уровень |
| `/api/state?level=…` | 0,45 с | 178,9 МБ | dict, 256 записей |

- `/api/uncertainty.png` и `/api/bathymetry.png` (`main.py:158`, `:182`) пересчитывают всё при **каждом** запросе. Один цикл `curl` — 100% ядра и ~150 МБ пиков подряд.
- Кэш `surface.png` и `islands` обходится тривиально — ключ строится из значения уровня: 40 запросов с шагом 0,0013 м заняли **33,7 с** (измерено).
- Эндпоинты объявлены как `def`, а не `async def` → Starlette уводит их в threadpool anyio (документированный размер по умолчанию — 40 воркеров, не измерял). 40 одновременных `/api/state` при измеренном пике 179 МБ — это ~7 ГБ.

Воспроизведение: `for i in $(seq 1 200); do curl -s -o /dev/null "http://host:8000/api/state?level=-27.$i" & done`

---

# СРЕДНИЙ РИСК

## M-1. Отсутствие ограничений на параметры: пять 500-х вместо 422

Все воспроизведены через `TestClient`, точные исключения:

| запрос | код | исключение | место |
|---|---|---|---|
| `/api/surface.png?level=1e308` | 500 | `OverflowError: cannot convert float infinity to integer` | `main.py:155` |
| `/api/surface.png?level=nan` | 500 | `ValueError: cannot convert float NaN to integer` | `main.py:155` |
| `/api/state?level=nan` | 500 | `ValueError: cannot convert float NaN to integer` | `model.py:280` |
| `/api/islands?level=-1e308` | 500 | `OverflowError: cannot convert float infinity to integer` | `model.py:280` |
| `/api/island-timeline?steps=-5` | 500 | `ValueError: Number of samples, -5, must be non-negative` | `main.py:299` |

Причина одна: `int(round(level * 1000))` без валидации диапазона. Ни у одного `Query` в `main.py` нет `ge`/`le`. Утечки стека наружу нет (uvicorn отдаёт голое `Internal Server Error`), но трассировки идут в логи, а 500 маскирует настоящие сбои.

Отдельно: строки отсекаются pydantic корректно (`level=abc` → 422), `probe` с `nan`/`1e308` честно отдаёт `outside_aoi` (`model.py:347` — сравнение с NaN даёт False). `scenario=../../etc/passwd` безопасен, но возвращает 200 с `"year": null` вместо 422 — молчаливая ошибка, не уязвимость.

## M-2. Docker-образ: 407 МБ лишних данных, включая локальные пути разработчика

`backend/Dockerfile:10` — `COPY data /app/data`, `.dockerignore` **отсутствует** (проверено). `.gitignore` на Docker не влияет.

Замерено: `du -sh data` = **413 МБ**, из них `data/raw` = **407 МБ**. В образ едут:
- `data/raw/masks/` и `masks_v2/` — промежуточные растры (в репозиторий они частично не берутся сознательно);
- `data/raw/*.log` — gitignored, но не dockerignored. Содержат `C:\Users\alnur\Documents\casp\...` в 18 местах (`export_v2.log`, `w1–w4.log`, `x1–x4.log`, `masks_export.log`). Приложению из них не нужно ничего: `model.py` читает только `data/out/`.

Воспроизведение: `docker build -f backend/Dockerfile -t t . && docker run --rm t ls /app/data/raw/`

Права: `USER tayaz` (uid 10001) — правильно. Но `chown -R tayaz /app` (`Dockerfile:13`) отдаёт рабочему пользователю запись в **собственный код** `/app/backend`, чего для read-only-приложения не нужно; любой примитив записи становится персистентностью. Нет `--read-only` в compose.

## M-3. `allow_origins=["*"]` — не обосновано в том виде, как настроено

`main.py:38-40`. `allow_credentials` не выставлен (по умолчанию `False`) — то есть классического CSRF-чтения с куками нет. Что оно реально открывает (проверено сырым сокетом):

```
GET /api/health, Origin: https://evil.example
→ access-control-allow-origin: *

OPTIONS /api/shift, Origin: https://evil.example
  Access-Control-Request-Method: DELETE
  Access-Control-Request-Headers: authorization,x-anything
→ access-control-allow-methods: DELETE, GET, HEAD, OPTIONS, PATCH, POST, PUT
→ access-control-allow-headers: authorization,x-anything
→ access-control-max-age: 600
```

1. `allow_methods=["*"]` и `allow_headers=["*"]` — чистый шум: в приложении нет ни одного не-GET маршрута. Preflight подтверждает DELETE/PUT/PATCH/POST и эхом отдаёт `authorization`. Это заранее выданное разрешение на маршруты, которых пока нет — в частности на будущий эндпоинт досье.
2. Реальная экспозиция — когда инстанс поднят **не в интернете**, а на localhost жюри / во внутренней сети заказчика. Тогда любой публичный сайт, открытый в браузере оператора, читает всё содержимое внутреннего инстанса и пользуется браузером как проксей для H-4/H-5.
3. Коммерческий актив продукта — `shift.geojson` (299 КБ, `/api/shift`) — забирается кросс-доменно с любой страницы без атрибуции.

Заголовков безопасности нет вообще: ни `X-Content-Type-Options`, ни CSP, ни `Referrer-Policy`.

## M-4. Зависимости: starlette заперт уязвимой версией

Запрос в OSV по каждому пакету (`api.osv.dev/v1/query`), реально установленный набор:

**Достижимо в этом коде:**
- **starlette 0.41.3** — 7 CVE. Версия **не поднимается без смены fastapi**: `fastapi==0.115.6` требует `starlette<0.42.0,>=0.40.0` (проверено через `importlib.metadata`). Значимые: `CVE-2026-48818` (HIGH, SSRF/кража NTLM через UNC-пути в **StaticFiles на Windows**, исправлено в 1.1.0) — код монтирует StaticFiles (`main.py:322`), а разработка ведётся на Windows; `CVE-2025-62727` (HIGH, O(n²) DoS через Range в `FileResponse`, 0.49.1); `CVE-2026-48710` (Host-header, 1.0.1).
  **Честно: обе воспроизвести в этой конфигурации не удалось.** UNC — пять векторов (`//127.0.0.1/share/x`, `//localhost/C$/Windows/win.ini`, `///…`, `/%2f%2f…`, `/..//…`), все 404. Range — до 2000 диапазонов в заголовке отрабатывает за 0,00 с, дальше упирается в лимит длины строки uvicorn. Считать «не эксплуатируется» нельзя: это конфигурация, а не исправление.

**Присутствует, но в рантайме недостижимо:**
- **Pillow 11.0.0** — 17 CVE (CVE-2026-59199, -59205, -54058, -42311, -25990 и др., исправления в 12.1.1–12.3.0). Все по **чтению** изображений (PSD/TGA/FITS/PCF/JPEG2000/PDF) или по `Image.new`/`paste`/`crop`/`RankFilter`. Код только **пишет** PNG из numpy (`main.py:126-129`) и никогда не открывает пользовательские изображения. Достижимого пути нет — но 17 HIGH едут в образ и всплывут при первом же сканировании реестра у заказчика.

**Отсутствие lock-файла — отдельная проблема:**
- Транзитивные зависимости не закреплены. `uvicorn[standard]==0.34.0` требует лишь `h11>=0.8`. У `h11 0.14.0` есть `CVE-2025-43859` (**CRITICAL**, request smuggling через Chunked-Encoding). Сегодня pip резолвит `h11 0.16.0` (исправлено) — но это везение расписания, а не гарантия: образ **невоспроизводим**, две сборки одного Dockerfile дают разный набор зависимостей.
- `pipeline/requirements.txt` использует `>=` во всех трёх строках. `earthengine-api` тянет `requests` (CVE-2024-47081 — утечка `.netrc`) и `urllib3` (6 CVE). На рантайм не влияет, но это путь, по которому в среду попадают учётные данные GEE.

Чисто: fastapi 0.115.6, uvicorn 0.34.0, **numpy 2.2.0**, scipy 1.15.0, pydantic, anyio, PyYAML, websockets, httptools.

## M-5. Нет ни одного ограничителя ресурсов на всей цепочке

- `docker-compose.yml` — нет `mem_limit`, `cpus`, `pids_limit`, `read_only`.
- `Dockerfile:21` — uvicorn без `--limit-concurrency`, `--limit-max-requests`, `--timeout-keep-alive`. Таймаута запроса у uvicorn нет **вообще** — запрос из H-4 держит воркер часами.
- Нет rate-limiting, нет обратного прокси.
- `HEALTHCHECK` (`Dockerfile:18-19`) считает контейнер здоровым, пока `/api/health` возвращает 200. Но `main.py:60-63` возвращает **200 с `"status":"degraded"`**, когда модель не загрузилась. Контейнер без модели рапортует «healthy».

---

# НИЗКИЙ РИСК / ПРОВЕРЕНО ЧИСТО

**Обход каталога через StaticFiles — не воспроизводится.** 15 векторов, в том числе сырым сокетом мимо нормализации httpx (`/../backend/app/main.py`, `/..%2F..%2F…`, `/%2e%2e%2f…`, `/..%5c..%5c…`, `/....//....//…`, `/%252e%252e/…`, `/vendor/../../../../backend/requirements.txt`) — все 404. Защита целиком лежит на `commonpath`-проверке в `starlette.staticfiles.lookup_path`, своей проверки в коде нет; символических ссылок в `frontend/static/` нет.

**`numpy.load` — безопасен, но код стоит рядом с ловушкой.** `model.py:64` вызывает `np.load(bundle_path)` **без** `allow_pickle`, а начиная с numpy 1.16.3 умолчание — `False`. Проверено прямой атакой: npz с `drying_level.npy`, содержащим `__reduce__ → os.system('echo PWNED_BY_NPZ')`:
```
np.load(p)['drying_level']                  → ValueError: Object arrays cannot be loaded when allow_pickle=False
np.load(p, allow_pickle=True)['…']          → PWNED_BY_NPZ   (RCE подтверждён)
```
Опасность в формулировке самой numpy: на мусорном `fit.npz` (H-2) выдаётся `ValueError: This file contains pickled (object) data. If you trust the file you can load it unsafely using the allow_pickle= keyword`. Разработчик, чинящий H-2 по подсказке из сообщения, получает RCE из файла, который по H-1 и так никем не заверен. Стоит зафиксировать `allow_pickle=False` явно — как комментарий о намерении, а не как изменение поведения.

**Фронтенд — чисто.** `app.js` строит DOM через `createElement`/`textContent`, `innerHTML`/`eval`/`document.write` нет ни одного. `maplibre-gl.js` вендорён локально, внешних `http(s)://` в `index.html`/`app.js`/`style.css` нет — приложение действительно не ходит наружу, включая тайлы карты. CSP отсутствует (M-3), но эксплуатировать нечем.

**`dossier.py` / `norms.py` / `07_isohypse.py` — не отслеживаются git и не подключены** к `main.py` (импортов нет). На будущее, когда досье получит HTTP-эндпоинт: `render_html` (`dossier.py:806-808`) экранирует `site_name` и `doc_title` через `html.escape(quote=True)` — верно; но `_row(label, value)` (`dossier.py:569`) экранирует только `label`, `value` по контракту принимает сырой HTML. Сейчас все вызывающие подставляют `_esc`/`_fmt`, при подключении к HTTP это надо перепроверить. Также `sys.path.insert(0, …)` в `dossier.py:262` и `:284` — импорт-хайджек низкой значимости (каталог собственный).

**Тесты.** 20 тестов проверяют свойства модели и один сценарий отсутствия артефакта. Ни один не покрывает: граничные значения параметров (M-1), повреждённый артефакт (H-2), верхнюю границу `steps` (H-4), целостность `fit.npz` (H-1).

---

Ключевые файлы: `C:\Users\alnur\Documents\casp\backend\app\main.py`, `C:\Users\alnur\Documents\casp\backend\app\model.py`, `C:\Users\alnur\Documents\casp\backend\Dockerfile`, `C:\Users\alnur\Documents\casp\backend\requirements.txt`, `C:\Users\alnur\Documents\casp\docker-compose.yml`, `C:\Users\alnur\Documents\casp\pipeline\provenance.py`.