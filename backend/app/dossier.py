"""
Досье по участку побережья — подписываемый артефакт продукта.

ЗАЧЕМ. Проектная организация кладёт «динамику изменения берега (абразионные и
аккумулятивные процессы)» в состав исходных данных проекта водоохранной зоны —
Правила № 120-НҚ, п. 9 пп. 2) «по морю»; обследование по п. 8 ведётся «с учетом
прогноза изменения береговой линии водных объектов».

ФОРМУЛИРОВКА ЗДЕСЬ ВАЖНА. Прежняя редакция ссылалась на «ширину естественного
изменения берегов за десятилетний период» — это п. 16 тех же Правил, и относится
он к увеличению водоохранной ПОЛОСЫ, а полоса из продукта вырезана: при нашем
коридоре неопределённости ширина полосы 35-100 м неразрешима. Ссылка была не
просто неточной, а указывала на норму, которой продукт не удовлетворяет.

Числу в переписке никто не поверит: нужен документ, у которого видно
границы участка, дату, версию методики, отпечаток входов, коридор
неопределённости у каждой величины и перечень того, чего в нём нет. Этот модуль
собирает такой документ из УЖЕ ПОСЧИТАННЫХ артефактов data/out и data/*.

ЧТО ЗДЕСЬ НЕ СЧИТАЕТСЯ ЗАНОВО. Смещение по сегментам считает pipeline/06_shift.py;
досье только выбирает сегменты по границам участка и агрегирует их. Пересчёт
здесь означал бы вторую реализацию оценщика, и две реализации разошлись бы.

ПОЧЕМУ АГРЕГАТЫ ИДУТ С ДВУМЯ РАЗНЫМИ ИНТЕРВАЛАМИ. У медианы и p90 по участку два
независимых источника разброса: (1) неопределённость измерения в каждом сегменте
— она уже посчитана в 06_shift.py как shift_ci95_m по остаткам тренда; (2)
разброс между сегментами — участок неоднороден, и медиана по горстке сегментов
сама по себе неустойчива. Первый показываем как типичный интервал сегмента,
второй — как непараметрический интервал порядковой статистики (биномиальный,
без предположения о форме распределения; распределение смещений сильно скошено,
и нормальность здесь предполагать нельзя).

ДЕГРАДАЦИЯ, А НЕ ПАДЕНИЕ. Реестра норм (backend/app/norms.py) может ещё не быть,
паспорта сборки может не быть, каталог масок в поставку не входит. В каждом
таком случае раздел выводится с явной пометкой об отсутствии источника: досье
без раздела «правовая привязка» подписывать можно, досье с выдуманной нормой —
нельзя.

Использование:
    from backend.app.dossier import build_dossier, render_html
    data = build_dossier((52.0, 45.6, 53.0, 46.3), site_name="Участок ...")
    html_text = render_html(data)

Или из командной строки (проверка на реальных данных):
    python backend/app/dossier.py --bbox 52.0 45.6 53.0 46.3 --out /tmp/d.html
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from string import Template

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
OUT_DIR = DATA_DIR / "out"
RAW_DIR = DATA_DIR / "raw"
TEMPLATE_PATH = ROOT / "backend" / "templates" / "dossier.html"

# Средний радиус Земли (IUGG). Площадь участка считается по сферической формуле:
# участок задан прямоугольником в WGS-84, и на широте 45° разница «плоской»
# и сферической площади уже заметна, а площадь попадает в шапку документа.
EARTH_RADIUS_M = 6371008.8

# Минимальное число значимых сегментов, при котором агрегат по участку вообще
# имеет смысл. Медиана по одному-двум сегментам — это не медиана, а пересказ.
MIN_SEGMENTS_FOR_STATS = 3

# Уровень доверия интервалов. Совпадает с 06_shift.py (там 1,96 * SE наклона),
# чтобы два интервала в одном документе не означали разное.
CONFIDENCE = 0.95

# Язык документа. Казахский и английский предусмотрены структурно (ключи есть,
# переключатель работает), но не заполнены: выдумывать перевод юридических
# формулировок нельзя, их даёт только реестр норм.
SUPPORTED_LANGS = ("ru", "kk", "en")
DEFAULT_LANG = "ru"
LABELS: dict[str, dict[str, str]] = {
    "ru": {
        "doc_title": "Досье участка побережья: измеренное смещение береговой линии",
        "site_unnamed": "Участок задан прямоугольником в WGS-84",
    },
    # Заполняется только вместе с проверенным переводом. Пустой словарь означает
    # откат на русский с явной пометкой в документе, а не пустые строки в вёрстке.
    "kk": {},
    "en": {},
}


# --- вспомогательное: числа и форматирование --------------------------------
def _fmt(value: float | None, digits: int = 1) -> str:
    """Число в русской типографике: запятая, неразрывный пробел в разрядах."""
    if value is None or (isinstance(value, float) and not math.isfinite(value)):
        return "—"
    text = f"{value:,.{digits}f}".replace(",", " ").replace(".", ",")
    return text


def _esc(value) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _binomial_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) для X ~ Bin(n, p). Точно, через math.comb.

    Сегментов на участке — десятки, поэтому точная сумма дешевле и честнее
    нормального приближения, которое на малых n врёт именно там, где интервал
    важен.
    """
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    return sum(math.comb(n, i) * (p**i) * ((1 - p) ** (n - i)) for i in range(k + 1))


def _order_stat_ci(values_sorted: list[float], q: float) -> list[float] | None:
    """Непараметрический доверительный интервал квантиля уровня q.

    Границами служат порядковые статистики, номера которых берутся из
    биномиального распределения: количество наблюдений, попавших ниже истинного
    квантиля, распределено Bin(n, q). Форма распределения смещений не
    предполагается — она заведомо скошена.

    Возвращает None, если выборки не хватает, чтобы интервал вообще замкнулся:
    лучше отсутствие интервала, чем интервал, который не покрывает заявленное.
    """
    n = len(values_sorted)
    if n < MIN_SEGMENTS_FOR_STATS:
        return None
    alpha = 1.0 - CONFIDENCE
    lower_idx = None
    upper_idx = None
    for k in range(1, n + 1):
        if _binomial_cdf(k - 1, n, q) <= alpha / 2:
            lower_idx = k
        if upper_idx is None and _binomial_cdf(k - 1, n, q) >= 1 - alpha / 2:
            upper_idx = k
    if lower_idx is None or upper_idx is None:
        return None
    return [values_sorted[lower_idx - 1], values_sorted[upper_idx - 1]]


def _quantile(values_sorted: list[float], q: float) -> float:
    """Квантиль с линейной интерполяцией — то же определение, что в 06_shift.py.

    Определение фиксируется здесь явно, потому что медиана участка и медиана по
    всей области считаются разными кусками кода и обязаны считаться одинаково.
    """
    n = len(values_sorted)
    if n == 1:
        return values_sorted[0]
    pos = q * (n - 1)
    low = math.floor(pos)
    high = math.ceil(pos)
    if low == high:
        return values_sorted[int(pos)]
    return values_sorted[low] + (pos - low) * (values_sorted[high] - values_sorted[low])


def _bbox_area_km2(lon_min: float, lat_min: float, lon_max: float, lat_max: float) -> float:
    """Площадь прямоугольника на сфере: R² * Δλ * (sin φ2 − sin φ1)."""
    d_lon = math.radians(lon_max - lon_min)
    area_m2 = (
        EARTH_RADIUS_M**2 * d_lon * (math.sin(math.radians(lat_max)) - math.sin(math.radians(lat_min)))
    )
    return area_m2 / 1e6


def _sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


# --- чтение артефактов ------------------------------------------------------
def _load_shift() -> dict:
    path = OUT_DIR / "shift.geojson"
    if not path.exists():
        raise FileNotFoundError(
            f"нет артефакта {path}: соберите его командой python pipeline/06_shift.py"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _load_levels() -> dict[int, dict]:
    """Ряд уровня из data/level_annual.csv.

    Берём именно осреднённый по летнему окну уровень (level_m): маски собраны
    по летнему окну, и годовое среднее к ним не относится — расхождение
    систематическое, а не шумовое.
    """
    path = DATA_DIR / "level_annual.csv"
    if not path.exists():
        return {}
    rows = [line for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    out: dict[int, dict] = {}
    for row in csv.DictReader(rows):
        out[int(row["year"])] = {
            "level_m": float(row["level_m"]),
            "level_std_m": float(row["std_m"]),
            "altimetry_passes": int(row["n_obs"]),
            "used_for_training": row["used_for_training"] == "1",
        }
    return out


def _load_scene_counts(grid_shape: list[int] | None) -> tuple[dict[int, int], str | None]:
    """Число летних сцен по годам из индекса каталога масок.

    Каталогов масок в data/raw может лежать несколько (прогоны на разных
    областях). Выбираем не по имени, а по совпадению формы растра с сеткой
    артефакта: имя каталога — соглашение, форма — факт.

    Каталог масок в поставку приложения не входит (десятки мегабайт, .gitignore),
    поэтому отсутствие индекса — штатная ситуация, а не ошибка.
    """
    if not RAW_DIR.exists():
        return {}, "каталог сырых данных недоступен: число сцен по годам не приводится"

    fallback: dict[int, int] = {}
    for index_path in sorted(RAW_DIR.glob("*/index.json")):
        try:
            raw = json.loads(index_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        counts = {
            int(year): int(item["scenes"])
            for year, item in raw.items()
            if isinstance(item, dict) and "scenes" in item
        }
        if not counts:
            continue
        shapes = {tuple(item["shape"]) for item in raw.values() if isinstance(item, dict) and "shape" in item}
        if grid_shape is not None and tuple(grid_shape) in shapes:
            return counts, None
        fallback = fallback or counts

    if fallback:
        return {}, (
            "индекс масок найден, но его сетка не совпадает с сеткой артефакта — "
            "число сцен по годам не приводится, чтобы не подставить чужой прогон"
        )
    return {}, "индекс каталога масок недоступен: число сцен по годам не приводится"


def _provenance(model=None) -> dict:
    """Паспорт сборки через backend/app/model.py, метод provenance().

    Модель грузит растры целиком, поэтому вызывающий (например, FastAPI со своим
    синглтоном) может передать уже созданный экземпляр. Отсутствие артефакта —
    не ошибка досье: смещение лежит в отдельном файле и читается без модели.
    """
    if model is not None:
        return model.provenance()
    try:
        try:
            from .model import Tayaz  # пакетный импорт: uvicorn backend.app.main
        except ImportError:  # запуск файлом: python backend/app/dossier.py
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from model import Tayaz  # type: ignore[no-redef]
        return Tayaz().provenance()
    except (FileNotFoundError, ImportError, KeyError, ValueError) as exc:
        return {
            "available": False,
            "note": f"паспорт сборки недоступен: {exc}",
        }


def _load_legal() -> dict:
    """Раздел «Правовая привязка» из реестра норм.

    Реестр (backend/app/norms.py + data/norms.json) ведётся отдельно. Его может
    не быть — тогда раздел выводится с пометкой. Цитата без статьи и редакции в
    документ не попадает ни при каких условиях: сослаться на неё нельзя, а
    выглядеть она будет как ссылка.
    """
    try:
        try:
            from .norms import registry
        except ImportError:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from norms import registry  # type: ignore[no-redef]
        # Только verified: досье подписывают, и норма со статусом «похоже, что
        # так» в подписываемом документе неотличима от проверенной.
        records = [norm.as_dict() for norm in registry().verified_only()]
    except Exception as exc:  # noqa: BLE001 — реестра может не быть в любой форме
        return {
            "available": False,
            "note": "реестр норм недоступен",
            "reason": f"{type(exc).__name__}: {exc}",
            "norms": [],
            "incomplete_count": 0,
        }

    # Место в акте обязательно, но называется оно по-разному: у кодекса это
    # статья, у утверждённых приказом Правил — пункт. Прежняя редакция требовала
    # именно "article" и потому молча выбрасывала оба пункта Правил № 120-НҚ —
    # то есть ровно ту норму, которая делает продукт нужным (п. 8 и п. 9 пп. 2).
    # Ошибка была невидима: запись просто попадала в счётчик неполных.
    required = ("act", "text_ru", "revision")
    complete, incomplete = [], 0
    for item in records or []:
        if not isinstance(item, dict):
            incomplete += 1
            continue
        has_place = bool(
            str(item.get("article") or "").strip()
            or str(item.get("paragraph") or "").strip()
        )
        if has_place and all(str(item.get(field) or "").strip() for field in required):
            complete.append(
                {
                    "id": item.get("id"),
                    "act": item.get("act"),
                    "article": item.get("article"),
                    "paragraph": item.get("paragraph"),
                    # Готовая ссылка из реестра, а не сборка на месте: иначе
                    # кодекс и Правила цитировались бы в разных форматах.
                    "citation": item.get("citation"),
                    "text_ru": item.get("text_ru"),
                    "url": item.get("url"),
                    "revision": item.get("revision"),
                    "verification_status": item.get("verification_status"),
                }
            )
        else:
            incomplete += 1

    return {
        "available": True,
        "note": None if complete else "в реестре нет ни одной полной записи",
        "norms": complete,
        "incomplete_count": incomplete,
    }


# --- постоянные разделы -----------------------------------------------------
# Перечень ограничений — обязательная часть документа. Он идёт от продукта, а не
# от данных, поэтому лежит константой: список не должен незаметно похудеть от
# того, что в конкретном участке чего-то не оказалось.
LIMITS_RU = [
    "Ноль абсолютных вертикальных измерений: все проверки модели относительные. "
    "Смещение измерено как разность двух положений уреза, в разности высотный "
    "датум сокращается — но абсолютная отметка и высотная система при этом не "
    "определяются и в досье не приводятся.",
    "Нет геометрии черты населённых пунктов: изъятия и особые режимы, привязанные "
    "к границам населённых пунктов, в досье не учтены.",
    "Нет кадастровых границ земельных участков: сопоставление с землепользованием "
    "не выполнялось.",
    "Шаг расчётной сетки 120 м соответствует масштабам мельче 1:100 000 и не "
    "обеспечивает точность крупномасштабной съёмки (1:25 000 / 1:10 000). Продукт "
    "скрининговый и обосновывающий.",
    "Маска текущего (неполного) сезона непригодна для расчёта площадей: в оценку "
    "входят только полные летние окна наблюдений, состав годов указан в разделе 2.",
    "Сегменты, у которых доверительный интервал шире самой оценки, помечены как "
    "незначимые, и их величина не выдаётся как измерение и не входит в агрегаты "
    "по участку.",
    "Предвычисление выполнено в Google Earth Engine по некоммерческой лицензии — "
    "как исследовательское. Передача артефактов заказчику требует переноса "
    "выпечки на лицензионно чистый путь.",
]

LIMITS_STATEMENT_RU = (
    "Документ не является основанием для выноса границы в натуру и не заменяет "
    "инженерные изыскания."
)

# Источники, от которых зависят числа именно этого документа. Соответствуют
# data/sources.md; лицензия указана у каждого, потому что часть из них требует
# атрибуции в производных материалах.
SOURCES_RU = [
    {
        "name": "Landsat Collection 2 Level-2 (LT05/LE07/LC08/LC09)",
        "role": "годовые водные маски по летнему окну (1 июня — 15 сентября), "
        "обработка в Google Earth Engine",
        "license": "public domain (USGS/NASA); продукт содержит модифицированные данные Landsat",
        "url": None,
    },
    {
        "name": "DAHITI (DGFI-TUM), спутниковая альтиметрия уровня Каспия",
        "role": "ряд уровня моря по годам, осреднённый по летнему окну",
        "license": "открытая публикация с обязательной атрибуцией DAHITI; "
        "первоисточник: Schwatke C., Dettmering D., Bosch W., Seitz F. (2015), "
        "Hydrol. Earth Syst. Sci. 19, 4345–4364",
        "url": "https://doi.org/10.5194/hess-19-4345-2015",
    },
]


# --- сборка данных ----------------------------------------------------------
def build_dossier(
    bbox: tuple[float, float, float, float],
    *,
    site_name: str | None = None,
    lang: str = DEFAULT_LANG,
    model=None,
) -> dict:
    """Данные досье по участку. Пригодны и для JSON API, и для render_html().

    bbox — (lon_min, lat_min, lon_max, lat_max) в WGS-84.

    Сегмент относится к участку, если его центр попал внутрь прямоугольника.
    Правило указано в самом документе: сегмент — квадрат со стороной segment_km,
    и краевые сегменты частично выходят за границу участка.
    """
    lon_min, lat_min, lon_max, lat_max = (float(v) for v in bbox)
    if lon_min >= lon_max or lat_min >= lat_max:
        raise ValueError(
            "границы участка заданы неверно: ожидается (lon_min, lat_min, lon_max, lat_max) "
            f"с lon_min < lon_max и lat_min < lat_max, получено {bbox}"
        )

    lang_note = None
    if lang not in SUPPORTED_LANGS:
        raise ValueError(f"язык {lang!r} не поддерживается; допустимо: {SUPPORTED_LANGS}")
    if not LABELS.get(lang):
        lang_note = (
            f"Документ сформирован на русском языке: перевод на «{lang}» не выполнен. "
            "Юридические формулировки переводятся только вместе с проверенным "
            "переводом нормы, машинный перевод здесь недопустим."
        )
        lang = DEFAULT_LANG
    labels = LABELS[lang]

    shift = _load_shift()
    summary = shift.get("summary", {})
    features = shift.get("features", [])

    segments = []
    for feature in features:
        props = feature["properties"]
        # Геометрия сегмента — полигон ячейки, поэтому точка отбора берётся из
        # свойства centroid, а не из geometry.coordinates. Прежняя редакция
        # распаковывала координаты полигона как пару чисел и падала на первом же
        # сегменте: досье писалось под слой с точечной геометрией.
        centroid = props.get("centroid")
        if not centroid or len(centroid) != 2:
            continue
        lon, lat = float(centroid[0]), float(centroid[1])
        if not (lon_min <= lon <= lon_max and lat_min <= lat <= lat_max):
            continue
        significant = bool(props.get("significant"))
        segments.append(
            {
                "lon": lon,
                "lat": lat,
                # У незначимого сегмента величина не публикуется как измерение:
                # интервал шире оценки, знак смещения не различим.
                "shift_m": props["shift_m"] if significant else None,
                "ci95_m": props.get("shift_ci95_m"),
                "rate_m_per_year": props.get("rate_m_per_year") if significant else None,
                "span_years": props.get("span_years"),
                "years_used": props.get("years"),
                "year_from": props.get("year_from"),
                "year_to": props.get("year_to"),
                "significant": significant,
                "note": None
                if significant
                else "доверительный интервал шире оценки — сегмент не даёт значимого ответа",
            }
        )
    segments.sort(key=lambda s: (-s["lat"], s["lon"]))

    measured = sorted(s["shift_m"] for s in segments if s["significant"])
    cis = sorted(s["ci95_m"] for s in segments if s["significant"] and s["ci95_m"] is not None)

    headline: dict = {
        "window_years": summary.get("window_years"),
        "segment_km": summary.get("segment_km"),
        "segments_in_site": len(segments),
        "segments_significant": len(measured),
        "significant_fraction": round(len(measured) / len(segments), 3) if segments else None,
        # Единица берётся из артефакта, а не из константы: пролёт ряда равен
        # числу лет между первым и последним годом окна и десятилетием быть не
        # обязан — сейчас это 9 лет.
        "unit": (
            f"м за {summary.get('span_years')} лет"
            if summary.get("span_years")
            else "м за окно наблюдений"
        ),
        "median": None,
        "p90": None,
        "max": None,
        "typical_segment_ci95_m": round(_quantile(cis, 0.5), 1) if cis else None,
        "insufficient": None,
    }

    if len(measured) < MIN_SEGMENTS_FOR_STATS:
        headline["insufficient"] = (
            f"в границах участка {len(measured)} значимых сегментов — меньше "
            f"{MIN_SEGMENTS_FOR_STATS}, агрегаты по участку не рассчитываются. "
            "Пользуйтесь посегментными значениями."
        )
    else:
        for key, q in (("median", 0.5), ("p90", 0.9)):
            headline[key] = {
                "value_m": round(_quantile(measured, q), 1),
                "spread_ci95_m": [round(v, 1) for v in (_order_stat_ci(measured, q) or [])] or None,
            }
        top = max(
            (s for s in segments if s["significant"]),
            key=lambda s: s["shift_m"],
        )
        headline["max"] = {
            "value_m": round(top["shift_m"], 1),
            # У максимума интервала «между сегментами» не бывает: это одно
            # наблюдение. Показываем его собственную неопределённость измерения.
            "segment_ci95_m": round(top["ci95_m"], 1) if top["ci95_m"] is not None else None,
            "at_lonlat": [top["lon"], top["lat"]],
        }

    provenance = _provenance(model)

    # Форма растра нужна, чтобы выбрать индекс масок ТОГО ЖЕ прогона (в data/raw
    # может лежать несколько каталогов с разных областей). В паспорте сборки её
    # нет, зато она есть в fit_meta.json.
    grid_shape = None
    meta_path = OUT_DIR / "fit_meta.json"
    if meta_path.exists():
        try:
            fit_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            grid_shape = [int(fit_meta["height"]), int(fit_meta["width"])]
        except (OSError, ValueError, KeyError):
            grid_shape = None

    levels = _load_levels()
    scenes, scenes_note = _load_scene_counts(grid_shape)
    window = summary.get("window_years") or []
    series_years = (
        list(range(int(window[0]), int(window[1]) + 1)) if len(window) == 2 else sorted(levels)
    )
    series_rows = [
        {
            "year": year,
            "scenes": scenes.get(year),
            "level_m": levels.get(year, {}).get("level_m"),
            "level_std_m": levels.get(year, {}).get("level_std_m"),
            "altimetry_passes": levels.get(year, {}).get("altimetry_passes"),
        }
        for year in series_years
    ]
    series_notes = [
        "Уровень моря — среднее по летнему окну наблюдений (1 июня — 15 сентября) "
        "в шкале альтиметрии DAHITI. Это НЕ Балтийская система высот; ряд "
        "используется только для отбора и датировки наблюдений, в измеренное "
        "смещение его абсолютные значения не входят.",
        "Число сцен — количество летних сцен Landsat, вошедших в композит года.",
    ]
    if scenes_note:
        series_notes.append(scenes_note)

    return {
        "lang": lang,
        "lang_note": lang_note,
        "doc_title": labels["doc_title"],
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "site": {
            "name": site_name or labels["site_unnamed"],
            "bbox_wgs84": {
                "lon_min": lon_min,
                "lat_min": lat_min,
                "lon_max": lon_max,
                "lat_max": lat_max,
            },
            "area_km2": round(_bbox_area_km2(lon_min, lat_min, lon_max, lat_max), 1),
            "selection_rule": (
                "в участок включены сегменты, центр которых лежит внутри прямоугольника; "
                "сегмент — квадрат со стороной "
                f"{summary.get('segment_km')} км, поэтому краевые сегменты частично "
                "выходят за границу участка"
            ),
        },
        "method_version": summary.get("method_version"),
        "provenance": provenance,
        "shift": {**headline, "segments": segments},
        "series": {"rows": series_rows, "notes": series_notes},
        "legal": _load_legal(),
        "limits": {"items": list(LIMITS_RU), "statement": LIMITS_STATEMENT_RU},
        "sources": [dict(item) for item in SOURCES_RU],
        "reproduce": {
            "commands": [
                "python pipeline/01_level.py",
                "python pipeline/02_masks.py",
                "python pipeline/03_fit.py",
                "python pipeline/06_shift.py",
            ],
            "artifact": "data/out/shift.geojson",
            "artifact_sha256": _sha256(OUT_DIR / "shift.geojson"),
            "git_commit": provenance.get("git_commit"),
            "inputs_fingerprint": provenance.get("fingerprint"),
        },
    }


# --- вёрстка ----------------------------------------------------------------
def _row(label: str, value: str) -> str:
    return f"<tr><td>{_esc(label)}</td><td>{value}</td></tr>"


def _header_rows(data: dict) -> str:
    site = data["site"]
    box = site["bbox_wgs84"]
    prov = data["provenance"]
    rows = [
        _row(
            "Границы участка (WGS-84)",
            "<span class='mono'>"
            f"{box['lon_min']:.5f}, {box['lat_min']:.5f} — {box['lon_max']:.5f}, {box['lat_max']:.5f}"
            "</span>",
        ),
        _row("Площадь участка", f"{_fmt(site['area_km2'])} км²"),
        _row("Дата формирования (UTC)", _esc(data["generated_at_utc"])),
        _row("Версия методики", _esc(data["method_version"] or "не указана в артефакте")),
    ]
    if prov.get("available"):
        rows.append(
            _row("Отпечаток входных данных", f"<span class='mono'>{_esc(prov.get('fingerprint'))}</span>")
        )
        rows.append(_row("Артефакт собран (UTC)", _esc(prov.get("built_at_utc"))))
        if prov.get("git_commit"):
            rows.append(_row("Коммит кода", f"<span class='mono'>{_esc(prov['git_commit'])}</span>"))
        if prov.get("input_count") is not None:
            rows.append(_row("Число входных масок", _esc(prov["input_count"])))
    else:
        rows.append(
            _row(
                "Отпечаток входных данных",
                f"<span class='tag'>недоступен</span> {_esc(prov.get('note'))}",
            )
        )
    rows.append(_row("Правило отбора сегментов", _esc(site["selection_rule"])))
    return "\n".join(rows)


def _headline_block(data: dict) -> str:
    shift = data["shift"]
    window = shift.get("window_years") or []
    window_text = f"{window[0]}—{window[1]}" if len(window) == 2 else "—"

    parts = [
        "<p>Динамика изменения берега — смещение уреза, измеренное по сегментам "
        "побережья внутри участка (Правила № 120-НҚ, п. 9 пп. 2) «по морю»). "
        f"Окно наблюдений: {_esc(window_text)}. "
        f"Сегментов с берегом внутри участка: {shift['segments_in_site']}, "
        f"из них значимых: {shift['segments_significant']}"
        + (
            f" ({_fmt(100 * shift['significant_fraction'], 0)} %)."
            if shift["significant_fraction"] is not None
            else "."
        )
        + "</p>"
    ]

    if shift["insufficient"]:
        parts.append(f"<div class='note warn'>{_esc(shift['insufficient'])}</div>")
        return "\n".join(parts)

    def card(label: str, value_m: float, interval: str) -> str:
        return (
            "<div class='card'>"
            f"<div class='label'>{_esc(label)}</div>"
            f"<div class='value'>{_fmt(value_m)}&nbsp;м</div>"
            f"<div class='ci'>{interval}</div>"
            "</div>"
        )

    def spread(entry: dict) -> str:
        bounds = entry.get("spread_ci95_m")
        if not bounds:
            return "интервал по сегментам не рассчитан: сегментов слишком мало"
        return f"95&nbsp;%: {_fmt(bounds[0])} … {_fmt(bounds[1])}&nbsp;м (разброс по сегментам)"

    cards = [
        card("Медиана", shift["median"]["value_m"], spread(shift["median"])),
        card("p90", shift["p90"]["value_m"], spread(shift["p90"])),
        card(
            "Максимум",
            shift["max"]["value_m"],
            "95&nbsp;%: ±" + _fmt(shift["max"]["segment_ci95_m"]) + "&nbsp;м (интервал сегмента)"
            if shift["max"]["segment_ci95_m"] is not None
            else "интервал сегмента не определён",
        ),
    ]
    parts.append("<div class='cards'>" + "".join(cards) + "</div>")

    if shift["typical_segment_ci95_m"] is not None:
        parts.append(
            "<div class='note'>Типичная неопределённость измерения в одном сегменте: "
            f"±{_fmt(shift['typical_segment_ci95_m'])}&nbsp;м (медиана 95&nbsp;% интервалов по "
            "значимым сегментам). Интервалы у медианы и p90 показывают другое — разброс "
            "между сегментами участка; они рассчитаны по порядковым статистикам, без "
            "предположения о форме распределения.</div>"
        )
    parts.append(
        "<div class='note'>Величина датум-независима: она получена как разность двух "
        "положений береговой линии, при вычитании высотная система сокращается. "
        "Пересчёт между шкалой альтиметрии и Балтийской системой высот для неё не требуется "
        "и не выполняется.</div>"
    )
    return "\n".join(parts)


def _segments_table(data: dict) -> str:
    segments = data["shift"]["segments"]
    if not segments:
        return "<p>В границах участка нет сегментов побережья с достаточной длиной береговой линии.</p>"
    span = segments[0].get("span_years")
    head = (
        f"<tr><th>Центр сегмента (lon, lat)</th><th class='num'>Смещение за "
        f"{_esc(span)} лет, м</th>"
        "<th class='num'>95&nbsp;% интервал, ±м</th><th class='num'>Темп, м/год</th>"
        "<th class='num'>Лет</th><th>Статус</th></tr>"
    )
    rows = []
    for seg in segments:
        value = _fmt(seg["shift_m"]) if seg["significant"] else "не измерено"
        status = "измерено" if seg["significant"] else _esc(seg["note"])
        rows.append(
            "<tr>"
            f"<td class='mono'>{seg['lon']:.5f}, {seg['lat']:.5f}</td>"
            f"<td class='num'>{value}</td>"
            f"<td class='num'>{_fmt(seg['ci95_m'])}</td>"
            f"<td class='num'>{_fmt(seg['rate_m_per_year'], 1)}</td>"
            f"<td class='num'>{_esc(seg['years_used'])}</td>"
            f"<td>{status}</td>"
            "</tr>"
        )
    return "<table>" + head + "".join(rows) + "</table>"


def _series_table(data: dict) -> str:
    rows = data["series"]["rows"]
    if not rows:
        return "<p>Ряд наблюдений недоступен.</p>"
    head = (
        "<tr><th>Год</th><th class='num'>Сцен Landsat</th><th class='num'>Уровень моря, м (DAHITI)</th>"
        "<th class='num'>СКО уровня, м</th><th class='num'>Проходов альтиметрии</th></tr>"
    )
    body = "".join(
        "<tr>"
        f"<td class='num'>{row['year']}</td>"
        f"<td class='num'>{_esc(row['scenes']) if row['scenes'] is not None else '—'}</td>"
        f"<td class='num'>{_fmt(row['level_m'], 3)}</td>"
        f"<td class='num'>{_fmt(row['level_std_m'], 3)}</td>"
        f"<td class='num'>{_esc(row['altimetry_passes']) if row['altimetry_passes'] is not None else '—'}</td>"
        "</tr>"
        for row in rows
    )
    return "<table>" + head + body + "</table>"


def _series_notes(data: dict) -> str:
    return "".join(f"<div class='note'>{_esc(note)}</div>" for note in data["series"]["notes"])


def _legal_block(data: dict) -> str:
    legal = data["legal"]
    if not legal["available"]:
        return (
            "<div class='note warn'><b>Реестр норм недоступен.</b> Раздел «Правовая привязка» "
            "не заполнен: цитаты норм берутся только из реестра "
            "(<span class='mono'>data/norms.json</span>), выдержки по памяти в подписываемый "
            f"документ не помещаются. Причина: {_esc(legal.get('reason'))}</div>"
        )
    if not legal["norms"]:
        return (
            "<div class='note warn'>Реестр норм доступен, но не содержит ни одной записи, "
            "пригодной для цитирования (нужны акт, статья, редакция и текст). "
            f"Записей отклонено: {legal['incomplete_count']}.</div>"
        )

    blocks = []
    for norm in legal["norms"]:
        url = norm.get("url")
        link = f" · <a href='{_esc(url)}'>{_esc(url)}</a>" if url else ""
        tail = [f"редакция: {_esc(norm['revision'])}"]
        if norm.get("verification_status"):
            tail.append(f"статус проверки: {_esc(norm['verification_status'])}")
        if norm.get("id"):
            tail.append(f"идентификатор в реестре: <span class='mono'>{_esc(norm['id'])}</span>")
        blocks.append(
            "<div class='norm'>"
            # Готовая ссылка из реестра, если она есть: у кодекса и у Правил
            # разные единицы деления (статья против пункта), и склеивать их
            # здесь значило бы держать вторую реализацию цитирования.
            f"<div class='head'>{_esc(norm.get('citation') or norm['act'])}</div>"
            f"<blockquote>{_esc(norm['text_ru'])}</blockquote>"
            f"<div class='tail'>{' · '.join(tail)}{link}</div>"
            "</div>"
        )
    if legal["incomplete_count"]:
        blocks.append(
            f"<div class='note'>Записей реестра пропущено как неполные (нет акта, места "
            f"в акте, редакции или текста): {legal['incomplete_count']}.</div>"
        )
    return "\n".join(blocks)


def _limits_items(data: dict) -> str:
    return "\n".join(f"<li>{_esc(item)}</li>" for item in data["limits"]["items"])


def _sources_items(data: dict) -> str:
    items = []
    for source in data["sources"]:
        url = source.get("url")
        link = f" <a href='{_esc(url)}'>{_esc(url)}</a>" if url else ""
        items.append(
            f"<li><b>{_esc(source['name'])}</b> — {_esc(source['role'])}. "
            f"Лицензия и атрибуция: {_esc(source['license'])}.{link}</li>"
        )
    return "\n".join(items)


def _reproduce_rows(data: dict) -> str:
    repro = data["reproduce"]
    commands = "<br>".join(f"<span class='mono'>{_esc(cmd)}</span>" for cmd in repro["commands"])
    rows = [
        _row("Команды пересборки", commands),
        _row("Артефакт", f"<span class='mono'>{_esc(repro['artifact'])}</span>"),
        _row(
            "SHA-256 артефакта",
            f"<span class='mono'>{_esc(repro['artifact_sha256'] or 'недоступен')}</span>",
        ),
        _row(
            "Отпечаток входов",
            f"<span class='mono'>{_esc(repro['inputs_fingerprint'] or 'недоступен')}</span>",
        ),
        _row("Коммит кода", f"<span class='mono'>{_esc(repro['git_commit'] or 'недоступен')}</span>"),
    ]
    return "\n".join(rows)


def render_html(data: dict) -> str:
    """HTML документа из словаря build_dossier(). Без внешних зависимостей."""
    if not TEMPLATE_PATH.exists():
        raise FileNotFoundError(f"нет шаблона {TEMPLATE_PATH}")
    template = Template(TEMPLATE_PATH.read_text(encoding="utf-8"))
    return template.substitute(
        doc_title=_esc(data["doc_title"]),
        site_name=_esc(data["site"]["name"]),
        header_rows=_header_rows(data),
        headline_block=_headline_block(data),
        segments_table=_segments_table(data),
        series_table=_series_table(data),
        series_notes=_series_notes(data),
        legal_block=_legal_block(data),
        limits_items=_limits_items(data),
        limits_statement=_esc(data["limits"]["statement"]),
        sources_items=_sources_items(data),
        reproduce_rows=_reproduce_rows(data),
        lang_note=_esc(
            data["lang_note"] or "Язык документа: русский."
        ),
    )


def build_dossier_html(
    bbox: tuple[float, float, float, float],
    *,
    site_name: str | None = None,
    lang: str = DEFAULT_LANG,
    model=None,
) -> str:
    """Досье сразу в HTML — для эндпоинта, отдающего документ."""
    return render_html(build_dossier(bbox, site_name=site_name, lang=lang, model=model))


def main() -> int:
    parser = argparse.ArgumentParser(description="Досье по участку побережья")
    parser.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        required=True,
        metavar=("LON_MIN", "LAT_MIN", "LON_MAX", "LAT_MAX"),
    )
    parser.add_argument("--name", default=None, help="название участка в шапке")
    parser.add_argument("--out", default=None, help="куда записать HTML")
    parser.add_argument("--json", action="store_true", help="вывести словарь данных, а не HTML")
    args = parser.parse_args()

    data = build_dossier(tuple(args.bbox), site_name=args.name)
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=1))
        return 0

    page = render_html(data)
    if args.out:
        Path(args.out).write_text(page, encoding="utf-8")
        print(f"записано: {args.out} ({len(page)} символов)")
    else:
        print(page)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
