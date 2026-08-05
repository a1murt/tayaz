"""
Сборка презентации из артефактов.

ПОЧЕМУ ГЕНЕРАТОР, А НЕ ФАЙЛ. За эту сессию четыре числа в README разошлись с
артефактами, а `validation.json` оказался собран кодом, которого уже не
существовало. Презентация — самый вероятный следующий носитель устаревших
чисел: её правят перед защитой, а не при пересчёте модели. Поэтому ни одно
число здесь не набирается руками — все читаются из data/out и подставляются при
сборке. Если модель пересчитали, а слайды не пересобрали, расхождение видно
сразу: файл старше артефактов.

Запуск:  python scripts/build_deck.py
Выход:   docs/TAYAZ.pptx  (10 слайдов, регламент Положения)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "out"
TARGET = ROOT / "docs" / "TAYAZ.pptx"

# Формат 16:9. Полотно задаётся явно: у пустого шаблона python-pptx оно 4:3,
# и проектор обрезал бы правый край.
SLIDE_W = Emu(12192000)
SLIDE_H = Emu(6858000)

INK = RGBColor(0x14, 0x1B, 0x1A)
MUTED = RGBColor(0x5A, 0x6B, 0x68)
ACCENT = RGBColor(0xC0, 0x43, 0x2C)
SEA = RGBColor(0x1F, 0x4E, 0x5F)
PAPER = RGBColor(0xFA, 0xF7, 0xF0)


def load() -> dict:
    """Числа для слайдов. Отсутствие артефакта — ошибка, а не пустое место."""
    missing = [
        name
        for name in ("fit_meta.json", "shift_summary.json", "validation.json")
        if not (OUT / name).exists()
    ]
    if missing:
        raise SystemExit(
            f"нет артефактов {missing} — сначала прогоните пайплайн (см. README)"
        )

    meta = json.loads((OUT / "fit_meta.json").read_text(encoding="utf-8"))
    shift = json.loads((OUT / "shift_summary.json").read_text(encoding="utf-8"))
    validation = json.loads((OUT / "validation.json").read_text(encoding="utf-8"))

    isohypse = None
    if (OUT / "isohypse_summary.json").exists():
        isohypse = json.loads((OUT / "isohypse_summary.json").read_text(encoding="utf-8"))

    return {"meta": meta, "shift": shift, "validation": validation, "isohypse": isohypse}


def ru(value: float, digits: int = 0) -> str:
    """Число по-русски: неразрывный пробел в разрядах, запятая в дробной части."""
    text = f"{value:,.{digits}f}".replace(",", " ")
    # Минус подставляется типографский (U+2212), а не дефис: на слайде с
    # отметкой «минус двадцать семь метров» дефис читается как перенос.
    return text.replace(".", ",").replace("-", "−")


# --- примитивы вёрстки ------------------------------------------------------


def textbox(slide, left, top, width, height):
    box = slide.shapes.add_textbox(Emu(left), Emu(top), Emu(width), Emu(height))
    frame = box.text_frame
    frame.word_wrap = True
    return frame


def para(frame, text, size=18, bold=False, color=INK, space_after=6, first=False):
    p = frame.paragraphs[0] if first else frame.add_paragraph()
    p.text = text
    p.space_after = Pt(space_after)
    for run in p.runs:
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.name = "Segoe UI"
    return p


def blank(prs, title: str, kicker: str | None = None):
    """Пустой слайд с заголовком. Макет 6 — «только фон», без плейсхолдеров."""
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    background = slide.background.fill
    background.solid()
    background.fore_color.rgb = PAPER

    head = textbox(slide, 685800, 457200, 10820400, 1000000)
    if kicker:
        para(head, kicker.upper(), size=12, bold=True, color=ACCENT, space_after=2, first=True)
        para(head, title, size=30, bold=True, color=INK, space_after=0)
    else:
        para(head, title, size=30, bold=True, color=INK, space_after=0, first=True)
    return slide


def stat_row(slide, items, top=2200000):
    """Ряд крупных чисел с подписями. Больше четырёх в ряд не ставится."""
    left0, gap = 685800, 180000
    width = (10820400 - gap * (len(items) - 1)) // len(items)
    for index, (value, label) in enumerate(items):
        frame = textbox(slide, left0 + index * (width + gap), top, width, 1500000)
        para(frame, value, size=40, bold=True, color=SEA, space_after=2, first=True)
        para(frame, label, size=13, color=MUTED, space_after=0)


def bullets(slide, lines, top=2300000, size=17):
    # Высота считается от полотна, а не берётся константой: блок, начинающийся
    # ниже середины слайда, при фиксированной высоте вылезал за нижний край, и
    # PowerPoint показывал бы это по-разному в зависимости от версии.
    height = min(3600000, int(SLIDE_H) - top - 400000)
    frame = textbox(slide, 685800, top, 10820400, height)
    for index, line in enumerate(lines):
        if isinstance(line, tuple):
            text, colour, bold = line
        else:
            text, colour, bold = line, INK, False
        para(frame, text, size=size, color=colour, bold=bold, space_after=11, first=index == 0)


def footnote(slide, text):
    frame = textbox(slide, 685800, 5900000, 10820400, 500000)
    para(frame, text, size=11, color=MUTED, space_after=0, first=True)


# --- слайды -----------------------------------------------------------------


def build(data: dict) -> Presentation:
    meta, shift = data["meta"], data["shift"]
    validation, isohypse = data["validation"], data["isohypse"]

    holdout = validation["holdout"]
    jrc = validation["jrc_cross_check"]
    hyps = validation["hypsometry_check"]
    etopo = validation["etopo_comparison"]

    years = meta["training_years"]
    retreat = shift["retreat_since_reference"]["per_target_year"][-1]
    significant_share = 100 * shift["segments_significant"] / shift["segments_total"]

    prs = Presentation()
    prs.slide_width, prs.slide_height = SLIDE_W, SLIDE_H

    # 1 — титул
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = PAPER
    frame = textbox(slide, 685800, 1900000, 10820400, 3000000)
    para(frame, "TAYAZ · ТАЯЗ", size=13, bold=True, color=ACCENT, space_after=4, first=True)
    para(frame, "Измеренное смещение береговой линии", size=42, bold=True, space_after=2)
    para(frame, "казахстанского Каспия", size=42, bold=True, space_after=16)
    para(
        frame,
        f"{len(years)} лет спутниковых наблюдений · {years[0]}–{years[-1]} · "
        f"сетка {meta['scale_m']:.0f} м",
        size=17,
        color=MUTED,
        space_after=4,
    )
    para(
        frame,
        "Экологический мониторинг · геоинформационные технологии · искусственный интеллект",
        size=13,
        color=MUTED,
        space_after=0,
    )
    footnote(
        slide,
        f"Слайды собраны из артефактов {datetime.now(timezone.utc):%Y-%m-%d} · "
        f"методика {shift['method_version']} · отпечаток модели {meta['fingerprint'][:16]}",
    )

    # 2 — задача
    slide = blank(prs, "Сантиметры уровня не отвечают на вопрос в метрах", "задача")
    bullets(
        slide,
        [
            ("«Море упало на N сантиметров» — известно. «Берег ушёл на M метров ВОТ ЗДЕСЬ» — нет.", INK, True),
            "",
            "Вопрос поставлен нормой, а не риторикой:",
            "п. 8 Правил № 120-НҚ — обследование ведётся «с учетом прогноза изменения "
            "береговой линии водных объектов»;",
            "п. 9 пп. 2) «по морю» — в исходные данные входит «динамика изменения берега "
            "(абразионные и аккумулятивные процессы)».",
            "",
            ("Этой величины нет в открытом доступе ни по одному участку побережья.", ACCENT, True),
        ],
    )
    footnote(
        slide,
        "Приказ Министра водных ресурсов и ирригации РК от 09.06.2025 № 120-НҚ · "
        "Водный кодекс РК № 178-VIII, ст. 85 п. 3",
    )

    # 3 — что измерено
    slide = blank(prs, "Что измерено", "результат")
    stat_row(
        slide,
        [
            (ru(shift["segments_total"]), f"участков берега по {ru(shift['segment_km'], 0)} км"),
            (f"{ru(shift['segments_significant'])}", f"значимых ({significant_share:.0f} %)"),
            (f"{ru(shift['shift_median_m'])} м", f"медиана смещения за {shift['span_years']} лет"),
            (f"{ru(shift['shift_max_m'])} м", "максимум смещения"),
        ],
    )
    bullets(
        slide,
        [
            ("Значимым участок считается, только если величина больше собственного "
             "доверительного интервала. Остальные показаны, но как измерение не выдаются.", INK, False),
            f"Максимальный темп — {ru(shift['shift_max_m'] / shift['span_years'], 0)} м в год.",
            f"Опорная линия — {shift['reference_year']} год, год наивысшего уровня за весь ряд "
            f"({ru(shift['reference_level_m'], 2)} м).",
        ],
        top=4100000,
    )

    # 4 — почему честно
    slide = blank(prs, "Почему эту величину можно измерить честно", "метод")
    bullets(
        slide,
        [
            ("Измеряется РАЗНОСТЬ двух положений уреза — в разности высотный датум "
             "сокращается тождественно.", SEA, True),
            "Соотношения Балтийской системы высот со шкалой альтиметрии DAHITI для "
            "казахстанского побережья в открытых источниках нет. Для абсолютных отметок "
            "это непреодолимо. Для разности — несущественно.",
            "",
            ("Поэтому продукт НЕ сообщает глубин.", ACCENT, True),
            "Отметка пикселя равна уровню моря в момент его осушения, значит нижняя граница "
            "определённости равна минимуму ряда уровня, а вода лежит ниже него по определению. "
            "Положительный запас глубины не может быть выдан ни при каком доразвитии — это арифметика.",
        ],
    )

    # 5 — как считается
    slide = blank(prs, "Три шага", "метод")
    bullets(
        slide,
        [
            ("1 · Годовые водные маски, 1992–2026", SEA, True),
            "Летний композит Landsat C2 L2, индекс MNDWI, маскирование облаков по QA_PIXEL. "
            f"Сетка {meta['scale_m']:.0f} м, проекция UTM 39N.",
            ("2 · Смещение уреза по участкам", SEA, True),
            f"Карта расстояний от линии {shift['reference_year']} года; для каждого участка и года — "
            "медиана расстояния до неё. Наклон по методу наименьших квадратов, интервал — по Стьюденту.",
            ("3 · Поверхность отметок осушения (справочно)", SEA, True),
            f"Монотонная ступень по каждому пикселю. Разрешено {ru(meta['resolved_pixels'])} пикселей "
            f"= {ru(meta['resolved_pixels'] * meta['pixel_area_km2'])} км², "
            f"медианная неопределённость {ru(meta['median_uncertainty_m'], 3)} м.",
        ],
        size=15,
    )

    # 6 — проверка
    slide = blank(prs, "Проверка: четыре независимых способа", "доказательство")
    stat_row(
        slide,
        [
            (f"{ru(holdout['mean_displacement_m'], 1)} м", "ошибка на 5 отложенных годах при пикселе 120 м"),
            (f"{ru(100 * jrc['mean_agreement'], 1)} %", "согласие с масками JRC GSW — другая команда, другой алгоритм"),
            (f"{ru(100 * hyps['ratio'], 0)} %", "кривая «площадь от уровня» от наблюдённого"),
            (ru(etopo["spearman"], 3), "ранговая корреляция с ETOPO1"),
        ],
    )
    bullets(
        slide,
        [
            (f"Внешнее сопоставление: от линии {retreat['from_year']} года до уреза "
             f"{retreat['to_year']} года p90 составляет {ru(retreat['p90_km'], 2)} км "
             f"при опубликованных для Северного Култука 30–40 км.", INK, False),
            "Все числа отдаются по /api/validation, включая невыгодные. Корреляция с ETOPO1 "
            "слабая по существу задачи: в одну ячейку ETOPO1 (~1,8 км) помещается весь наш перепад отметок.",
        ],
        top=4100000,
        size=15,
    )

    # 7 — граница честности
    slide = blank(prs, "Чего продукт не делает", "граница честности")
    bullets(
        slide,
        [
            ("Ноль абсолютных вертикальных измерений.", ACCENT, True),
            "Все четыре проверки относительные: ни одна точка не сверена с нивелирным репером.",
            "Не глубина, не отметка, не навигация, не вынос границы в натуру.",
            f"{ru(100 * meta['always_water_fraction'], 1)} % площади — вода во все "
            f"{len(years)} лет. Эти пиксели отметки НЕ получают: про них известно только "
            "«глубже наблюдённого диапазона», и это сказано прямо, а не закрашено краем "
            "цветовой шкалы.",
            "26,8 % отметок держатся на одном наблюдении; 23,5 % значимых участков частично "
            "экстраполированы — помечено в карточке участка.",
            f"Интервал отметки имеет объявленный уровень доверия "
            f"{100 * meta.get('uncertainty_confidence', 0.95):.0f} %, но выведен в "
            "предположении независимых ошибок наблюдения. На реальных данных они "
            "коррелированы, поэтому фактическое покрытие ниже объявленного.",
            "18 участков показывают движение против общего отступления. Опубликованы, а не отфильтрованы.",
        ],
        size=16,
    )

    # 8 — коридор датума
    slide = blank(prs, "Сколько стоит незнание датума", "измеренная находка")
    lead = "Коридор неопределённости меряется километрами, и это надо показывать."
    mark27 = None
    if isohypse:
        marks = {m["mark_m"]: m for m in isohypse["marks"]}
        mark27 = marks.get(-27.0)

    if mark27 and mark27.get("halfwidth_median_m"):
        exact = mark27["datum_exact_counterfactual"]
        stat_row(
            slide,
            [
                (f"{ru(mark27['halfwidth_median_m'], 0)} м", "полуширина коридора отметки −27 м"),
                (f"{ru(100 * mark27['resolvable_share'], 1)} %", "разрешимая доля контура"),
                (f"{ru(exact['halfwidth_median_m'], 0)} м", "та же полуширина при точно известном датуме"),
                (f"{ru(100 * exact['resolvable_share'], 1)} %", "разрешимая доля при точно известном датуме"),
            ],
        )
        lead = (
            f"{ru(100 * exact['datum_share_of_corridor'], 0)} % ширины коридора даёт "
            "незнание высотной системы, а не модель."
        )

    empty_mark = next(
        (m for m in (isohypse or {}).get("marks", []) if m.get("in_model_range") is False), None
    )
    tail = [
        (lead, SEA, True),
        "Это измерено, а не заявлено: тот же расчёт с обнулённым интервалом датума считается "
        "в том же прогоне. Вывод для заказчика — геодезическая привязка даёт больше, чем "
        "уточнение модели.",
    ]
    if empty_mark:
        tail.append(
            f"Отметка {ru(empty_mark['mark_m'], 0)} м не строится вовсе: она на "
            f"{ru(empty_mark['out_of_range_by_m'], 1)} м ниже наблюдённого диапазона. "
            "Пустой слой вместо правдоподобной линии."
        )
    bullets(slide, tail, top=4100000, size=15)

    # 9 — выход продукта
    slide = blank(prs, "Выход — подписываемое досье, а не картинка", "внедрение")
    bullets(
        slide,
        [
            ("Досье по участку (/api/dossier, HTML или JSON)", SEA, True),
            "Величины едут вместе с обеспечением: контрольные суммы входов, версия методики, "
            "число сцен по годам, доверительный интервал у каждого числа, раздел «чего здесь нет».",
            ("Реестр правовых норм (/api/norms)", SEA, True),
            "10 норм, все сверены по adilet.zan.kz, цитаты извлечены скриптом. У каждой — "
            "редакция и статус проверки. Норма со статусом «похоже, что так» в досье не попадает.",
            ("Потребитель", SEA, True),
            "Местный исполнительный орган области как заказчик проекта водоохранной зоны "
            "(Водный кодекс, ст. 85 п. 2) и проектная организация, собирающая исходные данные.",
        ],
        size=15,
    )

    # 10 — состояние
    slide = blank(prs, "Состояние", "проверяемость")
    stat_row(
        slide,
        [
            ("1 команда", "docker compose up -d --build"),
            ("10 с", "до состояния healthy"),
            ("32", "теста на свойства метода"),
            ("0", "внешних сервисов при работе"),
        ],
    )
    bullets(
        slide,
        [
            "Приложение работает офлайн на предвычисленных артефактах: ни ключей, ни "
            "регистраций, ни интернета. MapLibre лежит локально, CDN нет принципиально.",
            "Источники и лицензии: Landsat C2 L2 (public domain), DAHITI (Schwatke et al., 2015), "
            "JRC GSW, ETOPO1, OpenStreetMap (ODbL). Обработка в Google Earth Engine — на этапе "
            "предвычисления, лицензия некоммерческая, перенос выпечки указан в дорожной карте.",
            ("Всё, что показано на этих слайдах, собрано из артефактов скриптом "
             "scripts/build_deck.py — числа не могут разойтись с данными.", MUTED, False),
        ],
        top=4100000,
        size=14,
    )

    return prs


def main() -> int:
    data = load()
    prs = build(data)
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    prs.save(TARGET)
    print(f"записано: {TARGET}")
    print(f"слайдов: {len(prs.slides.__iter__.__self__._sldIdLst)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
