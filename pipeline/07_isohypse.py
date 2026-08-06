"""
Шаг 7. Справочный слой юридически значимых изогипс с коридором неопределённости.

ЧТО ЭТО И ПОЧЕМУ ЭТО ПОЛОСА, А НЕ ЛИНИЯ.

Закон привязывает свои построения к абсолютным отметкам:
  - минус 29 м — нижняя граница зоны влияния сгонно-нагонных колебаний
    («в пределах акватории»), Экологический кодекс РК, ст. 272;
  - минус 27 м — отметка, от которой отсчитывается водоохранная зона
    Каспийского моря шириной 2000 м, Экологический кодекс РК, ст. 270;
  - минус 26 м — верхняя граница зоны влияния сгонно-нагонных колебаний
    «на суше», Экологический кодекс РК, ст. 272.

Провести такую отметку по нашей модели НЕЛЬЗЯ ОДНОЙ ЛИНИЕЙ по двум независимым
причинам, и обе не устраняются доработкой кода.

1. ВЫСОТНАЯ СИСТЕМА ОТМЕТКИ НЕИЗВЕСТНА. Ни одна из процитированных норм не
   называет высотную систему, в которой заданы эти отметки, а численного
   соотношения между Балтийской системой высот и шкалой альтиметрии DAHITI для
   казахстанского побережья в открытых источниках нет. Поэтому смещение датума
   здесь — ПАРАМЕТР со своим доверительным интервалом (--datum-shift,
   --datum-ci), а не константа в коде: любой, кто получит соотношение систем из
   геодезических материалов, обязан пересчитать слой со своим числом. Смещение и
   его интервал попадают в КАЖДЫЙ объект выходного файла — чтобы отметку нельзя
   было процитировать в отрыве от предположения, на котором она держится.

   Знак: отметка в шкале модели = отметка закона + смещение датума.

2. ОТМЕТКА ПИКСЕЛЯ ИЗВЕСТНА С ТОЧНОСТЬЮ ДО ПОЛУМЕТРА, А ДНО ПОЧТИ ПЛОСКОЕ.
   Вертикальная неопределённость переводится в горизонтальную делением на
   локальный уклон. При уклоне порядка 1:3000 полметра по вертикали — это
   километры по горизонтали. Продукт обязан показывать эти километры, иначе
   потребитель примет ширину пера карты за точность отметки.

Отсюда выход: полоса шириной 2 * (неопределённость отметки + неопределённость
датума) / локальный уклон. Там, где уклон ниже порога, полоса не ограничена — и
такой участок помечается неразрешимым и НЕ РИСУЕТСЯ. Слой отвечает на вопрос
«на какой доле побережья продукт вообще способен провести юридическую отметку»,
и ответ этот в сводке дан кривой распределения полуширины, а не одним числом.

Слой СПРАВОЧНЫЙ. Измеряемая величина продукта — смещение уреза (шаг 6), там
датум сокращается в разности тождественно и предположений не требуется.

Запуск:  python pipeline/07_isohypse.py
         python pipeline/07_isohypse.py --datum-shift -0.20 --datum-ci 0.46
         python pipeline/07_isohypse.py --marks -27 --cell-km 0.48
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geo import grid_from_meta  # noqa: E402
from provenance import METHOD_VERSION, file_digest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
# См. пояснение в gee_common: каталог вывода переключается переменной окружения,
# чтобы пересчёт шёл мимо рабочих артефактов.
OUT_DIR = Path(os.getenv("TAYAZ_OUT_DIR") or (ROOT / "data" / "out"))

# Отметки закона и точная привязка каждой к норме. Редакция намеренно не
# проставлена: в открытых материалах, на которых собран продукт, действующая
# редакция статьи не подтверждена, а выдумывать её нельзя — потребитель обязан
# сверить текст по adilet.zan.kz перед тем, как положить слой в документ.
LEGAL_MARKS = {
    -29.0: {
        "norm_id": "eco400-st272-p1",
        "meaning": (
            "нижняя граница зоны влияния сгонно-нагонных колебаний "
            "в пределах акватории"
        ),
    },
    -27.0: {
        "norm_id": "eco400-st270",
        "meaning": (
            "отметка, от которой отсчитывается водоохранная зона "
            "Каспийского моря шириной 2000 м"
        ),
    },
    -26.0: {
        "norm_id": "eco400-st272-p1",
        "meaning": (
            "верхняя граница зоны влияния сгонно-нагонных колебаний на суше"
        ),
    },
}


def legal_basis(mark: float) -> dict:
    """Привязка отметки к норме — ИЗ РЕЕСТРА, а не из строк в этом файле.

    Прежняя редакция держала название акта и номер статьи прямо здесь и
    сопровождала каждую отметку пометкой «редакция статьи не проверена». При
    этом те же статьи лежали в `data/norms.json` сверенными по adilet, с
    редакцией и датой проверки: слой игнорировал собственный проверенный
    источник и выдавал в машиночитаемый файл цитату без редакции — ровно то,
    что реестр и создавался запрещать.

    Отсутствие нормы в реестре — ошибка сборки, а не пропуск поля. Слой с
    юридической отметкой, за которой не стоит сверенная норма, лучше не
    собрать вовсе, чем собрать и отдать.
    """
    entry = LEGAL_MARKS.get(mark)
    if entry is None:
        return {"meaning": None, "note": "отметка не привязана ни к одной норме реестра"}

    sys.path.insert(0, str(ROOT / "backend" / "app"))
    from norms import registry  # noqa: E402 — путь достраивается на месте

    norm = registry().find(entry["norm_id"])
    if norm is None:
        raise SystemExit(
            f"нормы {entry['norm_id']} нет в реестре data/norms.json — "
            f"отметку {mark} нельзя выводить в слой без сверенной нормы"
        )

    record = norm.as_dict()
    return {
        "norm_id": record["id"],
        "citation": record["citation"],
        "act": record["act"],
        "article": record["article"],
        "paragraph": record["paragraph"],
        "revision": record["revision"],
        "verification_status": record["verification_status"],
        "url": record["url"],
        "meaning": entry["meaning"],
    }


# --- вспомогательное -------------------------------------------------------


def _num(value: float, digits: int = 3):
    """Число для JSON или None: в JSON нет ни NaN, ни бесконечности.

    Неразрешимый участок обязан выглядеть как отсутствие ответа, а не как
    большое число, которое кто-нибудь усреднит.
    """
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


def nan_aware_mean(
    values: np.ndarray, valid: np.ndarray, window: int
) -> tuple[np.ndarray, np.ndarray]:
    """Скользящее среднее только по валидным пикселям и доля валидных в окне.

    Разрешённая часть сетки — это узкая полоса (около 12% площади), окружённая
    NaN. Обычное сглаживание затянуло бы NaN внутрь полосы и съело бы её края,
    поэтому среднее считается как сумма по валидным, делённая на их долю в окне.
    """
    weight = uniform_filter(valid.astype(np.float64), size=window, mode="nearest")
    total = uniform_filter(np.where(valid, values, 0.0), size=window, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        return total / weight, weight


def local_slope(
    drying: np.ndarray, valid: np.ndarray, window: int, scale_m: float, min_weight: float
) -> np.ndarray:
    """Локальный уклон дна (модуль градиента отметки), безразмерный.

    Сглаживание применяется дважды и по разным причинам. До взятия градиента —
    потому что отметка пикселя квантована шагом ряда уровня (соседние отметки
    отличаются на дискретные ступени порядка 0,1-0,2 м), и «сырой» градиент
    измерял бы эту ступеньку, а не рельеф. После — потому что модуль градиента
    величина существенно положительная: шум в неё не усредняется к нулю, а
    накапливается, и без осреднения уклон систематически завышается, то есть
    коридор получился бы УЖЕ честного.

    Там, где в окне слишком мало валидных соседей, уклон не определён: пустой
    ответ лучше, чем уклон, посчитанный по двум пикселям на краю полосы.
    """
    smoothed, weight = nan_aware_mean(drying, valid, window)
    enough = weight >= min_weight
    field = np.where(enough, np.nan_to_num(smoothed, nan=0.0), 0.0)

    # np.gradient со ШАГОМ СЕТКИ В МЕТРАХ — иначе уклон вышел бы на пиксель,
    # а не на метр, и коридор ошибся бы ровно в scale_m раз.
    grad_y, grad_x = np.gradient(field, scale_m, scale_m)
    magnitude = np.hypot(grad_y, grad_x)

    averaged, _ = nan_aware_mean(magnitude, enough, window)
    return np.where(enough, averaged, np.nan)


def side_transitions(below: np.ndarray, valid: np.ndarray):
    """Переходы через изогипсу между соседними валидными пикселями.

    Длина контура считается числом таких переходов, умноженным на шаг сетки, —
    тем же оценщиком, которым в проекте меряется длина береговой линии
    (fitting.shoreline_length_m), только ограниченным валидной областью: за её
    пределами отметки нет, и «переход» там был бы переходом в неизвестность.

    Возвращает пары индексов (по горизонтали и по вертикали) — по ним считается
    и длина, и доля разрешимой части.
    """
    h_pair = valid[:, :-1] & valid[:, 1:] & (below[:, :-1] != below[:, 1:])
    v_pair = valid[:-1, :] & valid[1:, :] & (below[:-1, :] != below[1:, :])
    return h_pair, v_pair


def contour_pixels(h_pair: np.ndarray, v_pair: np.ndarray, shape) -> np.ndarray:
    """Пиксели, через которые проходит контур (участники хотя бы одного перехода)."""
    mask = np.zeros(shape, bool)
    mask[:, :-1] |= h_pair
    mask[:, 1:] |= h_pair
    mask[:-1, :] |= v_pair
    mask[1:, :] |= v_pair
    return mask


def percentile_curve(values: np.ndarray) -> dict:
    """Кривая распределения — честный ответ на «а где продукт вообще отвечает»."""
    if values.size == 0:
        return {str(p): None for p in (10, 25, 50, 75, 90)}
    return {
        str(p): _num(float(np.percentile(values, p)), 1) for p in (10, 25, 50, 75, 90)
    }


# --- основной расчёт -------------------------------------------------------


def main() -> int:
    parser = argparse.ArgumentParser()
    # Значения по умолчанию у этих двух аргументов НЕТ намеренно.
    #
    # Докстринг этого же файла утверждает, что численного соотношения между
    # Балтийской системой высот и шкалой альтиметрии DAHITI для казахстанского
    # побережья в открытых источниках нет. Прежняя редакция при этом ставила
    # default=-0.51 — величину, оценённую по двум парам значений, — и любой,
    # запустивший скрипт без флага, получал слой, построенный на подобранной
    # константе, ничем не отличимый на вид от построенного на измеренной.
    # Обязательный аргумент делает предположение видимым в месте вызова:
    # он появляется в командной строке, в Makefile и в истории команд.
    parser.add_argument(
        "--datum-shift",
        type=float,
        required=True,
        help=(
            "смещение датума, м: отметка в шкале модели = отметка закона + смещение. "
            "Величина берётся из геодезических материалов; значения по умолчанию нет "
            "намеренно — соотношение высотных систем для казахстанского побережья в "
            "открытых источниках отсутствует"
        ),
    )
    parser.add_argument(
        "--datum-ci",
        type=float,
        required=True,
        help="доверительный интервал смещения датума, м (плюс-минус); нуль допустим",
    )
    parser.add_argument(
        "--marks",
        type=str,
        default="-29,-27,-26",
        help="отметки закона через запятую",
    )
    parser.add_argument(
        "--smooth-px", type=int, default=5, help="окно сглаживания уклона, пикселей"
    )
    parser.add_argument(
        "--min-slope",
        type=float,
        default=1e-5,
        help="абсолютный порог уклона; ниже — коридор не ограничен",
    )
    parser.add_argument(
        "--max-halfwidth-m",
        type=float,
        default=2000.0,
        help="полуширина, выше которой участок считается неразрешимым",
    )
    parser.add_argument(
        "--cell-km", type=float, default=0.96, help="сторона ячейки выходной полосы, км"
    )
    args = parser.parse_args()

    if args.datum_ci < 0:
        raise SystemExit("--datum-ci не может быть отрицательным")

    fit_path = OUT_DIR / "fit.npz"
    meta_path = OUT_DIR / "fit_meta.json"
    if not fit_path.exists() or not meta_path.exists():
        raise SystemExit(f"нет {fit_path} или {meta_path}; сначала запустите 03_fit.py")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    data = np.load(fit_path)

    drying = data["drying_level"].astype(np.float64)
    uncertainty = data["uncertainty"].astype(np.float64)
    always_water = data["always_water"]
    always_dry = data["always_dry"]
    levels_sorted = np.asarray(data["levels_sorted"], dtype=np.float64)

    # Привязка берётся из паспорта артефакта, а не из текущих настроек области
    # интереса: fit.npz мог быть собран на другой AOI, и подстановка сегодняшних
    # границ молча сдвинула бы весь слой на десятки километров.
    scale_m = float(meta["scale_m"])
    height, width = drying.shape
    if (meta["height"], meta["width"]) != (height, width):
        raise SystemExit(
            f"паспорт описывает сетку {meta['height']}x{meta['width']}, "
            f"а в fit.npz {height}x{width} — артефакты рассинхронизированы"
        )

    # Растр лежит в метрической проекции (UTM 39N), а не в градусной сетке.
    # Перевод пикселя в координаты идёт через проекцию: линейная интерполяция
    # по прямоугольнику AOI, стоявшая здесь раньше, давала смещение с медианой
    # 3,2 км и максимумом 13,2 км — втрое больше самой ячейки слоя.
    grid = grid_from_meta(meta)

    # Разрешённый пиксель: отметка подогнана и это не «всегда вода» / «всегда
    # суша». В fit.npz такие пиксели уже NaN, проверка избыточна намеренно —
    # требование «вне диапазона в контур не попадает» должно быть видно в коде,
    # а не следовать из чужого инварианта.
    valid = np.isfinite(drying) & ~always_water & ~always_dry

    level_min = float(levels_sorted.min())
    level_max = float(levels_sorted.max())

    slope = local_slope(drying, valid, args.smooth_px, scale_m, min_weight=0.3)

    # Вертикальная неопределённость складывается: у отметки пикселя своя (разброс
    # почти оптимальных разрезов), у датума общая для всей карты. Складываются
    # арифметически, а не в квадратуре: интервал датума — не случайная ошибка с
    # известным распределением, а незнание величины, и оптимистичное сложение
    # здесь занизило бы коридор.
    sigma = uncertainty + args.datum_ci

    def corridor(sigma_field: np.ndarray):
        with np.errstate(invalid="ignore", divide="ignore"):
            hw = np.where(
                np.isfinite(slope) & (slope >= args.min_slope), sigma_field / slope, np.inf
            )
        return hw, np.isfinite(hw) & (hw <= args.max_halfwidth_m) & valid

    halfwidth, resolvable = corridor(sigma)

    # Тот же расчёт при ТОЧНО ИЗВЕСТНОМ датуме. Считается всегда и попадает в
    # сводку, потому что это главный вывод слоя: он показывает, сколько коридора
    # даёт незнание высотной системы, а сколько — сама модель. Раньше эту
    # величину получали вторым запуском с `--datum-ci 0`, и второй запуск
    # ПЕРЕЗАПИСЫВАЛ сводку первого — в артефакте оставался контрфакт вместо
    # рабочего слоя, причём молча.
    halfwidth_exact, resolvable_exact = corridor(uncertainty)

    cell_px = max(1, int(round(args.cell_km * 1000 / scale_m)))
    print(
        f"сетка {height}x{width}, шаг {scale_m:.0f} м, разрешено пикселей "
        f"{int(valid.sum())} ({valid.mean() * 100:.1f}%)"
    )
    print(
        f"диапазон отметок модели (шкала DAHITI): {level_min:.3f} .. {level_max:.3f} м"
    )
    print(
        f"смещение датума {args.datum_shift:+.2f} м (интервал ±{args.datum_ci:.2f} м); "
        f"ячейка полосы {cell_px} px = {cell_px * scale_m / 1000:.2f} км\n"
    )

    marks = [float(x) for x in args.marks.split(",") if x.strip()]
    features: list[dict] = []
    mark_reports: list[dict] = []

    for mark in marks:
        target = mark + args.datum_shift
        report = {
            "mark_m": mark,
            "target_level_dahiti_m": _num(target),
            "legal_basis": legal_basis(mark),
        }

        # Ниже минимума ряда уровня модель НЕ ЗНАЕТ НИЧЕГО: отметка пикселя равна
        # уровню моря в момент его осушения, а уровня ниже наблюдённого минимума
        # в ряде не было. Здесь честный ответ — пустой контур с указанием, на
        # сколько метров отметка не дотягивает до наблюдений, даже если взять
        # самый благоприятный конец интервала датума.
        target_hi = target + args.datum_ci
        target_lo = target - args.datum_ci
        if target_hi < level_min or target_lo > level_max:
            gap = level_min - target_hi if target_hi < level_min else target_lo - level_max
            where = "ниже" if target_hi < level_min else "выше"
            report.update(
                {
                    "in_model_range": False,
                    "out_of_range_by_m": _num(gap),
                    "features": 0,
                    "contour_length_km": None,
                    "resolvable_share": None,
                    "resolvable_length_km": None,
                    "halfwidth_median_m": None,
                    "halfwidth_p90_m": None,
                    "halfwidth_percentiles_m": percentile_curve(np.array([])),
                    "note": (
                        f"Отметка {mark:.0f} м в шкале модели даёт {target:.2f} м, что "
                        f"{where} наблюдённого диапазона уровня "
                        f"({level_min:.3f} .. {level_max:.3f} м) на {gap:.2f} м даже с "
                        f"учётом благоприятного края интервала датума. Модель ставит "
                        f"отметку пикселю по уровню моря в год его осушения, поэтому "
                        f"за пределами наблюдённого ряда уровня у неё нет данных. "
                        f"Контур не строится."
                    ),
                }
            )
            mark_reports.append(report)
            print(
                f"отметка {mark:+.0f} м -> {target:+.2f} м (DAHITI): вне диапазона "
                f"наблюдений на {gap:.2f} м, контур пуст"
            )
            continue

        below = valid & (drying < target)
        h_pair, v_pair = side_transitions(below, valid)
        n_transitions = int(h_pair.sum() + v_pair.sum())
        if n_transitions == 0:
            report.update(
                {
                    "in_model_range": True,
                    "out_of_range_by_m": None,
                    "features": 0,
                    "contour_length_km": 0.0,
                    "resolvable_share": None,
                    "resolvable_length_km": 0.0,
                    "halfwidth_median_m": None,
                    "halfwidth_p90_m": None,
                    "halfwidth_percentiles_m": percentile_curve(np.array([])),
                    "note": "Изогипса не пересекает разрешённую часть сетки.",
                }
            )
            mark_reports.append(report)
            print(f"отметка {mark:+.0f} м -> {target:+.2f} м (DAHITI): контур пуст")
            continue

        contour_len_m = n_transitions * scale_m

        # Разрешимой считается та часть контура, у которой ОБА пикселя перехода
        # разрешимы: коридор строится поперёк линии, и одного берега перехода
        # для его построения недостаточно.
        h_ok = h_pair & resolvable[:, :-1] & resolvable[:, 1:]
        v_ok = v_pair & resolvable[:-1, :] & resolvable[1:, :]
        resolvable_len_m = int(h_ok.sum() + v_ok.sum()) * scale_m

        on_contour = contour_pixels(h_pair, v_pair, drying.shape) & valid
        hw_contour = halfwidth[on_contour]
        finite = hw_contour[np.isfinite(hw_contour)]
        slope_unknown = int(np.count_nonzero(~np.isfinite(hw_contour)))

        # Контрфакт: контур тот же (он зависит от смещения датума, а не от его
        # интервала), меняются только ширина коридора и разрешимость.
        h_exact = h_pair & resolvable_exact[:, :-1] & resolvable_exact[:, 1:]
        v_exact = v_pair & resolvable_exact[:-1, :] & resolvable_exact[1:, :]
        hw_exact = halfwidth_exact[on_contour]
        finite_exact = hw_exact[np.isfinite(hw_exact)]
        exact_len_m = int(h_exact.sum() + v_exact.sum()) * scale_m

        # Полоса: пиксели, отметка которых отличается от целевой не больше, чем на
        # суммарную вертикальную неопределённость. Это и есть коридор — его
        # горизонтальная ширина по построению равна 2 * sigma / уклон.
        band_all = valid & (np.abs(drying - target) <= sigma)
        band = band_all & resolvable

        # ПЕРЕКРЁСТНАЯ ПРОВЕРКА. Ширину полосы можно получить вторым, независимым
        # от уклона способом: площадь полосы, делённая на длину контура. Числа не
        # обязаны совпасть, и расхождение показывается, а не прячется — обе
        # оценки смещены, и обе односторонне (см. note в сводке).
        band_area_km2 = float(band_all.sum()) * scale_m * scale_m / 1e6
        width_from_area_m = band_area_km2 * 1e6 / contour_len_m

        cells = _emit_cells(
            band=band,
            halfwidth=halfwidth,
            slope=slope,
            cell_px=cell_px,
            grid=grid,
            width=width,
            height=height,
            mark=mark,
            datum_shift=args.datum_shift,
            datum_ci=args.datum_ci,
        )
        features.extend(cells)

        report.update(
            {
                "in_model_range": True,
                "out_of_range_by_m": None,
                "features": len(cells),
                "band_pixels": int(band_all.sum()),
                "band_pixels_drawn": int(band.sum()),
                "contour_length_km": _num(contour_len_m / 1000, 1),
                "resolvable_length_km": _num(resolvable_len_m / 1000, 1),
                "resolvable_share": _num(resolvable_len_m / contour_len_m, 3),
                "contour_pixels": int(on_contour.sum()),
                "contour_pixels_slope_unknown": slope_unknown,
                "halfwidth_median_m": _num(
                    float(np.median(finite)) if finite.size else float("nan"), 1
                ),
                "halfwidth_p90_m": _num(
                    float(np.percentile(finite, 90)) if finite.size else float("nan"), 1
                ),
                "halfwidth_percentiles_m": percentile_curve(finite),
                "datum_exact_counterfactual": {
                    "halfwidth_median_m": _num(
                        float(np.median(finite_exact)) if finite_exact.size else float("nan"), 1
                    ),
                    "resolvable_share": _num(exact_len_m / contour_len_m, 3),
                    "resolvable_length_km": _num(exact_len_m / 1000, 1),
                    "datum_share_of_corridor": _num(
                        1 - float(np.median(finite_exact)) / float(np.median(finite))
                        if finite.size and finite_exact.size and float(np.median(finite)) > 0
                        else float("nan"),
                        3,
                    ),
                    "note": (
                        "Тот же слой при точно известном смещении датума (интервал датума "
                        "обнулён). Разность двух коридоров — цена незнания высотной системы: "
                        "она показывает, что даёт больше, геодезическая привязка или уточнение "
                        "модели. Величина СЧИТАЕТСЯ, а не берётся из отдельного запуска."
                    ),
                },
                "cross_check": {
                    "band_area_km2": _num(band_area_km2, 1),
                    "width_from_area_m": _num(width_from_area_m, 1),
                    "width_from_slope_m": _num(
                        2 * float(np.median(finite)) if finite.size else float("nan"), 1
                    ),
                    "ratio": _num(
                        2 * float(np.median(finite)) / width_from_area_m
                        if finite.size and width_from_area_m > 0
                        else float("nan"),
                        2,
                    ),
                    "note": (
                        "Ширина полосы, полученная из площади и длины контура, и "
                        "ширина, полученная из уклона, — независимые оценки одной "
                        "величины. Обе смещены, и направление смещения известно: "
                        "длина контура считается числом переходов между пикселями и "
                        "для ломаной линии завышена (для прямой под 45 градусов — в "
                        "корень из двух раз), отчего оценка по площади занижается; "
                        "уклон снят со сглаженного поля отметок и потому занижен, "
                        "отчего коридор расширяется. В слой выведена бОльшая из "
                        "оценок — коридор скорее шире действительного, чем уже."
                    ),
                },
                "note": (
                    "Полоса построена для указанного смещения датума. Участки, где "
                    "уклон дна ниже порога и коридор не ограничен, помечены "
                    "неразрешимыми и в геометрию не выведены."
                ),
            }
        )
        mark_reports.append(report)

        pct = report["halfwidth_percentiles_m"]
        print(
            f"отметка {mark:+.0f} м -> {target:+.2f} м (DAHITI): контур "
            f"{report['contour_length_km']} км, разрешимо "
            f"{report['resolvable_share'] * 100:.1f}% длины"
        )
        print(
            f"    полуширина коридора, м: p10 {pct['10']}, p25 {pct['25']}, "
            f"p50 {pct['50']}, p75 {pct['75']}, p90 {pct['90']}"
        )
        exact = report["datum_exact_counterfactual"]
        print(
            f"    при точно известном датуме: полуширина {exact['halfwidth_median_m']} м, "
            f"разрешимо {exact['resolvable_share'] * 100:.1f}% "
            f"(незнание датума даёт {exact['datum_share_of_corridor'] * 100:.0f}% коридора)"
        )
        print(f"    объектов полосы: {len(cells)} (ячейка {args.cell_km} км)\n")

    summary = {
        "method_version": METHOD_VERSION,
        "artifact": {"name": fit_path.name, "sha256": file_digest(fit_path)},
        "datum": {
            "shift_m": args.datum_shift,
            "ci_m": args.datum_ci,
            "convention": "отметка в шкале модели = отметка закона + смещение датума",
            "note": (
                "Высотная система, в которой заданы отметки закона, в норме не "
                "названа, а соотношение Балтийской системы высот со шкалой "
                "альтиметрии DAHITI для казахстанского побережья в открытых "
                "источниках отсутствует. Смещение задаётся параметром и подлежит "
                "замене на величину из геодезических материалов; слой без "
                "указанного смещения недействителен."
            ),
        },
        "model_level_range_dahiti_m": [_num(level_min), _num(level_max)],
        "grid": {
            "scale_m": scale_m,
            "cell_km": args.cell_km,
            "cell_px": cell_px,
            "aoi_wgs84": meta["aoi_wgs84"],
            "crs": meta.get("crs"),
            "binding": "через проекцию (pipeline/geo.py), не интерполяцией по градусам",
        },
        "slope": {
            "smooth_window_px": args.smooth_px,
            "smooth_window_m": args.smooth_px * scale_m,
            "min_slope": args.min_slope,
            "max_halfwidth_m": args.max_halfwidth_m,
            "median_over_valid": _num(float(np.nanmedian(slope[valid])), 6),
            "note": (
                "Уклон — модуль градиента отметки осушения, сглаженный скользящим "
                "окном. Порог полуширины взят равным ширине водоохранной зоны "
                "Каспийского моря (2000 м): коридор шире зоны, которую он должен "
                "помочь отложить, ответом не является."
            ),
        },
        "marks": mark_reports,
        "scope": (
            "Слой справочный и скрининговый. Шаг сетки 120 м соответствует "
            "масштабам мельче 1:100000 и не пригоден для выноса границы в натуру. "
            "Измеряемая величина продукта — смещение уреза (shift.geojson), в нём "
            "высотный датум сокращается в разности и предположений не требует."
        ),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "isohypse.geojson").write_text(
        json.dumps(
            {"type": "FeatureCollection", "summary": summary, "features": features},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (OUT_DIR / "isohypse_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8"
    )

    print(f"объектов всего: {len(features)}")
    print(f"записано: {OUT_DIR / 'isohypse.geojson'}")
    print(f"записано: {OUT_DIR / 'isohypse_summary.json'}")
    return 0


def _emit_cells(
    *,
    band: np.ndarray,
    halfwidth: np.ndarray,
    slope: np.ndarray,
    cell_px: int,
    grid,
    width: int,
    height: int,
    mark: float,
    datum_shift: float,
    datum_ci: float,
) -> list[dict]:
    """Полоса как набор ячеек-полигонов.

    Ячейка около километра выбрана не для экономии файла, а потому что коридор
    здесь измеряется километрами: рисовать его границу по пикселю в 120 м значило
    бы изображать точность, которой в слое нет.

    Привязка ячеек идёт через проекцию (`geo.Grid`), а не интерполяцией по
    прямоугольнику в градусах. Прежняя редакция оправдывала интерполяцию тем,
    что «различие проекций меньше самой ячейки»; это оказалось неверным —
    расхождение доходило до 13 км при ячейке в 1 км.
    """
    rows = math.ceil(height / cell_px)
    cols = math.ceil(width / cell_px)
    pad_h, pad_w = rows * cell_px - height, cols * cell_px - width

    padded = np.pad(band, ((0, pad_h), (0, pad_w)), constant_values=False)
    counts = padded.reshape(rows, cell_px, cols, cell_px).sum(axis=(1, 3))

    out: list[dict] = []
    for row, col in zip(*np.nonzero(counts)):
        r0, c0 = int(row) * cell_px, int(col) * cell_px
        r1, c1 = min(r0 + cell_px, height), min(c0 + cell_px, width)
        tile = band[r0:r1, c0:c1]
        hw = halfwidth[r0:r1, c0:c1][tile]
        sl = slope[r0:r1, c0:c1][tile]
        if hw.size == 0:
            continue

        # Стороны ячейки прямые в проекции и кривые в градусах, поэтому контур
        # строится не четырьмя углами, а разбиением каждой стороны: при стороне
        # около километра спрямление уже заметно.
        ring = grid.ring_lonlat(r0, c0, r1, c1)
        out.append(
            {
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [ring]},
                "properties": {
                    "mark_m": mark,
                    "corridor_halfwidth_m": round(float(np.median(hw)), 1),
                    # Признак остаётся в свойствах, хотя в файл попадают только
                    # разрешимые ячейки: без него объект нельзя процитировать
                    # отдельно от файла, а его будут цитировать отдельно.
                    "resolvable": True,
                    "datum_shift_m": datum_shift,
                    "datum_ci_m": datum_ci,
                    "slope_median": round(float(np.median(sl)), 6),
                    "band_pixels": int(tile.sum()),
                },
            }
        )
    return out


if __name__ == "__main__":
    raise SystemExit(main())
