"""
Выпуск набора артефактов: сверка с эталоном и продвижение в рабочий каталог.

ЗАЧЕМ. Пересчёт модели — не безобидная операция. Новый ряд уровня, новые сцены
или правка оценщика могут ухудшить качество, и заметить это по одному взгляду на
карту нельзя: карта выглядит правдоподобно при любых числах. Продукт, у которого
величины уходят в состав исходных данных проекта, обязан обновляться так, чтобы
ухудшение ОСТАНАВЛИВАЛО выпуск, а не приезжало к потребителю.

КАК УСТРОЕНО. Пересчёт идёт в отдельный каталог, а не поверх рабочего. Затем
проверки нового набора сравниваются с эталоном; при выходе за допуск продвижение
отклоняется и рабочие артефакты остаются нетронутыми. Допуски заданы здесь
явно, с обоснованием каждого — «на глаз» их подобрать нельзя, потому что порог,
подогнанный под текущий прогон, перестаёт быть проверкой.

Запуск:
    python scripts/release.py --check data/out              # сверить с эталоном
    python scripts/release.py --check staging --promote     # и продвинуть
    python scripts/release.py --set-baseline data/out       # зафиксировать эталон
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "out"
BASELINE = ROOT / "data" / "baseline.json"

# Файлы, составляющие выпуск. Набор перечислен явно: артефакты должны ехать
# комплектом, иначе слой смещения окажется от одной модели, а изогипсы от другой
# — ровно та рассинхронизация, которая уже случалась в этом проекте.
RELEASE_FILES = (
    "fit.npz",
    "fit_meta.json",
    "manifest.json",
    "validation.json",
    "shift.geojson",
    "shift_summary.json",
    "isohypse.geojson",
    "isohypse_summary.json",
    "assets.geojson",
)


def _get(document: dict, path: str):
    node = document
    for key in path.split("."):
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


# Допуски. Каждый — не круглое число из головы, а граница, за которой утверждение
# продукта перестаёт быть верным.
GATES = (
    {
        "key": "holdout.mean_displacement_m",
        "file": "validation.json",
        "direction": "lower_is_better",
        "tolerance": 0.25,
        "why": (
            "ошибка положения уреза на отложенных годах. Рост на четверть означает, "
            "что заявленная в документации точность больше не достигается"
        ),
    },
    {
        "key": "jrc_cross_check.mean_agreement",
        "file": "validation.json",
        "direction": "higher_is_better",
        "tolerance": 0.03,
        "why": (
            "согласие с независимыми масками JRC. Падение на три процентных пункта "
            "указывает на смену поведения детектора воды, а не на шум"
        ),
    },
    {
        "key": "hypsometry_check.ratio",
        "file": "validation.json",
        "direction": "closer_to_one",
        "tolerance": 0.10,
        "why": (
            "кривая «площадь суши от уровня». Ею отвечают на вопрос «сколько "
            "обнажится», и уход от единицы бьёт прямо по этому ответу"
        ),
    },
    {
        "key": "segments_significant",
        "file": "shift_summary.json",
        "direction": "higher_is_better",
        "tolerance": 0.20,
        "why": (
            "число участков, где измерение состоялось. Резкое падение означает, что "
            "продукт стал отвечать реже, даже если оставшиеся ответы точнее"
        ),
    },
)


def read_aoi(directory: Path):
    """Область интереса набора. Нужна, чтобы не сравнивать несравнимое."""
    path = directory / "fit_meta.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("aoi_wgs84")


def read_metrics(directory: Path) -> dict:
    values = {}
    for gate in GATES:
        path = directory / gate["file"]
        if not path.exists():
            values[gate["key"]] = None
            continue
        document = json.loads(path.read_text(encoding="utf-8"))
        values[gate["key"]] = _get(document, gate["key"])
    return values


def evaluate(current: dict, baseline: dict) -> tuple[bool, list[dict]]:
    """Сравнение с эталоном. Возвращает решение и разбор по каждому допуску."""
    verdicts = []
    passed = True

    for gate in GATES:
        key = gate["key"]
        new, old = current.get(key), baseline.get(key)
        row = {"metric": key, "baseline": old, "current": new, "why": gate["why"]}

        if new is None:
            row.update(ok=False, reason="метрика отсутствует в новом наборе")
            passed = False
            verdicts.append(row)
            continue
        if old is None:
            row.update(ok=True, reason="эталона нет — метрика принята как новый эталон")
            verdicts.append(row)
            continue

        direction = gate["direction"]
        tolerance = gate["tolerance"]

        if direction == "lower_is_better":
            limit = old * (1 + tolerance)
            ok = new <= limit
            row["limit"] = round(limit, 4)
        elif direction == "higher_is_better":
            limit = old * (1 - tolerance) if old > 1 else old - tolerance
            ok = new >= limit
            row["limit"] = round(limit, 4)
        else:  # closer_to_one
            limit = tolerance
            ok = abs(new - 1.0) <= abs(old - 1.0) + limit
            row["limit"] = round(abs(old - 1.0) + limit, 4)

        row["ok"] = bool(ok)
        row["reason"] = "в допуске" if ok else "ВЫХОД ЗА ДОПУСК"
        passed = passed and bool(ok)
        verdicts.append(row)

    return passed, verdicts


def completeness(directory: Path) -> list[str]:
    return [name for name in RELEASE_FILES if not (directory / name).exists()]


def consistency(directory: Path) -> list[str]:
    """Артефакты обязаны быть от одной модели.

    Проверяется не наличие файлов, а то, что слой смещения и слой изогипс
    собраны на ТОЙ ЖЕ сетке, что и подгонка. Рассинхронизация этого рода уже
    случалась: изогипсы оставались от прежнего `fit.npz` и молча отдавались по
    API вместе со свежей моделью.
    """
    problems = []
    meta_path = directory / "fit_meta.json"
    if not meta_path.exists():
        return ["нет fit_meta.json — сверить геометрию не с чем"]
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected = (meta.get("height"), meta.get("width"))

    isohypse = directory / "isohypse_summary.json"
    if isohypse.exists():
        document = json.loads(isohypse.read_text(encoding="utf-8"))
        aoi = _get(document, "grid.aoi_wgs84")
        if aoi and aoi != meta.get("aoi_wgs84"):
            problems.append("изогипсы собраны на другой области интереса")

    # Справочный слой объектов тоже привязан к области. Проверка добавлена по
    # факту: слой оставался от ПЕРВОЙ области интереса через два расширения
    # подряд и молча отдавался по API — 12 объектов вместо 418. Ни одна метрика
    # затвора его не касалась, потому что он не измеряет, а показывает.
    assets = directory / "assets.geojson"
    if assets.exists():
        aoi = json.loads(assets.read_text(encoding="utf-8")).get("aoi")
        model_aoi = meta.get("aoi_wgs84") or {}
        expected_aoi = [
            model_aoi.get("lon_min"),
            model_aoi.get("lat_min"),
            model_aoi.get("lon_max"),
            model_aoi.get("lat_max"),
        ]
        if aoi and list(aoi) != expected_aoi:
            problems.append(
                f"слой объектов собран на другой области: {list(aoi)} против {expected_aoi}"
            )

    shift_layer = directory / "shift.geojson"
    if shift_layer.exists():
        # Сверка ГЕОМЕТРИИ, а не только версии методики. Проверяется, что центр
        # каждого сегмента попадает в пиксель внутри сетки модели.
        #
        # Сравнивать с прямоугольником области В ГРАДУСАХ нельзя, и это не
        # придирка: растр покрывает габарит области В ПРОЕКЦИИ, поэтому у краёв
        # он законно выходит за градусную рамку. Первая редакция этой проверки
        # сравнивала с рамкой и отвергла собственный правильный набор из-за
        # одного сегмента на 54,10 в.д. при границе 54,0.
        sys.path.insert(0, str(ROOT / "pipeline"))
        from geo import grid_from_meta  # noqa: E402

        document = json.loads(shift_layer.read_text(encoding="utf-8"))
        grid = grid_from_meta(meta)
        outside = 0
        for feature in document.get("features", []):
            centroid = feature.get("properties", {}).get("centroid")
            if not centroid:
                continue
            col, row = grid.lonlat_to_pixel(centroid[0], centroid[1])
            if not (-1 <= col <= grid.width and -1 <= row <= grid.height):
                outside += 1
        if outside:
            problems.append(
                f"{outside} сегментов слоя смещения лежат вне области модели — "
                "слой собран на другой области интереса"
            )

    shift = directory / "shift_summary.json"
    if shift.exists():
        document = json.loads(shift.read_text(encoding="utf-8"))
        if document.get("method_version") != meta.get("method_version"):
            problems.append(
                f"версия методики у слоя смещения {document.get('method_version')} "
                f"не совпадает с моделью {meta.get('method_version')}"
            )

    if None in expected:
        problems.append("в паспорте модели нет размеров сетки")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", type=Path, help="каталог набора для сверки")
    parser.add_argument("--promote", action="store_true", help="продвинуть в data/out при успехе")
    parser.add_argument("--set-baseline", type=Path, help="зафиксировать каталог как эталон")
    args = parser.parse_args()

    if args.set_baseline:
        metrics = read_metrics(args.set_baseline)
        aoi = read_aoi(args.set_baseline)
        BASELINE.write_text(
            json.dumps(
                {
                    "recorded_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "source": str(args.set_baseline),
                    "aoi_wgs84": aoi,
                    "metrics": metrics,
                    "note": (
                        "Эталон качества выпуска. Новый набор артефактов не продвигается "
                        "в рабочий каталог, если хотя бы одна метрика вышла за допуск "
                        "(scripts/release.py, GATES)."
                    ),
                },
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        print(f"эталон записан: {BASELINE}")
        for key, value in metrics.items():
            print(f"  {key} = {value}")
        return 0

    if not args.check:
        parser.error("нужен --check КАТАЛОГ или --set-baseline КАТАЛОГ")

    missing = completeness(args.check)
    if missing:
        print(f"НАБОР НЕПОЛОН: не хватает {missing}")
        return 1

    problems = consistency(args.check)
    for problem in problems:
        print(f"РАССИНХРОНИЗАЦИЯ: {problem}")

    if not BASELINE.exists():
        print(f"эталона нет ({BASELINE}); зафиксируйте его: --set-baseline {args.check}")
        return 1

    document = json.loads(BASELINE.read_text(encoding="utf-8"))
    baseline = document["metrics"]

    # СМЕНА ОБЛАСТИ ДЕЛАЕТ ЧАСТЬ МЕТРИК НЕСОПОСТАВИМОЙ, и молчать об этом
    # опаснее, чем отказать. Число значимых участков растёт вместе с длиной
    # побережья: при переходе с прежней области на полную оно выросло со 192 до
    # 523 — не потому, что модель стала лучше, а потому, что берега стало
    # втрое больше. Затвор, сравнивший бы эти числа, отрапортовал бы успех,
    # которого не проверял.
    if document.get("aoi_wgs84") and read_aoi(args.check) != document["aoi_wgs84"]:
        print("ОБЛАСТЬ ИНТЕРЕСА ИЗМЕНИЛАСЬ с момента снятия эталона.")
        print(f"  эталон: {document['aoi_wgs84']}")
        print(f"  набор:  {read_aoi(args.check)}")
        print(
            "Часть метрик через смену области несопоставима: число участков "
            "зависит от длины побережья, а не только от качества модели."
        )
        print("Сверьте набор вручную и снимите новый эталон явно:")
        print(f"  python scripts/release.py --set-baseline {args.check}")
        return 1

    current = read_metrics(args.check)
    passed, verdicts = evaluate(current, baseline)

    print(f"сверка набора {args.check} с эталоном от "
          f"{json.loads(BASELINE.read_text(encoding='utf-8'))['recorded_at_utc']}\n")
    for row in verdicts:
        mark = "  ok  " if row["ok"] else " СТОП "
        print(f"[{mark}] {row['metric']}: эталон {row['baseline']} -> {row['current']}"
              + (f", предел {row['limit']}" if "limit" in row else ""))
        if not row["ok"]:
            print(f"          {row['why']}")

    passed = passed and not problems
    print()
    if not passed:
        print("ВЫПУСК ОТКЛОНЁН. Рабочие артефакты не тронуты.")
        return 1

    print("все допуски соблюдены")
    if args.promote:
        if args.check.resolve() == OUT_DIR.resolve():
            print("набор уже в рабочем каталоге, продвигать нечего")
            return 0
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        for name in RELEASE_FILES:
            shutil.copy2(args.check / name, OUT_DIR / name)
        print(f"продвинуто в {OUT_DIR}: {len(RELEASE_FILES)} файлов")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
