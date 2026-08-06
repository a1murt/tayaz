"""
Шаг 5. Объекты, для которых считается срок осушения.

Берём реальные объекты OpenStreetMap внутри AOI: острова (в том числе островные
лежбища тюленя), населённые пункты побережья, причалы и пристани, маяки.

Почему именно OSM и почему мы НЕ рисуем границу резервата «Каспий итбалығы»:
официальная граница задана постановлением Правительства РК в текстовом виде,
машиночитаемого слоя в открытом доступе нет. Нарисовать её «на глаз» и показать
жюри как факт — это ровно тот класс ошибок, который вскрывается одним вопросом.
Поэтому в слое только то, у чего есть проверяемая геометрия, а резерват
упоминается текстом с указанием площади из постановления.

Лицензия OSM — ODbL, атрибуция обязательна (см. data/sources.md).

Запуск:  python pipeline/05_assets.py
"""

from __future__ import annotations

import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gee_common as G  # noqa: E402

# Основной инстанс Overpass регулярно отдаёт 504 на площадных запросах,
# поэтому идём по списку зеркал и разбиваем выборку на короткие запросы.
#
# ТОЛЬКО ИНСТАНСЫ С ПОЛНЫМ ПОКРЫТИЕМ МИРА. Региональные добавлять нельзя, и это
# не предосторожность, а замер: `overpass.osm.ch` отвечает за 0,4 с кодом 200 и
# ПУСТЫМ списком на наш прямоугольник, тогда как полные отдают 421-425
# населённых пунктов. Пустой ответ регионального зеркала неотличим от «объектов
# там нет» — он самый быстрый в списке и вытеснил бы верные.
#
# Порядок — по замеру 7 августа 2026 на запросе населённых пунктов по всей
# области (перемеряйте, а не гадайте: доступность зеркал меняется):
#   overpass.openstreetmap.fr   1,9 с   421
#   maps.mail.ru               18,3 с   421
#   overpass.private.coffee    58,1 с   425
#   overpass.kumi.systems      таймаут 60 с
#   overpass-api.de            504
# Из списка удалён `overpass.osm.jp`: сертификат просрочен (SEC_E_CERT_EXPIRED),
# отказ на стороне сервера и не устраняется с нашей стороны.
OVERPASS_MIRRORS = (
    "https://overpass.openstreetmap.fr/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
)

LON_MIN, LAT_MIN, LON_MAX, LAT_MAX = G.AOI_BOUNDS
BBOX = f"{LAT_MIN},{LON_MIN},{LAT_MAX},{LON_MAX}"

# Каждый запрос — одна тема. Так вероятность таймаута кратно ниже, а частичный
# отказ не обнуляет всю выборку.
# `out center` обязателен: `out tags` возвращает теги БЕЗ координат, и объекты
# молча теряются на этапе разбора.
QUERIES = {
    "islands": f'[out:json][timeout:90];(node["place"="island"]({BBOX});way["place"="island"]({BBOX}););out center;',
    "settlements": f'[out:json][timeout:90];node["place"~"^(city|town|village|hamlet)$"]({BBOX});out center;',
    "lighthouses": f'[out:json][timeout:90];node["man_made"="lighthouse"]({BBOX});out center;',
    "piers": f'[out:json][timeout:60];way["man_made"="pier"]({BBOX});out center;',
}

KIND_LABELS = {
    "island": "остров",
    "settlement": "населённый пункт",
    "pier": "причал",
    "lighthouse": "маяк",
    "harbour": "гавань",
    "landmark": "навигационный знак",
}


def classify(tags: dict) -> str | None:
    if tags.get("place") == "island":
        return "island"
    if tags.get("place") in {"city", "town", "village", "hamlet"}:
        return "settlement"
    if tags.get("man_made") == "pier":
        return "pier"
    if tags.get("man_made") == "lighthouse":
        return "lighthouse"
    if tags.get("harbour") == "yes":
        return "harbour"
    if tags.get("seamark:type") == "landmark":
        return "landmark"
    return None


def fetch_one(query: str, label: str) -> list[dict] | None:
    """Один тематический запрос, по очереди на каждом зеркале.

    Возвращает `None`, если ни одно зеркало не дало пригодного ответа. При
    замере зеркала отказали по теме «населённые пункты», и слой записался с 16
    объектами вместо 418 — область в паспорте была верной, поэтому затвор
    выпуска ничего бы не заметил.

    ПУСТОЙ ОТВЕТ НЕ ПРИНИМАЕТСЯ ЗА ОТВЕТ. Зеркало с неполным покрытием отдаёт на
    чужую область код 200 и ноль объектов — замерено на `overpass.osm.ch`: 0,4 с
    и пусто там, где полные инстансы дают 421 объект. Отличить такой ответ от
    «объектов действительно нет» по самому ответу невозможно, поэтому пустой
    результат считается неудачей и опрашивается следующее зеркало.

    Цена этого решения названа прямо: на области, где темы честно пусты, прогон
    откажется писать слой. Для казахстанского побережья все четыре темы
    непусты (12/425/10/98 при замере), а неверный слой хуже отсутствующего.
    """
    data = urllib.parse.urlencode({"data": query}).encode()
    for mirror in OVERPASS_MIRRORS:
        host = urllib.parse.urlparse(mirror).netloc
        request = urllib.request.Request(
            mirror, data=data, headers={"User-Agent": "TAYAZ/0.1 (Caspian Hackathon 2026)"}
        )
        try:
            with urllib.request.urlopen(request, timeout=150) as response:
                payload = json.loads(response.read().decode("utf-8"))
            elements = payload.get("elements", [])
            if not elements:
                print(f"  {label}: {host} — пусто, вероятно нет покрытия; следующее зеркало")
                continue
            print(f"  {label}: {len(elements)} элементов ({host})")
            return elements
        except Exception as exc:  # noqa: BLE001 — Overpass отвечает по-разному
            print(f"  {label}: {host} — {exc}")
            time.sleep(3)
    print(f"  {label}: ни одно зеркало не дало пригодного ответа")
    return None


def fetch() -> tuple[dict, list[str]]:
    elements: list[dict] = []
    failed: list[str] = []
    for label, query in QUERIES.items():
        result = fetch_one(query, label)
        if result is None:
            failed.append(label)
            continue
        elements.extend(result)
    return {"elements": elements}, failed


def main() -> int:
    print(f"запрос Overpass по bbox {BBOX}")
    payload, failed = fetch()
    if failed:
        # Слой не пишется вовсе. Неполный справочный слой хуже отсутствующего:
        # отсутствие видно сразу, а нехватку половины населённых пунктов на
        # карте не отличить от того, что их там и нет.
        print(f"\nОТКАЗ: темы {', '.join(failed)} не получены, слой НЕ записан.")
        print("Overpass отвечает неровно — повторите запуск через несколько минут.")
        return 1

    features = []
    seen: set[tuple] = set()
    for element in payload.get("elements", []):
        tags = element.get("tags", {})
        kind = classify(tags)
        if kind is None:
            continue

        lon = element.get("lon") or (element.get("center") or {}).get("lon")
        lat = element.get("lat") or (element.get("center") or {}).get("lat")
        if lon is None or lat is None:
            continue

        name = tags.get("name:ru") or tags.get("name") or tags.get("name:kk")
        if not name:
            continue

        key = (round(lon, 4), round(lat, 4), name)
        if key in seen:
            continue
        seen.add(key)

        features.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [round(lon, 6), round(lat, 6)]},
                "properties": {
                    "osm_id": f"{element['type']}/{element['id']}",
                    "name": name,
                    "kind": kind,
                    "kind_label": KIND_LABELS[kind],
                    "population": tags.get("population"),
                },
            }
        )

    collection = {
        "type": "FeatureCollection",
        "attribution": "© OpenStreetMap contributors, ODbL",
        "generated_from": "Overpass API",
        "aoi": list(G.AOI_BOUNDS),
        "features": sorted(features, key=lambda f: (f["properties"]["kind"], f["properties"]["name"])),
    }

    # Слой кладётся в каталог артефактов, а не в data/: он привязан к области
    # интереса и обязан проходить затвор выпуска вместе с остальными. Пока он
    # лежал отдельно, пересчёт его не касался — и в выпуске на всё побережье
    # приложение отдавало слой ПЕРВОЙ области: 12 населённых пунктов на
    # прямоугольник 50,4-53,2 в.д. вместо 418 объектов на 48,6-54,2.
    G.OUT_DIR.mkdir(parents=True, exist_ok=True)
    target = G.OUT_DIR / "assets.geojson"
    target.write_text(json.dumps(collection, indent=1, ensure_ascii=False), encoding="utf-8")

    counts: dict[str, int] = {}
    for feature in features:
        kind = feature["properties"]["kind"]
        counts[kind] = counts.get(kind, 0) + 1

    print(f"записано {target}: {len(features)} объектов")
    for kind, count in sorted(counts.items()):
        print(f"  {KIND_LABELS[kind]}: {count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
