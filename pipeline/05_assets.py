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
OVERPASS_MIRRORS = (
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass-api.de/api/interpreter",
    "https://overpass.osm.jp/api/interpreter",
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


def fetch_one(query: str, label: str) -> list[dict]:
    """Один тематический запрос, по очереди на каждом зеркале."""
    data = urllib.parse.urlencode({"data": query}).encode()
    for mirror in OVERPASS_MIRRORS:
        request = urllib.request.Request(
            mirror, data=data, headers={"User-Agent": "TAYAZ/0.1 (Caspian Hackathon 2026)"}
        )
        try:
            with urllib.request.urlopen(request, timeout=150) as response:
                payload = json.loads(response.read().decode("utf-8"))
            elements = payload.get("elements", [])
            print(f"  {label}: {len(elements)} элементов ({urllib.parse.urlparse(mirror).netloc})")
            return elements
        except Exception as exc:  # noqa: BLE001 — Overpass отвечает по-разному
            print(f"  {label}: {urllib.parse.urlparse(mirror).netloc} — {exc}")
            time.sleep(3)
    print(f"  {label}: ни одно зеркало не ответило, тема пропущена")
    return []


def fetch() -> dict:
    elements: list[dict] = []
    for label, query in QUERIES.items():
        elements.extend(fetch_one(query, label))
    return {"elements": elements}


def main() -> int:
    print(f"запрос Overpass по bbox {BBOX}")
    payload = fetch()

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

    target = G.ROOT / "data" / "assets.geojson"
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
