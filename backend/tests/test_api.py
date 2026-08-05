"""
Тесты HTTP-слоя.

Проверяются не «ручки отвечают 200», а свойства, на которых держится доверие к
продукту: что модель не выдаёт измерение там, где его нет, что экстраполяция
всегда помечена, что деградация без артефактов внятная, и что кэши ограничены.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ARTEFACT = ROOT / "data" / "out" / "fit.npz"
needs_artefact = pytest.mark.skipif(
    not ARTEFACT.exists(), reason="нет артефакта подгонки: запустите make fit"
)


@pytest.fixture(scope="module")
def client() -> TestClient:
    from backend.app.main import app

    return TestClient(app)


@needs_artefact
def test_health_reports_ready(client: TestClient) -> None:
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["training_years"] >= 20, "модель обучена на подозрительно коротком ряде"
    assert 0 < body["resolved_fraction"] < 1


@needs_artefact
def test_meta_always_carries_disclaimer_and_datum_note(client: TestClient) -> None:
    """Оговорки о назначении и о высотной системе обязаны ехать вместе с данными.

    Если продукт когда-нибудь начнут потреблять по API, оговорка не должна
    оставаться только в README, который никто не откроет.
    """
    body = client.get("/api/meta").json()
    assert "промерн" in body["disclaimer"].lower(), "нет оговорки о назначении слоя"
    assert body["datum_note"], "нет оговорки о высотной системе"
    assert "DAHITI" in body["datum_note"]


@needs_artefact
def test_extrapolation_below_observed_range_is_flagged(client: TestClient) -> None:
    """Ниже наблюдённого диапазона ответ обязан нести явный флаг и пояснение."""
    meta = client.get("/api/scenarios").json()
    below = meta["level_observed_min"] - 1.0

    body = client.get("/api/state", params={"level": below}).json()
    assert body["extrapolation"] is True
    assert body["extrapolation_note"]

    inside = client.get("/api/state", params={"level": meta["base_level"]}).json()
    assert inside["extrapolation"] is False, "базовый уровень помечен как экстраполяция"


@needs_artefact
def test_water_area_is_monotone_in_level(client: TestClient) -> None:
    """Чем выше уровень, тем больше воды. Нарушение означает потерю физического смысла."""
    scenarios = client.get("/api/scenarios").json()
    lo, hi = scenarios["level_observed_min"], scenarios["level_observed_max"]
    levels = [lo + (hi - lo) * i / 6 for i in range(7)]

    areas = [
        client.get("/api/state", params={"level": lvl}).json()["water_area_km2"]
        for lvl in levels
    ]
    assert all(a <= b + 1e-6 for a, b in zip(areas, areas[1:])), f"площадь немонотонна: {areas}"


@needs_artefact
def test_probe_never_invents_a_value(client: TestClient) -> None:
    """Вне области интереса и на неразрешённых пикселях запрещено возвращать отметку."""
    outside = client.get("/api/probe", params={"lon": 10.0, "lat": 10.0}).json()
    assert outside["status"] == "outside_aoi"
    assert "drying_level_m" not in outside

    meta = client.get("/api/meta").json()["aoi_wgs84"]
    centre_lon = (meta["lon_min"] + meta["lon_max"]) / 2
    centre_lat = (meta["lat_min"] + meta["lat_max"]) / 2
    inside = client.get("/api/probe", params={"lon": centre_lon, "lat": centre_lat}).json()
    assert inside["status"] in {
        "resolved", "deeper_than_observed", "above_observed", "unresolved",
    }
    if inside["status"] != "resolved":
        assert inside["note"], "статус без объяснения бесполезен пользователю"
        assert "drying_level_m" not in inside


@needs_artefact
def test_hypsometry_is_monotone_and_labelled(client: TestClient) -> None:
    body = client.get("/api/hypsometry").json()
    curve = body["curve"]
    assert len(curve) > 10
    # уровень идёт вниз — площадь суши обязана расти
    areas = [point["land_km2"] for point in curve]
    assert all(a <= b + 1e-6 for a, b in zip(areas, areas[1:])), "кривая немонотонна"
    assert body["note"], "кривая без оговорки об экстраполяции"


@needs_artefact
def test_rasters_are_png_and_cached_bounded(client: TestClient) -> None:
    scenarios = client.get("/api/scenarios").json()
    level = scenarios["base_level"]

    for path, params in [
        ("/api/surface.png", {"level": level}),
        ("/api/bathymetry.png", {}),
        ("/api/uncertainty.png", {}),
    ]:
        response = client.get(path, params=params)
        assert response.status_code == 200, path
        assert response.headers["content-type"] == "image/png"
        assert response.content[:8] == b"\x89PNG\r\n\x1a\n", f"{path} вернул не PNG"
        assert len(response.content) > 1000


@needs_artefact
def test_island_area_is_reported_with_count(client: TestClient) -> None:
    """Острова считаются из самой поверхности, а не берутся из справочника.

    Прежняя редакция теста требовала, чтобы при падении уровня островов
    становилось НЕ БОЛЬШЕ — и это допущение неверно. Падение уровня не только
    сливает острова с материком, но и выводит из-под воды новые банки, которые
    какое-то время остаются изолированными. Число островов немонотонно по
    уровню, и требовать монотонности означало бы проверять не свойство природы,
    а собственное заблуждение.

    Проверяем то, что обязано выполняться: список непуст, площади положительны
    и отсортированы по убыванию, координаты лежат внутри области.
    """
    scenarios = client.get("/api/scenarios").json()
    meta = client.get("/api/meta").json()["aoi_wgs84"]
    body = client.get("/api/islands", params={"level": scenarios["base_level"]}).json()

    islands = body["islands"]
    assert islands, "на базовом уровне не найдено ни одного острова"
    areas = [item["area_km2"] for item in islands]
    assert all(area > 0 for area in areas)
    assert areas == sorted(areas, reverse=True), "острова не отсортированы по площади"

    for item in islands:
        lon, lat = item["centroid_lonlat"]
        assert meta["lon_min"] - 0.5 <= lon <= meta["lon_max"] + 0.5, lon
        assert meta["lat_min"] - 0.5 <= lat <= meta["lat_max"] + 0.5, lat


@needs_artefact
def test_land_only_grows_as_level_falls(client: TestClient) -> None:
    """Инвариант поверхности: при более низком уровне суши не меньше.

    Это и есть монотонность модели, выраженная через API. В отличие от числа
    островов, она обязана выполняться всегда: пиксель, обнажившийся при уровне
    L, остаётся сушей при любом уровне ниже L.
    """
    scenarios = client.get("/api/scenarios").json()
    high = client.get("/api/state", params={"level": scenarios["level_observed_max"]}).json()
    low = client.get("/api/state", params={"level": scenarios["level_observed_min"]}).json()
    assert low["water_area_km2"] <= high["water_area_km2"]


@needs_artefact
def test_island_computation_is_cached(client: TestClient) -> None:
    """Повторный запрос обязан идти из кэша: без этого расширенная сетка ложится."""
    import time

    level = client.get("/api/scenarios").json()["base_level"] - 0.37
    started = time.perf_counter()
    client.get("/api/islands", params={"level": level})
    first = time.perf_counter() - started

    started = time.perf_counter()
    client.get("/api/islands", params={"level": level})
    second = time.perf_counter() - started

    assert second < max(first, 0.01), "второй запрос не быстрее — кэш не работает"


@needs_artefact
def test_validation_report_exposes_all_checks(client: TestClient) -> None:
    """Отчёт проверки обязан отдавать и невыгодные числа тоже."""
    response = client.get("/api/validation")
    if response.status_code == 404:
        pytest.skip("проверка ещё не проводилась")
    body = response.json()
    assert "holdout" in body
    assert body["holdout"]["mean_displacement_m"] > 0
    assert "per_year" in body["holdout"] and len(body["holdout"]["per_year"]) >= 3


@needs_artefact
def test_norms_are_exposed_and_only_publishable_by_default(client: TestClient) -> None:
    """Реестр норм обязан отдаваться вместе со сводкой по статусам.

    Разница между total и publishable — это те нормы, которые показывать
    нельзя. Если сводки нет, потребитель API не отличит «норм всего десять» от
    «десять прошли проверку».
    """
    body = client.get("/api/norms").json()
    summary = body["summary"]
    assert summary["total"] >= 1
    assert summary["publishable"] <= summary["total"]
    assert sum(summary["by_status"].values()) == summary["total"]

    assert len(body["norms"]) == summary["publishable"]
    for norm in body["norms"]:
        assert norm["text_ru"].strip(), "норма без текста бесполезна как ссылка"
        assert norm["article"] or norm["paragraph"], "норма без места в акте"
        assert norm["revision"], "норма без указания редакции неподписываема"


@needs_artefact
def test_dossier_carries_its_legal_section(client: TestClient) -> None:
    """Раздел «правовая привязка» обязан быть непустым — и это регрессионный тест.

    Досье вызывало из реестра функцию, которой в нём не было, а широкий
    `except Exception` превращал это в тихую пометку «реестр недоступен».
    Документ собирался, выглядел целым и не содержал ни одной нормы.

    Отдельно проверяется, что в досье попадают Правила № 120-НҚ: они делятся на
    пункты, а не на статьи, и прежний фильтр полноты записи выбрасывал именно
    их — то есть ровно ту норму, ради которой продукт и нужен.
    """
    params = {"lon_min": 52.4, "lat_min": 45.3, "lon_max": 52.8, "lat_max": 45.6}
    body = client.get("/api/dossier", params=params).json()

    legal = body["legal"]
    assert legal["available"] is True, legal.get("reason")
    assert legal["norms"], "досье собралось без единой нормы"
    assert legal["incomplete_count"] == 0, "запись реестра отброшена как неполная"

    acts = " ".join(norm["act"] for norm in legal["norms"])
    assert "120-НҚ" in acts or "водоохранных зон и полос" in acts

    # Единица величины обязана следовать за данными, а не быть константой:
    # «за десятилетие» при пролёте ряда в девять лет — неверная подпись.
    assert str(body["shift"]["window_years"][1] - body["shift"]["window_years"][0]) in body["shift"]["unit"]


@needs_artefact
def test_dossier_rejects_an_inverted_bbox(client: TestClient) -> None:
    """Перепутанные границы участка — ошибка запроса, а не пустой документ."""
    response = client.get(
        "/api/dossier",
        params={"lon_min": 52.8, "lat_min": 45.3, "lon_max": 52.4, "lat_max": 45.6},
    )
    assert response.status_code == 400
    assert "границы" in response.json()["detail"].lower()


def test_app_starts_without_artefacts_and_says_why(tmp_path, monkeypatch) -> None:
    """Без артефактов приложение обязано подниматься и объяснять, чего не хватает.

    Падение контейнера в рестарт-цикл на старте — худший из возможных вариантов:
    комиссия видит «unhealthy» и не понимает причины.
    """
    import importlib

    monkeypatch.setenv("TAYAZ_OUT_DIR", str(tmp_path))
    import backend.app.model as model_module

    monkeypatch.setattr(model_module, "OUT_DIR", tmp_path)
    main_module = importlib.reload(importlib.import_module("backend.app.main"))

    with TestClient(main_module.app) as degraded:
        body = degraded.get("/api/health").json()
        assert body["status"] == "degraded"
        assert "make pipeline" in body["reason"] or "артефакт" in body["reason"]
        assert degraded.get("/api/state", params={"level": -27.0}).status_code == 503

    # вернуть модуль в нормальное состояние для остальных тестов
    monkeypatch.undo()
    importlib.reload(importlib.import_module("backend.app.main"))


@needs_artefact
def test_edge_segments_are_flagged_and_excluded_from_headline(client: TestClient) -> None:
    """Сегменты у края расчётной сетки не входят в сводные числа.

    У такого сегмента берег срезан границей области, а расстояние до опорной
    линии считается преобразованием расстояний ВНУТРИ массива: ближайшая суша
    опорного года может лежать за пределами области, и тогда берётся более
    далёкая внутренняя — величина завышается. Публиковать их наравне с
    остальными значило бы выдавать за измерение то, что измерено на обрубке.

    Из слоя они при этом не выброшены: потребитель обязан видеть, где область
    кончается, а не гадать, почему берег обрывается.
    """
    layer = client.get("/api/shift").json()
    summary = layer["summary"]
    features = layer["features"]

    edge = [f for f in features if f["properties"].get("at_grid_edge")]
    assert edge, "признак края не проставлен ни одному сегменту"
    assert summary["segments_at_grid_edge"] == len(edge)

    significant_edge = [f for f in edge if f["properties"]["significant"]]

    # Правило отбора воспроизводится здесь ОДИН раз и намеренно: если его
    # переписать ещё и в другом тесте, две копии разойдутся при первой же
    # правке — ровно так этот тест и упал, когда к правилу добавилось условие
    # о достроенном опорном годе.
    usable = [
        f
        for f in features
        if f["properties"]["significant"]
        and not f["properties"]["exceeds_segment"]
        and not f["properties"]["at_grid_edge"]
        and f["properties"]["in_kazakhstan"]
        and f["properties"]["reference_gap_share"] <= 0.25
    ]
    assert summary["segments_usable"] == len(usable), (
        "сводка считает сегменты не по тем же правилам, что и слой"
    )

    assert summary["segments_usable"] < summary["segments_significant"], (
        f"ни один из {len(significant_edge)} краевых значимых сегментов не исключён"
    )
    assert summary["coverage_note"], "исключение без объяснения бесполезно"
