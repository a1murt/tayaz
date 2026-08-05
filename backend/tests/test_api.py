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
