"""
Тесты устойчивости и границ.

Аудит безопасности отдельно отметил: ни один тест не покрывал ни повреждённый
артефакт, ни границы параметров, ни целостность сетки. Все находки ниже были
воспроизведены на этом коде, поэтому здесь проверяются не гипотезы, а known
failure modes — каждый тест соответствует конкретной находке.

Общее у них одно: во всех случаях продукт вёл себя не «плохо», а МОЛЧА. Слой,
который идёт в обоснование водоохранной зоны, обязан падать заметно.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ARTEFACT = ROOT / "data" / "out" / "fit.npz"
META = ROOT / "data" / "out" / "fit_meta.json"
needs_artefact = pytest.mark.skipif(not ARTEFACT.exists(), reason="нет артефакта подгонки")


@pytest.fixture(scope="module")
def client() -> TestClient:
    from backend.app.main import app

    return TestClient(app)


# --- целостность артефакта --------------------------------------------------


@needs_artefact
def test_grid_mismatch_is_rejected_before_the_array_is_read(tmp_path) -> None:
    """Подменённый растр обязан отвергаться, и отвергаться ДЁШЕВО.

    Без этой проверки подмена не вызывала ни одной ошибки: привязка к местности
    берёт форму сетки из паспорта, а значения приходили из массива другого
    размера — координаты уезжали молча.

    Отдельно проверяется цена отказа. Формат .npz — это zip, и сжатый файл в
    мегабайт разворачивается в гигабайты. Проверка обязана читать заголовок, а
    не массив, иначе она выполняет атаку прежде, чем её обнаружит.
    """
    import tracemalloc

    from backend.app.model import Tayaz

    shutil.copy(META, tmp_path / "fit_meta.json")
    side = 16384
    zeros = np.zeros((side, side), np.float32)
    np.savez_compressed(
        tmp_path / "fit.npz",
        drying_level=zeros,
        uncertainty=zeros,
        fit_errors=np.zeros((side, side), np.uint8),
        n_valid=np.zeros((side, side), np.uint8),
        always_water=np.zeros((side, side), bool),
        always_dry=np.zeros((side, side), bool),
        levels_sorted=np.zeros(30),
    )
    del zeros

    claimed_bytes = side * side * 4
    assert claimed_bytes > 1_000_000_000, "подложенный массив должен быть заведомо огромным"

    tracemalloc.start()
    try:
        with pytest.raises(ValueError, match="форм"):
            Tayaz(bundle_path=tmp_path / "fit.npz", meta_path=tmp_path / "fit_meta.json")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()

    assert peak < 50_000_000, (
        f"отказ стоил {peak / 1e6:.0f} МБ — значит массив всё-таки разворачивался"
    )


@needs_artefact
def test_missing_array_in_bundle_is_named(tmp_path) -> None:
    """Архив без нужного массива — внятная ошибка, а не KeyError из недр numpy."""
    from backend.app.model import Tayaz

    shutil.copy(META, tmp_path / "fit_meta.json")
    meta = json.loads(META.read_text(encoding="utf-8"))
    shape = (meta["height"], meta["width"])
    np.savez_compressed(tmp_path / "fit.npz", drying_level=np.zeros(shape, np.float32))

    with pytest.raises(ValueError, match="uncertainty"):
        Tayaz(bundle_path=tmp_path / "fit.npz", meta_path=tmp_path / "fit_meta.json")


@pytest.mark.parametrize(
    "payload, label",
    [
        (b"hello world", "посторонние данные"),
        (b"PK\x03\x04 broken", "обрезанный архив"),
    ],
)
def test_corrupt_artefact_degrades_instead_of_killing_the_process(
    tmp_path, monkeypatch, payload: bytes, label: str
) -> None:
    """Битый артефакт обязан давать деградацию, а не падение на импорте.

    Прежняя редакция ловила только FileNotFoundError, и обещание «приложение
    поднимется и объяснит причину» выполнялось в одном случае из четырёх.
    В остальных процесс падал на импорте, а `restart: unless-stopped` превращал
    это в бесконечный рестарт-цикл, при котором HEALTHCHECK не отрабатывает ни
    разу и причина не видна нигде.
    """
    import importlib

    (tmp_path / "fit.npz").write_bytes(payload)
    if META.exists():
        shutil.copy(META, tmp_path / "fit_meta.json")

    monkeypatch.setenv("TAYAZ_OUT_DIR", str(tmp_path))
    import backend.app.model as model_module

    monkeypatch.setattr(model_module, "OUT_DIR", tmp_path)
    main_module = importlib.reload(importlib.import_module("backend.app.main"))

    with TestClient(main_module.app) as degraded:
        body = degraded.get("/api/health").json()
        assert body["status"] == "degraded", f"{label}: приложение не сообщило о деградации"
        assert body["reason"], f"{label}: деградация без причины бесполезна"

    monkeypatch.undo()
    importlib.reload(importlib.import_module("backend.app.main"))


# --- границы параметров -----------------------------------------------------


@needs_artefact
@pytest.mark.parametrize(
    "path, params",
    [
        ("/api/surface.png", {"level": 1e308}),
        ("/api/surface.png", {"level": float("nan")}),
        ("/api/state", {"level": float("nan")}),
        ("/api/islands", {"level": -1e308}),
        ("/api/island-timeline", {"steps": -5}),
        ("/api/probe", {"lon": 1e308, "lat": 0.0}),
    ],
)
def test_out_of_range_parameters_are_rejected_not_crashed(
    client: TestClient, path: str, params: dict
) -> None:
    """Негодный параметр — 422, а не 500.

    Причина у всех шести была одна: `int(round(level * 1000))` без проверки
    диапазона. 500 не только некрасив — он маскирует настоящие сбои, потому что
    в логах неотличим от них.
    """
    assert client.get(path, params=params).status_code == 422


@needs_artefact
def test_island_timeline_cannot_be_asked_for_unbounded_work(client: TestClient) -> None:
    """Число шагов ограничено сверху.

    Каждый шаг размечает связные области по 8,5 млн пикселей (измерено 0,35 с
    на шаг). Без границы один GET заказывает часы процессорного времени, а
    np.linspace выделяет память по числу шагов ещё до входа в цикл.
    """
    assert client.get("/api/island-timeline", params={"steps": 100_000}).status_code == 422
    assert client.get("/api/island-timeline", params={"steps": 6}).status_code == 200


# --- сетевая поверхность ----------------------------------------------------


@needs_artefact
def test_preflight_does_not_grant_methods_that_do_not_exist(client: TestClient) -> None:
    """Preflight не должен подтверждать DELETE: не-GET маршрутов в приложении нет.

    Со звёздочкой в allow_methods браузеру заранее подтверждались DELETE, PUT и
    POST — разрешение на маршруты, которых пока нет, в частности на будущий
    эндпоинт досье.
    """
    response = client.options(
        "/api/shift",
        headers={
            "Origin": "https://example.test",
            "Access-Control-Request-Method": "DELETE",
        },
    )
    allowed = response.headers.get("access-control-allow-methods", "")
    assert "DELETE" not in allowed
    assert "PUT" not in allowed


@needs_artefact
def test_security_headers_are_present(client: TestClient) -> None:
    """Заголовков не было ни одного; проверяется минимальный набор."""
    headers = client.get("/api/health").headers
    assert headers.get("X-Content-Type-Options") == "nosniff"
    assert headers.get("Referrer-Policy") == "no-referrer"


# --- оговорки, уходящие с данными -------------------------------------------


@needs_artefact
def test_meta_states_the_limits_first_and_says_no_depth(client: TestClient) -> None:
    """`/api/meta` обязан назвать ограничения, а не только описать данные.

    Оговорка едет с данными потому, что интегратор README не откроет. Слово
    «псевдоглубины» здесь запрещено отдельно: приставка не делает запрещённое
    утверждение допустимым.
    """
    body = client.get("/api/meta").json()
    disclaimer = body["disclaimer"].lower()

    assert "псевдоглуб" not in disclaimer
    assert "абсолютных вертикальных измерений" in disclaimer
    assert body["scale_note"], "нет оговорки о масштабе"
    assert "1:100 000" in body["scale_note"]


def test_a_year_without_observations_stops_the_fit() -> None:
    """Год из сплошных «нет данных» обязан останавливать подгонку, а не худеть в ней.

    ПОЧЕМУ ЭТО ТЕСТ. Отказ получения маски выглядит как год, в котором нигде
    ничего не видно: файл на месте, форма верна, стек собирается. Оценщик не
    засчитает по такому году ни одного наблюдения, подгонка пройдёт, а паспорт
    назовёт год обучающим — поддержка оценки уменьшится молча. Это тот же
    случай, что пустой ответ зеркала Overpass: успех по форме без содержания.

    Порог отделяет отказ от бедных данных, а не хорошие годы от плохих: самый
    тонкий реальный год (2003, 37 сцен) даёт 71,8% наблюдённой площади.
    """
    import importlib.util

    spec = importlib.util.spec_from_file_location("fit_stage", ROOT / "pipeline" / "03_fit.py")
    fit_stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fit_stage)

    good = np.zeros((4, 4), np.uint8)
    empty = np.full((4, 4), 255, np.uint8)

    coverage = fit_stage.audit_year_coverage(np.stack([good, good]), [2001, 2002])
    assert coverage == {"2001": 1.0, "2002": 1.0}

    with pytest.raises(SystemExit) as failure:
        fit_stage.audit_year_coverage(np.stack([good, empty]), [2001, 2002])
    assert "2002" in str(failure.value), "в сообщении обязан быть назван виновный год"

    # Тонкий, но настоящий год проходит: 2003-й с его 71,8% не должен блокировать выпуск.
    thin = np.full((4, 4), 255, np.uint8)
    thin[:3] = 0  # наблюдено 75% площади
    fit_stage.audit_year_coverage(np.stack([good, thin]), [2001, 2003])
