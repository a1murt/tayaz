"""
Тесты эксплуатационного слоя.

Продукт разворачивает не автор, а оператор, у которого нет ни истории решений,
ни возможности спросить. Поэтому проверяется не «ручка отвечает», а то, на что
оператор будет опираться: отличима ли живость от готовности, объявлен ли
контракт версией, ограничена ли частота, и можно ли найти запрос в журнале по
жалобе пользователя.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ARTEFACT = ROOT / "data" / "out" / "fit.npz"
needs_artefact = pytest.mark.skipif(not ARTEFACT.exists(), reason="нет артефакта подгонки")


@pytest.fixture(scope="module")
def client() -> TestClient:
    from backend.app.main import app

    return TestClient(app)


@needs_artefact
def test_liveness_and_readiness_are_separate(client: TestClient) -> None:
    """Живость и готовность отвечают на разные вопросы.

    Перезапускать контейнер, у которого не доехали артефакты, бессмысленно:
    после перезапуска они не появятся, а оркестратор будет крутить его вечно.
    Живость — «нужен ли перезапуск», готовность — «можно ли слать трафик».
    """
    live = client.get("/api/live")
    assert live.status_code == 200
    assert live.json()["status"] == "alive"

    ready = client.get("/api/ready")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"
    assert ready.json()["fingerprint"], "готовность без отпечатка не даёт опоры"


@needs_artefact
def test_contract_is_versioned_and_old_paths_still_work(client: TestClient) -> None:
    """Версионированный путь обязан отдавать то же, что и прежний.

    Путь без версии — обещание, которого нельзя сдержать: любое изменение схемы
    ломает потребителя молча. Дублирование сделано программно, поэтому тест
    сверяет содержимое, а не наличие маршрута.
    """
    for path in ("/api/health", "/api/meta", "/api/shift", "/api/provenance"):
        old = client.get(path)
        new = client.get("/api/v1" + path[len("/api") :])
        assert new.status_code == old.status_code, path
        assert new.content == old.content, f"{path} и его версия расходятся"


@needs_artefact
def test_every_response_carries_a_request_id(client: TestClient) -> None:
    """Без идентификатора жалоба «отдалась ерунда» неразрешима: в журнале нечего искать."""
    response = client.get("/api/health")
    assert response.headers.get("X-Request-Id")

    supplied = client.get("/api/health", headers={"X-Request-Id": "abc123"})
    assert supplied.headers["X-Request-Id"] == "abc123", (
        "переданный клиентом идентификатор обязан сохраняться: иначе сквозная "
        "трассировка через прокси не собирается"
    )


def test_rate_limiter_triggers_and_can_be_disabled(monkeypatch) -> None:
    """Ограничитель обязан срабатывать, иначе он украшение.

    Проверяется сама функция, а не поведение через HTTP: гонять три сотни
    запросов внутри теста дорого, а логика окна от транспорта не зависит.
    """
    import backend.app.main as main_module

    monkeypatch.setattr(main_module, "RATE_LIMIT_REQUESTS", 3)
    monkeypatch.setattr(main_module, "RATE_LIMIT_WINDOW_S", 60)
    monkeypatch.setattr(main_module, "_requests_by_client", {})

    assert not main_module._rate_limited("1.2.3.4")
    assert not main_module._rate_limited("1.2.3.4")
    assert not main_module._rate_limited("1.2.3.4")
    assert main_module._rate_limited("1.2.3.4"), "лимит не сработал"
    assert not main_module._rate_limited("5.6.7.8"), "лимит одного адреса задел другой"

    monkeypatch.setattr(main_module, "RATE_LIMIT_REQUESTS", 0)
    assert not main_module._rate_limited("1.2.3.4"), "нулевой лимит обязан выключать проверку"


@needs_artefact
def test_provenance_reports_artefact_age(client: TestClient) -> None:
    """Возраст набора обязан ехать вместе с данными.

    По самим числам свежий набор от собранного два года назад не отличить:
    и тот и другой выглядят одинаково правдоподобно.
    """
    body = client.get("/api/provenance").json()
    assert body["available"] is True
    assert isinstance(body["age_days"], int)
    assert body["age_days"] >= 0
    assert isinstance(body["stale"], bool)
    assert body["freshness_note"]


def test_release_gate_rejects_a_worse_artefact_set(tmp_path) -> None:
    """Затвор выпуска обязан останавливать ухудшение, а не сообщать о нём.

    Это главное свойство пути обновления: пересчёт может ухудшить модель, и по
    карте этого не увидеть — она выглядит правдоподобно при любых числах.
    """
    import json
    import shutil
    import subprocess

    source = ROOT / "data" / "out"
    if not (ROOT / "data" / "baseline.json").exists():
        pytest.skip("эталон не зафиксирован")

    # Состав набора берётся из самого затвора, а не переписывается здесь. Список
    # уже разошёлся однажды: в затвор добавился слой объектов, и тест стал падать
    # на неполноте вместо проверяемого им ухудшения метрики.
    import importlib.util

    spec = importlib.util.spec_from_file_location("release_gate", ROOT / "scripts" / "release.py")
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)

    for name in gate.RELEASE_FILES:
        if (source / name).exists():
            shutil.copy2(source / name, tmp_path / name)

    validation = json.loads((tmp_path / "validation.json").read_text(encoding="utf-8"))
    validation["holdout"]["mean_displacement_m"] *= 2.0
    (tmp_path / "validation.json").write_text(
        json.dumps(validation, ensure_ascii=False), encoding="utf-8"
    )

    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "release.py"), "--check", str(tmp_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert result.returncode == 1, "ухудшенный набор прошёл затвор"
    assert "ОТКЛОНЁН" in result.stdout
