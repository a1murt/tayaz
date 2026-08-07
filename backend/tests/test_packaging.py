"""
Тесты упаковки: соберётся ли контейнер и поднимется ли в нём приложение.

ПОЧЕМУ ЭТО ОТДЕЛЬНЫЙ ФАЙЛ. Положение требует, чтобы комиссия развернула проект
самостоятельно, поэтому `docker compose up` — первая команда, которую увидит
проверяющий, и единственная, отказ которой нельзя ничем компенсировать. При этом
образ ломается способами, которых не видно ни одному другому тесту: локальные
прогоны идут из корня репозитория, где на месте ВСЁ, а в образ попадает только
то, что перечислено в `COPY`.

К моменту написания этих тестов образ был сломан тремя независимыми способами
одновременно, и ни один не проявлялся локально:

1. `backend/app/model.py` берёт привязку растра из `pipeline/geo.py`, а каталог
   `pipeline` в образ не копировался — `ModuleNotFoundError` на импорте;
2. `pyproj`, без которого `geo.py` не импортируется, отсутствовал в
   `backend/requirements.txt`;
3. `.dockerignore` не было вовсе, поэтому в контекст сборки уходило 420 МБ, а
   `COPY data /app/data` запекал в образ 285 МБ промежуточных масок.

Первые два дают падение на импорте, то есть контейнер уходит в рестарт-цикл и
`/api/health` не отвечает даже деградированным ответом.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = ROOT / "backend" / "Dockerfile"
DOCKERIGNORE = ROOT / ".dockerignore"
REQUIREMENTS = ROOT / "backend" / "requirements.txt"

needs_dockerfile = pytest.mark.skipif(
    not DOCKERFILE.exists(), reason="нет backend/Dockerfile"
)


def _copied_sources() -> list[str]:
    """Пути-источники из инструкций COPY, кроме отдельных файлов зависимостей."""
    text = DOCKERFILE.read_text(encoding="utf-8")
    sources = []
    for line in text.splitlines():
        match = re.match(r"\s*COPY\s+(\S+)\s+(\S+)\s*$", line)
        if match:
            sources.append(match.group(1))
    return sources


@needs_dockerfile
def test_every_copied_path_exists() -> None:
    """COPY несуществующего пути валит сборку, а не выдаёт предупреждение."""
    for source in _copied_sources():
        assert (ROOT / source).exists(), f"Dockerfile копирует {source}, которого нет"


@needs_dockerfile
def test_image_contains_every_package_the_app_imports_from() -> None:
    """Каталоги, которые приложение добавляет в sys.path, обязаны попасть в образ.

    Проверяется не список из головы, а фактические `sys.path.insert` в модулях
    приложения: если завтра появится ещё одна такая вставка, тест потребует
    добавить каталог в Dockerfile.
    """
    copied = {source.strip("/") for source in _copied_sources()}

    referenced: set[str] = set()
    for module in (ROOT / "backend" / "app").glob("*.py"):
        for match in re.finditer(
            r"sys\.path\.insert\([^)]*?/\s*[\"'](\w+)[\"']", module.read_text(encoding="utf-8")
        ):
            referenced.add(match.group(1))

    missing = {name for name in referenced if name not in copied and (ROOT / name).is_dir()}
    assert not missing, (
        f"приложение импортирует из {sorted(missing)}, но Dockerfile этот каталог "
        "не копирует — контейнер упадёт на импорте"
    )


@needs_dockerfile
def test_runtime_requirements_cover_the_geometry_dependency() -> None:
    """pyproj нужен на этапе ВЫПОЛНЕНИЯ, а не только пересчёта.

    Соблазн держать его в pipeline/requirements.txt велик: модуль лежит в
    каталоге пайплайна. Но импортирует его backend/app/model.py, то есть он
    нужен приложению всегда.
    """
    requirements = REQUIREMENTS.read_text(encoding="utf-8").lower()
    assert "pyproj" in requirements, (
        "backend/app/model.py импортирует pipeline/geo.py, который требует pyproj"
    )


def test_dockerignore_excludes_intermediate_masks() -> None:
    """Маски не нужны приложению и не должны попадать ни в контекст, ни в образ.

    Docker не читает .gitignore, поэтому запись должна быть именно здесь.
    """
    assert DOCKERIGNORE.exists(), "нет .dockerignore: в контекст сборки уйдут все 420 МБ"
    text = DOCKERIGNORE.read_text(encoding="utf-8")
    assert re.search(r"^\s*data/raw/?\s*$", text, re.MULTILINE), (
        "маски data/raw не исключены — они попадут в образ через COPY data"
    )


def test_reference_layer_belongs_to_the_released_model() -> None:
    """Справочный слой объектов обязан быть от той же области, что и модель.

    ПОЧЕМУ ЭТОТ ТЕСТ ЕСТЬ. Слой лежал отдельно от артефактов, в `data/`, и
    пересчёт его не касался: он пережил два расширения области подряд и
    отдавался по API от ПЕРВОЙ — 12 населённых пунктов на прямоугольник
    50,4–53,2 в.д. вместо 418 объектов на 48,6–54,2. Ни одна проверка этого не
    видела, потому что слой ничего не измеряет, а только показывает; на карте
    редкие точки выглядят как отсутствие поселений, а не как отсутствие данных.
    """
    import json

    out = ROOT / "data" / "out"
    assets = out / "assets.geojson"
    meta = out / "fit_meta.json"
    if not assets.exists() or not meta.exists():
        pytest.skip("нет артефактов")

    layer = json.loads(assets.read_text(encoding="utf-8"))
    model = json.loads(meta.read_text(encoding="utf-8"))["aoi_wgs84"]
    expected = [model["lon_min"], model["lat_min"], model["lon_max"], model["lat_max"]]

    assert list(layer.get("aoi", [])) == expected, (
        f"слой объектов собран на области {layer.get('aoi')}, а модель на {expected}"
    )
    kinds = {feature["properties"]["kind"] for feature in layer["features"]}
    assert kinds >= {"island", "settlement", "lighthouse", "pier"}, (
        f"в слое не все темы: {sorted(kinds)} — запрос к Overpass прошёл частично"
    )


def test_no_intermediate_masks_are_tracked_by_git() -> None:
    """Промежуточные маски не должны лежать в репозитории.

    ПОЧЕМУ ЭТОТ ТЕСТ ЕСТЬ. Правило `.gitignore` не снимает с учёта то, что уже
    попало в индекс раньше него. Так и вышло: 49 файлов масок ПРЕЖНЕЙ области
    (195 МБ) оставались отслеживаемыми, хотя и `.gitignore`, и README, и
    docs/STATE.md утверждали обратное. Обнаружено при подготовке к публикации —
    то есть три документа говорили одно, а git делал другое, и никто не спорил.

    Проверяется факт по git, а не по .gitignore: правило может быть верным при
    неверном состоянии индекса, что и было.
    """
    import subprocess

    result = subprocess.run(
        ["git", "ls-files", "data/raw"],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if result.returncode != 0:
        pytest.skip("git недоступен")

    tracked = [line for line in result.stdout.splitlines() if line.strip()]
    masks = [name for name in tracked if "/masks" in name]
    assert not masks, (
        f"в репозитории отслеживается {len(masks)} файлов промежуточных масок "
        f"(например, {masks[0]}). Снимите: git rm -r --cached data/raw/masks_*"
    )
