"""
Происхождение данных (data lineage).

Продукт публикует числа, на которые кто-то будет ссылаться. Значит по каждому
опубликованному артефакту должно быть возможно ответить: из каких именно входов
он собран, какой версией кода, когда, и совпадает ли то, что лежит на диске, с
тем, что было при сборке.

Без этого нельзя ни воспроизвести результат за прошлую дату, ни доказать, что
показанная цифра получена из заявленных данных, — а для геопространственного
продукта, попадающего в чужие документы, это основное требование.

Реализовано минимально достаточно и без внешних зависимостей: SHA-256 по входам,
версии окружения, отметка времени в UTC, коммит git, если он доступен.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

# Версия методики. Меняется, когда меняется СМЫСЛ результата: определение маски,
# оцениватель, правило неопределённости. Смена версии обязывает пересобрать
# артефакты — старые и новые числа несравнимы.
METHOD_VERSION = "1.0.0"

_HASH_CHUNK = 1 << 20


def file_digest(path: Path) -> str:
    """SHA-256 файла. Читаем кусками: маски весят десятки мегабайт."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _git_commit() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            cwd=Path(__file__).resolve().parents[1],
        )
        return result.stdout.strip() or None if result.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {"python": sys.version.split()[0]}
    for name in ("numpy", "scipy"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except ImportError:
            versions[name] = "absent"
    return versions


def build_manifest(
    *,
    mask_paths: list[Path],
    level_csv: Path,
    aoi: tuple[float, float, float, float],
    scale_m: int,
    crs: str,
    training_years: list[int],
    extra: dict | None = None,
) -> dict:
    """Полный паспорт сборки артефакта."""
    inputs = []
    for path in sorted(mask_paths):
        inputs.append(
            {
                "name": path.name,
                "sha256": file_digest(path),
                "bytes": path.stat().st_size,
            }
        )

    # Отпечаток входов: если изменился хоть один байт хоть одной маски или ряда
    # уровня, отпечаток другой, и артефакт нельзя выдавать за прежний.
    fingerprint = hashlib.sha256(
        json.dumps(
            {
                "method": METHOD_VERSION,
                "inputs": [item["sha256"] for item in inputs],
                "levels": file_digest(level_csv),
                "aoi": list(aoi),
                "scale_m": scale_m,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()

    return {
        "method_version": METHOD_VERSION,
        "fingerprint": fingerprint,
        "built_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "platform": platform.platform(),
        "packages": _package_versions(),
        "grid": {"aoi_wgs84": list(aoi), "scale_m": scale_m, "crs": crs},
        "training_years": training_years,
        "level_series": {"name": level_csv.name, "sha256": file_digest(level_csv)},
        "masks": inputs,
        "sources": {
            "masks": (
                "Landsat Collection 2 Level-2 (LT05/LE07/LC08/LC09), летний медианный "
                "композит MNDWI > 0, обработка в Google Earth Engine"
            ),
            "levels": (
                "DAHITI satellite altimetry (DGFI-TUM), Schwatke et al. 2015, "
                "doi:10.5194/hess-19-4345-2015"
            ),
        },
        **(extra or {}),
    }


def verify_manifest(manifest: dict, mask_dir: Path, level_csv: Path) -> dict:
    """Сходятся ли входы на диске с тем, из чего собран артефакт.

    Возвращает отчёт, а не бросает исключение: приложение должно уметь
    подняться и честно сообщить о расхождении, а не падать в рестарт-цикл.
    """
    missing: list[str] = []
    changed: list[str] = []

    for item in manifest.get("masks", []):
        path = mask_dir / item["name"]
        if not path.exists():
            missing.append(item["name"])
        elif file_digest(path) != item["sha256"]:
            changed.append(item["name"])

    level_ok = level_csv.exists() and (
        file_digest(level_csv) == manifest.get("level_series", {}).get("sha256")
    )

    return {
        "consistent": not missing and not changed and level_ok,
        "missing_inputs": missing,
        "changed_inputs": changed,
        "level_series_matches": level_ok,
        "note": (
            "Входы недоступны локально — это нормально для развёрнутого приложения: "
            "оно работает на готовом артефакте, а исходные маски в поставку не входят."
            if missing and not changed
            else None
        ),
    }
