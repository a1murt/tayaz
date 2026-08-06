#!/usr/bin/env bash
# Полная пересборка модели после экспорта масок.
#
# Ждёт, пока параллельные воркеры 02_masks.py закончат все годы, затем
# последовательно выполняет подгонку и проверки. Ожидание сделано опросом файлов,
# а не флагом от воркеров: воркеров несколько, любой из них может упасть, и
# единственный надёжный признак готовности — наличие самих растров.
set -euo pipefail

cd "$(dirname "$0")/.."

AOI_NAME="${TAYAZ_AOI_NAME:-v3}"
MASK_DIR="data/raw/masks_${AOI_NAME}"
EXPECTED="${EXPECTED_MASKS:-35}"
DEADLINE=$(( $(date +%s) + 5400 ))  # ждём не дольше полутора часов

echo "жду ${EXPECTED} масок в ${MASK_DIR}"
while true; do
  have=$(ls "${MASK_DIR}"/water_*.npy 2>/dev/null | wc -l)
  if [ "$have" -ge "$EXPECTED" ]; then
    echo "все ${have} масок на месте"
    break
  fi
  if [ "$(date +%s)" -gt "$DEADLINE" ]; then
    echo "ОЖИДАНИЕ ИСТЕКЛО: готово ${have} из ${EXPECTED}" >&2
    exit 1
  fi
  sleep 30
done

echo "=== подгонка ==="
python pipeline/03_fit.py

echo "=== проверки ==="
python pipeline/04_validate.py

echo "=== тесты ==="
python -m pytest backend/tests -q

echo "ГОТОВО"
