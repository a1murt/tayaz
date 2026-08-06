.PHONY: help up down logs dev test pipeline level masks fit shift isohypse validate assets deck check clean

# Имя области интереса определяет каталог масок. То же значение читает
# pipeline/03_fit.py, поэтому менять его надо в одном месте.
AOI_NAME ?= v3
OUT_DIR ?= data/out

help:
	@echo "TAYAZ"
	@echo "  make up        — собрать и запустить (http://localhost:8000)"
	@echo "  make down      — остановить"
	@echo "  make logs      — логи контейнера"
	@echo "  make dev       — запустить локально без Docker"
	@echo "  make test      — тесты"
	@echo "  make deck      — пересобрать презентацию из артефактов"
	@echo "  make check     — сверить набор артефактов с эталоном качества"
	@echo ""
	@echo "Пересборка модели (нужен доступ к Earth Engine, необязательно):"
	@echo "  make pipeline  — все шаги предвычисления по порядку"
	@echo "  make level     — ряд уровня по летнему окну"
	@echo "  make masks     — годовые водные маски 1992-2026"
	@echo "  make fit       — подгонка отметок осушения"
	@echo "  make shift     — ЯДРО: смещение береговой линии по участкам"
	@echo "  make isohypse  — справочные изогипсы с коридором неопределённости"
	@echo "  make validate  — четыре независимые проверки"

up:
	docker compose up -d --build
	@echo "готово: http://localhost:8000"

down:
	docker compose down

logs:
	docker compose logs -f tayaz

dev:
	python -m uvicorn backend.app.main:app --reload --port 8000

test:
	python -m pytest backend/tests -q

# Порядок важен: смещение и изогипсы читают fit.npz, проверка читает и маски,
# и подгонку. Прежняя редакция цели не собирала ни 06_shift, ни 07_isohypse —
# то есть `make pipeline` не строил главный артефакт продукта.
pipeline: level masks fit shift isohypse validate assets

level:
	python pipeline/01_level.py

masks:
	python pipeline/02_masks.py

fit:
	python pipeline/03_fit.py

shift:
	python pipeline/06_shift.py

# Смещение датума и его интервал передаются ЯВНО и не имеют значений по
# умолчанию в самом скрипте: это предположение, а не измерение, и оно обязано
# быть видно в месте вызова. Числа ниже — оценка по двум парам значений
# (DECISIONS.md, D-02), и они подлежат замене на величину из геодезических
# материалов, после чего коридор сузится примерно втрое.
DATUM_SHIFT ?= -0.51
DATUM_CI ?= 0.46

isohypse:
	python pipeline/07_isohypse.py --datum-shift $(DATUM_SHIFT) --datum-ci $(DATUM_CI)

validate:
	python pipeline/04_validate.py

assets:
	python pipeline/05_assets.py

# Презентация собирается из data/out и потому обязана пересобираться после
# пересчёта модели, иначе на слайдах останутся числа прошлого прогона.
deck:
	python scripts/build_deck.py

# Затвор выпуска. Пересчёт может ухудшить модель, а по карте этого не увидеть:
# она выглядит правдоподобно при любых числах. См. docs/OPERATIONS.md, раздел 4.
check:
	python scripts/release.py --check $(OUT_DIR)

# Удаляются маски ТЕКУЩЕЙ области, а не каталог "masks": прежняя редакция цели
# указывала на имя, которое пайплайн уже не использует, и потому либо не делала
# ничего, либо сносила данные другого прогона.
clean:
	rm -rf data/raw/masks_$(AOI_NAME)
