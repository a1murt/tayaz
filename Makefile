.PHONY: help up down logs dev test pipeline masks fit validate assets clean

help:
	@echo "TAYAZ"
	@echo "  make up        — собрать и запустить (http://localhost:8000)"
	@echo "  make down      — остановить"
	@echo "  make logs      — логи контейнера"
	@echo "  make dev       — запустить локально без Docker"
	@echo "  make test      — тесты"
	@echo ""
	@echo "Пересборка модели (нужен доступ к Earth Engine, необязательно):"
	@echo "  make pipeline  — все шаги предвычисления по порядку"
	@echo "  make masks     — годовые водные маски 1992-2026"
	@echo "  make fit       — подгонка отметок осушения"
	@echo "  make validate  — проверка на отложенных годах"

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

pipeline: masks fit validate assets

masks:
	python pipeline/02_masks.py

fit:
	python pipeline/01_level.py
	python pipeline/03_fit.py

validate:
	python pipeline/04_validate.py

assets:
	python pipeline/05_assets.py

clean:
	rm -rf data/raw/masks
