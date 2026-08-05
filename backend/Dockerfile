FROM python:3.12-slim

# Зависимости ставим отдельным слоем, чтобы правки кода не пересобирали их.
WORKDIR /app
COPY backend/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY backend /app/backend
COPY frontend/static /app/frontend/static
COPY data /app/data
# Пайплайн копируется НЕ ради возможности пересчёта — для него нужен Earth
# Engine, которого в образе нет. Дело в одном модуле: backend/app/model.py
# берёт из pipeline/geo.py привязку растра к координатам. Без этого каталога
# приложение падает на импорте, а не деградирует: обёртка вокруг загрузки
# модели ловит отсутствие артефактов, но не отсутствие модуля.
COPY pipeline /app/pipeline

# Непривилегированный пользователь: контейнеру не нужен root.
RUN useradd --create-home --uid 10001 tayaz && chown -R tayaz /app
USER tayaz

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=25s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health',timeout=4).status==200 else 1)"

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
