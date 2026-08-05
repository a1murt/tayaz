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

# Проверяется СОДЕРЖИМОЕ ответа, а не код. /api/health намеренно отдаёт 200 и в
# деградированном состоянии — чтобы комиссия видела причину вместо контейнера,
# бьющегося в рестарт-цикле. Но для оркестратора «модель не загрузилась» это не
# здоровье: прежняя проверка рапортовала healthy у контейнера без артефактов.
HEALTHCHECK --interval=15s --timeout=5s --start-period=25s --retries=5 \
  CMD python -c "import json,urllib.request,sys; r=urllib.request.urlopen('http://127.0.0.1:8000/api/health',timeout=4); sys.exit(0 if json.load(r).get('status')=='ok' else 1)"

# --limit-concurrency ограничивает число одновременно обрабатываемых запросов:
# без него сотня параллельных обращений к тяжёлым растрам уводит хост по памяти.
# --timeout-keep-alive не даёт удерживать воркер простаивающим соединением.
CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000", \
     "--limit-concurrency", "32", "--timeout-keep-alive", "15"]
