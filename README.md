# Практическая работа № 2: поиск по регламентам

Левченков Артемий Викторович, вариант 3. Учебный RAG-стенд ищет ответ в PDF и DOCX и показывает, на какой документ опирается ответ.

[Отчёт](отчет.md) · [Схема в draw.io](architecture.drawio)

## Запуск

Понадобятся Docker с Compose и интернет для первой загрузки образов и моделей. Сервисы общаются внутри сети Compose. Основные команды выполняются из корня репозитория.

    docker compose up -d --build --wait
    docker compose exec ollama ollama pull qwen2.5:1.5b
    docker compose exec app python rag.py ingest
    docker compose exec app python rag.py ask 'Что оформляют по форме IT-042?'
    docker compose exec app python rag.py evaluate

Загрузка регламентов при первом запуске скачивает модель эмбеддингов. Вызов `ask` по умолчанию использует гибридный поиск. Для проверки отдельных веток можно добавить `--mode text` или `--mode vector`.

    docker compose down

Команда останавливает стенд. Данные PostgreSQL и скачанные модели хранятся в томах Compose и используются при следующем запуске.
