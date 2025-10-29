# 🔍 Search Data (Embed) - Система семантического поиска

## 📁 Описание

Папка содержит систему семантического поиска с использованием embedding моделей и векторной базы данных Qdrant. Система поддерживает интерактивный и пакетный поиск с детальными метриками производительности и оценки качества.

## 🏗️ Структура папки

```
Search_data (embed)/
├── 📁 configs/                    # Конфигурационные файлы
│   ├── phrase_similarity_config.py # Основная конфигурация моделей и фраз
│   ├── knowledge_base_sets/       # Наборы фраз для векторизации
│   │   ├── sql_nb.json           # SQL база знаний
│   │   ├── B24_Combined.json     # Объединенный набор B24
│   │   ├── B24_new.json          # Новый набор B24
│   │   └── ...
│   └── question_phrases/          # Вопросы для пакетной обработки
│       ├── question_phrases.json
│       ├── question_phrases b24.json
│       └── question_phrases sql nb.json
├── 📁 Embedding Test/            # Система оценки качества
│   ├── evaluate_search_results.py # Оценка результатов поиска
│   ├── etalon_sets/              # Папка с эталонными ответами
│   │   ├── etalon.json           # Основные эталонные ответы
│   │   ├── etalon_sql.json       # Эталоны для SQL базы знаний
│   │   ├── etalon_sql_hard.json  # Эталоны для сложных SQL запросов
│   │   └── etalon b24.json       # Эталоны для B24
│   └── Test_Results/             # Папка с отчетами оценки
│       └── evaluation_report_*.txt
├── 📁 results/                    # Результаты поиска и тестирования
│   ├── sql kb results/          # Результаты по SQL базе знаний
│   ├── sql hard results/        # Результаты сложных SQL запросов
│   ├── b24 results/              # Результаты по B24
│   └── examples results/        # Результаты тестирования контекста
├── 🔧 interactive_search.py      # Главный интерактивный скрипт для поиска
└── 📖 README.md                  # Этот файл
```

## 🚀 Основные компоненты

### 1. **interactive_search.py**
Основной интерактивный скрипт для семантического поиска.

**Возможности:**
- ✅ Выбор набора фраз для векторизации из `knowledge_base_sets/`
- ✅ Очистка существующих коллекций Qdrant
- ✅ Векторизация фраз из конфигурационных файлов
- ✅ Интерактивный поиск по одному запросу
- ✅ Пакетная обработка множества запросов из `question_phrases/`
- ✅ Метрики производительности (embedding time, search time)
- ✅ Сохранение результатов в JSON формате

**Использование:**
```bash
cd "Search_data (embed)"
python3 interactive_search.py
```

**Процесс работы:**
1. Выбор набора фраз (SQL, B24, и т.д.) из `configs/knowledge_base_sets/`
2. Опция очистки коллекций Qdrant
3. Опция векторизации фраз в выбранные коллекции
4. Выбор режима поиска:
   - Одиночный запрос (интерактивный ввод)
   - Пакетная обработка (из файлов в `configs/question_phrases/`)

### 2. **Embedding Test/evaluate_search_results.py**
Система оценки качества результатов поиска по эталонным данным.

**Метрики:**
- 🎯 Балльная система оценки (target_text_first, second, third)
  - **target_text_first** (приоритетный): 5=1-е место, 2=2-е место, 1=3-е место
  - **target_text_second** (второстепенный): 2=1-е место, 4=2-е место, 1=3-е место  
  - **target_text_third** (дополнительный): 1=1-е место, 2=2-е место, 3=3-е место
- 📊 Recall@5 - доля найденных эталонных ответов в топ-5 результатах
- ⏱️ Среднее время векторизации и поиска
- 📈 Рейтинг моделей по качеству поиска

**Использование:**
```bash
cd "Search_data (embed)/Embedding Test"
python3 evaluate_search_results.py
```

**Результат:**
- Отчет сохраняется в `Test_Results/evaluation_report_{timestamp}.txt`
- Детальная статистика по каждой модели
- Единая таблица результатов с рейтингом моделей

## 📊 Поддерживаемые модели

### Активные модели

1. **intfloat/multilingual-e5-base** (768d)
   - Контейнер: `tanuki-embedder-intfloat-base`
   - Коллекция: `demo_768_intfloat_base`
   - Префикс: `passage: ` (для векторизации документов)
   - Префикс: `query: ` (для поисковых запросов)

2. **sentence-transformers/distiluse-base-multilingual-cased-v2** (512d)
   - Контейнер: `tanuki-embedder-distiluse`
   - Коллекция: `demo_512_distiluse`
   - Префикс: нет

### Конфигурация моделей

Модели настраиваются в `configs/phrase_similarity_config.py`:

```python
MODELS_CONFIG = {
    "intfloat_base": {
        "container": "tanuki-embedder-intfloat-base",
        "model_name": "intfloat/multilingual-e5-base",
        "collection": "demo_768_intfloat_base",
        "dimension": 768,
        "hnsw_config": {
            "m": 16,
            "ef_construct": 128,
            "full_scan_threshold": 2000
        }
    },
    "distiluse": {
        "container": "tanuki-embedder-distiluse",
        "model_name": "sentence-transformers/distiluse-base-multilingual-cased-v2",
        "collection": "demo_512_distiluse",
        "dimension": 512,
        "hnsw_config": {
            "m": 16,
            "ef_construct": 100,
            "full_scan_threshold": 2000
        }
    }
}
```

## 🔧 Установка и настройка

### Предварительные требования

- Docker и Docker Compose
- Python 3.8+
- Qdrant (запускается через Docker)

### Установка зависимостей

```bash
pip install -r ../../requirements.txt
```

Основные зависимости:
- `qdrant-client` - клиент для работы с Qdrant
- `sentence-transformers` - работа с embedding моделями
- `numpy` - математические операции

### Запуск Docker контейнеров

```bash
cd ../..
docker-compose up -d
```

Это запустит:
- Qdrant векторную базу данных
- Embedding модели в отдельных контейнерах

## 📈 Метрики и оценка

### Система баллов в evaluate_search_results.py

- **target_text_first** (приоритетный): 5=1-е место, 2=2-е место, 1=3-е место, 0=не найден
- **target_text_second** (второстепенный): 2=1-е место, 4=2-е место, 1=3-е место, 0=не найден
- **target_text_third** (дополнительный): 1=1-е место, 2=2-е место, 3=3-е место, 0=не найден

**Максимальный балл за запрос:** 12 баллов (5+4+3)

### Метрики производительности

- **Recall@5**: Доля найденных эталонных ответов в топ-5 результатах (среди всех трех target_text)
- **Embedding time**: Время векторизации запроса (секунды)
- **Search time**: Время поиска в Qdrant (секунды)
- **Upsert latency**: Время создания и загрузки векторов

## 📋 Результаты тестирования

### SQL Knowledge Base (102 запроса)

Лучшие модели:
- 🥇 **intfloat_base**: 425 баллов, Recall@5: 0.435, Embedding: 1.16с, Search: 0.019с
- 🥈 **distiluse**: 315 баллов, Recall@5: 0.343, Embedding: 0.60с, Search: 0.016с

### SQL Hard Test (20 сложных запросов)

Сложные специализированные SQL запросы показывают более низкую точность поиска для всех моделей.

## 🎯 Примеры использования

### Интерактивный поиск

```bash
python3 interactive_search.py
```

Скрипт проведет вас через:
1. Выбор набора фраз из `configs/knowledge_base_sets/`
2. Опцию очистки коллекций
3. Опцию векторизации фраз
4. Выбор режима поиска (одиночный/пакетный)

### Пакетная обработка

Подготовьте файл с вопросами в `configs/question_phrases/question_phrases.json`:
```json
{
  "questions": [
    "Как настроить воронку продаж?",
    "Что такое SELECT в SQL?",
    ...
  ]
}
```

Выберите в скрипте режим "пакетная обработка".

### Оценка качества

После выполнения поиска запустите оценку:

```bash
cd "Embedding Test"
python3 evaluate_search_results.py
```

**Что делает скрипт:**
1. Загружает эталонные ответы из `etalon_sets/etalon.json`
2. Находит все файлы результатов в `../results/`
3. Сравнивает результаты каждой модели с эталоном
4. Генерирует детальный отчет
5. Сохраняет отчет в `Test_Results/evaluation_report_{timestamp}.txt`

**Формат отчета:**
- Детальная статистика по каждой модели
- Баллы за каждый запрос
- Единая таблица с рейтингом моделей
- Метрики производительности (Recall@5, Embedding time, Search time)

## 🔗 Интеграция

### Добавление новых наборов фраз

1. Создайте JSON файл в `configs/knowledge_base_sets/`:
```json
{
  "name": "Мой набор",
  "description": "Описание набора",
  "phrases": [
    "Фраза 1",
    "Фраза 2",
    ...
  ]
}
```

2. Набор автоматически загрузится при запуске `interactive_search.py`

### Добавление новых вопросов для пакетной обработки

1. Создайте или отредактируйте файл в `configs/question_phrases/`:
```json
{
  "questions": [
    "Вопрос 1",
    "Вопрос 2",
    ...
  ]
}
```

2. Файл `question_phrases.json` используется по умолчанию
3. Можно создать отдельные файлы для разных наборов (например, `question_phrases b24.json`)

### Добавление новых моделей

1. Добавьте модель в `docker-compose.yml` в корне проекта
2. Создайте контейнер для модели
3. Добавьте конфигурацию в `configs/phrase_similarity_config.py`:
   - Укажите контейнер, название модели
   - Настройте параметры HNSW (m, ef_construct, full_scan_threshold)
   - Укажите размерность векторов
4. Запустите `interactive_search.py` и создайте коллекцию через меню

## 📝 Планы развития

- [ ] Добавление больше embedding моделей
- [ ] Оптимизация HNSW параметров на основе результатов тестирования
- [ ] Автоматический выбор оптимальных параметров для каждой модели
- [ ] Веб-интерфейс для поиска
- [ ] API для интеграции с другими системами
- [ ] Поддержка динамической загрузки вопросов для разных наборов фраз

## 🔗 Связанные документы

- Основной README проекта: `../../README.md`
- QUICK_START: `../../QUICK_START.md`

---

**Search Data (Embed)** - Система семантического поиска для анализа текстовых данных с использованием современных embedding моделей и векторных баз данных.