# Конфигурация для тестирования косинусной схожести фраз

import json
import os

# Наборы фраз для тестирования: загружаются из JSON файлов в каталоге knowledge_base_sets
def _load_phrase_sets():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    phrase_sets_dir = os.path.join(base_dir, "knowledge_base_sets")
    loaded_sets = {}
    if not os.path.isdir(phrase_sets_dir):
        return loaded_sets
    for filename in os.listdir(phrase_sets_dir):
        if not filename.lower().endswith(".json"):
            continue
        filepath = os.path.join(phrase_sets_dir, filename)
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Ожидаем формат {"name": "ЛУК", "phrases": ["...", ...]}
            name = data.get("name")
            phrases = data.get("phrases")
            if isinstance(name, str) and isinstance(phrases, list):
                loaded_sets[name] = phrases
        except Exception:
            # Пропускаем некорректные файлы без падения
            continue
    return loaded_sets

PHRASE_SETS = _load_phrase_sets()

# Наборы вопросов для пакетной обработки
def _load_question_phrases():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    question_file = os.path.join(base_dir, "question_phrases", "question_phrases.json")
    if not os.path.isfile(question_file):
        return []
    try:
        with open(question_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        questions = data.get("questions", [])
        if isinstance(questions, list):
            return questions
    except Exception:
        pass
    return []

QUESTION_PHRASES = _load_question_phrases()

# Конфигурация моделей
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

# Настройки Qdrant
QDRANT_CONFIG = {
    "host": "host.docker.internal",
    "port": 6333
}

# Настройки вывода
OUTPUT_CONFIG = {
    "results_dir": "results",
    "timestamp_format": "%Y%m%d_%H%M%S"
}
