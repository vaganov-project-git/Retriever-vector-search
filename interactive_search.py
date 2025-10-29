#!/usr/bin/env python3
"""
Интерактивный поиск похожих фраз с использованием различных моделей эмбеддингов
"""

import json
import time
import os
from datetime import datetime
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, VectorParams, Distance
from sentence_transformers import SentenceTransformer

# Импортируем конфигурацию
from configs.phrase_similarity_config import MODELS_CONFIG, PHRASE_SETS, QUESTION_PHRASES

# Конфигурация
QDRANT_CONFIG = {
    "host": "localhost",
    "port": 6333
}

# Конфигурация для Docker контейнеров
QDRANT_DOCKER_CONFIG = {
    "host": "host.docker.internal",
    "port": 6333
}

def get_prefix_for_model(model_name, is_query=False):
    """Определяет префикс для модели"""
    if model_name in ["intfloat_small", "intfloat_base", "arctic"]:
        return "query: " if is_query else "passage: "
    elif model_name in ["gte_base", "gte_multilingual"]:
        return "query: " if is_query else "document: "
    else:
        return ""  # BGE-M3, RuBERT, MiniLM и distiluse не требуют префиксов

def clear_collections():
    """Очищает все коллекции в Qdrant"""
    print("🧹 Очищаем коллекции...")
    print()
    
    client = QdrantClient(host=QDRANT_CONFIG["host"], port=QDRANT_CONFIG["port"])
    
    success_count = 0
    for model_name, model_config in MODELS_CONFIG.items():
        try:
            print(f"--- Очищаем коллекцию: {model_name} ---")
            client.delete_collection(model_config["collection"])
            print(f"✅ {model_name} - коллекция удалена")
            success_count += 1
        except Exception as e:
            print(f"❌ {model_name} - ошибка: {e}")
    
    print(f"\n📊 Успешно очищено: {success_count}/{len(MODELS_CONFIG)} коллекций")
    
    if success_count == 0:
        print("❌ Не удалось очистить коллекции. Продолжаем с существующими.")
        return False
    else:
        print("✅ Коллекции успешно очищены!")
        return True

def create_collections():
    """Создает коллекции в Qdrant"""
    from qdrant_client.models import HnswConfigDiff
    
    client = QdrantClient(host=QDRANT_CONFIG["host"], port=QDRANT_CONFIG["port"])
    
    for model_name, model_config in MODELS_CONFIG.items():
        try:
            # Получаем HNSW конфигурацию из конфига
            hnsw_config = model_config.get("hnsw_config", {
                "m": 16, 
                "ef_construct": 100, 
                "full_scan_threshold": 10000
            })
            
            client.create_collection(
                collection_name=model_config["collection"],
                vectors_config=VectorParams(
                    size=model_config["dimension"],
                    distance=Distance.COSINE
                ),
                hnsw_config=HnswConfigDiff(
                    m=hnsw_config["m"],
                    ef_construct=hnsw_config["ef_construct"],
                    full_scan_threshold=hnsw_config["full_scan_threshold"]
                )
            )
            print(f"✅ Создана коллекция: {model_name} (HNSW: m={hnsw_config['m']}, ef_construct={hnsw_config['ef_construct']})")
        except Exception as e:
            print(f"❌ Ошибка создания коллекции {model_name}: {e}")

def vectorize_phrases(phrase_set_name, phrases):
    """Векторизирует фразы и сохраняет в Qdrant"""
    print(f"🔄 Векторизируем фразы для набора '{phrase_set_name}'...")
    print(f"Количество фраз: {len(phrases)}")
    print()
    
    success_count = 0
    
    for model_name, model_config in MODELS_CONFIG.items():
        try:
            print(f"--- Обрабатываем модель: {model_name} ---")
            
            # Определяем префикс
            prefix = get_prefix_for_model(model_name, is_query=False)
            if prefix:
                print(f"📝 Используем префикс: '{prefix}'")
                prefixed_phrases = [prefix + phrase for phrase in phrases]
            else:
                prefixed_phrases = phrases
            
            # Засекаем время векторизации
            embedding_start = time.time()
            
            # Создаем временный файл для скрипта
            import subprocess
            import tempfile
            
            script_content = f"""
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
import json

model = SentenceTransformer('{model_config["model_name"]}', trust_remote_code=True)
client = QdrantClient(host='{QDRANT_DOCKER_CONFIG["host"]}', port={QDRANT_DOCKER_CONFIG["port"]})

phrases = {json.dumps(prefixed_phrases)}
embeddings = model.encode(phrases, normalize_embeddings=True)

points = []
for i, (phrase, emb) in enumerate(zip(phrases, embeddings)):
    points.append(PointStruct(
        id=i,
        vector=emb.tolist(),
        payload={{"text": phrase, "phrase_set": "{phrase_set_name}"}}
    ))

client.upsert(collection_name='{model_config["collection"]}', points=points)
print("SUCCESS")
"""
            
            # Создаем временный файл
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as temp_file:
                temp_file.write(script_content)
                temp_file_path = temp_file.name
            
            try:
                # Копируем файл в контейнер и выполняем
                subprocess.run([
                    "docker", "cp", temp_file_path, f"{model_config['container']}:/tmp/vectorize.py"
                ], check=True)
                
                result = subprocess.run(
                    ["docker", "exec", model_config["container"], "python", "/tmp/vectorize.py"],
                    capture_output=True,
                    text=True,
                    timeout=300  # Увеличиваем таймаут для больших наборов
                )
                
            finally:
                # Удаляем временный файл
                os.unlink(temp_file_path)
            
            embedding_time = time.time() - embedding_start
            
            if result.returncode == 0:
                print(f"✅ {model_name} - векторы созданы (время: {embedding_time:.3f}с)")
                success_count += 1
            else:
                print(f"❌ {model_name} - ошибка: {result.stderr}")
                
        except Exception as e:
            print(f"❌ {model_name} - ошибка: {e}")
    
    print(f"\n📊 Успешно обработано: {success_count}/{len(MODELS_CONFIG)} моделей")
    
    if success_count == 0:
        print("❌ Не удалось векторизировать фразы. Завершение работы.")
        return False
    else:
        print("✅ Векторизация завершена!")
        return True

def search_similar_phrases(query, model_name, model_config):
    """Ищет похожие фразы для запроса"""
    try:
        print(f"--- Поиск в модели: {model_name} ---")
        
        # Определяем префикс для запроса
        query_prefix = get_prefix_for_model(model_name, is_query=True)
        if query_prefix:
            print(f"📝 Используем префикс для запроса: '{query_prefix}'")
            prefixed_query = query_prefix + query
        else:
            prefixed_query = query
        
        # Засекаем время векторизации
        embedding_start = time.time()
        
        # Векторизируем запрос через Docker контейнер
        import subprocess
        import tempfile
        
        script_content = f"""
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
import json
import time

model = SentenceTransformer('{model_config["model_name"]}', trust_remote_code=True)
client = QdrantClient(host='{QDRANT_DOCKER_CONFIG["host"]}', port={QDRANT_DOCKER_CONFIG["port"]})

query = "{prefixed_query}"

# Засекаем время векторизации
embedding_start = time.time()
query_vector = model.encode([query], normalize_embeddings=True)[0]
embedding_time = time.time() - embedding_start

# Засекаем время поиска
search_start = time.time()
search_results = client.search(
    collection_name='{model_config["collection"]}',
    query_vector=query_vector.tolist(),
    limit=5,
    with_payload=True,
    search_params={{"hnsw_ef": {model_config["hnsw_config"]["ef_construct"]}}}
)
search_time = time.time() - search_start

results = []
for result in search_results:
    results.append({{
        "id": result.id,
        "score": result.score,
        "text": result.payload["text"],
        "phrase_set": result.payload.get("phrase_set", "unknown")
    }})

# Возвращаем результаты и оба времени
output = {{
    "results": results,
    "embedding_time": round(embedding_time, 4),
    "search_time": round(search_time, 4)
}}

print(json.dumps(output, ensure_ascii=False))
"""
        
        # Создаем временный файл
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as temp_file:
            temp_file.write(script_content)
            temp_file_path = temp_file.name
        
        try:
            # Копируем файл в контейнер и выполняем
            subprocess.run([
                "docker", "cp", temp_file_path, f"{model_config['container']}:/tmp/search.py"
            ], check=True)
            
            result = subprocess.run(
                ["docker", "exec", model_config["container"], "python", "/tmp/search.py"],
                capture_output=True,
                text=True,
                timeout=120  # Увеличиваем timeout до 2 минут
            )
            
        finally:
            # Удаляем временный файл
            os.unlink(temp_file_path)
        
        if result.returncode == 0:
            output_data = json.loads(result.stdout)
            search_results = output_data["results"]
            embedding_time = output_data["embedding_time"]
            search_time = output_data["search_time"]
            print(f"✅ {model_name} - найдено {len(search_results)} результатов (векторизация: {embedding_time:.4f}с, поиск: {search_time:.4f}с)")
            return search_results, embedding_time, search_time
        else:
            print(f"❌ {model_name} - ошибка: {result.stderr}")
            return [], 0, 0
            
    except Exception as e:
        print(f"❌ {model_name} - ошибка: {e}")
        return [], 0, 0

def save_search_results(query, results_by_model, phrase_set_name, embedding_times=None, search_times=None):
    """Сохраняет результаты поиска в файл"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"results/search_results_{phrase_set_name}_{timestamp}.json"
    
    os.makedirs("results", exist_ok=True)
    
    output_data = {
        "query": query,
        "phrase_set": phrase_set_name,
        "timestamp": timestamp,
        "results_by_model": results_by_model
    }
    
    # Добавляем времена, если переданы
    if embedding_times:
        output_data["embedding_times"] = embedding_times
    if search_times:
        output_data["search_times"] = search_times
    
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"💾 Результаты сохранены в файл: {filename}")

def process_single_query(query, phrase_set_name):
    """Обрабатывает один запрос"""
    print(f"\n🔍 Ищем похожие фразы для запроса: '{query}'")
    print()
    
    results_by_model = {}
    embedding_times = {}
    search_times = {}
    successful_searches = 0
    
    for model_name, model_config in MODELS_CONFIG.items():
        results, embedding_time, search_time = search_similar_phrases(query, model_name, model_config)
        if results:
            results_by_model[model_name] = results
            embedding_times[model_name] = embedding_time
            search_times[model_name] = search_time
            successful_searches += 1
    
    if successful_searches > 0:
        print(f"\n📊 Найдены результаты в {successful_searches}/{len(MODELS_CONFIG)} моделях")
        
        # Сохраняем результаты с временем поиска
        save_search_results(query, results_by_model, phrase_set_name, embedding_times, search_times)
        
        # Выводим краткую сводку
        print("\n📋 КРАТКАЯ СВОДКА:")
        for model_name, results in results_by_model.items():
            if results:
                best_match = results[0]
                embedding_time = embedding_times.get(model_name, 0)
                search_time = search_times.get(model_name, 0)
                total_time = embedding_time + search_time
                print(f"  {model_name}: {best_match['text'][:50]}... (сходство: {best_match['score']:.3f}, время: {total_time:.4f}с)")
    else:
        print("❌ Не удалось найти похожие фразы ни в одной модели.")
    
    return successful_searches > 0

def process_batch_queries(queries, phrase_set_name):
    """Обрабатывает несколько запросов из набора фраз"""
    print(f"\n🔄 ОБРАБОТКА НАБОРА ЗАПРОСОВ")
    print(f"Набор: {phrase_set_name}")
    print(f"Количество запросов: {len(queries)}")
    print("-" * 50)
    
    successful_queries = 0
    total_queries = len(queries)
    
    for i, query in enumerate(queries, 1):
        print(f"\n[{i}/{total_queries}] Обрабатываем запрос: '{query}'")
        
        if process_single_query(query, phrase_set_name):
            successful_queries += 1
        
        print("-" * 30)
    
    print(f"\n📊 ИТОГИ ОБРАБОТКИ:")
    print(f"Успешно обработано: {successful_queries}/{total_queries} запросов")
    print(f"Процент успеха: {successful_queries/total_queries*100:.1f}%")

def run_interactive_search():
    """Запускает интерактивный поиск"""
    print("🚀 ИНТЕРАКТИВНЫЙ ПОИСК ПОХОЖИХ ФРАЗ")
    print("=" * 60)
    print()
    
    # Настройка коллекций
    print("🧹 НАСТРОЙКА КОЛЛЕКЦИЙ")
    print("-" * 30)
    
    clear_choice = input("Очистить все коллекции в Qdrant? (y/n): ").lower().strip()
    if clear_choice == 'y':
        if clear_collections():
            create_collections()
    print()
    
    # Выбор набора фраз
    print("📝 ВЫБОР НАБОРА ФРАЗ")
    print("-" * 30)
    print("Доступные наборы фраз:")
    for i, (name, phrases) in enumerate(PHRASE_SETS.items(), 1):
        print(f"{i}. {name}")
    
    while True:
        try:
            choice = input(f"\nВыберите набор фраз (1-{len(PHRASE_SETS)}): ").strip()
            if choice.lower() == 'quit':
                print("👋 До свидания!")
                return
            
            choice_num = int(choice)
            if 1 <= choice_num <= len(PHRASE_SETS):
                phrase_set_name = list(PHRASE_SETS.keys())[choice_num - 1]
                phrases = PHRASE_SETS[phrase_set_name]
                break
            else:
                print("❌ Введите число из доступного диапазона.")
        except ValueError:
            print("❌ Введите число.")
    
    print(f"✅ Выбран набор: {phrase_set_name}")
    print()
    
    # Векторизация фраз
    print("🔄 ВЕКТОРИЗАЦИЯ ФРАЗ")
    print("-" * 30)
    
    vectorize_choice = input("Создать новые векторы из выбранного набора фраз? (y/n): ").lower().strip()
    if vectorize_choice == 'y':
        if not vectorize_phrases(phrase_set_name, phrases):
            return
    else:
        print("ℹ️  Используем существующие векторы")
    print()
    
    # Выбор режима поиска
    print("🔍 РЕЖИМ ПОИСКА")
    print("-" * 30)
    print("1. Один запрос (интерактивный режим)")
    print("2. Несколько запросов (пакетная обработка)")
    
    while True:
        mode_choice = input("\nВыберите режим (1-2): ").strip()
        if mode_choice.lower() == 'quit':
            print("👋 До свидания!")
            return
        
        if mode_choice == '1':
            # Интерактивный поиск
            print("\n🔍 ИНТЕРАКТИВНЫЙ ПОИСК")
            print("Введите 'quit' для выхода")
            print("-" * 40)
            
            while True:
                query = input("\nВведите ваш запрос: ").strip()
                
                if query.lower() == 'quit':
                    print("👋 До свидания!")
                    return
                
                if not query:
                    print("❌ Введите непустой запрос.")
                    continue
                
                process_single_query(query, phrase_set_name)
            break
            
        elif mode_choice == '2':
            # Пакетная обработка
            print("\n🔄 ПАКЕТНАЯ ОБРАБОТКА")
            print("-" * 30)
            
            if not QUESTION_PHRASES:
                print("❌ Файл с вопросами для пакетной обработки не найден или пуст.")
                print("Создайте файл configs/question_phrases/question_phrases.json с массивом вопросов.")
                continue
            
            print(f"Найдено {len(QUESTION_PHRASES)} вопросов для пакетной обработки:")
            for i, question in enumerate(QUESTION_PHRASES[:5], 1):  # Показываем первые 5
                print(f"{i}. {question}")
            if len(QUESTION_PHRASES) > 5:
                print(f"... и еще {len(QUESTION_PHRASES) - 5} вопросов")
            
            # Подтверждение
            confirm = input(f"\nОбработать {len(QUESTION_PHRASES)} вопросов? (y/n): ").lower().strip()
            if confirm == 'y':
                process_batch_queries(QUESTION_PHRASES, "Batch_Questions")
            else:
                print("❌ Пакетная обработка отменена.")
            break
            
        else:
            print("❌ Введите 1 или 2.")

if __name__ == "__main__":
    run_interactive_search()
