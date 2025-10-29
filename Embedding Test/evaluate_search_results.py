#!/usr/bin/env python3
"""
Скрипт для оценки качества поиска по результатам из папки results
Сравнивает ТОП-3 ответа каждой модели с эталонными ответами из etalon_sets/etalon.json
"""

import json
import os
import glob
from typing import Dict, List, Tuple
from datetime import datetime

def load_etalon(etalon_path: str) -> Dict[str, Dict[str, str]]:
    """Загружает эталонные ответы из etalon_sets/etalon.json"""
    with open(etalon_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    etalon = {}
    for test in data['tests']:
        query = test['query']
        # Поддерживаем новый формат с тремя целевыми текстами
        if 'target_text_first' in test and 'target_text_second' in test and 'target_text_third' in test:
            etalon[query] = {
                'first': test['target_text_first'],
                'second': test['target_text_second'],
                'third': test['target_text_third']
            }
        elif 'target_text_first' in test and 'target_text_second' in test:
            etalon[query] = {
                'first': test['target_text_first'],
                'second': test['target_text_second'],
                'third': None
            }
        elif 'target_text' in test:
            # Для обратной совместимости со старым форматом
            etalon[query] = {
                'first': test['target_text'],
                'second': None,
                'third': None
            }
    
    return etalon

def load_search_results(results_dir: str) -> List[Dict]:
    """Загружает все файлы результатов поиска"""
    pattern = os.path.join(results_dir, "search_results_*.json")
    result_files = glob.glob(pattern)
    
    all_results = []
    for file_path in result_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                all_results.append(data)
        except Exception as e:
            print(f"Ошибка загрузки файла {file_path}: {e}")
    
    return all_results

def normalize_text(text: str) -> str:
    """Нормализует текст для сравнения (убирает префиксы, лишние пробелы)"""
    # Убираем префиксы моделей
    prefixes = ["query: ", "passage: ", "document: "]
    for prefix in prefixes:
        if text.startswith(prefix):
            text = text[len(prefix):]
    
    # Нормализуем пробелы
    text = ' '.join(text.split())
    return text.strip()

def normalize_query(query: str) -> str:
    """Нормализует запрос для сравнения"""
    # Убираем лишние пробелы и приводим к нижнему регистру
    return ' '.join(query.split()).lower()

def find_matching_etalon_query(query: str, etalon: Dict[str, Dict[str, str]]) -> str:
    """Находит соответствующий запрос в эталонных данных"""
    normalized_query = normalize_query(query)
    
    # Сначала попробуем точное совпадение
    for etalon_query in etalon.keys():
        if normalize_query(etalon_query) == normalized_query:
            return etalon_query
    
    # Затем попробуем частичное совпадение (эталонный запрос содержится в нашем)
    # Учитываем, что в etalon.json запросы могут быть обрезаны на "..."
    for etalon_query in etalon.keys():
        normalized_etalon = normalize_query(etalon_query)
        # Убираем "..." из конца эталонного запроса для сравнения
        if normalized_etalon.endswith('...'):
            normalized_etalon = normalized_etalon[:-3].strip()
        
        if normalized_etalon in normalized_query:
            return etalon_query
    
    # И наоборот (наш запрос содержится в эталонном)
    for etalon_query in etalon.keys():
        normalized_etalon = normalize_query(etalon_query)
        # Убираем "..." из конца эталонного запроса для сравнения
        if normalized_etalon.endswith('...'):
            normalized_etalon = normalized_etalon[:-3].strip()
        
        if normalized_query in normalized_etalon:
            return etalon_query
    
    return None

def calculate_recall_at_k(target_texts: Dict[str, str], search_results: List[Dict], k: int = 5) -> float:
    """
    Вычисляет Recall@k для заданного количества результатов поиска
    
    Args:
        target_texts: Словарь с эталонными текстами (first, second, third)
        search_results: Список результатов поиска от модели
        k: Количество результатов для анализа (по умолчанию 5)
    
    Returns:
        Recall@k как число от 0.0 до 1.0
    """
    if not search_results:
        return 0.0
    
    # Создаем множество эталонных текстов для быстрого поиска
    target_texts_set = set()
    for key, text in target_texts.items():
        if text:  # Проверяем, что текст не пустой
            normalized_text = normalize_text(text)
            target_texts_set.add(normalized_text)
    
    if not target_texts_set:
        return 0.0
    
    # Берем первые k результатов
    top_k_results = search_results[:k]
    
    # Создаем множество найденных текстов
    found_texts_set = set()
    for result in top_k_results:
        normalized_text = normalize_text(result['text'])
        found_texts_set.add(normalized_text)
    
    # Вычисляем пересечение
    intersection = target_texts_set.intersection(found_texts_set)
    
    # Recall@k = количество найденных эталонных текстов / общее количество эталонных текстов
    recall_at_k = len(intersection) / len(target_texts_set)
    
    return recall_at_k

def extract_timing_metrics(search_results: List[Dict]) -> Dict[str, Dict[str, List[float]]]:
    """
    Извлекает метрики времени (embedding_times и search_times) из результатов поиска
    
    Returns:
        Dict с ключами 'embedding_times' и 'search_times', где значения - это
        словари {model_name: [список_времен]}
    """
    embedding_times = {}
    search_times = {}
    
    for result_data in search_results:
        # Извлекаем embedding_times
        if 'embedding_times' in result_data:
            for model_name, embedding_time in result_data['embedding_times'].items():
                if model_name not in embedding_times:
                    embedding_times[model_name] = []
                embedding_times[model_name].append(embedding_time)
        
        # Извлекаем search_times
        if 'search_times' in result_data:
            for model_name, search_time in result_data['search_times'].items():
                if model_name not in search_times:
                    search_times[model_name] = []
                search_times[model_name].append(search_time)
    
    return {
        'embedding_times': embedding_times,
        'search_times': search_times
    }

def calculate_average_times(timing_metrics: Dict[str, Dict[str, List[float]]]) -> Dict[str, Dict[str, float]]:
    """
    Вычисляет средние времена для каждой модели
    
    Returns:
        Dict с ключами 'embedding_times' и 'search_times', где значения - это
        словари {model_name: среднее_время}
    """
    avg_times = {
        'embedding_times': {},
        'search_times': {}
    }
    
    for metric_type in ['embedding_times', 'search_times']:
        for model_name, times_list in timing_metrics[metric_type].items():
            if times_list:
                avg_times[metric_type][model_name] = sum(times_list) / len(times_list)
            else:
                avg_times[metric_type][model_name] = 0.0
    
    return avg_times

def calculate_score(target_texts: Dict[str, str], search_results: List[Dict]) -> Tuple[int, int, int]:
    """
    Вычисляет баллы за поиск для трех вариантов ответов:
    
    target_text_first (приоритетный):
    - 5 баллов если на 1 месте, 2 балла если на 2 месте, 1 балл если на 3 месте
    
    target_text_second (второстепенный):
    - 2 балла если на 1 месте, 4 балла если на 2 месте, 1 балл если на 3 месте
    
    target_text_third (дополнительный):
    - 1 балл если на 1 месте, 2 балла если на 2 месте, 3 балла если на 3 месте
    
    Возвращает: (баллы_за_first, баллы_за_second, баллы_за_third)
    """
    first_score = 0
    second_score = 0
    third_score = 0
    
    # Ищем first (приоритетный ответ)
    if target_texts['first']:
        first_normalized = normalize_text(target_texts['first'])
        for i, result in enumerate(search_results[:3]):
            result_text = normalize_text(result['text'])
            if result_text == first_normalized:
                if i == 0:  # 1-е место
                    first_score = 5
                elif i == 1:  # 2-е место
                    first_score = 2
                elif i == 2:  # 3-е место
                    first_score = 1
                break
    
    # Ищем second (второстепенный ответ)
    if target_texts['second']:
        second_normalized = normalize_text(target_texts['second'])
        for i, result in enumerate(search_results[:3]):
            result_text = normalize_text(result['text'])
            if result_text == second_normalized:
                if i == 0:  # 1-е место
                    second_score = 2
                elif i == 1:  # 2-е место
                    second_score = 4
                elif i == 2:  # 3-е место
                    second_score = 1
                break
    
    # Ищем third (дополнительный ответ)
    if target_texts['third']:
        third_normalized = normalize_text(target_texts['third'])
        for i, result in enumerate(search_results[:3]):
            result_text = normalize_text(result['text'])
            if result_text == third_normalized:
                if i == 0:  # 1-е место
                    third_score = 1
                elif i == 1:  # 2-е место
                    third_score = 2
                elif i == 2:  # 3-е место
                    third_score = 3
                break
    
    return first_score, second_score, third_score

def evaluate_models(etalon: Dict[str, Dict[str, str]], search_results: List[Dict]) -> Dict[str, Dict[str, Dict[str, int]]]:
    """Оценивает все модели по всем запросам"""
    
    # Собираем результаты по моделям и запросам
    model_scores = {}
    
    for result_data in search_results:
        query = result_data['query']
        phrase_set = result_data['phrase_set']
        
        # Ищем соответствующий запрос в эталонных данных
        matching_etalon_query = find_matching_etalon_query(query, etalon)
        if not matching_etalon_query:
            print(f"⚠️  Нет эталонного ответа для запроса: {query}")
            continue
            
        target_texts = etalon[matching_etalon_query]
        results_by_model = result_data['results_by_model']
        
        for model_name, model_results in results_by_model.items():
            if model_name not in model_scores:
                model_scores[model_name] = {}
            
            first_score, second_score, third_score = calculate_score(target_texts, model_results)
            recall_at_5 = calculate_recall_at_k(target_texts, model_results, k=5)
            
            model_scores[model_name][query] = {
                'first': first_score,
                'second': second_score,
                'third': third_score,
                'total': first_score + second_score + third_score,
                'recall_at_5': recall_at_5
            }
    
    return model_scores

def generate_report(model_scores: Dict[str, Dict[str, Dict[str, int]]], etalon: Dict[str, Dict[str, str]], avg_times: Dict[str, Dict[str, float]] = None) -> str:
    """Генерирует отчет в виде таблицы"""
    
    # Получаем все уникальные запросы
    all_queries = set()
    for model_data in model_scores.values():
        all_queries.update(model_data.keys())
    all_queries = sorted(list(all_queries))
    
    # Заголовок таблицы
    report = []
    report.append("=" * 150)
    report.append("ОЦЕНКА КАЧЕСТВА ПОИСКА ПО МОДЕЛЯМ (НОВАЯ СИСТЕМА БАЛЛОВ)")
    report.append("=" * 150)
    report.append("target_text_first (приоритетный): 5=1-е место, 2=2-е место, 1=3-е место, 0=не найден")
    report.append("target_text_second (второстепенный): 2=1-е место, 4=2-е место, 1=3-е место, 0=не найден")
    report.append("target_text_third (дополнительный): 1=1-е место, 2=2-е место, 3=3-е место, 0=не найден")
    report.append("Максимум за запрос: 12 баллов (5+4+3)")
    report.append("")
    
    # Единая таблица с основными метриками
    if avg_times:
        report.append("🏆 ЕДИНАЯ ТАБЛИЦА РЕЗУЛЬТАТОВ")
        report.append("=" * 120)
        report.append(f"{'Место':<6} {'Модель':<20} {'Баллы':<8} {'Процент':<10} {'Recall@5':<10} {'Embedding':<12} {'Search':<12} {'Запросов':<10}")
        report.append("-" * 120)
        
        # Сортируем модели по баллам (убывание)
        sorted_models = sorted(model_scores.items(), key=lambda x: sum(data['total'] for data in x[1].values()), reverse=True)
        
        medals = ['🥇', '🥈', '🥉', '4️⃣', '5️⃣', '6️⃣', '7️⃣', '8️⃣', '9️⃣']
        
        for i, (model_name, model_data) in enumerate(sorted_models):
            total_queries = len(model_data)
            total_scores = [data['total'] for data in model_data.values()]
            recall_scores = [data['recall_at_5'] for data in model_data.values()]
            
            total_all = sum(total_scores)
            max_possible = total_queries * 12
            percentage = (total_all / max_possible * 100) if max_possible > 0 else 0
            avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
            
            # Временные метрики
            avg_embedding = avg_times['embedding_times'].get(model_name, 0.0)
            avg_search = avg_times['search_times'].get(model_name, 0.0)
            
            medal = medals[i] if i < len(medals) else f'{i+1}️⃣'
            
            report.append(f"{medal:<6} {model_name:<20} {total_all:<8} {percentage:<10.1f}% {avg_recall:<10.3f} {avg_embedding:<12.4f} {avg_search:<12.4f} {total_queries:<10}")
        
        report.append("-" * 120)
        report.append("")
        report.append("📊 ОБЪЯСНЕНИЕ МЕТРИК:")
        report.append("• Баллы - общее количество набранных баллов")
        report.append("• Процент - эффективность относительно максимума (100% = идеал)")
        report.append("• Recall@5 - доля найденных эталонных ответов в топ-5")
        report.append("• Embedding - среднее время векторизации запроса (секунды)")
        report.append("• Search - среднее время поиска в Qdrant (секунды)")
        report.append("")
        report.append("=" * 120)
        report.append("")
    
    # Заголовки колонок
    header = f"{'Модель':<20}"
    for query in all_queries:
        # Сокращаем длинные запросы для таблицы
        short_query = query[:25] + "..." if len(query) > 25 else query
        header += f"{short_query:<30}"
    header += f"{'ИТОГО':<10}"
    report.append(header)
    report.append("-" * len(header))
    
    # Данные по моделям
    for model_name in sorted(model_scores.keys()):
        row = f"{model_name:<20}"
        total_score = 0
        
        for query in all_queries:
            scores = model_scores[model_name].get(query, {'first': 0, 'second': 0, 'third': 0, 'total': 0, 'recall_at_5': 0.0})
            total_score += scores['total']
            row += f"{scores['total']:<30}"
        
        row += f"{total_score:<10}"
        report.append(row)
    
    report.append("-" * len(header))
    
    # Итоговая строка
    total_row = f"{'ИТОГО':<20}"
    for query in all_queries:
        query_total = sum(model_scores[model].get(query, {'total': 0})['total'] for model in model_scores.keys())
        total_row += f"{query_total:<30}"
    total_row += f"{sum(sum(model_data[query]['total'] for query in model_data) for model_data in model_scores.values()):<10}"
    report.append(total_row)
    
    report.append("")
    report.append("=" * 150)
    
    # Таблица с Recall@5
    report.append("ТАБЛИЦА RECALL@5:")
    report.append("=" * 150)
    report.append("Recall@5 показывает, какая доля эталонных ответов найдена в топ-5 результатах")
    report.append("")
    
    # Заголовок таблицы Recall@5
    recall_header = f"{'Модель':<20}"
    for query in all_queries:
        short_query = query[:25] + "..." if len(query) > 25 else query
        recall_header += f"{short_query:<30}"
    recall_header += f"{'СРЕДНИЙ':<10}"
    report.append(recall_header)
    report.append("-" * len(recall_header))
    
    # Данные по моделям для Recall@5
    for model_name in sorted(model_scores.keys()):
        row = f"{model_name:<20}"
        recall_scores = []
        
        for query in all_queries:
            scores = model_scores[model_name].get(query, {'recall_at_5': 0.0})
            recall_at_5 = scores['recall_at_5']
            recall_scores.append(recall_at_5)
            row += f"{recall_at_5:<30.3f}"
        
        avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
        row += f"{avg_recall:<10.3f}"
        report.append(row)
    
    report.append("-" * len(recall_header))
    
    # Итоговая строка для Recall@5
    total_recall_row = f"{'ИТОГО':<20}"
    for query in all_queries:
        query_avg_recall = sum(model_scores[model].get(query, {'recall_at_5': 0.0})['recall_at_5'] for model in model_scores.keys()) / len(model_scores)
        total_recall_row += f"{query_avg_recall:<30.3f}"
    # Рассчитываем общий средний Recall@5 безопасно
    total_recall = 0
    total_queries = 0
    for model_data in model_scores.values():
        for query_data in model_data.values():
            if 'recall_at_5' in query_data:
                total_recall += query_data['recall_at_5']
                total_queries += 1
    
    overall_avg_recall = total_recall / total_queries if total_queries > 0 else 0
    total_recall_row += f"{overall_avg_recall:<10.3f}"
    report.append(total_recall_row)
    
    report.append("")
    report.append("=" * 150)
    
    # Детальная статистика
    report.append("ДЕТАЛЬНАЯ СТАТИСТИКА:")
    report.append("")
    
    for model_name in sorted(model_scores.keys()):
        model_data = model_scores[model_name]
        total_queries = len(model_data)
        
        # Подсчитываем баллы по категориям
        first_scores = [data['first'] for data in model_data.values()]
        second_scores = [data['second'] for data in model_data.values()]
        third_scores = [data['third'] for data in model_data.values()]
        total_scores = [data['total'] for data in model_data.values()]
        recall_scores = [data['recall_at_5'] for data in model_data.values()]
        
        total_first = sum(first_scores)
        total_second = sum(second_scores)
        total_third = sum(third_scores)
        total_all = sum(total_scores)
        avg_recall_at_5 = sum(recall_scores) / len(recall_scores) if recall_scores else 0.0
        
        max_possible = total_queries * 12  # Максимум 5+4+3 балла за запрос
        percentage = (total_all / max_possible * 100) if max_possible > 0 else 0
        
        report.append(f"{model_name}:")
        report.append(f"  Всего запросов: {total_queries}")
        report.append(f"  Баллы first: {total_first}, second: {total_second}, third: {total_third}, общий: {total_all}/{max_possible}")
        report.append(f"  Процент успеха: {percentage:.1f}%")
        report.append(f"  Средний Recall@5: {avg_recall_at_5:.3f}")
        
        # Распределение по позициям для first (5,2,1,0)
        first_positions = {5: 0, 2: 0, 1: 0, 0: 0}
        for score in first_scores:
            if score in first_positions:
                first_positions[score] += 1
        
        # Распределение по позициям для second (2,4,1,0)
        second_positions = {2: 0, 4: 0, 1: 0, 0: 0}
        for score in second_scores:
            if score in second_positions:
                second_positions[score] += 1
        
        # Распределение по позициям для third (1,2,3,0)
        third_positions = {1: 0, 2: 0, 3: 0, 0: 0}
        for score in third_scores:
            if score in third_positions:
                third_positions[score] += 1
        
        report.append(f"  First (5,2,1,0): {first_positions[5]},{first_positions[2]},{first_positions[1]},{first_positions[0]}")
        report.append(f"  Second (2,4,1,0): {second_positions[2]},{second_positions[4]},{second_positions[1]},{second_positions[0]}")
        report.append(f"  Third (1,2,3,0): {third_positions[1]},{third_positions[2]},{third_positions[3]},{third_positions[0]}")
        report.append("")
    
    return "\n".join(report)

def main():
    """Основная функция"""
    
    # Пути к файлам
    script_dir = os.path.dirname(os.path.abspath(__file__))
    etalon_path = os.path.join(script_dir, "etalon_sets", "etalon.json")
    results_dir = os.path.join(os.path.dirname(script_dir), "results")
    
    print("🔍 Загрузка эталонных ответов...")
    etalon = load_etalon(etalon_path)
    print(f"✅ Загружено {len(etalon)} эталонных ответов")
    
    # Подсчитываем количество first, second и third ответов
    first_count = sum(1 for data in etalon.values() if data['first'])
    second_count = sum(1 for data in etalon.values() if data['second'])
    third_count = sum(1 for data in etalon.values() if data['third'])
    print(f"   - target_text_first: {first_count}")
    print(f"   - target_text_second: {second_count}")
    print(f"   - target_text_third: {third_count}")
    
    print("\n📁 Загрузка результатов поиска...")
    search_results = load_search_results(results_dir)
    print(f"✅ Загружено {len(search_results)} файлов результатов")
    
    print("\n🧮 Вычисление оценок...")
    model_scores = evaluate_models(etalon, search_results)
    
    print("\n⏱️ Извлечение временных метрик...")
    timing_metrics = extract_timing_metrics(search_results)
    avg_times = calculate_average_times(timing_metrics)
    
    # Выводим информацию о временных метриках
    if avg_times['embedding_times']:
        print(f"✅ Найдены метрики времени для {len(avg_times['embedding_times'])} моделей")
        for model_name, avg_time in avg_times['embedding_times'].items():
            print(f"   - {model_name}: embedding={avg_time:.4f}с, search={avg_times['search_times'].get(model_name, 0.0):.4f}с")
    else:
        print("⚠️ Временные метрики не найдены в файлах результатов")
    
    print("\n📊 Генерация отчета...")
    report = generate_report(model_scores, etalon, avg_times)
    
    # Сохраняем отчет в папку Test_Results
    test_results_dir = os.path.join(script_dir, "Test_Results")
    os.makedirs(test_results_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_path = os.path.join(test_results_dir, f"evaluation_report_{timestamp}.txt")
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)
    
    print(f"✅ Отчет сохранен: {report_path}")
    print("\n" + "="*50)
    print("КРАТКИЙ ОТЧЕТ:")
    print("="*50)
    print(report)

if __name__ == "__main__":
    main()
