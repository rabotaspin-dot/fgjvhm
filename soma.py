# ============================================================
#  SOMA — soma.py
#  Главный класс — точка входа всей системы
#  Объединяет все компоненты в единый интерфейс
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time
from typing import Optional, Dict, List

from core.smap import SMAP
from core.sencoder import SEncoder
from core.sreasoner import SReasoner, ReasoningResult
from core.sgenerator import SGenerator
from core.slearner import SLearner
from memory.context_stack import ContextStack
from language.vocabulary import load_base_vocabulary
from config import CONFIG


class SOMA:
    """
    SOMA — Semantic Ontological Memory Architecture

    Полная система:
    SMAP (память) + SEncoder (понимание) + SReasoner (мышление)
    + SGenerator (генерация) + SLearner (обучение) + ContextStack (диалог)

    Использование:
        soma = SOMA()
        response = soma.ask("что такое нейросеть?")
        print(response)

        soma.teach("нейросеть", "is_a", "искусственный интеллект")
        soma.teach_text("Нейросеть обучается на данных и делает предсказания.")
    """

    def __init__(self, language: str = "ru", load_memory: bool = True):
        print("=" * 50)
        print("  SOMA — Инициализация системы")
        print("=" * 50)

        start = time.perf_counter()

        # --- Ядро памяти ---
        self.smap = SMAP()

        # --- Контекст диалога ---
        self.context = ContextStack(max_depth=10)

        # --- Компоненты ---
        self.encoder = SEncoder(self.smap, language)
        self.reasoner = SReasoner(self.smap, self.context)
        self.generator = SGenerator()
        self.learner = SLearner(self.smap, self.encoder)

        self.language = language

        # --- Загрузка памяти ---
        memory_loaded = False
        if load_memory:
            memory_loaded = self.smap.load(CONFIG.SAVE_PATH)

        # --- Базовый словарь (если память пуста) ---
        if not memory_loaded or self.smap.total_nodes < 10:
            load_base_vocabulary(self.smap)

        elapsed = (time.perf_counter() - start) * 1000
        print(f"  Узлов в памяти: {self.smap.total_nodes}")
        print(f"  Связей: {self.smap.total_edges}")
        print(f"  Время инициализации: {elapsed:.1f} мс")
        print("=" * 50)

    # -------------------------------------------------------
    #  Главный интерфейс
    # -------------------------------------------------------

    def ask(self, query: str, verbose: bool = False) -> str:
        """
        Задать вопрос системе.
        Возвращает текстовый ответ.
        """
        result = self._process(query)
        response = self.generator.generate(result, query)

        # Сохраняем в контекст
        self.context.push(
            user_input=query,
            activated_ids=[n.node_id for n in result.activated_nodes],
            response_ids=[n.node_id for n in result.reasoning_path],
            response_text=response,
        )

        # Учимся из обмена
        self.learner.learn_from_exchange(query, response, positive=True)

        if verbose:
            self._print_verbose(query, result, response)

        return response

    def ask_detailed(self, query: str) -> Dict:
        """
        Задать вопрос и получить полный ответ с метаданными.
        """
        result = self._process(query)
        detailed = self.generator.generate_with_meta(result, query)

        self.context.push(
            user_input=query,
            activated_ids=[n.node_id for n in result.activated_nodes],
            response_ids=[n.node_id for n in result.reasoning_path],
            response_text=detailed["response"],
        )

        return detailed

    def _process(self, query: str) -> ReasoningResult:
        """Внутренний pipeline: запрос → ReasoningResult"""
        # Кодируем запрос
        input_nodes = self.encoder.encode(query)
        intent = self.encoder.detect_intent(query)

        # Рассуждаем
        result = self.reasoner.reason(input_nodes, intent)

        return result

    # -------------------------------------------------------
    #  Обучение
    # -------------------------------------------------------

    def teach(self, subject: str, relation: str, obj: str,
              weight: float = 0.8):
        """
        Явно обучить факту.
        Пример: soma.teach("python", "is_a", "язык программирования")
        """
        self.learner.teach(subject, relation, obj, weight)

    def teach_text(self, text: str):
        """
        Обучить из текста.
        Пример: soma.teach_text("Python — это язык программирования высокого уровня.")
        """
        self.learner.teach_text(text)

    def teach_paragraph(self, paragraph: str):
        """Обучить из абзаца"""
        self.learner.teach_paragraph(paragraph)

    def feedback(self, was_correct: bool):
        """
        Обратная связь по последнему ответу.
        was_correct=True: ответ был верным
        was_correct=False: ответ был неверным
        """
        last = self.context.get_last_frame()
        if not last:
            return

        if was_correct:
            print("[SOMA] Ответ отмечен как верный. Усиливаю связи.")
        else:
            print("[SOMA] Ответ отмечен как неверный. Ослабляю связи.")
            # Ослабляем связи последнего обмена
            self.learner.learn_from_exchange(
                last.user_input,
                last.response_text,
                positive=False
            )

    # -------------------------------------------------------
    #  Утилиты
    # -------------------------------------------------------

    def reset_context(self):
        """Сбросить контекст диалога (начать новый разговор)"""
        self.context.clear()
        print("[SOMA] Контекст сброшен.")

    def save(self):
        """Сохранить память на диск"""
        self.smap.save(CONFIG.SAVE_PATH)
        print(f"[SOMA] Память сохранена.")

    def stats(self) -> Dict:
        """Статистика системы"""
        return {
            "memory": self.smap.stats(),
            "context": self.context.stats(),
            "learning": self.learner.stats(),
        }

    def _print_verbose(self, query: str,
                        result: ReasoningResult, response: str):
        """Подробный вывод для отладки"""
        print(f"\n{'─'*50}")
        print(f"  Запрос: {query}")
        print(f"  Намерение: {max(result.intent.items(), key=lambda x: x[1]) if result.intent else 'unknown'}")
        print(f"  Активировано концептов: {len(result.activated_nodes)}")
        print(f"  Топ концепты: {result.get_top_surfaces(5)}")
        print(f"  Уверенность: {result.confidence:.2f}")
        print(f"  Время рассуждения: {result.reasoning_time_ms:.2f} мс")
        print(f"  Ответ: {response}")
        print(f"{'─'*50}\n")