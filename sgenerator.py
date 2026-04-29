# ============================================================
#  SOMA — core/sgenerator.py
#  SGenerator — генератор ответа
#  ReasoningResult → финальный текстовый ответ
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
from typing import List, Dict, Optional
from core.snode import SNode, AbstractionLevel
from core.sreasoner import ReasoningResult
from language.grammar import GrammarStitcher
from config import CONFIG


class SGenerator:
    """
    Генератор ответа SOMA.

    Принимает ReasoningResult → возвращает текстовый ответ.

    Процесс:
    1. Взять путь рассуждения из ReasoningResult
    2. Выбрать стратегию генерации по intent
    3. Передать в GrammarStitcher
    4. Постобработка и форматирование
    5. Вернуть финальный текст

    Скорость: O(k) где k = длина пути рассуждения
    """

    def __init__(self):
        self.stitcher = GrammarStitcher()

    def generate(self,
                 result: ReasoningResult,
                 original_query: str = "") -> str:
        """
        Главный метод генерации.
        ReasoningResult → строка ответа.
        """
        start_time = time.perf_counter()

        # Если нет пути — используем топ активированных
        path = result.reasoning_path
        if not path:
            path = result.activated_nodes[:8]

        # Если вообще ничего нет
        if not path:
            return self._no_knowledge_response(original_query)

        # Генерируем через грамматический сшиватель
        text = self.stitcher.generate(
            reasoning_path=path,
            intent=result.intent,
            confidence=result.confidence,
        )

        # Постобработка
        text = self._postprocess(text, original_query)

        gen_time = (time.perf_counter() - start_time) * 1000

        return text

    def generate_with_meta(self,
                            result: ReasoningResult,
                            original_query: str = "") -> Dict:
        """
        Генерация с метаданными (для отладки и анализа).
        """
        start_time = time.perf_counter()
        text = self.generate(result, original_query)
        gen_time = (time.perf_counter() - start_time) * 1000

        return {
            "response": text,
            "confidence": result.confidence,
            "reasoning_time_ms": result.reasoning_time_ms,
            "generation_time_ms": gen_time,
            "total_time_ms": result.reasoning_time_ms + gen_time,
            "activated_concepts": result.get_top_surfaces(5),
            "intent": result.intent,
        }

    # -------------------------------------------------------
    #  Постобработка
    # -------------------------------------------------------

    def _postprocess(self, text: str, query: str) -> str:
        """Постобработка сгенерированного текста"""
        if not text:
            return self._no_knowledge_response(query)

        # Убираем двойные пробелы
        while "  " in text:
            text = text.replace("  ", " ")

        # Убираем двойные точки
        text = text.replace("..", ".").replace(". .", ".")

        # Капитализация первой буквы
        if text:
            text = text[0].upper() + text[1:]

        # Финальная точка
        if text and text[-1] not in ".!?":
            text += "."

        # Ограничение длины
        words = text.split()
        if len(words) > CONFIG.MAX_RESPONSE_LENGTH:
            text = " ".join(words[:CONFIG.MAX_RESPONSE_LENGTH]) + "..."

        return text

    def _no_knowledge_response(self, query: str) -> str:
        """Ответ при отсутствии знаний"""
        if query:
            return (
                f"По запросу '{query}' у меня недостаточно знаний. "
                f"Я могу учиться — расскажите мне больше об этом."
            )
        return "Недостаточно информации для ответа на данный вопрос."