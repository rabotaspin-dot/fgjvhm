# ============================================================
#  SOMA — core/sencoder.py
#  SEncoder — кодировщик текста в смысловые узлы
#  Текст → [SNode, SNode, ...] — цепочка активаций
#  БЕЗ токенов — напрямую в семантическое пространство
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import List, Dict, Tuple, Optional
from core.snode import SNode, AbstractionLevel, RelationType
from core.smap import SMAP
from language.morphology import Morphology, MorphToken
from config import CONFIG


class SEncoder:
    """
    Семантический кодировщик.

    Принимает текст → возвращает список активированных SNode.

    Процесс:
    1. Морфо-анализ → ключевые токены
    2. Для каждого токена: поиск в SMAP или создание нового узла
    3. Создание связей между соседними токенами (co-occurrence)
    4. Возврат цепочки SNode

    Скорость: O(n) где n = количество ключевых слов
    """

    def __init__(self, smap: SMAP, language: str = "ru"):
        self.smap = smap
        self.language = language
        self.morph = Morphology(language)

    def encode(self, text: str) -> List[SNode]:
        """
        Главный метод: текст → список SNode.
        Возвращает только смысловые узлы (без стоп-слов).
        """
        # Шаг 1: Морфо-анализ
        key_tokens = self.morph.get_key_tokens(text, max_tokens=20)

        if not key_tokens:
            # Попробуем взять всё
            all_tokens = self.morph.tokenize(text)
            key_tokens = [t for t in all_tokens if t.pos != "PUNCT"][:10]

        # Шаг 2: Токены → SNode
        nodes = []
        for token in key_tokens:
            node = self._token_to_node(token)
            if node:
                nodes.append(node)

        # Шаг 3: Создаём co-occurrence связи между соседними узлами
        self._create_cooccurrence_links(nodes)

        # Шаг 4: Определяем уровень абстракции запроса
        nodes = self._assign_levels(nodes, text)

        return nodes

    def encode_to_ids(self, text: str) -> List[str]:
        """Быстрая версия — только ID узлов"""
        nodes = self.encode(text)
        return [n.node_id for n in nodes]

    def encode_to_surfaces(self, text: str) -> List[str]:
        """Получить леммы ключевых слов"""
        tokens = self.morph.tokenize_to_strings(text)
        return tokens

    def _token_to_node(self, token: MorphToken) -> Optional[SNode]:
        """Преобразовать токен в SNode"""
        # Определяем уровень абстракции по POS
        level_map = {
            "NOUN": AbstractionLevel.MORPHEME,
            "VERB": AbstractionLevel.MORPHEME,
            "ADJ":  AbstractionLevel.MORPHEME,
            "ADV":  AbstractionLevel.MORPHEME,
            "NUM":  AbstractionLevel.SYMBOL,
            "UNK":  AbstractionLevel.MORPHEME,
        }
        level = level_map.get(token.pos, AbstractionLevel.MORPHEME)

        # Ищем по лемме (нормальная форма)
        node = self.smap.pool.get_by_surface(token.lemma)

        if node is None:
            # Ищем по оригинальному слову
            node = self.smap.pool.get_by_surface(token.surface)

        if node is None:
            # Создаём новый узел
            node = self.smap.add_or_get(token.lemma, level, self.language)

        # Обновляем вес на основе важности токена
        node.weight = min(3.0, node.weight + token.importance * 0.1)
        self.smap.pool.update(node)

        return node

    def _create_cooccurrence_links(self, nodes: List[SNode]):
        """
        Создать связи совместной встречаемости.
        Слова которые встречаются рядом — связаны.
        """
        window = 3  # окно совместной встречаемости

        for i, node_a in enumerate(nodes):
            for j in range(i + 1, min(i + window + 1, len(nodes))):
                node_b = nodes[j]
                distance = j - i

                # Чем ближе слова — тем сильнее связь
                weight = 1.0 / distance

                self.smap.connect_nodes(
                    node_a, node_b,
                    RelationType.CONTEXT,
                    weight * 0.5  # контекстные связи слабее семантических
                )

    def _assign_levels(self, nodes: List[SNode], original_text: str) -> List[SNode]:
        """
        Анализировать тип запроса и назначить правильные уровни.
        Вопросы поднимаются до уровня PHRASE.
        """
        is_question = any(
            original_text.lower().startswith(q)
            for q in ["что", "как", "почему", "зачем", "кто", "где", "когда",
                      "what", "how", "why", "who", "where", "when"]
        ) or "?" in original_text

        if is_question:
            # В вопросах первый смысловой узел — на уровне PHRASE
            for node in nodes[:2]:
                if node.level == AbstractionLevel.MORPHEME:
                    node.level = AbstractionLevel.PHRASE
                    self.smap.pool.update(node)

        return nodes

    def detect_intent(self, text: str) -> Dict[str, float]:
        """
        Определить намерение запроса.
        Возвращает веса разных типов намерений.
        """
        text_lower = text.lower()
        intents = {
            "question_what":   0.0,  # что такое X
            "question_how":    0.0,  # как сделать X
            "question_why":    0.0,  # почему X
            "question_who":    0.0,  # кто такой X
            "command":         0.0,  # сделай X
            "statement":       0.0,  # X является Y
            "comparison":      0.0,  # X или Y
        }

        # Вопросы
        if any(text_lower.startswith(w) for w in ["что", "what"]):
            intents["question_what"] = 0.9
        if any(text_lower.startswith(w) for w in ["как", "how"]):
            intents["question_how"] = 0.9
        if any(text_lower.startswith(w) for w in ["почему", "зачем", "why"]):
            intents["question_why"] = 0.9
        if any(text_lower.startswith(w) for w in ["кто", "who"]):
            intents["question_who"] = 0.9

        # Команды
        command_words = ["сделай", "напиши", "создай", "объясни", "расскажи",
                         "помоги", "покажи", "найди"]
        if any(w in text_lower for w in command_words):
            intents["command"] = 0.8

        # Сравнение
        if " или " in text_lower or " vs " in text_lower or " versus " in text_lower:
            intents["comparison"] = 0.8

        # Если ничего — утверждение
        if max(intents.values()) == 0.0:
            intents["statement"] = 0.5

        return intents