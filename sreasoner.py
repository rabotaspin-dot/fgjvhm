# ============================================================
#  SOMA — core/sreasoner.py
#  SReasoner — Ядро мышления SOMA
#  Spreading Activation = аналог Attention без матриц
#  Вход: активированные узлы → Выход: облако релевантных концептов
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
from typing import List, Dict, Optional, Tuple
from core.snode import SNode, AbstractionLevel, RelationType
from core.smap import SMAP
from memory.context_stack import ContextStack
from config import CONFIG


class ReasoningResult:
    """Результат работы SReasoner"""

    def __init__(self):
        self.activated_nodes: List[SNode] = []       # топ активированных узлов
        self.activation_map: Dict[str, float] = {}   # все активации
        self.reasoning_path: List[SNode] = []        # путь рассуждения
        self.intent: Dict[str, float] = {}           # намерение запроса
        self.topic_nodes: List[SNode] = []           # главные узлы темы
        self.context_nodes: List[SNode] = []         # контекстные узлы
        self.confidence: float = 0.0                  # уверенность в понимании
        self.reasoning_time_ms: float = 0.0

    def get_top_surfaces(self, n: int = 10) -> List[str]:
        return [n.surface for n in self.activated_nodes[:n]]


class SReasoner:
    """
    Ядро мышления SOMA.

    Алгоритм:
    1. Взять входные узлы (из SEncoder)
    2. Добавить контекст из ContextStack
    3. Запустить Spreading Activation по графу
    4. Выделить топ-K наиболее активированных узлов
    5. Найти путь рассуждения (для связной генерации)
    6. Вернуть ReasoningResult

    Скорость: O(k*d) где k=входных узлов, d=глубина
    Типично: 1-10 мс
    """

    def __init__(self, smap: SMAP, context: ContextStack):
        self.smap = smap
        self.context = context

    def reason(self,
               input_nodes: List[SNode],
               intent: Optional[Dict[str, float]] = None,
               top_k: int = None) -> ReasoningResult:
        """
        Главный метод рассуждения.
        Принимает входные узлы → возвращает ReasoningResult.
        """
        start_time = time.perf_counter()
        top_k = top_k or CONFIG.TOP_K_NODES

        result = ReasoningResult()
        result.intent = intent or {}

        if not input_nodes:
            result.confidence = 0.0
            return result

        # --- Шаг 1: Начальные активации ---
        initial_activations = self._build_initial_activations(input_nodes)

        # --- Шаг 2: Контекстные активации ---
        context_activations = self.context.get_context_activations()

        # --- Шаг 3: Spreading Activation ---
        all_activations = self.smap.activate_and_spread(
            seed_surfaces=[n.surface for n in input_nodes],
            context_activations=context_activations,
            decay=CONFIG.ACTIVATION_DECAY,
            max_depth=self._get_depth(intent),
            threshold=CONFIG.ACTIVATION_THRESHOLD,
        )

        result.activation_map = all_activations

        # --- Шаг 4: Топ активированных ---
        top_nodes = self.smap.get_top_activated(all_activations, top_k)
        result.activated_nodes = top_nodes

        # --- Шаг 5: Разделить на тематические и контекстные ---
        result.topic_nodes, result.context_nodes = self._split_nodes(
            top_nodes, input_nodes
        )

        # --- Шаг 6: Путь рассуждения ---
        result.reasoning_path = self._build_reasoning_path(
            input_nodes, result.topic_nodes, intent
        )

        # --- Шаг 7: Уверенность ---
        result.confidence = self._calc_confidence(
            input_nodes, all_activations, result.topic_nodes
        )

        # --- Сброс активаций ---
        self.smap.reset_activations()

        result.reasoning_time_ms = (time.perf_counter() - start_time) * 1000
        return result

    # -------------------------------------------------------
    #  Вспомогательные методы
    # -------------------------------------------------------

    def _build_initial_activations(self, input_nodes: List[SNode]) -> Dict[str, float]:
        """Построить начальные активации из входных узлов"""
        activations = {}
        total = len(input_nodes)

        for i, node in enumerate(input_nodes):
            # Узлы в начале запроса важнее (позиционный вес)
            position_weight = 1.0 - (i / (total + 1)) * 0.3

            # Узлы с высоким весом в памяти важнее
            memory_weight = min(1.0, node.weight / 3.0)

            activation = position_weight * memory_weight
            activations[node.node_id] = activation

        return activations

    def _get_depth(self, intent: Optional[Dict[str, float]]) -> int:
        """Определить глубину рассуждения по намерению"""
        if not intent:
            return CONFIG.MAX_ACTIVATION_DEPTH

        # "Почему" требует глубокого рассуждения
        if intent.get("question_why", 0) > 0.5:
            return min(8, CONFIG.MAX_ACTIVATION_DEPTH + 2)

        # "Что такое" — средняя глубина
        if intent.get("question_what", 0) > 0.5:
            return CONFIG.MAX_ACTIVATION_DEPTH

        # "Как" — средняя глубина
        if intent.get("question_how", 0) > 0.5:
            return CONFIG.MAX_ACTIVATION_DEPTH

        return CONFIG.MAX_ACTIVATION_DEPTH

    def _split_nodes(self,
                     all_nodes: List[SNode],
                     input_nodes: List[SNode]) -> Tuple[List[SNode], List[SNode]]:
        """
        Разделить активированные узлы на:
        - topic_nodes: напрямую связанные с запросом
        - context_nodes: всплывшие из контекста
        """
        input_ids = {n.node_id for n in input_nodes}

        topic = []
        context = []

        context_ids = set(self.context.get_context_activations().keys())

        for node in all_nodes:
            if node.node_id in input_ids:
                topic.append(node)
            elif node.node_id in context_ids:
                context.append(node)
            else:
                topic.append(node)  # новые связанные концепты → тема

        return topic, context

    def _build_reasoning_path(self,
                               input_nodes: List[SNode],
                               topic_nodes: List[SNode],
                               intent: Optional[Dict[str, float]]) -> List[SNode]:
        """
        Построить путь рассуждения — последовательность узлов
        которая образует логически связный ответ.

        Стратегия зависит от типа вопроса.
        """
        if not input_nodes or not topic_nodes:
            return topic_nodes[:5] if topic_nodes else []

        # Стартовые узлы = главные концепты запроса
        start_nodes = input_nodes[:3]

        # Для "что такое" — путь: запрос → IS_A → свойства → примеры
        if intent and intent.get("question_what", 0) > 0.5:
            return self._path_definition(start_nodes, topic_nodes)

        # Для "как" — путь: запрос → USED_FOR → шаги → результат
        if intent and intent.get("question_how", 0) > 0.5:
            return self._path_howto(start_nodes, topic_nodes)

        # Для "почему" — причинно-следственный путь
        if intent and intent.get("question_why", 0) > 0.5:
            return self._path_causal(start_nodes, topic_nodes)

        # По умолчанию — топ активированных
        return topic_nodes[:8]

    def _path_definition(self, start: List[SNode],
                          candidates: List[SNode]) -> List[SNode]:
        """Путь для определения: что → класс → свойства → примеры"""
        path = list(start)

        # Добавляем IS_A соседей
        for node in start:
            for nid in node.get_related_by_type(RelationType.IS_A):
                parent = self.smap.get_by_id(nid)
                if parent and parent not in path:
                    path.append(parent)
                    break

        # Добавляем похожие концепты
        for c in candidates:
            if c not in path:
                path.append(c)
            if len(path) >= 8:
                break

        return path

    def _path_howto(self, start: List[SNode],
                     candidates: List[SNode]) -> List[SNode]:
        """Путь для инструкций: действие → шаги → результат"""
        path = list(start)

        # Добавляем USED_FOR и CAUSES связи
        for node in start:
            for nid in node.get_related_by_type(RelationType.USED_FOR):
                purpose = self.smap.get_by_id(nid)
                if purpose and purpose not in path:
                    path.append(purpose)

            for nid in node.get_related_by_type(RelationType.CAUSES):
                effect = self.smap.get_by_id(nid)
                if effect and effect not in path:
                    path.append(effect)

        # Дополняем кандидатами
        for c in candidates:
            if c not in path:
                path.append(c)
            if len(path) >= 8:
                break

        return path

    def _path_causal(self, start: List[SNode],
                      candidates: List[SNode]) -> List[SNode]:
        """Причинно-следственный путь"""
        path = list(start)

        for node in start:
            # Причины
            for nid in node.get_related_by_type(RelationType.CAUSED_BY):
                cause = self.smap.get_by_id(nid)
                if cause and cause not in path:
                    path.insert(0, cause)

            # Следствия
            for nid in node.get_related_by_type(RelationType.CAUSES):
                effect = self.smap.get_by_id(nid)
                if effect and effect not in path:
                    path.append(effect)

        for c in candidates:
            if c not in path:
                path.append(c)
            if len(path) >= 8:
                break

        return path

    def _calc_confidence(self,
                          input_nodes: List[SNode],
                          activations: Dict[str, float],
                          topic_nodes: List[SNode]) -> float:
        """
        Вычислить уверенность системы в понимании запроса.
        Основано на: количестве активированных узлов и их весах.
        """
        if not input_nodes:
            return 0.0

        # Сколько входных узлов нашли соответствия в памяти
        found = sum(1 for n in input_nodes
                    if n.weight > 1.0 or n.frequency > 0)
        coverage = found / len(input_nodes)

        # Средняя активация топ узлов
        if topic_nodes:
            avg_act = sum(
                activations.get(n.node_id, 0.0)
                for n in topic_nodes[:5]
            ) / min(5, len(topic_nodes))
        else:
            avg_act = 0.0

        return min(1.0, coverage * 0.6 + avg_act * 0.4)