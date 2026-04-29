# ============================================================
#  SOMA — core/smap.py
#  SMAP — Semantic Memory Associative Pool
#  Главное хранилище: объединяет HashPool + ConceptGraph
#  Единая точка доступа ко всей памяти системы
# ============================================================

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import Optional, List, Dict, Tuple, Set
from core.snode import SNode, AbstractionLevel, RelationType, create_snode, cosine_similarity
from memory.hash_pool import HashPool
from memory.concept_graph import ConceptGraph
from config import CONFIG


class SMAP:
    """
    Semantic Memory Associative Pool.

    Объединяет:
    - HashPool: O(1) доступ к узлам по ID/тексту
    - ConceptGraph: граф связей и распространение активации

    Это "долговременная память" SOMA — всё что система знает.
    """

    def __init__(self):
        self.pool = HashPool(CONFIG.INITIAL_POOL_SIZE)
        self.graph = ConceptGraph()

    # -------------------------------------------------------
    #  Добавление знаний
    # -------------------------------------------------------

    def add_node(self, node: SNode) -> bool:
        """Добавить узел в память"""
        return self.pool.add(node)

    def add_or_get(self, surface: str,
                   level: AbstractionLevel = AbstractionLevel.MORPHEME,
                   language: str = "ru") -> SNode:
        """Получить существующий или создать новый узел"""
        return self.pool.get_or_create(surface, level, language)

    def connect(self, surface_a: str, surface_b: str,
                rel_type: str = RelationType.SIMILAR_TO,
                weight: float = 1.0,
                level: AbstractionLevel = AbstractionLevel.MORPHEME):
        """
        Создать связь между двумя концептами по тексту.
        Узлы создаются автоматически если не существуют.
        """
        node_a = self.add_or_get(surface_a, level)
        node_b = self.add_or_get(surface_b, level)

        self.graph.add_edge(node_a.node_id, node_b.node_id, rel_type, weight)
        node_a.add_relation(rel_type, node_b.node_id)

        self.pool.update(node_a)

    def connect_nodes(self, node_a: SNode, node_b: SNode,
                      rel_type: str = RelationType.SIMILAR_TO,
                      weight: float = 1.0):
        """Создать связь между двумя SNode объектами"""
        self.graph.add_edge(node_a.node_id, node_b.node_id, rel_type, weight)
        node_a.add_relation(rel_type, node_b.node_id)
        self.pool.update(node_a)

    def strengthen_connection(self, surface_a: str, surface_b: str,
                               rel_type: str, delta: float = 0.1):
        """Усилить связь между концептами (Hebbian)"""
        node_a = self.pool.get_by_surface(surface_a)
        node_b = self.pool.get_by_surface(surface_b)
        if node_a and node_b:
            self.graph.strengthen_edge(node_a.node_id, node_b.node_id, rel_type, delta)

    # -------------------------------------------------------
    #  Доступ к узлам
    # -------------------------------------------------------

    def get(self, surface: str) -> Optional[SNode]:
        """Получить узел по тексту"""
        return self.pool.get_by_surface(surface)

    def get_by_id(self, node_id: str) -> Optional[SNode]:
        """Получить узел по ID"""
        return self.pool.get_by_id(node_id)

    def get_neighbors(self, surface: str,
                      rel_types: Optional[List[str]] = None) -> List[SNode]:
        """Получить соседей узла"""
        node = self.pool.get_by_surface(surface)
        if not node:
            return []

        neighbor_tuples = self.graph.get_neighbors(node.node_id, rel_types)
        result = []
        for target_id, _, _ in neighbor_tuples:
            target = self.pool.get_by_id(target_id)
            if target:
                result.append(target)
        return result

    def find_similar(self, node: SNode, top_k: int = 10,
                     min_similarity: float = 0.5) -> List[Tuple[SNode, float]]:
        """
        Найти похожие узлы по косинусному сходству векторов.
        Используется когда граф не даёт прямых связей.
        """
        results = []
        for candidate in self.pool:
            if candidate.node_id == node.node_id:
                continue
            if candidate.level != node.level:
                continue

            sim = cosine_similarity(node.concept_vector, candidate.concept_vector)
            if sim >= min_similarity:
                results.append((candidate, sim))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    # -------------------------------------------------------
    #  Распространение активации — ЯДРО ИНТЕЛЛЕКТА
    # -------------------------------------------------------

    def activate_and_spread(self,
                             seed_surfaces: List[str],
                             context_activations: Optional[Dict[str, float]] = None,
                             decay: float = None,
                             max_depth: int = None,
                             threshold: float = None) -> Dict[str, float]:
        """
        Главная операция SMAP:
        1. Активировать начальные узлы (из запроса)
        2. Распространить активацию по графу
        3. Учесть контекст
        4. Вернуть карту активаций

        Это аналог forward pass в нейросети — только без матриц.
        """
        decay = decay or CONFIG.ACTIVATION_DECAY
        max_depth = max_depth or CONFIG.MAX_ACTIVATION_DEPTH
        threshold = threshold or CONFIG.ACTIVATION_THRESHOLD

        # Начальные активации из текста запроса
        initial: Dict[str, float] = {}

        for surface in seed_surfaces:
            node = self.pool.get_by_surface(surface)
            if node:
                # Вес начальной активации зависит от важности узла
                initial[node.node_id] = min(1.0, node.weight * 0.8)

                # Активируем сам узел
                node.activate(initial[node.node_id])
                self.pool.update(node)

        # Добавляем контекст с меньшим весом
        if context_activations:
            for node_id, ctx_act in context_activations.items():
                prev = initial.get(node_id, 0.0)
                initial[node_id] = min(1.0, prev + ctx_act * 0.3)

        if not initial:
            return {}

        # Распространяем активацию
        all_activations = self.graph.spread_activation(
            initial, decay, max_depth, threshold
        )

        # Обновляем узлы
        for node_id, activation in all_activations.items():
            node = self.pool.get_by_id(node_id)
            if node and activation > threshold:
                node.activation = activation
                self.pool.update(node)

        return all_activations

    def get_top_activated(self, activations: Dict[str, float],
                          top_k: int = None) -> List[SNode]:
        """
        Получить TOP-K наиболее активированных узлов.
        Это "мысли" которые всплыли в ответ на запрос.
        """
        top_k = top_k or CONFIG.TOP_K_NODES

        sorted_ids = sorted(activations.items(), key=lambda x: x[1], reverse=True)
        result = []

        for node_id, act in sorted_ids[:top_k * 2]:
            node = self.pool.get_by_id(node_id)
            if node and act > CONFIG.ACTIVATION_THRESHOLD:
                node.activation = act
                result.append(node)
            if len(result) >= top_k:
                break

        return result

    # -------------------------------------------------------
    #  Поиск путей (для генерации связного ответа)
    # -------------------------------------------------------

    def find_reasoning_path(self, start_surface: str,
                             end_surface: str,
                             max_depth: int = 5) -> Optional[List[SNode]]:
        """Найти путь рассуждения между двумя концептами"""
        start = self.pool.get_by_surface(start_surface)
        end = self.pool.get_by_surface(end_surface)

        if not start or not end:
            return None

        path_ids = self.graph.find_path(start.node_id, end.node_id, max_depth)
        if not path_ids:
            return None

        nodes = []
        for nid in path_ids:
            node = self.pool.get_by_id(nid)
            if node:
                nodes.append(node)

        return nodes

    def get_concept_cluster(self, surface: str, depth: int = 2) -> List[SNode]:
        """Получить кластер концептов вокруг данного"""
        node = self.pool.get_by_surface(surface)
        if not node:
            return []

        cluster_ids = self.graph.get_cluster_around(node.node_id, depth)
        result = []
        for nid in cluster_ids:
            n = self.pool.get_by_id(nid)
            if n:
                result.append(n)
        return result

    # -------------------------------------------------------
    #  Сброс активации
    # -------------------------------------------------------

    def reset_activations(self):
        """Сбросить все активации после inference"""
        self.pool.reset_all_activations()

    # -------------------------------------------------------
    #  Статистика
    # -------------------------------------------------------

    @property
    def total_nodes(self) -> int:
        return self.pool.size

    @property
    def total_edges(self) -> int:
        return self.graph.total_edges

    def stats(self) -> dict:
        return {
            "nodes": self.pool.stats(),
            "graph": self.graph.stats(),
        }

    # -------------------------------------------------------
    #  Сохранение / Загрузка
    # -------------------------------------------------------

    def save(self, path: str = None):
        path = path or CONFIG.SAVE_PATH
        self.pool.save(path)
        self.graph.save(path)
        print(f"[SMAP] Память сохранена → {path}")

    def load(self, path: str = None) -> bool:
        path = path or CONFIG.SAVE_PATH
        pool_ok = self.pool.load(path)
        graph_ok = self.graph.load(path)
        if pool_ok or graph_ok:
            print(f"[SMAP] Память загружена из {path}")
            return True
        return False