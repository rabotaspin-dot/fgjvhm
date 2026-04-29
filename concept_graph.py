# ============================================================
#  SOMA — memory/concept_graph.py
#  Граф концептов — структура связей между SNode
#  Навигация по смыслу, поиск путей, распространение активации
# ============================================================

import json
import os
from typing import Dict, List, Optional, Tuple, Set
from collections import defaultdict, deque
from core.snode import SNode, RelationType


class ConceptGraph:
    """
    Направленный взвешенный граф концептов.
    Хранит связи между SNode и позволяет:
    - Находить пути между концептами
    - Распространять активацию
    - Находить соседей
    - Искать кластеры смыслов
    """

    def __init__(self):
        # Граф смежности: node_id → {rel_type: [(target_id, weight), ...]}
        self._edges: Dict[str, Dict[str, List[Tuple[str, float]]]] = defaultdict(
            lambda: defaultdict(list)
        )

        # Обратный граф: target_id → [source_id] (для обратного поиска)
        self._reverse_edges: Dict[str, List[str]] = defaultdict(list)

        # Статистика рёбер
        self.total_edges: int = 0

    # -------------------------------------------------------
    #  Управление рёбрами
    # -------------------------------------------------------

    def add_edge(self, source_id: str, target_id: str,
                 rel_type: str = RelationType.SIMILAR_TO,
                 weight: float = 1.0):
        """Добавить связь между двумя узлами"""
        # Проверяем дубликаты
        existing = self._edges[source_id][rel_type]
        for i, (tid, _) in enumerate(existing):
            if tid == target_id:
                # Обновляем вес если связь уже есть
                existing[i] = (target_id, max(existing[i][1], weight))
                return

        self._edges[source_id][rel_type].append((target_id, weight))
        self._reverse_edges[target_id].append(source_id)
        self.total_edges += 1

    def strengthen_edge(self, source_id: str, target_id: str,
                        rel_type: str, delta: float = 0.1):
        """Усилить существующую связь (Hebbian)"""
        edges = self._edges[source_id][rel_type]
        for i, (tid, w) in enumerate(edges):
            if tid == target_id:
                edges[i] = (tid, min(1.0, w + delta))
                return

        # Если связи нет — создаём
        self.add_edge(source_id, target_id, rel_type, delta)

    def weaken_edge(self, source_id: str, target_id: str,
                    rel_type: str, delta: float = 0.05):
        """Ослабить связь"""
        edges = self._edges[source_id][rel_type]
        for i, (tid, w) in enumerate(edges):
            if tid == target_id:
                new_w = w - delta
                if new_w <= 0:
                    edges.pop(i)
                    self.total_edges -= 1
                else:
                    edges[i] = (tid, new_w)
                return

    def remove_edge(self, source_id: str, target_id: str, rel_type: str):
        """Удалить связь"""
        edges = self._edges[source_id][rel_type]
        for i, (tid, _) in enumerate(edges):
            if tid == target_id:
                edges.pop(i)
                self.total_edges -= 1
                return

    # -------------------------------------------------------
    #  Поиск соседей
    # -------------------------------------------------------

    def get_neighbors(self, node_id: str,
                      rel_types: Optional[List[str]] = None) -> List[Tuple[str, str, float]]:
        """
        Получить всех соседей узла.
        Возвращает: [(target_id, rel_type, weight), ...]
        """
        result = []
        node_edges = self._edges.get(node_id, {})

        for rel_type, edges in node_edges.items():
            if rel_types and rel_type not in rel_types:
                continue
            for target_id, weight in edges:
                result.append((target_id, rel_type, weight))

        # Сортировка по весу
        result.sort(key=lambda x: x[2], reverse=True)
        return result

    def get_strong_neighbors(self, node_id: str,
                             min_weight: float = 0.3,
                             top_k: int = 10) -> List[Tuple[str, str, float]]:
        """Получить только сильные связи"""
        all_neighbors = self.get_neighbors(node_id)
        filtered = [(tid, rt, w) for tid, rt, w in all_neighbors if w >= min_weight]
        return filtered[:top_k]

    def get_reverse_neighbors(self, node_id: str) -> List[str]:
        """Получить узлы которые ссылаются на данный"""
        return self._reverse_edges.get(node_id, [])

    # -------------------------------------------------------
    #  Поиск путей
    # -------------------------------------------------------

    def find_path(self, start_id: str, end_id: str,
                  max_depth: int = 5) -> Optional[List[str]]:
        """
        BFS поиск пути между двумя узлами.
        Возвращает список node_id от start до end.
        """
        if start_id == end_id:
            return [start_id]

        visited: Set[str] = {start_id}
        queue: deque = deque([(start_id, [start_id])])

        while queue:
            current_id, path = queue.popleft()

            if len(path) > max_depth:
                continue

            for target_id, _, _ in self.get_neighbors(current_id):
                if target_id == end_id:
                    return path + [target_id]

                if target_id not in visited:
                    visited.add(target_id)
                    queue.append((target_id, path + [target_id]))

        return None

    def find_all_paths(self, start_id: str, end_id: str,
                       max_depth: int = 4, max_paths: int = 5) -> List[List[str]]:
        """Найти несколько путей между узлами"""
        paths = []
        stack = [(start_id, [start_id])]

        while stack and len(paths) < max_paths:
            current_id, path = stack.pop()

            if current_id == end_id:
                paths.append(path)
                continue

            if len(path) >= max_depth:
                continue

            for target_id, _, _ in self.get_neighbors(current_id):
                if target_id not in path:
                    stack.append((target_id, path + [target_id]))

        return paths

    # -------------------------------------------------------
    #  Распространение активации (Spreading Activation)
    # -------------------------------------------------------

    def spread_activation(self,
                          initial_activations: Dict[str, float],
                          decay: float = 0.6,
                          max_depth: int = 6,
                          threshold: float = 0.05) -> Dict[str, float]:
        """
        Распространить активацию по графу от начальных узлов.
        Возвращает словарь: {node_id: итоговая_активация}

        Это ядро интеллекта SOMA — аналог attention в трансформерах,
        но без матричных вычислений, работает за O(k*d) где
        k=начальных узлов, d=глубина.
        """
        # Текущий уровень активации
        activations: Dict[str, float] = dict(initial_activations)

        # Очередь для BFS: (node_id, уровень_активации, глубина)
        queue: deque = deque()
        for node_id, act in initial_activations.items():
            if act > threshold:
                queue.append((node_id, act, 0))

        visited_counts: Dict[str, int] = defaultdict(int)

        while queue:
            node_id, current_act, depth = queue.popleft()

            if depth >= max_depth:
                continue

            # Получаем соседей
            neighbors = self.get_neighbors(node_id)

            for target_id, rel_type, edge_weight in neighbors:
                # Активация передаётся с затуханием и весом связи
                propagated = current_act * decay * edge_weight

                if propagated < threshold:
                    continue

                # Суммируем активацию
                prev = activations.get(target_id, 0.0)
                activations[target_id] = min(1.0, prev + propagated)

                # Ограничиваем посещения одного узла
                visited_counts[target_id] += 1
                if visited_counts[target_id] <= 3:
                    queue.append((target_id, propagated, depth + 1))

        return activations

    # -------------------------------------------------------
    #  Анализ графа
    # -------------------------------------------------------

    def get_hub_nodes(self, top_k: int = 20) -> List[Tuple[str, int]]:
        """Найти узлы-хабы (с наибольшим количеством связей)"""
        degree = {}
        for node_id in self._edges:
            total = sum(len(edges) for edges in self._edges[node_id].values())
            degree[node_id] = total

        sorted_nodes = sorted(degree.items(), key=lambda x: x[1], reverse=True)
        return sorted_nodes[:top_k]

    def get_cluster_around(self, node_id: str, depth: int = 2) -> Set[str]:
        """Получить кластер узлов вокруг данного"""
        cluster = {node_id}
        frontier = {node_id}

        for _ in range(depth):
            next_frontier = set()
            for nid in frontier:
                for target_id, _, _ in self.get_neighbors(nid):
                    if target_id not in cluster:
                        cluster.add(target_id)
                        next_frontier.add(target_id)
            frontier = next_frontier

        return cluster

    def has_edge(self, source_id: str, target_id: str, rel_type: Optional[str] = None) -> bool:
        """Проверить наличие связи"""
        if source_id not in self._edges:
            return False
        if rel_type:
            edges = self._edges[source_id].get(rel_type, [])
            return any(tid == target_id for tid, _ in edges)
        else:
            for edges in self._edges[source_id].values():
                if any(tid == target_id for tid, _ in edges):
                    return True
            return False

    # -------------------------------------------------------
    #  Статистика
    # -------------------------------------------------------

    @property
    def node_count(self) -> int:
        return len(self._edges)

    def stats(self) -> dict:
        return {
            "nodes_with_edges": self.node_count,
            "total_edges": self.total_edges,
            "avg_degree": self.total_edges / max(1, self.node_count),
        }

    # -------------------------------------------------------
    #  Сохранение
    # -------------------------------------------------------

    def save(self, path: str):
        os.makedirs(path, exist_ok=True)
        filepath = os.path.join(path, "concept_graph.json")

        # Конвертируем defaultdict в обычный dict для JSON
        edges_data = {}
        for src, rel_dict in self._edges.items():
            edges_data[src] = {}
            for rel_type, edge_list in rel_dict.items():
                edges_data[src][rel_type] = edge_list

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(edges_data, f, ensure_ascii=False)

        print(f"[ConceptGraph] Сохранено {self.total_edges} рёбер → {filepath}")

    def load(self, path: str) -> bool:
        filepath = os.path.join(path, "concept_graph.json")
        if not os.path.exists(filepath):
            return False

        with open(filepath, 'r', encoding='utf-8') as f:
            edges_data = json.load(f)

        for src, rel_dict in edges_data.items():
            for rel_type, edge_list in rel_dict.items():
                for target_id, weight in edge_list:
                    self.add_edge(src, target_id, rel_type, weight)

        print(f"[ConceptGraph] Загружено {self.total_edges} рёбер из {filepath}")
        return True