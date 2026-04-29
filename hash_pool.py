# ============================================================
#  SOMA — memory/hash_pool.py
#  Хэш-пул — O(1) хранилище всех SNode
#  Основа быстрого доступа к любому узлу
# ============================================================

import json
import os
from typing import Optional, List, Dict, Iterator
from core.snode import SNode, create_snode, AbstractionLevel


class HashPool:
    """
    Хэш-таблица для мгновенного доступа к SNode по ID или тексту.
    Главная структура данных SOMA — всё хранится здесь.
    """

    def __init__(self, initial_size: int = 100_000):
        # Основное хранилище: node_id → SNode
        self._pool: Dict[str, SNode] = {}

        # Индекс по тексту: surface → node_id
        # Позволяет искать по слову а не по хэшу
        self._surface_index: Dict[str, str] = {}

        # Индекс по уровню абстракции: level → [node_id]
        self._level_index: Dict[int, List[str]] = {i: [] for i in range(5)}

        # Статистика
        self.total_lookups: int = 0
        self.total_hits: int = 0

    # -------------------------------------------------------
    #  CRUD операции — O(1)
    # -------------------------------------------------------

    def add(self, node: SNode) -> bool:
        """Добавить узел в пул. Возвращает True если добавлен, False если уже есть."""
        if node.node_id in self._pool:
            return False

        self._pool[node.node_id] = node
        self._surface_index[node.surface.lower()] = node.node_id
        self._level_index[int(node.level)].append(node.node_id)
        return True

    def get_by_id(self, node_id: str) -> Optional[SNode]:
        """Получить узел по ID — O(1)"""
        self.total_lookups += 1
        node = self._pool.get(node_id)
        if node:
            self.total_hits += 1
        return node

    def get_by_surface(self, surface: str) -> Optional[SNode]:
        """Получить узел по тексту — O(1)"""
        self.total_lookups += 1
        node_id = self._surface_index.get(surface.lower())
        if node_id:
            self.total_hits += 1
            return self._pool.get(node_id)
        return None

    def get_or_create(self, surface: str, level: AbstractionLevel = AbstractionLevel.MORPHEME, language: str = "ru") -> SNode:
        """Получить узел или создать новый если не существует"""
        existing = self.get_by_surface(surface)
        if existing:
            return existing

        new_node = create_snode(surface, level, language=language)
        self.add(new_node)
        return new_node

    def update(self, node: SNode):
        """Обновить существующий узел"""
        if node.node_id in self._pool:
            self._pool[node.node_id] = node

    def remove(self, node_id: str) -> bool:
        """Удалить узел из пула"""
        node = self._pool.get(node_id)
        if not node:
            return False

        del self._pool[node_id]

        # Удаляем из индексов
        surface_key = node.surface.lower()
        if self._surface_index.get(surface_key) == node_id:
            del self._surface_index[surface_key]

        level_list = self._level_index[int(node.level)]
        if node_id in level_list:
            level_list.remove(node_id)

        return True

    def contains(self, surface: str) -> bool:
        """Проверить наличие узла по тексту"""
        return surface.lower() in self._surface_index

    def contains_id(self, node_id: str) -> bool:
        """Проверить наличие узла по ID"""
        return node_id in self._pool

    # -------------------------------------------------------
    #  Поиск и фильтрация
    # -------------------------------------------------------

    def get_by_level(self, level: AbstractionLevel) -> List[SNode]:
        """Получить все узлы определённого уровня абстракции"""
        ids = self._level_index.get(int(level), [])
        return [self._pool[nid] for nid in ids if nid in self._pool]

    def get_top_by_weight(self, n: int = 100) -> List[SNode]:
        """Получить N самых важных узлов по весу"""
        nodes = list(self._pool.values())
        nodes.sort(key=lambda x: x.weight, reverse=True)
        return nodes[:n]

    def get_top_activated(self, n: int = 20) -> List[SNode]:
        """Получить N наиболее активированных узлов"""
        nodes = [n for n in self._pool.values() if n.activation > 0]
        nodes.sort(key=lambda x: x.activation, reverse=True)
        return nodes[:n]

    def search_by_prefix(self, prefix: str, max_results: int = 10) -> List[SNode]:
        """Поиск узлов по началу текста"""
        prefix_lower = prefix.lower()
        results = []
        for surface, node_id in self._surface_index.items():
            if surface.startswith(prefix_lower):
                node = self._pool.get(node_id)
                if node:
                    results.append(node)
            if len(results) >= max_results:
                break
        return results

    def get_multiple(self, node_ids: List[str]) -> List[SNode]:
        """Получить несколько узлов по списку ID"""
        result = []
        for nid in node_ids:
            node = self._pool.get(nid)
            if node:
                result.append(node)
        return result

    # -------------------------------------------------------
    #  Сброс активации
    # -------------------------------------------------------

    def reset_all_activations(self):
        """Сбросить активацию всех узлов (после каждого inference)"""
        for node in self._pool.values():
            node.activation = 0.0

    def decay_all_activations(self, decay: float = 0.6):
        """Затухание активации всех узлов"""
        for node in self._pool.values():
            node.activation *= decay

    # -------------------------------------------------------
    #  Статистика
    # -------------------------------------------------------

    @property
    def size(self) -> int:
        return len(self._pool)

    @property
    def hit_rate(self) -> float:
        if self.total_lookups == 0:
            return 0.0
        return self.total_hits / self.total_lookups

    def stats(self) -> dict:
        return {
            "total_nodes": self.size,
            "total_lookups": self.total_lookups,
            "hit_rate": f"{self.hit_rate:.2%}",
            "by_level": {
                f"L{i}": len(ids)
                for i, ids in self._level_index.items()
            }
        }

    # -------------------------------------------------------
    #  Итерация
    # -------------------------------------------------------

    def __iter__(self) -> Iterator[SNode]:
        return iter(self._pool.values())

    def __len__(self) -> int:
        return self.size

    def __contains__(self, surface: str) -> bool:
        return self.contains(surface)

    # -------------------------------------------------------
    #  Сохранение и загрузка
    # -------------------------------------------------------

    def save(self, path: str):
        """Сохранить всё хранилище на диск"""
        os.makedirs(path, exist_ok=True)
        filepath = os.path.join(path, "hash_pool.json")

        data = {
            "nodes": [node.to_dict() for node in self._pool.values()]
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"[HashPool] Сохранено {self.size} узлов → {filepath}")

    def load(self, path: str) -> bool:
        """Загрузить хранилище с диска"""
        filepath = os.path.join(path, "hash_pool.json")
        if not os.path.exists(filepath):
            return False

        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        for node_data in data["nodes"]:
            node = SNode.from_dict(node_data)
            self.add(node)

        print(f"[HashPool] Загружено {self.size} узлов из {filepath}")
        return True