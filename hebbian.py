# ============================================================
#  SOMA — training/hebbian.py
#  Hebbian Learning — "что активируется вместе, то связывается"
#  Основной механизм обучения SOMA из текста
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from typing import List, Tuple, Dict
from core.snode import SNode, RelationType
from core.smap import SMAP
from config import CONFIG


class HebbianLearner:
    """
    Hebbian обучение для SOMA.

    Принцип Хебба: "Нейроны которые активируются вместе — связываются вместе"
    В SOMA: узлы которые встречаются в одном контексте — получают усиленную связь.

    Используется для:
    - Обучения на текстах
    - Усиления связей при правильных ответах
    - Формирования ассоциаций
    """

    def __init__(self, smap: SMAP, learning_rate: float = None):
        self.smap = smap
        self.lr = learning_rate or CONFIG.HEBBIAN_RATE
        self.updates_count = 0

    def learn_from_coactivation(self, nodes: List[SNode],
                                  window: int = 3):
        """
        Обучиться на группе совместно активированных узлов.
        Все узлы в окне window усиливают связи между собой.
        """
        for i, node_a in enumerate(nodes):
            for j in range(i + 1, min(i + window + 1, len(nodes))):
                node_b = nodes[j]
                distance = j - i

                # Чем ближе — тем сильнее обучение
                effective_lr = self.lr / distance

                # Усиливаем SIMILAR_TO связь (базовая ассоциация)
                self.smap.graph.strengthen_edge(
                    node_a.node_id,
                    node_b.node_id,
                    RelationType.SIMILAR_TO,
                    effective_lr
                )
                # Симметрично
                self.smap.graph.strengthen_edge(
                    node_b.node_id,
                    node_a.node_id,
                    RelationType.SIMILAR_TO,
                    effective_lr * 0.7
                )

                self.updates_count += 1

    def learn_from_text(self, text: str, encoder=None):
        """
        Обучиться на одном тексте.
        Текст → токены → узлы → Hebbian обновление.
        """
        if encoder is None:
            return

        nodes = encoder.encode(text)
        if len(nodes) >= 2:
            self.learn_from_coactivation(nodes)

        # Увеличиваем вес часто встречающихся узлов
        for node in nodes:
            node.weight = min(3.0, node.weight + self.lr * 0.5)
            self.smap.pool.update(node)

    def learn_from_corpus(self, texts: List[str], encoder=None):
        """Обучиться на корпусе текстов"""
        print(f"[Hebbian] Обучение на {len(texts)} текстах...")
        for i, text in enumerate(texts):
            self.learn_from_text(text, encoder)
            if (i + 1) % 100 == 0:
                print(f"[Hebbian] Обработано {i+1}/{len(texts)}")
        print(f"[Hebbian] Готово. Обновлений: {self.updates_count}")

    def learn_positive_pair(self, nodes_a: List[SNode],
                              nodes_b: List[SNode]):
        """
        Усилить связи между двумя группами узлов.
        Используется когда ответ был правильным (позитивный сигнал).
        """
        for na in nodes_a:
            for nb in nodes_b:
                self.smap.graph.strengthen_edge(
                    na.node_id, nb.node_id,
                    RelationType.CONTEXT,
                    self.lr
                )
        self.updates_count += len(nodes_a) * len(nodes_b)

    def decay_weak_connections(self, threshold: float = 0.05):
        """
        Ослабить и удалить слабые связи.
        Регуляризация — предотвращает переполнение памяти.
        """
        removed = 0
        for src_id in list(self.smap.graph._edges.keys()):
            for rel_type in list(self.smap.graph._edges[src_id].keys()):
                edges = self.smap.graph._edges[src_id][rel_type]
                strong_edges = [(tid, w) for tid, w in edges if w >= threshold]
                removed += len(edges) - len(strong_edges)
                self.smap.graph._edges[src_id][rel_type] = strong_edges

        if removed > 0:
            self.smap.graph.total_edges -= removed
            print(f"[Hebbian] Удалено слабых связей: {removed}")