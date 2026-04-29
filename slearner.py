# ============================================================
#  SOMA — core/slearner.py
#  SLearner — главный модуль обучения
#  Объединяет Hebbian + Contrastive + Abstraction Lift
# ============================================================

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from typing import List, Dict, Tuple, Optional
from core.snode import SNode, AbstractionLevel, RelationType
from core.smap import SMAP
from core.sencoder import SEncoder
from training.hebbian import HebbianLearner
from config import CONFIG


class SLearner:
    """
    Главный модуль обучения SOMA.

    Три механизма:
    1. Hebbian — ассоциации из совместной встречаемости
    2. Contrastive — усиление правильных путей, ослабление неверных
    3. Abstraction Lift — поднятие частых паттернов на уровень выше

    Также отвечает за:
    - Обучение на новых фактах (teach)
    - Обучение из диалога (learn_from_exchange)
    - Загрузку внешних датасетов
    """

    def __init__(self, smap: SMAP, encoder: SEncoder):
        self.smap = smap
        self.encoder = encoder
        self.hebbian = HebbianLearner(smap)

        # Счётчики паттернов для Abstraction Lift
        self._pattern_counts: Dict[str, int] = {}

        # Статистика
        self.facts_learned = 0
        self.exchanges_learned = 0

    # -------------------------------------------------------
    #  Обучение из диалога
    # -------------------------------------------------------

    def learn_from_exchange(self,
                             query: str,
                             response: str,
                             positive: bool = True):
        """
        Обучиться из одного обмена вопрос-ответ.
        positive=True: ответ был правильным → усилить связи
        positive=False: ответ был неверным → ослабить связи
        """
        query_nodes = self.encoder.encode(query)
        response_nodes = self.encoder.encode(response)

        if not query_nodes or not response_nodes:
            return

        if positive:
            # Усиливаем связи вопрос→ответ
            self.hebbian.learn_positive_pair(query_nodes, response_nodes)

            # Hebbian внутри каждой части
            self.hebbian.learn_from_coactivation(query_nodes)
            self.hebbian.learn_from_coactivation(response_nodes)
        else:
            # Ослабляем связи
            for qa in query_nodes:
                for ra in response_nodes:
                    self.smap.graph.weaken_edge(
                        qa.node_id, ra.node_id,
                        RelationType.CONTEXT,
                        CONFIG.CONTRASTIVE_RATE
                    )

        self.exchanges_learned += 1

    # -------------------------------------------------------
    #  Обучение новым фактам
    # -------------------------------------------------------

    def teach(self, subject: str, relation: str, obj: str,
              weight: float = 0.8):
        """
        Явно обучить системе факту: subject --relation--> object
        Например: teach("нейросеть", "is_a", "искусственный интеллект")
        """
        level = AbstractionLevel.CONCEPT

        subj_node = self.smap.add_or_get(subject, level)
        obj_node = self.smap.add_or_get(obj, level)

        # Валидация типа связи
        valid_relations = {
            "is_a": RelationType.IS_A,
            "has_part": RelationType.HAS_PART,
            "causes": RelationType.CAUSES,
            "caused_by": RelationType.CAUSED_BY,
            "similar_to": RelationType.SIMILAR_TO,
            "opposite_of": RelationType.OPPOSITE_OF,
            "used_for": RelationType.USED_FOR,
            "property_of": RelationType.PROPERTY_OF,
        }

        rel_type = valid_relations.get(relation.lower(), RelationType.SIMILAR_TO)

        self.smap.connect_nodes(subj_node, obj_node, rel_type, weight)

        # Обратная связь для SIMILAR_TO и IS_A
        if rel_type == RelationType.SIMILAR_TO:
            self.smap.connect_nodes(obj_node, subj_node, rel_type, weight * 0.8)

        # Увеличиваем важность узлов
        subj_node.weight = min(3.0, subj_node.weight + 0.2)
        obj_node.weight = min(3.0, obj_node.weight + 0.2)
        self.smap.pool.update(subj_node)
        self.smap.pool.update(obj_node)

        self.facts_learned += 1

    def teach_text(self, text: str):
        """
        Обучить системе текста — извлечь факты и загрузить в память.
        """
        nodes = self.encoder.encode(text)
        if nodes:
            self.hebbian.learn_from_coactivation(nodes, window=4)
            self._check_abstraction_lift(nodes)
        self.facts_learned += len(nodes)

    def teach_paragraph(self, paragraph: str):
        """Обучить абзацу — разбиваем на предложения"""
        sentences = self._split_sentences(paragraph)
        for sent in sentences:
            self.teach_text(sent)

    def load_facts_from_json(self, filepath: str):
        """
        Загрузить факты из JSON файла.
        Формат: [{"subject": "X", "relation": "is_a", "object": "Y"}, ...]
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            facts = json.load(f)

        print(f"[SLearner] Загрузка {len(facts)} фактов...")
        for fact in facts:
            self.teach(
                fact.get("subject", ""),
                fact.get("relation", "similar_to"),
                fact.get("object", ""),
                fact.get("weight", 0.8)
            )
        print(f"[SLearner] Загружено. Фактов в памяти: {self.facts_learned}")

    def load_texts_from_file(self, filepath: str):
        """Загрузить тексты для обучения из файла (по строкам)"""
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        texts = [line.strip() for line in lines if line.strip()]
        print(f"[SLearner] Обучение на {len(texts)} строках...")
        self.hebbian.learn_from_corpus(texts, self.encoder)

    # -------------------------------------------------------
    #  Abstraction Lift
    # -------------------------------------------------------

    def _check_abstraction_lift(self, nodes: List[SNode]):
        """
        Проверить нужно ли поднять паттерн на уровень выше.
        Если паттерн встречается часто → создаём концепт более высокого уровня.
        """
        if len(nodes) < 2:
            return

        # Ключ паттерна — отсортированные поверхностные формы
        surfaces = sorted(n.surface for n in nodes[:3])
        pattern_key = "+".join(surfaces)

        self._pattern_counts[pattern_key] = self._pattern_counts.get(pattern_key, 0) + 1

        count = self._pattern_counts[pattern_key]

        if count >= CONFIG.ABSTRACTION_THRESHOLD:
            # Поднимаем паттерн — создаём новый концепт
            concept_name = "_".join(surfaces[:2])
            self._lift_to_concept(nodes[:3], concept_name)
            # Сбрасываем счётчик
            self._pattern_counts[pattern_key] = 0

    def _lift_to_concept(self, nodes: List[SNode], concept_name: str):
        """Создать новый концепт из часто встречающегося паттерна"""
        # Создаём концепт более высокого уровня
        concept = self.smap.add_or_get(concept_name, AbstractionLevel.CONCEPT)
        concept.weight = 2.0

        # Связываем все узлы паттерна с новым концептом
        for node in nodes:
            self.smap.connect_nodes(node, concept, RelationType.IS_A, 0.6)
            if node.level < AbstractionLevel.CONCEPT:
                node.level = AbstractionLevel(min(4, int(node.level) + 1))
                self.smap.pool.update(node)

        self.smap.pool.update(concept)

    # -------------------------------------------------------
    #  Утилиты
    # -------------------------------------------------------

    def _split_sentences(self, text: str) -> List[str]:
        """Разбить текст на предложения"""
        import re
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip() and len(s.strip()) > 3]

    def stats(self) -> dict:
        return {
            "facts_learned": self.facts_learned,
            "exchanges_learned": self.exchanges_learned,
            "hebbian_updates": self.hebbian.updates_count,
            "tracked_patterns": len(self._pattern_counts),
        }