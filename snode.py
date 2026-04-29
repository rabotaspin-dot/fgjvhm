# ============================================================
#  SOMA — core/snode.py
#  Смысловой узел (SNode) — базовая единица всей системы
#  Вместо токенов — узлы смысла с векторами и связями
# ============================================================

import hashlib
import time
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from enum import IntEnum
import math
import random


# --- Уровни абстракции ---
class AbstractionLevel(IntEnum):
    SYMBOL   = 0   # буква, символ
    MORPHEME = 1   # морфема, слово
    PHRASE   = 2   # фраза, идея
    CONCEPT  = 3   # концепт, категория
    META     = 4   # знание о знании


# --- Типы связей между узлами ---
class RelationType:
    IS_A        = "is_a"        # является частью
    HAS_PART    = "has_part"    # содержит
    CAUSES      = "causes"      # вызывает
    CAUSED_BY   = "caused_by"   # вызывается
    SIMILAR_TO  = "similar_to"  # похоже на
    OPPOSITE_OF = "opposite_of" # противоположность
    EXAMPLE_OF  = "example_of"  # пример
    USED_FOR    = "used_for"    # используется для
    PROPERTY_OF = "property_of" # свойство
    FOLLOWS     = "follows"     # следует за (последовательность)
    CONTEXT     = "context"     # контекстная связь


@dataclass
class SNode:
    """
    Смысловой узел — основная единица памяти SOMA.
    Хранит смысл, связи, уровень абстракции и статистику.
    """

    # Уникальный идентификатор (хэш)
    node_id: str

    # Текстовое представление (слово/фраза/концепт)
    surface: str

    # Вектор смысла — 64-мерное пространство
    concept_vector: List[float]

    # Уровень абстракции
    level: AbstractionLevel = AbstractionLevel.MORPHEME

    # Связи: {тип_связи: [node_id, ...]}
    relations: Dict[str, List[str]] = field(default_factory=dict)

    # Вес/важность узла (растёт при частом использовании)
    weight: float = 1.0

    # Текущий уровень активации (временный, при inference)
    activation: float = 0.0

    # Частота использования
    frequency: int = 0

    # Временная метка создания
    created_at: float = field(default_factory=time.time)

    # Временная метка последнего использования
    last_used: float = field(default_factory=time.time)

    # Языковая метка
    language: str = "ru"

    def __post_init__(self):
        # Инициализация словаря связей по типам
        for rel_type in vars(RelationType).values():
            if isinstance(rel_type, str) and not rel_type.startswith('_'):
                if rel_type not in self.relations:
                    self.relations[rel_type] = []

    # -------------------------------------------------------
    #  Работа со связями
    # -------------------------------------------------------

    def add_relation(self, rel_type: str, target_id: str, max_relations: int = 32):
        """Добавить связь с другим узлом"""
        if rel_type not in self.relations:
            self.relations[rel_type] = []
        if target_id not in self.relations[rel_type]:
            if len(self.relations[rel_type]) < max_relations:
                self.relations[rel_type].append(target_id)

    def remove_relation(self, rel_type: str, target_id: str):
        """Удалить связь"""
        if rel_type in self.relations:
            self.relations[rel_type] = [
                nid for nid in self.relations[rel_type] if nid != target_id
            ]

    def get_all_related_ids(self) -> List[str]:
        """Получить все связанные узлы (все типы связей)"""
        result = []
        for ids in self.relations.values():
            result.extend(ids)
        return list(set(result))

    def get_related_by_type(self, rel_type: str) -> List[str]:
        """Получить связанные узлы определённого типа"""
        return self.relations.get(rel_type, [])

    # -------------------------------------------------------
    #  Активация
    # -------------------------------------------------------

    def activate(self, amount: float):
        """Увеличить активацию узла"""
        self.activation = min(1.0, self.activation + amount)
        self.last_used = time.time()
        self.frequency += 1

    def decay_activation(self, decay_factor: float = 0.6):
        """Затухание активации"""
        self.activation *= decay_factor

    def reset_activation(self):
        """Сбросить активацию"""
        self.activation = 0.0

    # -------------------------------------------------------
    #  Векторные операции
    # -------------------------------------------------------

    def similarity(self, other: 'SNode') -> float:
        """Косинусное сходство между двумя узлами"""
        return cosine_similarity(self.concept_vector, other.concept_vector)

    def update_vector(self, other_vector: List[float], rate: float = 0.01):
        """Обновить вектор смысла (Hebbian-подобное обновление)"""
        for i in range(len(self.concept_vector)):
            self.concept_vector[i] += rate * (other_vector[i] - self.concept_vector[i])
        # Нормализация
        self.concept_vector = normalize_vector(self.concept_vector)

    # -------------------------------------------------------
    #  Утилиты
    # -------------------------------------------------------

    def to_dict(self) -> dict:
        """Сериализация для сохранения"""
        return {
            "node_id": self.node_id,
            "surface": self.surface,
            "concept_vector": self.concept_vector,
            "level": int(self.level),
            "relations": self.relations,
            "weight": self.weight,
            "frequency": self.frequency,
            "created_at": self.created_at,
            "last_used": self.last_used,
            "language": self.language,
        }

    @classmethod
    def from_dict(cls, data: dict) -> 'SNode':
        """Десериализация"""
        node = cls(
            node_id=data["node_id"],
            surface=data["surface"],
            concept_vector=data["concept_vector"],
            level=AbstractionLevel(data["level"]),
            relations=data.get("relations", {}),
            weight=data.get("weight", 1.0),
            frequency=data.get("frequency", 0),
            created_at=data.get("created_at", time.time()),
            last_used=data.get("last_used", time.time()),
            language=data.get("language", "ru"),
        )
        return node

    def __repr__(self):
        return (f"SNode('{self.surface}' "
                f"L{self.level} "
                f"w={self.weight:.2f} "
                f"act={self.activation:.2f})")


# ============================================================
#  ФАБРИКА узлов
# ============================================================

def create_snode(
    surface: str,
    level: AbstractionLevel = AbstractionLevel.MORPHEME,
    concept_dim: int = 64,
    language: str = "ru"
) -> SNode:
    """
    Создать новый SNode для текстовой единицы.
    Вектор инициализируется псевдослучайно на основе текста (детерминированно).
    """
    node_id = compute_hash(surface + str(level) + language)
    vector = text_to_initial_vector(surface, concept_dim)

    return SNode(
        node_id=node_id,
        surface=surface,
        concept_vector=vector,
        level=level,
        language=language,
    )


def compute_hash(text: str) -> str:
    """Вычислить хэш для текстовой единицы"""
    return hashlib.sha256(text.encode('utf-8')).hexdigest()[:16]


def text_to_initial_vector(text: str, dim: int = 64) -> List[float]:
    """
    Детерминированная инициализация вектора на основе текста.
    Каждый символ влияет на вектор — похожие слова получают близкие векторы.
    """
    seed = int(hashlib.md5(text.encode('utf-8')).hexdigest(), 16) % (2**32)
    rng = random.Random(seed)

    # Базовый случайный вектор
    vector = [rng.gauss(0, 1) for _ in range(dim)]

    # Добавляем символьные признаки
    for i, char in enumerate(text[:min(len(text), dim)]):
        vector[i % dim] += ord(char) / 1000.0

    # Нормализация
    return normalize_vector(vector)


def normalize_vector(vector: List[float]) -> List[float]:
    """L2-нормализация вектора"""
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0:
        return vector
    return [x / norm for x in vector]


def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    """Косинусное сходство двух векторов"""
    if len(v1) != len(v2):
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(x * x for x in v1))
    norm2 = math.sqrt(sum(x * x for x in v2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)