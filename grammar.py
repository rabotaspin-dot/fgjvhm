# ============================================================
#  SOMA — language/grammar.py
#  Грамматический сшиватель — узлы → связный текст
#  Правиловой быстрый генератор связок между концептами
# ============================================================

from typing import List, Dict, Optional, Tuple
from core.snode import SNode, AbstractionLevel, RelationType


class GrammarStitcher:
    """
    Грамматический сшиватель.
    Принимает последовательность SNode → производит связный текст.

    Не нейросетевой — правиловой + шаблонный.
    Быстро, предсказуемо, структурированно.
    """

    # --- Шаблоны для разных типов связей ---
    RELATION_TEMPLATES = {
        RelationType.IS_A: [
            "{a} является {b}",
            "{a} — это {b}",
            "{a} относится к категории {b}",
        ],
        RelationType.HAS_PART: [
            "{a} включает {b}",
            "{a} состоит из {b}",
            "в состав {a} входит {b}",
        ],
        RelationType.CAUSES: [
            "{a} приводит к {b}",
            "{a} вызывает {b}",
            "следствием {a} является {b}",
        ],
        RelationType.CAUSED_BY: [
            "{a} возникает из-за {b}",
            "{a} обусловлено {b}",
            "причиной {a} служит {b}",
        ],
        RelationType.SIMILAR_TO: [
            "{a} схоже с {b}",
            "{a} связано с {b}",
            "{a} и {b} тесно связаны",
        ],
        RelationType.OPPOSITE_OF: [
            "{a} противоположно {b}",
            "{a} и {b} — противоположности",
        ],
        RelationType.USED_FOR: [
            "{a} используется для {b}",
            "{a} применяется в {b}",
            "назначение {a} — {b}",
        ],
        RelationType.PROPERTY_OF: [
            "{a} является свойством {b}",
            "{b} характеризуется {a}",
        ],
        RelationType.CONTEXT: [
            "{a} и {b}",
            "{a}, а также {b}",
        ],
    }

    # --- Шаблоны для начала ответа по типу вопроса ---
    INTENT_OPENERS = {
        "question_what": [
            "{topic} — это {definition}.",
            "{topic} представляет собой {definition}.",
        ],
        "question_how": [
            "Чтобы {topic}, необходимо {steps}.",
            "Процесс {topic} включает {steps}.",
        ],
        "question_why": [
            "{topic} происходит потому что {reason}.",
            "Причина {topic} заключается в {reason}.",
        ],
        "question_who": [
            "{topic} — это {definition}.",
        ],
        "default": [
            "{topic} связано с {related}.",
            "По теме {topic}: {related}.",
        ]
    }

    # --- Соединительные слова ---
    CONNECTORS = [
        "Кроме того,", "Также", "При этом", "Важно отметить,",
        "Следует добавить,", "В частности,", "Более того,",
    ]

    def __init__(self):
        self._connector_idx = 0

    def _next_connector(self) -> str:
        c = self.CONNECTORS[self._connector_idx % len(self.CONNECTORS)]
        self._connector_idx += 1
        return c

    def generate(self,
                 reasoning_path: List[SNode],
                 intent: Optional[Dict[str, float]] = None,
                 confidence: float = 0.5) -> str:
        """
        Главный метод: путь SNode → текст ответа.
        """
        self._connector_idx = 0

        if not reasoning_path:
            return self._fallback_response(intent)

        intent = intent or {}

        # Определяем тип вопроса
        intent_type = self._detect_primary_intent(intent)

        # Строим ответ по стратегии
        if intent_type == "question_what":
            text = self._build_definition(reasoning_path)
        elif intent_type == "question_how":
            text = self._build_howto(reasoning_path)
        elif intent_type == "question_why":
            text = self._build_causal(reasoning_path)
        elif intent_type == "question_who":
            text = self._build_definition(reasoning_path)
        else:
            text = self._build_general(reasoning_path)

        # Добавляем оговорку если уверенность низкая
        if confidence < 0.3:
            text = "Мои знания по этой теме ограничены. " + text
        elif confidence < 0.5:
            text += " (У меня пока мало информации по этой теме.)"

        return text.strip()

    # -------------------------------------------------------
    #  Стратегии построения ответа
    # -------------------------------------------------------

    def _build_definition(self, path: List[SNode]) -> str:
        """Строим определение: что такое X"""
        if not path:
            return ""

        main = path[0]
        sentences = []

        # Главное определение
        is_a_nodes = self._get_related_nodes(main, RelationType.IS_A, path)
        similar_nodes = self._get_related_nodes(main, RelationType.SIMILAR_TO, path)

        if is_a_nodes:
            sentences.append(f"{main.surface.capitalize()} — это {is_a_nodes[0].surface}.")
        elif similar_nodes:
            sentences.append(
                f"{main.surface.capitalize()} — понятие, связанное с "
                f"{', '.join(n.surface for n in similar_nodes[:2])}."
            )
        else:
            sentences.append(f"{main.surface.capitalize()} — концепт в данной области.")

        # Дополнительные свойства
        property_nodes = self._get_related_nodes(main, RelationType.HAS_PART, path)
        if property_nodes:
            parts = ", ".join(n.surface for n in property_nodes[:3])
            sentences.append(f"{self._next_connector()} {main.surface} включает: {parts}.")

        # Применение
        use_nodes = self._get_related_nodes(main, RelationType.USED_FOR, path)
        if use_nodes:
            uses = ", ".join(n.surface for n in use_nodes[:2])
            sentences.append(f"Используется для: {uses}.")

        # Связанные концепты из пути
        remaining = [n for n in path[1:] if n not in is_a_nodes + similar_nodes + property_nodes]
        if remaining:
            related = ", ".join(n.surface for n in remaining[:3])
            sentences.append(f"{self._next_connector()} связанные понятия: {related}.")

        return " ".join(sentences)

    def _build_howto(self, path: List[SNode]) -> str:
        """Строим инструкцию: как сделать X"""
        if not path:
            return ""

        main = path[0]
        sentences = []

        sentences.append(f"О том, как работает {main.surface}:")

        # Причины и следствия как шаги
        cause_nodes = self._get_related_nodes(main, RelationType.CAUSES, path)
        if cause_nodes:
            for i, node in enumerate(cause_nodes[:3], 1):
                sentences.append(f"{i}. {main.surface.capitalize()} → {node.surface}.")

        # Применение
        use_nodes = self._get_related_nodes(main, RelationType.USED_FOR, path)
        if use_nodes:
            sentences.append(f"Применяется для: {', '.join(n.surface for n in use_nodes[:3])}.")

        # Связанные концепты
        remaining = [n for n in path[1:4] if n not in cause_nodes + use_nodes]
        if remaining:
            sentences.append(
                f"{self._next_connector()} важно понимать: "
                f"{', '.join(n.surface for n in remaining)}."
            )

        if len(sentences) == 1:
            sentences.append(
                f"Это включает работу с: "
                f"{', '.join(n.surface for n in path[1:4])}."
            )

        return " ".join(sentences)

    def _build_causal(self, path: List[SNode]) -> str:
        """Строим причинно-следственное объяснение"""
        if not path:
            return ""

        main = path[0]
        sentences = []

        # Причины
        cause_nodes = self._get_related_nodes(main, RelationType.CAUSED_BY, path)
        if cause_nodes:
            causes = ", ".join(n.surface for n in cause_nodes[:2])
            sentences.append(f"{main.surface.capitalize()} происходит из-за {causes}.")
        else:
            sentences.append(f"Причины {main.surface}:")

        # Следствия
        effect_nodes = self._get_related_nodes(main, RelationType.CAUSES, path)
        if effect_nodes:
            effects = ", ".join(n.surface for n in effect_nodes[:2])
            sentences.append(f"Это приводит к: {effects}.")

        # Контекст
        similar = self._get_related_nodes(main, RelationType.SIMILAR_TO, path)
        if similar:
            sentences.append(
                f"{self._next_connector()} связано с: "
                f"{', '.join(n.surface for n in similar[:3])}."
            )
        elif len(path) > 1:
            sentences.append(
                f"Это явление связано с: "
                f"{', '.join(n.surface for n in path[1:4])}."
            )

        return " ".join(sentences)

    def _build_general(self, path: List[SNode]) -> str:
        """Общий ответ для неопределённых запросов"""
        if not path:
            return ""

        main = path[0]
        sentences = []

        # Основное утверждение
        related = [n for n in path[1:] if n.node_id != main.node_id]

        if related:
            # Группируем по типу связи
            is_a = self._get_related_nodes(main, RelationType.IS_A, path)
            similar = self._get_related_nodes(main, RelationType.SIMILAR_TO, path)
            causes = self._get_related_nodes(main, RelationType.CAUSES, path)

            if is_a:
                sentences.append(f"{main.surface.capitalize()} — это {is_a[0].surface}.")

            if similar:
                sim_str = ", ".join(n.surface for n in similar[:3])
                sentences.append(f"Связано с: {sim_str}.")

            if causes:
                cause_str = ", ".join(n.surface for n in causes[:2])
                sentences.append(f"Приводит к: {cause_str}.")

            # Оставшиеся
            covered = set(n.node_id for n in is_a + similar + causes)
            extra = [n for n in related if n.node_id not in covered][:3]
            if extra:
                extra_str = ", ".join(n.surface for n in extra)
                sentences.append(f"Также связано: {extra_str}.")
        else:
            sentences.append(
                f"По теме '{main.surface}' у меня пока ограниченная информация."
            )

        return " ".join(sentences)

    # -------------------------------------------------------
    #  Утилиты
    # -------------------------------------------------------

    def _get_related_nodes(self, node: SNode,
                            rel_type: str,
                            available: List[SNode]) -> List[SNode]:
        """Получить связанные узлы из доступного пула"""
        related_ids = set(node.get_related_by_type(rel_type))
        result = [n for n in available if n.node_id in related_ids]
        return result

    def _detect_primary_intent(self, intent: Dict[str, float]) -> str:
        """Определить главное намерение"""
        if not intent:
            return "default"
        best = max(intent.items(), key=lambda x: x[1])
        if best[1] > 0.3:
            return best[0]
        return "default"

    def _fallback_response(self, intent: Optional[Dict[str, float]]) -> str:
        """Ответ когда ничего не нашли"""
        return (
            "По данному запросу у меня недостаточно информации. "
            "Попробуйте переформулировать вопрос или спросить о чём-то конкретном."
        )