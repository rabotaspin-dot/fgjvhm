# ============================================================
#  SOMA — memory/context_stack.py
#  Стек контекста — хранит текущий разговор и активный смысл
# ============================================================

import time
from typing import List, Dict, Optional, Tuple
from collections import deque
from dataclasses import dataclass, field


@dataclass
class ContextFrame:
    """Один фрейм контекста — один обмен вопрос/ответ"""
    turn_id: int
    user_input: str
    activated_node_ids: List[str]     # узлы активированные при понимании
    response_node_ids: List[str]      # узлы использованные в ответе
    response_text: str = ""
    timestamp: float = field(default_factory=time.time)
    importance: float = 1.0           # важность фрейма для контекста


class ContextStack:
    """
    Стек контекста диалога.
    Хранит историю активаций и позволяет:
    - Учитывать предыдущие реплики при ответе
    - Поддерживать "нить" разговора
    - Усиливать узлы которые часто встречаются в контексте
    """

    def __init__(self, max_depth: int = 10):
        self.max_depth = max_depth
        self._frames: deque = deque(maxlen=max_depth)
        self._turn_counter: int = 0

        # Текущие активные концепты (из последних N реплик)
        self._active_context: Dict[str, float] = {}

        # Затухание контекста со временем
        self.context_decay: float = 0.7

    def push(self, user_input: str,
             activated_ids: List[str],
             response_ids: List[str],
             response_text: str = "") -> ContextFrame:
        """Добавить новый фрейм в стек"""
        self._turn_counter += 1

        frame = ContextFrame(
            turn_id=self._turn_counter,
            user_input=user_input,
            activated_node_ids=activated_ids,
            response_node_ids=response_ids,
            response_text=response_text,
        )

        self._frames.append(frame)
        self._update_active_context(frame)
        return frame

    def _update_active_context(self, frame: ContextFrame):
        """Обновить активный контекст с затуханием старых значений"""
        # Затухаем старый контекст
        for key in self._active_context:
            self._active_context[key] *= self.context_decay

        # Добавляем новые активации
        all_ids = frame.activated_node_ids + frame.response_node_ids
        for node_id in all_ids:
            prev = self._active_context.get(node_id, 0.0)
            self._active_context[node_id] = min(1.0, prev + 0.5)

        # Удаляем слабые
        self._active_context = {
            k: v for k, v in self._active_context.items() if v > 0.05
        }

    def get_context_activations(self) -> Dict[str, float]:
        """
        Получить текущий контекст как словарь активаций.
        Используется SReasoner для учёта контекста разговора.
        """
        return dict(self._active_context)

    def get_recent_node_ids(self, last_n_turns: int = 3) -> List[str]:
        """Получить ID узлов из последних N реплик"""
        result = []
        frames = list(self._frames)[-last_n_turns:]
        for frame in frames:
            result.extend(frame.activated_node_ids)
            result.extend(frame.response_node_ids)
        return list(set(result))

    def get_last_frame(self) -> Optional[ContextFrame]:
        """Получить последний фрейм"""
        if self._frames:
            return self._frames[-1]
        return None

    def get_history_text(self, last_n: int = 5) -> List[Tuple[str, str]]:
        """Получить историю разговора как [(вопрос, ответ), ...]"""
        frames = list(self._frames)[-last_n:]
        return [(f.user_input, f.response_text) for f in frames]

    def is_topic_continuation(self, new_node_ids: List[str],
                               threshold: float = 0.3) -> bool:
        """
        Проверить — это продолжение темы или новая тема?
        Используется для адаптации стратегии ответа.
        """
        if not self._active_context:
            return False

        overlap = sum(
            self._active_context.get(nid, 0.0)
            for nid in new_node_ids
        )
        avg = overlap / max(1, len(new_node_ids))
        return avg >= threshold

    def clear(self):
        """Очистить стек контекста"""
        self._frames.clear()
        self._active_context.clear()
        self._turn_counter = 0

    @property
    def depth(self) -> int:
        return len(self._frames)

    @property
    def turn_count(self) -> int:
        return self._turn_counter

    def stats(self) -> dict:
        return {
            "turns": self._turn_counter,
            "context_nodes": len(self._active_context),
            "stack_depth": self.depth,
        }