# ============================================================
#  SOMA — language/morphology.py
#  Морфо-анализ: разбивка текста на смысловые единицы
#  Без ML — чисто правиловой быстрый анализ
# ============================================================

import re
from typing import List, Tuple, Dict
from dataclasses import dataclass


@dataclass
class MorphToken:
    """Один морфологический токен"""
    surface: str        # оригинальный текст
    lemma: str          # нормальная форма
    pos: str            # часть речи: NOUN, VERB, ADJ, ADV, PREP, CONJ, PRON, NUM, PUNCT, UNK
    is_stop: bool       # стоп-слово (не несёт смысловой нагрузки)
    importance: float   # важность для понимания (0.0-1.0)


class Morphology:
    """
    Быстрый морфо-анализатор.
    Правиловой подход — работает за O(n).
    Разбирает русский и английский текст.
    """

    # --- Стоп-слова русского ---
    STOP_RU = {
        "и", "в", "не", "на", "я", "быть", "он", "с", "что", "а",
        "по", "это", "она", "этот", "к", "но", "они", "мы", "как",
        "из", "у", "который", "то", "за", "свой", "весь", "год",
        "от", "так", "о", "для", "ты", "же", "все", "тот", "мне",
        "если", "или", "при", "был", "да", "вот", "ещё", "нет",
        "уже", "очень", "между", "там", "потом", "через", "эти",
        "её", "до", "вы", "ни", "здесь", "со", "бы", "об", "ли",
        "вдруг", "лишь", "ведь", "ну", "под", "про", "над", "без",
    }

    # --- Стоп-слова английского ---
    STOP_EN = {
        "the", "a", "an", "is", "are", "was", "were", "be", "been",
        "have", "has", "had", "do", "does", "did", "will", "would",
        "could", "should", "may", "might", "shall", "can", "to",
        "of", "in", "on", "at", "by", "for", "with", "as", "from",
        "and", "or", "but", "not", "no", "this", "that", "it", "he",
        "she", "they", "we", "i", "you", "my", "your", "his", "her",
    }

    # --- Суффиксы для определения части речи (русский) ---
    VERB_SUFFIXES_RU = ["ть", "ти", "чь", "ет", "ит", "ат", "ут", "ют",
                         "ает", "ает", "ует", "ился", "илась", "ился"]
    NOUN_SUFFIXES_RU = ["ость", "ение", "ание", "ство", "ник", "тель",
                         "ция", "щик", "чик", "ина", "изм"]
    ADJ_SUFFIXES_RU  = ["ный", "ской", "ный", "ий", "ая", "ое", "ые",
                         "ный", "льный", "тный"]

    def __init__(self, language: str = "ru"):
        self.language = language
        self.stop_words = self.STOP_RU if language == "ru" else self.STOP_EN

    def tokenize(self, text: str) -> List[MorphToken]:
        """
        Разбить текст на морфологические токены.
        Входной текст → список MorphToken.
        """
        # Нормализация текста
        text = text.strip()

        # Разбивка на слова с сохранением пунктуации
        raw_tokens = self._split_text(text)

        tokens = []
        for raw in raw_tokens:
            if not raw.strip():
                continue
            token = self._analyze_token(raw)
            tokens.append(token)

        return tokens

    def tokenize_to_strings(self, text: str) -> List[str]:
        """Быстрая версия — только список лемм без стоп-слов"""
        tokens = self.tokenize(text)
        return [t.lemma for t in tokens if not t.is_stop and t.pos != "PUNCT"]

    def get_key_tokens(self, text: str, max_tokens: int = 20) -> List[MorphToken]:
        """Получить только ключевые токены (несущие смысл)"""
        tokens = self.tokenize(text)
        key = [t for t in tokens if not t.is_stop and t.pos not in ("PUNCT", "UNK")]
        key.sort(key=lambda t: t.importance, reverse=True)
        return key[:max_tokens]

    def _split_text(self, text: str) -> List[str]:
        """Разбить текст на слова и знаки препинания"""
        # Регулярка: слова (кириллица + латиница + цифры) или знаки препинания
        pattern = r'[а-яёА-ЯЁa-zA-Z0-9]+|[.,!?;:—–\-()]'
        return re.findall(pattern, text.lower())

    def _analyze_token(self, word: str) -> MorphToken:
        """Анализ одного слова"""
        # Пунктуация
        if re.match(r'^[.,!?;:—–\-()]+$', word):
            return MorphToken(word, word, "PUNCT", True, 0.0)

        # Числа
        if re.match(r'^\d+$', word):
            return MorphToken(word, word, "NUM", False, 0.6)

        lemma = self._lemmatize(word)
        is_stop = lemma in self.stop_words or word in self.stop_words
        pos = self._detect_pos(word, lemma)

        importance = self._calc_importance(pos, is_stop, len(word))

        return MorphToken(word, lemma, pos, is_stop, importance)

    def _lemmatize(self, word: str) -> str:
        """Простая лемматизация — удаление окончаний"""
        if self.language != "ru":
            return word.lower()

        word = word.lower()

        # Простые правила для русского
        endings = [
            "ующего", "ующему", "ующих", "ующим", "ующими",
            "ающего", "ающему", "ающих", "ающим",
            "ается", "ается", "ующий", "ающий",
            "ений", "аний", "ений",
            "ости", "ость",
            "ного", "ному", "ным",
            "ская", "ский", "ское", "ских",
            "ных", "ным", "ными",
            "ами", "ями", "ого", "ому",
            "ах", "ях", "ей", "ий",
            "ая", "ое", "ые", "ий",
            "ем", "ом", "ой", "ую",
            "ых", "им", "их",
            "ть", "ти", "ся",
            "ет", "ит", "ат",
            "ов", "ев", "ью",
            "ам", "ам", "ах",
            "ов", "ев",
            "ый", "ой", "ий",
            "а", "я", "е", "и", "у", "ю", "о",
        ]

        for ending in endings:
            if word.endswith(ending) and len(word) > len(ending) + 2:
                return word[:-len(ending)]

        return word

    def _detect_pos(self, word: str, lemma: str) -> str:
        """Определить часть речи по суффиксам"""
        if self.language != "ru":
            return "UNK"

        w = word.lower()

        for suf in self.VERB_SUFFIXES_RU:
            if w.endswith(suf):
                return "VERB"

        for suf in self.ADJ_SUFFIXES_RU:
            if w.endswith(suf) and len(w) > 4:
                return "ADJ"

        for suf in self.NOUN_SUFFIXES_RU:
            if w.endswith(suf):
                return "NOUN"

        # По умолчанию — существительное
        return "NOUN"

    def _calc_importance(self, pos: str, is_stop: bool, word_len: int) -> float:
        """Вычислить важность слова для понимания смысла"""
        if is_stop:
            return 0.1
        if pos == "PUNCT":
            return 0.0

        base = {
            "NOUN": 0.9,
            "VERB": 0.8,
            "ADJ":  0.7,
            "ADV":  0.6,
            "NUM":  0.6,
            "UNK":  0.4,
        }.get(pos, 0.4)

        # Длинные слова важнее коротких (обычно)
        length_bonus = min(0.1, word_len / 100)

        return min(1.0, base + length_bonus)