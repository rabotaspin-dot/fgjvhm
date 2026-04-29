# ============================================================
#  SOMA — Semantic Ontological Memory Architecture
#  config.py — Центральная конфигурация системы
# ============================================================

class SomaConfig:
    # --- SNode ---
    CONCEPT_DIM = 64            # размерность вектора смысла
    MAX_RELATIONS = 32          # максимум связей у одного узла
    ABSTRACTION_LEVELS = 5      # уровни: символ→слово→фраза→концепт→мета

    # --- SMAP ---
    INITIAL_POOL_SIZE = 100_000  # начальный размер хэш-пула
    LOAD_FACTOR = 0.75           # порог расширения пула

    # --- SReasoner ---
    MAX_ACTIVATION_DEPTH = 6     # глубина распространения активации
    ACTIVATION_DECAY = 0.6       # затухание при каждом шаге
    TOP_K_NODES = 20             # сколько узлов берём для генерации
    ACTIVATION_THRESHOLD = 0.05  # минимальный уровень активации

    # --- SGenerator ---
    MAX_RESPONSE_LENGTH = 512    # максимум слов в ответе
    MIN_RESPONSE_LENGTH = 5      # минимум слов в ответе

    # --- SLearner ---
    HEBBIAN_RATE = 0.01          # скорость hebbian обучения
    CONTRASTIVE_RATE = 0.005     # скорость contrastive обучения
    ABSTRACTION_THRESHOLD = 10   # сколько раз паттерн должен встретиться для подъёма уровня

    # --- Язык ---
    DEFAULT_LANGUAGE = "ru"      # язык по умолчанию
    SUPPORTED_LANGUAGES = ["ru", "en"]

    # --- Система ---
    SAVE_PATH = "./soma_memory"  # путь сохранения памяти
    LOG_LEVEL = "INFO"
    DEBUG = False


# Глобальный конфиг
CONFIG = SomaConfig()