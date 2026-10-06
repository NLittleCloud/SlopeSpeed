import numpy as np

try:
    from .dataset import RouteWindowLoader
    from .model_features import sample_to_numpy, MODEL_FEATURES, TARGET_FEATURES
except ImportError:  # прямой запуск файла
    from dataset import RouteWindowLoader
    from model_features import sample_to_numpy, MODEL_FEATURES, TARGET_FEATURES


# ============================================================
# Финальная статистика TRAIN
# ============================================================

# Порядок признаков должен совпадать с MODEL_FEATURES:
#
# 0 x_local
# 1 y_local
# 2 z_local
# 3 heading_sin_model
# 4 heading_cos_model
# 5 curvature_model
# 6 dz_model
# 7 slope_pct_model

INPUT_MEAN = np.array([
    936.368546,
    0.078978,
    0.262652,
    0.000369,
    0.910805,
    0.000010,
    0.000616,
    0.006157,
], dtype=np.float32)

INPUT_STD = np.array([
    795.772883,
    89.569642,
    11.653748,
    0.342443,
    0.230578,
    0.005701,
    0.258027,
    2.580799,
], dtype=np.float32)


# Порядок target-признаков должен совпадать с TARGET_FEATURES:
#
# 0 x_local
# 1 y_local
# 2 z_local

TARGET_MEAN = np.array([
    1021.423118,
    1.742088,
    0.542156,
], dtype=np.float32)

TARGET_STD = np.array([
    419.842433,
    224.322547,
    12.229333,
], dtype=np.float32)


# ============================================================
# Какие входные признаки нормализуем
# ============================================================

# heading_sin_model и heading_cos_model НЕ нормализуем,
# потому что они уже находятся в диапазоне [-1, 1].

NORMALIZED_INPUT_INDICES = [
    0,  # x_local
    1,  # y_local
    2,  # z_local
    5,  # curvature_model
    6,  # dz_model
    7,  # slope_pct_model
]


# ============================================================
# Нормализация входа модели
# ============================================================

def normalize_input(
    x: np.ndarray,
) -> np.ndarray:
    """
    Нормализует входные признаки модели.

    Вход
    ----
    x:
        NumPy-массив формы:

            (N, 8)

        Например:
            BEFORE -> (50, 8)
            AFTER  -> (50, 8)

    Выход
    -----
    Новый NumPy-массив той же формы:

        (N, 8)

    Нормализуются:
        x_local
        y_local
        z_local
        curvature_model
        dz_model
        slope_pct_model

    Не нормализуются:
        heading_sin_model
        heading_cos_model
    """

    result = x.copy()

    for index in NORMALIZED_INPUT_INDICES:
        result[:, index] = (
            result[:, index]
            - INPUT_MEAN[index]
        ) / INPUT_STD[index]

    return result


# ============================================================
# Нормализация target
# ============================================================

def normalize_target(
    y: np.ndarray,
) -> np.ndarray:
    """
    Нормализует Ground Truth GAP.

    Вход
    ----
    y:
        shape:

            (gap_size, 3)

        Столбцы:
            x_local
            y_local
            z_local

    Выход
    -----
    Нормализованный массив той же формы.
    """

    result = (
        y - TARGET_MEAN
    ) / TARGET_STD

    return result.astype(
        np.float32,
        copy=False,
    )


# ============================================================
# Обратное преобразование target
# ============================================================

def denormalize_target(
    y_normalized: np.ndarray,
) -> np.ndarray:
    """
    Возвращает нормализованный prediction обратно
    в физические локальные координаты в метрах.

    Вход
    ----
    y_normalized:
        shape:

            (gap_size, 3)

        или позже, например:
            (batch, gap_size, 3)

    Выход
    -----
    x_local
    y_local
    z_local

    в исходных физических единицах.
    """

    result = (
        y_normalized * TARGET_STD
        + TARGET_MEAN
    )

    return result.astype(
        np.float32,
        copy=False,
    )


# ============================================================
# Подготовка одного sample к будущей модели
# ============================================================

def normalize_sample(
    sample,
):
    """
    Полностью подготавливает один RouteSample
    до нормализованных NumPy-массивов.

    Внутри вызывается sample_to_numpy().

    Возвращает
    ----------
    x_before:
        shape (50, 8)

    x_after:
        shape (50, 8)

    y_gap:
        shape (gap_size, 3)

    gap_size:
        количество точек GAP
    """

    x_before, x_after, y_gap, gap_size = (
        sample_to_numpy(sample)
    )

    x_before = normalize_input(
        x_before
    )

    x_after = normalize_input(
        x_after
    )

    y_gap = normalize_target(
        y_gap
    )

    return (
        x_before,
        x_after,
        y_gap,
        gap_size,
    )


# ============================================================
# Точка входа — быстрая проверка
# ============================================================

if __name__ == "__main__":

    loader = RouteWindowLoader(
        split="train"
    )

    sample_id = loader.windows.iloc[0]["sample_id"]

    sample = loader.get_sample(
        sample_id
    )

    # --------------------------------------------------------
    # Исходные массивы
    # --------------------------------------------------------

    (
        x_before_raw,
        x_after_raw,
        y_gap_raw,
        gap_size,
    ) = sample_to_numpy(
        sample
    )

    # --------------------------------------------------------
    # Нормализованные массивы
    # --------------------------------------------------------

    (
        x_before,
        x_after,
        y_gap,
        gap_size,
    ) = normalize_sample(
        sample
    )

    print("=" * 70)
    print("NORMALIZATION TEST")
    print("=" * 70)

    print("sample_id:", sample.sample_id)
    print("gap_size:", gap_size)

    print()

    # ========================================================
    # BEFORE
    # ========================================================

    print("X BEFORE RAW")
    print("shape:", x_before_raw.shape)
    print(x_before_raw[:3])

    print()

    print("X BEFORE NORMALIZED")
    print("shape:", x_before.shape)
    print(x_before[:3])

    print()

    # ========================================================
    # AFTER
    # ========================================================

    print("X AFTER RAW")
    print("shape:", x_after_raw.shape)
    print(x_after_raw[:3])

    print()

    print("X AFTER NORMALIZED")
    print("shape:", x_after.shape)
    print(x_after[:3])

    print()

    # ========================================================
    # TARGET
    # ========================================================

    print("Y GAP RAW")
    print("shape:", y_gap_raw.shape)
    print(y_gap_raw[:3])

    print()

    print("Y GAP NORMALIZED")
    print("shape:", y_gap.shape)
    print(y_gap[:3])

    print()

    # ========================================================
    # Проверяем обратное преобразование
    # ========================================================

    y_gap_restored = denormalize_target(
        y_gap
    )

    print("Y GAP RESTORED")
    print(y_gap_restored[:3])

    print()

    # Максимальная разница между исходным target
    # и target после:
    #
    # normalize -> denormalize

    restore_error = np.max(
        np.abs(
            y_gap_raw
            - y_gap_restored
        )
    )

    print(
        "Max restore error:",
        restore_error,
    )

    print()

    print("=" * 70)
    print("DONE")
    print("=" * 70)
