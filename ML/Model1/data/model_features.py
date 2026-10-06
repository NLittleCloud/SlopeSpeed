import numpy as np
import pandas as pd

EARTH_RADIUS_M = 6_371_000.0

#Вход модели - точки
MODEL_FEATURES = [
    "x_local",
    "y_local",
    "z_local",
    "heading_sin_model",
    "heading_cos_model",
    "curvature_model",
    "dz_model",
    "slope_pct_model",
]

#Выход модели - точки
TARGET_FEATURES = [
    "x_local",
    "y_local",
    "z_local",
]

#========================================================
#Перевод в локальные координаты относитально окна
#========================================================

#на сколько метров восточнее/западнее ЛСК? east
#на сколько метров она севернее/южнее ЛСК? north
def latlon_to_local_en(
    lat: np.ndarray,
    lon: np.ndarray,
    origin_lat: float,  #широта начала ЛСК
    origin_lon: float,  #долгота начала ЛСК
) -> tuple[np.ndarray, np.ndarray]:

    lat_rad = np.radians(lat)
    lon_rad = np.radians(lon)

    origin_lat_rad = np.radians(origin_lat)
    origin_lon_rad = np.radians(origin_lon)

    d_lat = lat_rad - origin_lat_rad
    d_lon = lon_rad - origin_lon_rad

    mean_lat = (lat_rad + origin_lat_rad) / 2.0

    east = (EARTH_RADIUS_M * np.cos(mean_lat)* d_lon)
    north = ( EARTH_RADIUS_M * d_lat)

    return east, north


def local_xy_to_latlon(
    x_local: np.ndarray,
    y_local: np.ndarray,
    origin_lat: float,
    origin_lon: float,
    axis_angle: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Обратное преобразование текущей оконной ЛСК в lat/lon."""
    x_local = np.asarray(x_local, dtype=np.float64)
    y_local = np.asarray(y_local, dtype=np.float64)
    cos_a = np.cos(axis_angle)
    sin_a = np.sin(axis_angle)
    east = x_local * cos_a - y_local * sin_a
    north = x_local * sin_a + y_local * cos_a

    origin_lat_rad = np.radians(origin_lat)
    lat_rad = origin_lat_rad + north / EARTH_RADIUS_M
    mean_lat = (lat_rad + origin_lat_rad) / 2.0
    cos_mean = np.cos(mean_lat)
    if np.any(np.abs(cos_mean) < 1e-12):
        raise ValueError("Обратное преобразование lat/lon не определено у полюса")
    lon_rad = np.radians(origin_lon) + east / (EARTH_RADIUS_M * cos_mean)
    return np.degrees(lat_rad), np.degrees(lon_rad)

#Разворот (локальная ось X) - направление от start_point до end_point
def get_window_axis_angle(
    start_point: pd.Series, #1 точка before
    end_point: pd.Series,   #2 последняя точка after
) -> float:
    east, north = latlon_to_local_en(
        lat=np.array([float(end_point["lat"])]),
        lon=np.array([float(end_point["lon"])]),
        origin_lat=float(start_point["lat"]),
        origin_lon=float(start_point["lon"]),
    )

    dx = east[0]
    dy = north[0]

    # atan2(y, x)
    angle = np.arctan2(dy, dx)

    return float(angle)

#Итог восточнее/западнее, севернее/южнее + ось - локальные x, y + z
def transform_dataframe_to_local(
    df: pd.DataFrame,
    origin_point: pd.Series, #1 точка befor
    axis_angle: float,       #найденная выше ось
) -> pd.DataFrame:

    result = df.copy()

    # lat/lon в метры относительно начала
    east, north = latlon_to_local_en(
        lat=result["lat"].to_numpy(dtype=float),
        lon=result["lon"].to_numpy(dtype=float),
        origin_lat=float(origin_point["lat"]),
        origin_lon=float(origin_point["lon"]),
    )

    cos_a = np.cos(axis_angle)
    sin_a = np.sin(axis_angle)

    x_local = (east * cos_a + north * sin_a)
    y_local = (-east * sin_a + north * cos_a)

    z_local = (
        result["z"].to_numpy(dtype=float)
        - float(origin_point["z"])
    )

    result["x_local"] = x_local
    result["y_local"] = y_local
    result["z_local"] = z_local

    return result

#Полный перерасчет. MAIN можно считать
def prepare_local_geometry(sample):
    # Начало локальной системы координат
    origin_point = sample.before.iloc[0]

    # Последняя точка всего рассматриваемого окна
    end_point = sample.after.iloc[-1]

    # Угол, на который ориентирована ось X
    axis_angle = get_window_axis_angle(
        start_point=origin_point,
        end_point=end_point,
    )

    # BEFORE
    before_local = transform_dataframe_to_local(
        df=sample.before,
        origin_point=origin_point,
        axis_angle=axis_angle,
    )

    #Перерасчет для after
    before_local = recalculate_features(before_local)

    # GAP
    gap_local = transform_dataframe_to_local(
        df=sample.gap,
        origin_point=origin_point,
        axis_angle=axis_angle,
    )

    # AFTER
    after_local = transform_dataframe_to_local(
        df=sample.after,
        origin_point=origin_point,
        axis_angle=axis_angle,
    )

    #Перерасчет для after
    after_local = recalculate_features(after_local)

    return before_local, gap_local, after_local

# Нормализация угла [-pi, +pi]
def wrap_angle(angle: np.ndarray) -> np.ndarray:
    return np.arctan2(
        np.sin(angle),
        np.cos(angle),
    )

#Перерасчет признаком after, только по известным точкам
def recalculate_features(
    after_local: pd.DataFrame,
) -> pd.DataFrame:
    
    if len(after_local) < 2:
        raise ValueError("AFTER должен содержать минимум 2 точки.")

    result = after_local.copy()

    x = result["x_local"].to_numpy(dtype=float)
    y = result["y_local"].to_numpy(dtype=float)
    z = result["z_local"].to_numpy(dtype=float)

    n = len(result)

    dx = np.zeros(n, dtype=float)
    dy = np.zeros(n, dtype=float)
    dz = np.zeros(n, dtype=float)

    # Для точек 1..N-1:
    # изменение относительно предыдущей точки AFTER.
    dx[1:] = x[1:] - x[:-1]
    dy[1:] = y[1:] - y[:-1]
    dz[1:] = z[1:] - z[:-1]

    # Для первой точки AFTER нет предыдущей известной точки,
    # потому что перед ней находится GAP.
    # Поэтому для неё используем направление
    # от AFTER[0] к AFTER[1].
    dx[0] = x[1] - x[0]
    dy[0] = y[1] - y[0]
    dz[0] = z[1] - z[0]

    # Горизонтальное расстояние между соседними точками.
    distance = np.sqrt(dx ** 2 + dy ** 2)

    # Heading в локальной системе координат.
    heading = np.arctan2(dy, dx)

    heading_sin = np.sin(heading)
    heading_cos = np.cos(heading)

    # Уклон.
    slope_pct = np.divide(
        dz * 100.0,
        distance,
        out=np.zeros_like(dz),
        where=distance > 1e-8,
    )

    # Изменение направления.
    delta_heading = np.zeros(n, dtype=float)

    delta_heading[1:] = wrap_angle(
        heading[1:] - heading[:-1]
    )

    # Для первой точки curvature определить корректно нельзя,
    # потому что нет предыдущего heading внутри AFTER.
    # Ставим 0.
    curvature = np.divide(
        delta_heading,
        distance,
        out=np.zeros_like(delta_heading),
        where=distance > 1e-8,
    )

    result["heading_sin_model"] = heading_sin
    result["heading_cos_model"] = heading_cos
    result["curvature_model"] = curvature
    result["dz_model"] = dz
    result["slope_pct_model"] = slope_pct

    return result

#========================================================
#Преобразования данных для модели
#========================================================

#sample - RouteSample из dataset.py
def sample_to_numpy(sample):

    before, gap, after = prepare_local_geometry(sample)
    x_before = before[MODEL_FEATURES].to_numpy(dtype=np.float32)
    x_after = after[ MODEL_FEATURES].to_numpy(dtype=np.float32)
    y_gap = gap[TARGET_FEATURES].to_numpy(dtype=np.float32)

    gap_size = int(sample.gap_size)

    #Проверки на всякий)
    if x_before.shape != (50, 8):
        raise ValueError(f"Некорректный BEFORE shape: {x_before.shape}")

    if x_after.shape != (50, 8):
        raise ValueError(f"Некорректный AFTER shape: {x_after.shape}")

    if y_gap.shape != (gap_size, 3):
        raise ValueError(f"Некорректный GAP shape: {y_gap.shape}")

    if not np.isfinite(x_before).all():
        raise ValueError("X BEFORE содержит NaN или Inf")

    if not np.isfinite(x_after).all():
        raise ValueError("X AFTER содержит NaN или Inf")

    if not np.isfinite(y_gap).all():
        raise ValueError("Y GAP содержит NaN или Inf")
    
    return x_before, x_after, y_gap, gap_size

#Для дальнейшей нормализации посмотреть разброс
def print_array_stats(name: str, data: np.ndarray, columns: list[str]):
    print()
    print("=" * 70)
    print(name)
    print("=" * 70)

    for i, column in enumerate(columns):
        values = data[:, i]

        print(
            f"{column:25s} "
            f"min={values.min():12.6f} "
            f"max={values.max():12.6f} "
            f"mean={values.mean():12.6f} "
            f"std={values.std():12.6f}"
        )

#Точка входа, проверка одного из примеров)
if __name__ == "__main__":
    from dataset import RouteWindowLoader

    loader = RouteWindowLoader(split="train")

    sample_id = loader.windows.iloc[0]["sample_id"]
    sample = loader.get_sample(sample_id)

    x_before, x_after, y_gap, gap_size = sample_to_numpy(sample)

    print("=" * 60)
    print("MODEL ARRAYS")
    print("=" * 60)
    print("sample_id:", sample.sample_id)
    print("gap_size:", gap_size)
    print()

    print("X BEFORE")
    print("shape:", x_before.shape)
    print("dtype:", x_before.dtype)
    print(x_before[:3])
    print()

    print("X AFTER")
    print("shape:", x_after.shape)
    print("dtype:", x_after.dtype)
    print(x_after[:3])
    print()

    print("Y GAP")
    print("shape:", y_gap.shape)
    print("dtype:", y_gap.dtype)
    print(y_gap[:3])

    print_array_stats("X BEFORE STATS", x_before, MODEL_FEATURES)
    print_array_stats("X AFTER STATS", x_after,MODEL_FEATURES)
    print_array_stats("Y GAP STATS", y_gap, TARGET_FEATURES)
