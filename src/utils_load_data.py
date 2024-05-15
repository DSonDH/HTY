import sys
import joblib
import numpy as np
import pandas as pd

sys.path.append("/home/sdh/HTY")
from omegaconf import OmegaConf
from sklearn import linear_model
from data.recorded_dates_24hRange import TYPHOON
from data.recorded_dates import TYPHOON, METEO, TOHT, RIVER_HIGH


def record_postive_label_duration_time(df: pd.DataFrame) -> list:
    result = []
    count = 0
    for i in range(len(df)):
        if df[i] > 0:
            count += 1
        elif count > 0:
            result.append(count)
            count = 0
            # date.append(df['시간'][i])
    if count > 0:
        result.append(count)
    return result


def record_nan_duration_time(df: pd.DataFrame) -> list:
    result = []
    count = 0
    for i in range(len(df)):
        if np.isnan(df[i]):
            count += 1
        elif count > 0:
            result.append(count)
            count = 0
    if count > 0:
        result.append(count)
    return result


# TOHT: Time of High Tide
def get_TOHT_indices() -> list:  # code 일반화 가능
    indices = []
    for i in range(len(TOHT)):
        start, end = TOHT[i]
        time_indices_ver2 = pd.date_range(start, end, freq="60T")
        indices.extend(time_indices_ver2)

    return indices


def get_riverHeight_indices() -> list:  # code 일반화 가능
    indices = []
    for i in range(len(RIVER_HIGH)):
        start, end = RIVER_HIGH[i]
        time_indices_ver2 = pd.date_range(start, end, freq="60T")
        indices.extend(time_indices_ver2)

    return indices


def get_meteoTsunami_indices() -> list:  # code 일반화 가능
    indices = []
    for i in range(len(METEO)):
        start, end = METEO[i]
        time_indices_ver2 = pd.date_range(start, end, freq="60T")
        indices.extend(time_indices_ver2)

    return indices


def get_typhoon_indices_reading_file():
    typhoon_indices = None
    for t1, t2 in TYPHOON:
        indices = pd.date_range(t1, t2, freq="60T")
        if typhoon_indices is None:
            typhoon_indices = indices
        typhoon_indices = typhoon_indices.append(indices)
    return typhoon_indices
