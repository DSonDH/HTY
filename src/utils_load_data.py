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


def get_linear_regression_model(X: list, y: list) -> object:
    """get linear regression fitted model"""
    regressor = linear_model.LinearRegression()
    regressor.fit(X, y)
    return regressor


def load_and_filter_y(cfg: OmegaConf):
    if "reproduce" in cfg.exp_name:
        _y = joblib.load(cfg.processed_obs_Xy_path)["y_residual"]
    else:
        _y = joblib.load(cfg.processed_obs_Xy_path)["y"]
        _y = _y[_y.columns.drop(list(_y.filter(regex="00")))]

    site_idx = cfg.sites.index(cfg.site) + 1

    # feature prediction 단계에서는 어려 KMAbuoy 중에 한 지점 골라야 함.
    # residual은 station안에 sites마다 동일하므로 다르게 처리
    if "predict" in cfg.exp_name:
        if cfg.infer_feature != "residual":
            if cfg.infer_feature == "riverHeight":
                y = _y.filter(like=f"{cfg.infer_feature}{site_idx}")
            else:
                y = _y.filter(like=cfg.infer_feature).filter(
                    like=f"{cfg.y_keyword}{site_idx}"
                )
        else:
            y = _y.filter(like=cfg.infer_feature)

    else:
        # 조위는 site별로 동일하므로
        y = _y

    return y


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
