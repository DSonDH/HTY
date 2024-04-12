import pandas as pd
import numpy as np
import os

from omegaconf import OmegaConf
from sklearn import linear_model
from utils_visualize_HTY import (
    draw_time_series_input_and_save,
)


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


def check_y_by_drawing(cfg: OmegaConf, y: pd.DataFrame, y_nonan: pd.DataFrame):
    if not os.path.exists(f"results/input_residual_visualization_{cfg.station}"):
        os.makedirs(f"results/input_residual_visualization_{cfg.station}")

    for col in y_nonan.filter(like=cfg.pred_feature).columns:
        y_tmp = y_nonan[col]

        indices = y_tmp.index[:: 24 * 30].to_list()
        indices.append(y_tmp.index[-1])
        for i, time in enumerate(indices[:-1]):
            save_path = (
                f"results/input_residual_visualization_{cfg.station}/{col}_{time}.jpg"
            )
            data = y.loc[time : indices[i + 1], col]
            x_index = np.arange(len(data))
            x_ticks = x_index[:: 24 * 11]
            xticklabels = data.iloc[x_ticks].index

            draw_time_series_input_and_save(
                cfg,
                data,
                x=x_index,
                label_name=col,
                save_path=save_path,
                x_ticks=x_ticks,
                xticklabels=xticklabels,
                dpi=100,
                dot_size=10,
            )


def check_obs_by_drawying(cfg: OmegaConf, X: pd.DataFrame):
    if not os.path.exists(f"results/input_visualization_{cfg.station}"):
        os.makedirs(f"results/input_visualization_{cfg.station}")

    for col in X.filter(like="lag00").columns:
        X_tmp = X[col]

        indices = X_tmp.index[:: 24 * 60].to_list()
        indices.append(X_tmp.index[-1])
        for i, time in enumerate(indices[:-1]):
            save_path = f"results/input_visualization_{cfg.station}/{col}_{time}.jpg"
            data = X.loc[time : indices[i + 1], col]
            x_index = np.arange(len(data))
            x_ticks = x_index[:: 24 * 11]
            xticklabels = data.iloc[x_ticks].index

            # if cfg.station == "Tongyeong" and "ws" in col:
            #     data = X.loc[time : indices[i + 1], "ws-buoyKHOA_lag00"]
            #     data2 = X.loc[time : indices[i + 1], "ws-buoyKMA1_lag00"]
            #     data3 = X.loc[time : indices[i + 1], "ws-buoyKMA2_lag00"]

            #     draw_ourlier_check_time_series_input_and_save(
            #         cfg,
            #         data,
            #         data2,
            #         data3,
            #         x=np.arange(len(data)),
            #         label_name="ws-buoyKHOA_lag00",
            #         save_path=f"results/input_visualization_{cfg.station}/outlier_check_{col}_{time}.jpg",
            #         x_ticks=x_ticks,
            #         xticklabels=xticklabels,
            #         dpi=100,
            #         dot_size=10,
            #     )

            # draw_time_series_input_and_save(
            #     cfg,
            #     data,
            #     x=x_index,
            #     label_name=col,
            #     save_path=save_path,
            #     x_ticks=x_ticks,
            #     xticklabels=xticklabels,
            #     dpi=100,
            #     dot_size=10,
            # )
