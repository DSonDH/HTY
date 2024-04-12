import sys
import pandas as pd
import joblib

from omegaconf import OmegaConf

sys.path.append("/home/sdh/HTY")
from utils import is_df_column_sorted_in_timeOrder, get_multiColName_from_sinlgeCol
from Step1_preprocessing_utils import (
    get_typhoon_information,
    get_Xlag_Xfuture_after_reading_obs,
    get_TWHfuture_and_RESfuture,
    get_RESlag,
)


def preprocess_pipeline_HTY_columnWise(cfg: OmegaConf) -> None:
    """preprocessing whole procedures.
    각각의 특징용 y는 여기서 pred_feature 필터하지 않고, step2 과정에서 뽑으니
    여기서는 전체를 저장하고 반환하기만 하면 됨
    """
    # 재료 준비
    x_lag_from_raw, x_future = get_Xlag_Xfuture_after_reading_obs(cfg)
    x_lag, TWH_future, res_future = get_TWHfuture_and_RESfuture(cfg, x_lag_from_raw)
    x_future = x_future.loc[x_lag.index]

    # 재료들로 후처리
    if "reproduce" in cfg.exp_name:
        res_lag = get_RESlag(res_future, cfg.lagging_duration, is_lag0_included=False)
        new_col_name = [item.replace("_future00", "") for item in res_lag.columns]
        res_lag = res_lag.set_axis(new_col_name, axis=1)

        names = get_multiColName_from_sinlgeCol(res_lag.columns)
        res_lag = res_lag.set_axis(names, axis=1)
        x_lag = pd.concat([x_lag, res_lag], axis=1)
        y_TWH = TWH_future
        y_residual = res_future

    else:  # predict과정, 딥러닝을 활용하는 과정
        if "residual" in cfg.input_features:
            target = res_future.filter(like="00")
            target = target.rename(columns={target.columns[0]: "residual"})
            res_lag = get_RESlag(target, cfg.lagging_duration, is_lag0_included=True)

            names = get_multiColName_from_sinlgeCol(res_lag.columns)
            res_lag = res_lag.set_axis(names, axis=1)
            x_lag = pd.concat([x_lag, res_lag], axis=1)
        y = pd.concat([x_future, res_future], axis=1)

    # additional meta information processing block
    x_lag["datetime"] = x_lag.index

    if "typhoon" in cfg.meta_types:
        df_typhoon = get_typhoon_information(cfg, x_lag)

        assert (
            len(df_typhoon.index.difference(x_lag.index)) == 0
        ), "x_lag에는 없는 태풍정보 기간이 있으므로 추가처리 필요"

        # update x_lag with typhoon information
        for col in df_typhoon.columns:
            x_lag[col] = df_typhoon[col]
            mask = x_lag.index[x_lag[col].isna()]
            x_lag.loc[mask, col] = 0
            assert x_lag[col].isna().sum() == 0

        print(f"{len(df_typhoon)} hours of typhoon informations updated !")

    # save
    if not cfg.processed_obs_Xy_path.endswith(".pkl"):
        save_fullPath = (
            f"{cfg.processed_obs_Xy_path}/{cfg.station}_{cfg.data_obs_suffix}.pkl"
        )
    else:
        save_fullPath = cfg.processed_obs_Xy_path

    # save preprocessing results
    if "reproduce" in cfg.exp_name:
        joblib.dump(
            {
                "x": x_lag,
                "y_TWH": y_TWH,
                "y_residual": y_residual,
            },
            save_fullPath,
        )
    else:
        joblib.dump({"x": x_lag, "y": y}, save_fullPath)
