import os
import sys
import joblib
import argparse
import pandas as pd

sys.path.append("/home/sdh/HTY")
from omegaconf import OmegaConf
from utils import get_multiColName_from_sinlgeCol
from utils_preprocess import (
    get_typhoon_information,
    get_Xlag_Xfuture_after_reading_obs,
    get_TWHfuture_and_RESfuture,
    get_RESlag,
)


def preprocess_pipeline_HTY_columnWise_and_save(cfg: OmegaConf) -> None:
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


"""read all related raw csvs -> qc -> save the pd.DataFrame
일단은 방법1으로 과업 진행함 .. 방법2는 index중복처리가 헬이더라

여러 site 합쳐서 input 만드는 방법 고찰
방법1 : 같은 시간에 한번에 합치기 (column 늘어남)
    ml modeling에서 iter / chain 방법으로 여러 군데 합치기 불가능함.
    직접 코드를 짜는것도 안됨. 원리상 불가능. 딥러닝도 안됨.
    단순 each방식으로만 가능함

방법2 : 같은시간이어도 무시하고, row wise하게 합치기
    각 지점별로 동일한 시간대라도 각각의 학습 instance로 만들려고 하면
    자료 갯수도 더 많이 가져갈 수 있음.
    다만, TWH예측의 경우 동일한 residual_TWH를 다른 site가 공유하므로
    label 하나에 대해 여러 X가 있게되긴 하지만 구현은 가능함.
"""
parser = argparse.ArgumentParser(description="HTY tuning code")
parser.add_argument(
    "--config_name",
    type=str,
    default=f"config.yaml",
    help="config for an experiment",
)
args = parser.parse_args()

cfg = OmegaConf.load(f"./conf/{args.config_name}")

# 2024년도에는 딥러닝도 포함해서 돌림
if "DL" in cfg.exp_name:
    cfg.is_deeplearning = True
    if "predict" not in cfg.exp_name:
        cfg.exp_name = "predict_" + cfg.exp_name

if "reproduce" in cfg.exp_name:
    assert not cfg.each_input_feature, "일단은 모든 4가지 input feature 쓰기로 함"
    assert cfg.head_mechanism == "once", (
        "reproduce 과정은 N가지 특징으로 1가지 특징 예측하는건데, "
        + "iter / chain 방식으로는 불가능함 ! 즉 each model로 Nto1만 상식적인 구현"
    )
    cfg.infer_hours = [0]
    cfg.infer_features = ["residual"]
    cfg.is_timeseries_forecast = False
    cfg.do_diff_input = False
    cfg.y_keyword = "residual"
    cfg.data_obs_suffix += "_reproduce"
else:  # prediction
    cfg.infer_hours = ["range(1_24_1)"]
    cfg.infer_features = ["ap", "wh", "ws", "residual"]
    cfg.is_timeseries_forecast = True
    if "obsNMresidual" in cfg.exp_name:
        cfg.do_diff_input = False
    else:
        cfg.do_diff_input = True
    cfg.y_keyword = "buoyKMA"
    cfg.data_obs_suffix += "_predict"

for station in cfg.stations:
    for infer_hour in cfg.infer_hours:
        # 항별로 예외가 있어서 itertool에서 빼냄
        cfg.station = station
        cfg.infer_hour = infer_hour
        
        cfg.processed_obs_Xy_path = (
            f"data/processed/{station}_{cfg.data_obs_suffix}_removeit.pkl"  # FIXME:!!!!!!!
        )

        if "reproduce" in cfg.exp_name or cfg.infer_feature == "residual":
            # predict인데 residual인 경우는 따로 항별로 하나씩만 모델링 가능 ~
            sites = ["allSite"]
        else:
            csvs = os.listdir(f"{cfg.data_path}/{cfg.station}/해양기상부이")
            sites = [item.split("_")[-1][:-4] for item in csvs]

        cfg.sites = sites
        # 한 station안에서 모든 site를 폴더 내에 있는 csv들의 이름으로부터 추출해서 for loop 돔
        preprocess_pipeline_HTY_columnWise_and_save(cfg)
