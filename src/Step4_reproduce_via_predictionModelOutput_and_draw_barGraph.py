from typing import Union

import os
import joblib
import pandas as pd
import numpy as np
import argparse

from pathlib import Path
from omegaconf import DictConfig, OmegaConf

from utils import convert_pred_hours, get_singleColName_from_multiCol
from utils_metrics import calculate_metrics_regression

from Step1_preprocessing_utils import (
    get_meteoTsunami_indices,
    get_riverHeight_indices,
    get_x_from_AImodel_pred_output,
    replace_Xy_with_numerical_model,
)

from Step2_pre_train_ml import load_obs_data
from Step2_kfold_cross_validation import evaluate_kfoldCV_ML


def reproduce_using_prediction_readingLog(
    cfg: Union[DictConfig, OmegaConf],
    roc: str,
) -> None:
    """
    reproduce best 모델 불러오기
    TWH 정답자료 가지고 있기

    predict best모델 불러오기
    predict best 입력자료, 출력자료 가지기

    predict_best자료를 reproduce_best에 주입해서
    결과 뽑고
    TWH정답자료랑 성능계산,
    bar-graph 그리기
    """

    # =====================================
    # cfg.station에 해당하는 모든 site추려서 for loop으로 불러오기
    feature_list = ["ap", "wh", "ws", "residual"]

    processed_obs_path = cfg.processed_obs_path

    if cfg.station == "Janghang":
        feature_list += "riverHeight"
    cfg.is_timeseries_forecast = True
    cfg.model_name = "lgb"
    cfg.processed_obs_path = (
        f"{processed_obs_path}/{cfg.station}_"
        + f"{cfg.data_obs_suffix}_predict.pkl"
    )
    exp_name = cfg.exp_name
    cfg.exp_name = cfg.step4.exp_name_predict
    if "obsNMresidual" in cfg.exp_name:
        cfg.do_diff_input = False
    else:
        cfg.do_diff_input = True

    if not os.path.exists(f"data/processed/step4_meta/X_predict_dict_{cfg.station}"):
        X_predict_dict = {}
        for feature in feature_list:
            if feature == "residual":
                sites = ["allSite"]
            else:
                csvs = os.listdir(f"{cfg_base.data_path}/{cfg_base.station}/해양기상부이")
                sites = [item.split("_")[-1][:-4] for item in csvs]
                cfg.pred_feature = feature
                cfg.y_keyword = "buoyKMA"

            cfg.sites = sites
            for site_idx, site in enumerate(sites):
                cfg.site = site

                target_predict = (
                    f"./outputs/log_{cfg.step4.exp_name_predict}/{cfg.station}/{site}/"
                    + f"{cfg.pred_hour}/{feature}/{cfg.model_version}/"
                )
                target_predict += f"{cfg.models[0]}_{roc}"

                # model
                model_predict_path = list(
                    (Path(target_predict)).glob(f"**/model_{site}.h5")
                )[0]
                model_predict = joblib.load(model_predict_path)

                # scaler
                scaler_predict_path = list(
                    (Path(target_predict)).glob("**/scaler_X_cv1.h5")
                )[0]
                cfg.scaler_save_path = scaler_predict_path.parent

                # data load
                X_obs, y_obs, cv, meta = load_obs_data(cfg)
                (
                    df_debug,
                    scores_dict,
                    obs_pred_allCV,
                    best_model,
                    X_obs_one_feature_predict,
                ) = evaluate_kfoldCV_ML(
                    cfg,
                    0,
                    X_obs,
                    y_obs,
                    None,
                    None,
                    meta,
                    cv,
                    pd.DataFrame(),
                    trained_model=model_predict,
                )

                if feature == "residual":
                    X_obs_one_feature_predict_select = X_obs_one_feature_predict.filter(
                        like=feature
                    ).loc[obs_pred_allCV.index]
                else:
                    X_obs_one_feature_predict_select = (
                        X_obs_one_feature_predict.filter(like=feature)
                        .filter(like=f"{cfg.y_keyword}{site_idx + 1}")
                        .loc[obs_pred_allCV.index]
                    )
                model_predict_out = obs_pred_allCV.filter(like="infer")

                oneFeat_oneSite = pd.concat(
                    [X_obs_one_feature_predict_select, model_predict_out], axis=1
                )
                X_predict_dict.update(
                    {f"{cfg.station}_{site}_{feature}": oneFeat_oneSite}
                )
                assert (
                    len(oneFeat_oneSite.columns) == 31
                ), "input or inference time has missing informations!"

        joblib.dump(
            X_predict_dict, f"data/processed/step4_meta/X_predict_dict_{cfg.station}"
        )
    else:
        X_predict_dict = joblib.load(
            f"data/processed/step4_meta/X_predict_dict_{cfg.station}"
        )

    cfg.exp_name = exp_name

    # =====================================
    # best reproduce model 추려서 결과 확인
    target_reproduce = (
        f"./outputs/log_{cfg.step4.exp_name_reproduce}/{cfg.station}/allSite/0/"
        + f"residual/{cfg.model_version}/{cfg.models[0]}_{roc}"
    )

    model_reproduce_path = list((Path(target_reproduce)).glob("**/model_allSite.h5"))[0]
    model_reproduce = joblib.load(model_reproduce_path)

    # TODO: scaler불러오기
    scaler_reproduce_path = list((Path(target_reproduce)).glob("**/scaler_X_cv1.h5"))[0]
    scaler_reproduce = joblib.load(scaler_reproduce_path)

    # laod reproduce data
    Xy_reproduce = joblib.load(
        f"{processed_obs_path}/{cfg.station}_{cfg.data_obs_suffix}_reproduce.pkl"
    )
    # FIXME: lag0도 residual 제외하고 들어가는데 왜 빠져있지 ?
    X_reproduce = Xy_reproduce["x"]
    names = get_singleColName_from_multiCol(X_reproduce.columns)
    X_reproduce = X_reproduce.set_axis(names, axis=1)

    column_select = []
    for col in X_reproduce.columns:
        for item in cfg.input_features:
            if item in col:
                column_select.append(col)
                break
    X_reproduce = X_reproduce[column_select]
   
    y_reproduce = Xy_reproduce["y_residual"]
    gt_TWH = Xy_reproduce["y_TWH"].reset_index().set_index("Time")

    # FIXME: do feedforward
    # rain, solarRadiation은 0처리
    # is_typhoon 0으로
    # 장항 한정, riverHeight는 예측값으로 넣기
    X_predict_dict["Incheon_덕적도_ap"].columns
    print("rearange X_predict_dict")
    for lag_idx in range(cfg.lagging_duration):
        for col in feature_list:

            ...


    for pred_idx in range(1, 25):
        print(pred_idx)
        X_input = ...



    # metric calculation

    # bar graph drawing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="HTY reproduce by using model prediction output"
    )
    parser.add_argument(
        "--config_name",
        type=str,
        default=f"config.yaml",
        help="config for an experiment",
    )
    args = parser.parse_args()

    cfg_base = OmegaConf.load(f"./conf/{args.config_name}")
    cfg_base.is_step4 = True
    assert (
        "step4" in cfg_base.exp_name
        and cfg_base.step4.exp_name_predict is not None
        and cfg_base.step4.exp_name_reproduce is not None
    ), "this code is only for step4: reproduce TWH with predicted features"
    cfg_base.pred_hours = ["range(1_24_1)"]
    cfg_base.pred_hours_decoded = convert_pred_hours(cfg_base.pred_hours)

    roc = "rgrs"
    cfg_base.roc = roc
    cfg_base.best_criteria = cfg_base.best_criteria[roc]

    save_dir = cfg_base.save_dir
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # =================
    for dataSet in [
        "trainSet",
        "testSet",
    ]:
        if dataSet == "trainSet":
            cfg_base.analyze_trainSet = True
        else:
            cfg_base.analyze_trainSet = False

        for station in cfg_base.stations:
            cfg_base.station = station

            # for feature in ["residual"]:
            #     cfg_base.pred_feature = feature

            cfg = cfg_base.copy()
            for pred_hour_idx, pred_hour in enumerate(cfg.pred_hours):
                cfg.pred_hour = pred_hour
                cfg.pred_hour_decoded = cfg.pred_hours_decoded[pred_hour_idx]
                cfg.model_version = "both_version"
                reproduce_using_prediction_readingLog(cfg, roc)
