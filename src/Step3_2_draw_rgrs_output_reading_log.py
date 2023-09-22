from typing import Union

import os
import joblib
import pandas as pd
import numpy as np
import argparse

from pathlib import Path
from omegaconf import DictConfig, OmegaConf

from utils import convert_pred_hours

from Step1_preprocessing_sdh import (
    get_typhoon_indices,
    get_meteoTsunami_indices,
    get_riverHigh_indices,
)
from utils_visualize_HTY import (
    plot_and_save_timeseries,
    plot_and_save_scatterPlot,
    plot_score_per_prediciton_time_scatter,
    plot_score_per_prediciton_time_barGraph,
)
from Step1_preprocessing_sdh import get_x_from_AImodel_pred_output
from Step3_3_get_train_results import get_train_result
from Step3_utils import get_best_model_results


def select_targets_and_draw_various_plots(
    cfg: OmegaConf,
    best_csv: pd.DataFrame,
    is_typhoon: list,
    wh_weight: pd.Series,
    X_input: pd.DataFrame,
    tide_pred: pd.DataFrame = None,
    gt_TWH: pd.DataFrame = None,
) -> None:
    # FIXME: 여기서도, 2개 지점 중 한 지점만 대상인데, time index로 잡아버려서 나중에
    # 유의미하지 않은 지점의 같은 시점도 잡혀버리지는 않나 ?
    # is_typhoon는 딱히 지점별로 중복이랄 것 없이 태풍 정보 가져옴.

    best_csv.index = pd.to_datetime(best_csv.index)

    typhoon_indices = is_typhoon[is_typhoon > 0].index
    meteo_indices = get_meteoTsunami_indices()
    riverHigh_indices = get_riverHigh_indices()
    idx_wh_high = wh_weight.index[wh_weight > 0]

    intersection_typhoon = best_csv.index.intersection(typhoon_indices)
    intersection_noTyphoon = best_csv.drop(intersection_typhoon).index
    intersection_meteo = best_csv.index.intersection(meteo_indices)
    intersection_riverHigh = best_csv.index.intersection(riverHigh_indices)

    # 현재시간이 파고 3? 5?이상인 것들...
    intersection_typhoon_highWH = intersection_typhoon.intersection(idx_wh_high)
    intersection_noTyphoon_highWH = best_csv.drop(intersection_typhoon_highWH).index
    intersection_meteo_highWH = intersection_meteo.intersection(idx_wh_high)
    intersection_highWH = best_csv.index.intersection(idx_wh_high)

    # best_csv_typhoon_to_plot = best_csv.loc[intersection_typhoon_highWH, :]
    best_csv_typhoon_to_plot = best_csv.loc[intersection_typhoon, :]
    best_csv_meteo_to_plot = best_csv.loc[intersection_meteo, :]
    best_csv_highWH_to_plot = best_csv.loc[intersection_highWH, :]
    best_csv_riverHigh_to_plot = best_csv.loc[intersection_riverHigh, :]

    best_csvs = [
        best_csv_typhoon_to_plot,
        best_csv_meteo_to_plot,
        best_csv_highWH_to_plot,
        best_csv_riverHigh_to_plot,
    ]

    if tide_pred is not None:
        tide_pred_typhoon_to_plot = tide_pred.loc[intersection_typhoon, :]
        tide_pred_meteo_to_plot = tide_pred.loc[intersection_meteo, :]
        tide_pred_highWH_to_plot = tide_pred.loc[intersection_highWH, :]
        tide_pred_riverHigh_to_plot = tide_pred.loc[intersection_riverHigh, :]
    else:
        tide_pred_typhoon_to_plot = None
        tide_pred_meteo_to_plot = None
        tide_pred_highWH_to_plot = None
        tide_pred_riverHigh_to_plot = None
    tide_preds = [
        tide_pred_typhoon_to_plot,
        tide_pred_meteo_to_plot,
        tide_pred_highWH_to_plot,
        tide_pred_riverHigh_to_plot,
    ]

    if gt_TWH is not None:
        gt_TWH_typhoon_to_plot = gt_TWH.loc[intersection_typhoon, :]
        gt_TWH_meteo_to_plot = gt_TWH.loc[intersection_meteo, :]
        gt_TWH_highWH_to_plot = gt_TWH.loc[intersection_highWH, :]
        gt_TWH_riverHigh_to_plot = gt_TWH.loc[intersection_riverHigh, :]
    else:
        gt_TWH_typhoon_to_plot = None
        gt_TWH_meteo_to_plot = None
        gt_TWH_highWH_to_plot = None
        gt_TWH_riverHigh_to_plot = None
    gt_TWHs = [
        gt_TWH_typhoon_to_plot,
        gt_TWH_meteo_to_plot,
        gt_TWH_highWH_to_plot,
        gt_TWH_riverHigh_to_plot,
    ]

    suffix = "_trainSet" if cfg.analyze_trainSet else ""

    # cfg.draw_target_keywords 가 2개 세팅되어있으면 list들에서 앞에 2개만 꺼내쓰네
    for best_csv_tmp, tide_pred_tmp, gt_TWH_tmp, keyword in zip(
        best_csvs, tide_preds, gt_TWHs, cfg.draw_target_keywords
    ):
        plot_and_save_timeseries(
            cfg,
            best_csv_tmp,
            X_input,
            save_suffix=f"_{keyword}{suffix}",
            tide_pred=tide_pred_tmp,
            gt_TWH=gt_TWH_tmp,
        )

    # obs, pred scatter plot
    plot_and_save_scatterPlot(
        cfg.station,
        cfg.pred_feature,
        cfg.model_version,
        best_csv.loc[intersection_typhoon, :],
        best_csv.loc[intersection_noTyphoon, :],
        cfg,
        save_suffix=f"{suffix}",
    )

    # 예측시간 별 성능지표 시계열
    plot_score_per_prediciton_time_barGraph(
        cfg,
        cfg.station,
        cfg.pred_feature,
        cfg.model_version,
        best_csv,
        save_suffix=f"{suffix}",
    )

    # plot_score_per_prediciton_time_scatter(
    #     cfg,
    #     cfg.station,
    #     cfg.pred_feature,
    #     cfg.model_version,
    #     best_csv,
    #     save_suffix=f"{suffix}",
    # )


def visualize_timeSeries_using_log(
    cfg: Union[DictConfig, OmegaConf],
    roc: str,
    df_record: pd.DataFrame,
) -> None:
    """
    ??? 아래 if __name__ == "__main__":에 쓴 변수들이
    global variable처럼 이 함수 내에도 활용이 되네 ...
    """
    meta = {}

    if "TWH" in cfg.exp_name and cfg.TWH.train_with == "step1Te":
        # FIXME 일단 lgb만 돌리고 있어서 lgb로 하드코딩함.
        # TWH 모델 입력자료 가시화를 위한 데이터 부르기
        # 특징별 예측 모델의 결과로 학습하는 경우면, 모델 output record를 다시 읽는것
        X_input = get_x_from_AImodel_pred_output(cfg)

        # 두가지 meta정보가 필요한데, 학습결과로 저장하지 않으니,
        # 각 feature모델 학습용 데이터에서 끌고오기로 함.
        X_input_dummy = joblib.load(cfg.processed_obs_path)["x"]
        meta["is_typhoon"] = X_input_dummy.is_typhoon
        weight_by = cfg.give_weight_by.criteria
        weight_name = f"weight_by_{weight_by.split('_')[0]}"
        meta[weight_name] = X_input_dummy[weight_name]
        meta["site"] = X_input_dummy["site"]
        meta["datetime"] = X_input_dummy["datetime"]
        del X_input_dummy

    else:
        # 관측자료를 입력으로 하는경우: 전처리 결과 읽음
        X_input = joblib.load(cfg.processed_obs_path)["x"]
        
        names = []
        for c1, c2 in X_input.columns:
            if c2 == "":
                names.append(f"{c1}")
            else:
                names.append(f"{c1}_{c2}")
        X_input = X_input.set_axis(names, axis=1)

        meta["is_typhoon"] = X_input.is_typhoon
        weight_by = cfg.give_weight_by.criteria
        weight_name = f"weight_by_{weight_by.split('_')[0]}"
        meta[weight_name] = X_input[weight_name]
        meta["site"] = X_input["site"]
        meta["datetime"] = X_input["datetime"]
        
        # remove meta from X
        X_input = X_input.drop(columns=list(meta.keys()))


    if cfg.each_input_feature:
        # target과 동일한 feature만 입력으로 사용
        X_input = X_input.filter(like=cfg.pred_feature)

    assert len(X_input.columns) > 0, "no features remained !"

    # best model 추려서 결과 확인
    target_prefix = (
        f"./outputs/log_{cfg.exp_name}/{cfg.station}/{cfg.pred_hour}/"
        + f"{cfg.pred_feature}/{cfg.model_version}/"
    )
    target_suffix = f"_{roc}"
    (
        best_model_name,
        best_trial,
        best_value,
        best_metrics,
        study_path_to_date,
    ) = get_best_model_results(
        cfg, target_prefix=target_prefix, target_suffix=target_suffix
    )
    cfg.model_name = best_model_name

    # assert best_value > 0, "f1 score is strange T_T"
    if best_model_name is None:
        print("best model name is strange !!!")
        return

    if best_metrics is None:
        print("best model metrics is strange !!!")
        return

    # filter metrics with metrics specified on configure file
    metrics = cfg.metrics[roc]
    selected_metrics = [best_metrics[item] for item in metrics]
    df_record.loc[str(cfg.pred_hour), :] = selected_metrics + [best_model_name]
    # show result
    print(f"\n----{model_version} {cfg.station}-{cfg.pred_feature} ----\n{df_record}")

    # model prediction result 불러오기
    if cfg.analyze_trainSet:
        # check train results of best model (refit if needed)
        best_csv = get_train_result(cfg, study_path_to_date)
    else:
        # check test results of best model
        best_csv_str = f"{study_path_to_date}/obs_pred_allCV_best.csv"
        best_csv = pd.read_csv(best_csv_str)

        if best_csv.columns[0] == "Unnamed: 0":
            best_csv = best_csv.set_index("Unnamed: 0")
        else:
            best_csv = best_csv.set_index("datetime")
        best_csv.index = pd.to_datetime(best_csv.index)

    # total wave height 정답값 (ground truth TWH) 같이 그려야하니 저장한 자료 불러오기
    # train 분석모드이건, test 분석모드이건, best_csv의 index에 해당하는 아이를 불러오면 됨.
    gt_TWH = None
    tide_pred = None
    if "TWH" in cfg.exp_name:
        # load grount truth TWH
        gt_TWH = joblib.load(cfg.processed_obs_path)["y_TWH"].reset_index()

        if gt_TWH.columns[0] == "index":
            gt_TWH = gt_TWH.set_index("index")
        else:
            gt_TWH = gt_TWH.set_index("datetime")

        # unique()안하면 중복 index가 여러번 호출되서 2 * 2배 됨
        gt_TWH = gt_TWH.loc[pd.to_datetime(best_csv.index.unique())]

        # laod prediction target : y_residual
        y_residual = joblib.load(cfg.processed_obs_path)["y_residual"].reset_index()
        if y_residual.columns[0] == "index":
            y_residual = y_residual.set_index("index")
        else:
            y_residual = y_residual.set_index("datetime")

        # unique()안하면 중복 index가 여러번 호출되서 2 * 2배 됨
        y_residual = y_residual.loc[pd.to_datetime(best_csv.index.unique())]
        y_residual.shift(-2)
        columns = [f"tidePred_{int(item.split('_')[1]):02d}_tide" for item in gt_TWH.columns]

        assert (
            sum(gt_TWH.index.unique() != y_residual.index.unique()) == 0
        ), "같은 전처리 함수 결관데 인덱스가 다르다고 ?!"

        # 예측조위 인덱스 조정
        tide_pred = pd.DataFrame(
            index=y_residual.index,
            data=(gt_TWH.values - y_residual.values),
            columns=columns,
        )
        tide_pred = tide_pred[
            tide_pred.columns.drop(list(tide_pred.filter(regex="00")))
        ]
        gt_TWH = gt_TWH[gt_TWH.columns.drop(list(gt_TWH.filter(regex="00")))]

    # plot many things
    select_targets_and_draw_various_plots(
        cfg,
        best_csv,
        is_typhoon,
        weight_by_wh,
        X_input,
        tide_pred=tide_pred,
        gt_TWH=gt_TWH,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HTY result visualization code")
    parser.add_argument(
        "--config_name",
        type=str,
        default=f"config_TWH.yaml",
        # default=f"config_TWH.yaml",
        help="config for an experiment",
    )
    args = parser.parse_args()

    cfg_base = OmegaConf.load(f"./conf/{args.config_name}")

    pred_hours = cfg_base.pred_hours

    cfg_base.pred_hours_decoded = convert_pred_hours(pred_hours)

    if cfg_base.is_regressor:
        roc = "rgrs"
    else:
        roc = "clsf"

    if "TWH" in cfg_base.exp_name:
        cfg_base.data_obs_suffix = cfg_base.TWH.data_obs_suffix
        cfg_base.cv_periods = cfg_base.TWH.cv_periods_TWH

    df_record = pd.DataFrame(
        columns=cfg_base.metrics[roc] + ["model"],
    )

    cfg_base.best_criteria = cfg_base.best_criteria[roc]

    save_dir = cfg_base.save_dir
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    for model_version in cfg_base.model_versions:
        for station in cfg_base.stations:
            cfg = cfg_base.copy()
            cfg.station = station
            # if "TWH" in cfg.exp_name:
            #     cfg.processed_obs_path = "finalize later"
            # else:
            cfg.processed_obs_path = (
                f"{cfg.processed_obs_path}/{station}_{cfg.data_obs_suffix}.pkl"
            )

            for pred_hour in pred_hours:
                cfg.pred_hour = pred_hour

                for feature in cfg.pred_features:
                    # if feature == "wp":
                    #     continue

                    cfg.pred_feature = feature
                    cfg.model_version = model_version

                    #
                    visualize_timeSeries_using_log(cfg, roc, df_record)
