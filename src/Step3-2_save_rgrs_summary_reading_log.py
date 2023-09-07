from typing import Union

import os
import joblib
import pandas as pd
import numpy as np
import argparse

from pathlib import Path
from omegaconf import DictConfig, OmegaConf

from utils import convert_pred_hours

from Step1_preprocessing_sdh import get_typhoon_indices, get_meteoTsunami_indices
from Step3_2_visualize_HTY import (
    plot_and_save_timeseries,
    plot_and_save_scatterPlot,
    plot_score_per_prediciton_time,
)


def visualize_timeSeries_using_log(cfg: Union[DictConfig, OmegaConf]) -> None:
    pred_hours = cfg.pred_hours

    pred_hours_decoded = convert_pred_hours(pred_hours)
    cfg.pred_hours_decoded = pred_hours_decoded

    models = cfg.models
    ports = cfg.stations

    if cfg.is_regressor:
        roc = "rgrs"
    else:
        roc = "clsf"
    metrics = cfg.metrics[roc]

    df = pd.DataFrame(
        columns=metrics + ["model"],
    )

    cfg.best_criteria = cfg.best_criteria[roc]

    save_dir = cfg.save_dir
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    for model_version in cfg.model_versions:
        for port in ports:
            source = f"{cfg.processed_obs_path}/{port}_{cfg.data_obs_suffix}.pkl"

            for feature in cfg.features:
                if feature == "wp":
                    continue

                cfg.station = port
                cfg.feature = feature
                cfg.model_version = model_version

                X_input = joblib.load(source)["x"]
                is_typhoon = X_input.is_typhoon
                wh_weight = X_input.weight_by_wh

                X_input = X_input.set_axis(
                    [f"{c1}_{c2}" for c1, c2 in X_input.columns], axis=1
                )
                if cfg.each_input_feature:
                    # target과 동일한 feature만 입력으로 사용
                    X_input = X_input.filter(like=feature)
                assert len(X_input.columns) > 0, "no features remained !"

                # for pred_hour in pred_hours:
                #     cfg.pred_hour = pred_hour
                pred_hour = pred_hours[0]
                best_value = np.inf
                best_model_name = None
                best_metrics = None
                for model in models:
                    target = (
                        f"./outputs/log_{cfg.exp_name}/{port}/{pred_hour}/"
                        + f"{feature}/{model_version}/{model}_{roc}"
                    )
                    all_metric_yamls = list((Path(target)).glob("**/metrics.yaml"))

                    # TODO best model, best param 존재하면 그거 읽고 넘기기.

                    value_all_trials = []
                    for metric_file in all_metric_yamls:
                        value = OmegaConf.load(metric_file)[cfg.best_criteria]
                        value_all_trials.append(value)

                    assert len(value_all_trials) > 0, "no output metrics found!"

                    if np.min(value_all_trials) < best_value:
                        best_model_name = model
                        best_trial = np.argmin(value_all_trials)
                        best_metric_yaml = all_metric_yamls[best_trial]
                        best_value = np.min(value_all_trials)
                        best_metrics = OmegaConf.load(best_metric_yaml)

                # assert best_value > 0, "f1 score is strange T_T"
                if best_model_name is None:
                    print("best model name is strange !!!")
                    continue

                if best_metrics is None:
                    print("best model metrics is strange !!!")
                    continue

                best_csv_str = (
                    f"{str(best_metric_yaml.parent.parent)}/obs_pred_allCV_best.csv"
                )

                if cfg.analyze_trainSet:
                    best_csv = pd.read_csv(best_csv_str)
                    
                else:
                    best_csv = pd.read_csv(best_csv_str)


                best_csv = best_csv.set_index("datetime")

                # filter metrics with metrics specified on configure file
                selected_metrics = [best_metrics[item] for item in metrics]

                df.loc[str(pred_hour), :] = selected_metrics + [best_model_name]

                # show one port-result
                print(f"\n----{model_version} {port}-{feature} ----")
                print(df)

                best_csv.index = pd.to_datetime(best_csv.index)

                typhoon_indices = is_typhoon[is_typhoon > 0].index
                meteo_indices = get_meteoTsunami_indices()
                intersection_typhoon = best_csv.index.intersection(typhoon_indices)
                intersection_noTyphoon = best_csv.drop(intersection_typhoon).index
                intersection_meteo = best_csv.index.intersection(meteo_indices)

                # 현재시간이 파고 5이상인 것들...
                wh_high = wh_weight.index[wh_weight > 0]

                intersection_wh_high = best_csv.index.intersection(wh_high)
                intersection_typhoon_highWH = intersection_typhoon.intersection(wh_high)
                intersection_noTyphoon_highWH = best_csv.drop(
                    intersection_typhoon_highWH
                ).index
                intersection_meteo_highWH = intersection_meteo.intersection(wh_high)

                # best_csv_typhoon_to_plot = best_csv.loc[intersection_typhoon_highWH, :]
                # 일단 태풍시기가 이상하니깐, 높은 파고 시기만 그리자
                best_csv_highWH_to_plot = best_csv.loc[intersection_wh_high, :]
                # 추가로 높은 파고 기간 필터링 할건지
                # idx = best_csv_meteo_to_plot.

                best_csv_meteo_to_plot = best_csv.loc[intersection_meteo, :]

                plot_and_save_timeseries(
                    cfg, best_csv_highWH_to_plot, X_input, save_suffix="_typhoon"
                )
                # plot_and_save_timeseries(
                #     cfg, best_csv_typhoon_to_plot, X_input, save_suffix="_typhoon"
                # )

                plot_and_save_timeseries(
                    cfg, best_csv_meteo_to_plot, X_input, save_suffix="_meteo"
                )
                # for typhoon in typhoon_times.keys():
                #     bool1 = pd.to_datetime(typhoon_times[typhoon][0]) <= pd.to_datetime(
                #         best_csv.index
                #     )
                #     bool2 = pd.to_datetime(best_csv.index) <= pd.to_datetime(
                #         typhoon_times[typhoon][1]
                #     )
                #     select = bool1 & bool2
                #     if sum(select) > 0:
                #         plot_and_save_timeseries(port, best_csv[select], cfg, X_input)

                # obs, pred scatter plot
                plot_and_save_scatterPlot(
                    port,
                    feature,
                    model_version,
                    best_csv.loc[intersection_typhoon, :],
                    best_csv.loc[intersection_noTyphoon, :],
                    cfg,
                )

                # 예측시간 별 성능지표 시계열
                plot_score_per_prediciton_time(
                    cfg, port, feature, model_version, best_csv
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HTY result visualization code")
    parser.add_argument(
        "--config_name",
        type=str,
        default=f"config.yaml",
        # default=f"config_iter.yaml",
        help="config for an experiment",
    )
    args = parser.parse_args()

    cfg = OmegaConf.load(f"./conf/{args.config_name}")

    visualize_timeSeries_using_log(cfg)
