from typing import Union

import os
import joblib
import pandas as pd
import numpy as np
import argparse

from pathlib import Path
from omegaconf import DictConfig, OmegaConf

from utils import convert_pred_hours

from Step2_pre_train_ml import load_obs_data, load_img_data
from Step2_kfold_cross_validation import (
    evaluate_kfoldCV_ML,
)
from Step3_2_visualize_HTY import (
    plot_and_save_timeseries,
    plot_and_save_scatterPlot,
    plot_score_per_prediciton_time,
    get_typhoon_indices,
    get_tsunami_indices,
)


def refit(
    cfg: OmegaConf,
    best_metric_yaml: object,
    X_obs: pd.DataFrame,
    y_obs: pd.DataFrame,
    X_img: pd.DataFrame,
    y_img: pd.DataFrame,
    meta,
    cv,
):
    """FIXME 재학습을 위한 코드. split이 랜덤하므로, 이걸로 성능이 살짝 달라질 수 있음.
    이 외에 성능이 달라질 요인이 있나 ... ?
    """
    cfg_model = OmegaConf.load(f"./conf/model/{cfg.model_name}.yaml")
    cfg = OmegaConf.merge(cfg, cfg_model)

    df_debug = pd.DataFrame()

    best_params_str = f"{str(best_metric_yaml.parent.parent)}/best_params.yaml"
    best_params = OmegaConf.load(best_params_str)

    cfg.is_singlerun = True
    cfg.default_params = best_params

    df_debug, scores_dict, obs_pred_allCV, model = evaluate_kfoldCV_ML(
        cfg, 0, X_obs, y_obs, X_img, y_img, meta, cv, df_debug
    )

    return scores_dict, obs_pred_allCV, model


def visualize_timeSeries_using_log(cfg: Union[DictConfig, OmegaConf]) -> None:
    pred_hours = cfg.pred_hours

    pred_hours_decoded = convert_pred_hours(pred_hours)
    cfg.pred_hours_decoded = pred_hours_decoded

    models = cfg.models
    stations = cfg.stations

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

    # TODO: 학습과정에서 저장된 cfg를 cfg2 혹은 다른 이름으로 불러와서 쓰면 편할듯?

    for model_version in cfg.model_versions:
        for station in stations:
            source = f"{cfg.processed_obs_path}/{station}_{cfg.data_obs_suffix}.pkl"
            cfg.processed_obs_path = source

            for feature in cfg.features:
                X_input = joblib.load(source)["x"]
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
                cfg.station = station

                best_value = np.inf
                best_model_name = None
                best_metrics = None
                for model in models:
                    target = (
                        f"./outputs/log_{cfg.exp_name}/{station}/{pred_hour}/"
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
                best_csv = pd.read_csv(best_csv_str)
                best_csv = best_csv.set_index("datetime")

                # for refitting
                os.environ["CUDA_VISIBLE_DEVICES"] = f"{cfg.gpu_index}"
                cfg.processed_obs_path = (
                    f"data/processed/{station}_{cfg.data_obs_suffix}.pkl"
                )
                cfg.station = station
                cfg.feature = feature
                cfg.model_version = model_version
                cfg.model_name = model
                cfg.pred_hour = pred_hour
                cfg.scaler_save_path = f"{str(best_metric_yaml.parent.parent)}"

                if cfg.modality_to_use in ["obs", "both"]:
                    X_obs, y_obs, cv, meta = load_obs_data(cfg)
                else:
                    X_obs, y_obs = None, None

                if cfg.modality_to_use in ["img", "both"]:
                    X_img, y_img, cv = load_img_data(cfg)
                else:
                    X_img, y_img = None, None

                # iter, chain 방식은 each_feature로 해야함 !!!
                scores_dict_refit, obs_pred_allCV_refit, model_refit = refit(
                    cfg,
                    best_metric_yaml,
                    X_obs,
                    y_obs,
                    X_img,
                    y_img,
                    meta,
                    cv,
                )
                print(f"refit result: {scores_dict_refit}")

                # filter metrics with metrics specified on configure file
                selected_metrics = [best_metrics[item] for item in metrics]

                df.loc[str(pred_hour), :] = selected_metrics + [best_model_name]

                # show one port-result
                print(f"\n----{model_version} {station}-{feature} ----")
                print(df)

                # train set testing work ...
                cv_idx = 1
                scaler = joblib.load(f"{cfg.scaler_save_path}/scaler_X_cv{cv_idx}.h5")
                X_obs_one_feature = X_obs.filter(like=feature)
                X_obs2 = X_obs_one_feature

                for i in range(X_obs2.shape[1]):
                    X_obs2.iloc[:, i] = scaler.transform(
                        X_obs2.iloc[:, i].values.reshape(-1, 1)
                    )

                pred_train = model_refit.predict(X_obs2.values)
                pred_train_scaled = pred_train
                for i in range(pred_train.shape[1]):
                    pred_train_scaled[:, i] = scaler.inverse_transform(
                        pred_train[:, i].reshape(-1, 1)
                    ).squeeze()

                train_gt_csv = pd.DataFrame(index=X_obs2.index)
                for i in range(y_obs.shape[1]):
                    train_gt_csv[f"pred_{i :02d}_{feature}"] = pred_train_scaled[:, i]
                    train_gt_csv[f"obs_{i :02d}_{feature}"] = y_obs.iloc[:, i]

                # train set 기상해일 결과 그리기
                tsunami_indices = get_tsunami_indices()
                intersection_tsunami = best_csv.index.intersection(tsunami_indices)
                if len(intersection_tsunami) > 0:
                    plot_and_save_timeseries(
                        station,
                        model_version,
                        feature,
                        train_gt_csv.loc[intersection_tsunami, :],
                        cfg,
                        X_input,
                        save_suffix="_meteoTRAIN"
                    )

                # train set typhoon 결과 그리기
                typhoon_indices = get_typhoon_indices(cfg.typhoon_csv_path, cfg.station)
                intersection_typhoon = best_csv.index.intersection(typhoon_indices)
                if len(intersection_typhoon) > 0:
                    plot_and_save_timeseries(
                        station,
                        model_version,
                        feature,
                        train_gt_csv.loc[intersection_typhoon, :],
                        cfg,
                        X_input,
                        save_suffix="_typhoonTRAIN"
                    )

                best_csv.index = pd.to_datetime(best_csv.index)
                typhoon_indices = get_typhoon_indices(cfg.typhoon_csv_path, cfg.station)
                intersection = best_csv.index.intersection(typhoon_indices)

                # test set 결과 그리기
                plot_and_save_timeseries(
                    station,
                    model_version,
                    feature,
                    best_csv.loc[intersection, :],
                    cfg,
                    X_input,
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
                    station,
                    feature,
                    model_version,
                    best_csv,
                    # best_csv.loc[:, columns[2 * idx : 2 * (idx + 1)]],
                    cfg,
                )

                # 예측시간 별 성능지표 시계열
                plot_score_per_prediciton_time(
                    cfg, station, feature, model_version, best_csv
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
