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
from Step2_pre_train_ml import load_obs_data, load_img_data
from Step2_kfold_cross_validation import (
    evaluate_kfoldCV_ML,
)
from Step3_2_visualize_HTY import (
    plot_and_save_timeseries,
    plot_and_save_scatterPlot,
    plot_score_per_prediciton_time,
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


def get_train_result(cfg:OmegaConf):
    if cfg.modality_to_use in ["obs", "both"]:
        X_obs, y_obs, cv, meta = load_obs_data(cfg)
    else:
        X_obs, y_obs = None, None

    if cfg.modality_to_use in ["img", "both"]:
        X_img, y_img, cv = load_img_data(cfg)
    else:
        X_img, y_img = None, None

    # iter, chain 방식은 each_feature로 해야함 !!!
    if cfg.refit:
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
    else:
        ...
        # FIXME: load saved model and get result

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

    return train_gt_csv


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
