import os
import optuna
import pandas as pd
import numpy as np
import joblib

from omegaconf import OmegaConf
from Step2_pre_train_ml import load_obs_data
from Step2_kfold_cross_validation import (
    evaluate_kfoldCV_ML,
    evaluate_kfoldCV_DL,
)
from utils_metrics import is_improved_score


def _main_for_optuna(trial: optuna.trial._trial.Trial, cfg: OmegaConf) -> float:
    """tuning pipeline specificatoin"""

    if cfg.on_debug:  # trial number는 0아니라 1부터 시작함.
        print("\n\n###### running on debug mode ! ###### \n\n")

    if cfg.is_singlerun:
        trial_number = trial
    else:
        trial_number = trial.number

    if not os.path.exists(f"{cfg.log_path}/{trial_number}"):
        os.makedirs(f"{cfg.log_path}/{trial_number}")

    # load preprocessed(step1) data
    print(f"[trial #{trial_number}] \nstep1 data loading start")

    X_obs, y_obs, cv, meta = load_obs_data(cfg)

    assert (
        X_obs is not None and y_obs is not None and cv is not None
    ), "data preparation has some errors !"

    unique_items = set([item.split("_")[0] for item in y_obs.columns])
    real_num_class = len(unique_items)
    
    assert cfg.num_class == real_num_class, (
        "num_class in config.yaml does not match with actual num_classes. \n"
        "fix config.yaml or recheck label data !"
    )

    suffix = f"_{cfg.site}"

    # result save 저장 위치 설정
    if cfg.is_singlerun:
        metrics_save_path = f"{cfg.log_path}/metrics{suffix}.yaml"
    else:  # multirun mode
        metrics_save_path = f"{cfg.log_path}/{trial_number}/metrics{suffix}.yaml"
        params_save_dir = f"{cfg.log_path}/{trial_number}/params{suffix}.yaml"
        cfg.params_save_dir = f"{cfg.log_path}/{trial_number}"

    # run 3fold training, evaluation code
    df_debug = pd.DataFrame()
    print("custom cv start")
    if cfg.model_name in cfg.dl_or_ml["ml"]:
        df_debug, scores_dict, obs_infer_allCV, best_model = evaluate_kfoldCV_ML(
            cfg, trial, X_obs, y_obs, meta, cv, df_debug
        )
    elif cfg.model_name in cfg.dl_or_ml["dl"]:
        df_debug, scores_dict, obs_infer_allCV = evaluate_kfoldCV_DL(
            cfg, trial, X_obs, y_obs, meta, cv, df_debug
        )
    else:
        assert False, (
            "model is unrecognized type."
            "'ml' or 'dl' should be specified in main config file"
        )

    print(f"=========== all port/inferH/cv log of {cfg.infer_feature} =========== ")
    print(f"{df_debug}")

    # save results (metrics and updated params)
    if not cfg.is_singlerun:
        OmegaConf.save(trial.params, params_save_dir)
    OmegaConf.save(OmegaConf.create(scores_dict), metrics_save_path)

    # trial 0이거나,
    # trial중 best보다 scores_dict[cfg.best_criteria] 가 더 높으면
    # 기존꺼 삭제하고 내꺼 저장하고
    if cfg.save_obs_infer:
        if trial_number == 0:
            obs_infer_allCV.to_csv(f"{cfg.log_path}/obs_infer_allCV_best{suffix}.csv")

        elif is_improved_score(
            direction=cfg.direction,
            before=trial.study.best_value,
            after=scores_dict[cfg.best_criteria],
        ):
            os.remove(f"{cfg.log_path}/obs_infer_allCV_best{suffix}.csv")
            obs_infer_allCV.to_csv(f"{cfg.log_path}/obs_infer_allCV_best{suffix}.csv")

    if cfg.save_model:
        if trial_number == 0:
            joblib.dump(best_model, f"{cfg.log_path}/model{suffix}.h5")
        elif is_improved_score(
            direction=cfg.direction,
            before=trial.study.best_value,
            after=scores_dict[cfg.best_criteria],
        ):
            joblib.dump(best_model, f"{cfg.log_path}/model{suffix}.h5")

    return scores_dict[cfg.best_criteria]
