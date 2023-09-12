import os
import argparse
import optuna
import pandas as pd
import numpy as np
import shutil
import itertools
import joblib

from datetime import datetime
from omegaconf import OmegaConf
from Step2_pre_train_ml import load_obs_data, load_img_data
from Step2_kfold_cross_validation import (
    evaluate_kfoldCV_ML,
    evaluate_kfoldCV_DL,
)
from utils import logging_callback, DotDict
from utils_metrics import is_improved_score
from Step3_save_summary_reading_log import record_results_using_log

# torch.autograd.detect_anomaly(True)


def _main_for_optuna(trial: optuna.trial._trial.Trial, cfg: OmegaConf) -> float:
    """tuning pipeline specificatoin"""

    if cfg.on_debug:  # trial number는 0아니라 1부터 시작함.
        print("\n\n###### running on debug mode ! ###### \n\n")

    if cfg.is_singlerun:
        trial_number = trial
    else:
        trial_number = trial.number

    os.makedirs(f"{cfg.log_path}/{trial_number}")

    # configure setting revision
    if cfg.labeling_by_cctv_or_vis not in ["cctv", "vis"]:
        if cfg.modality_to_use == "obs":
            cfg.labeling_by_cctv_or_vis = "vis"
        elif cfg.modality_to_use == "img":
            cfg.labeling_by_cctv_or_vis = "cctv"
        elif cfg.modality_to_use == "both":
            assert (
                0
            ), "In config.yaml, choose 'cctv' or 'vis' for proper labeling source !"
        else:
            assert 0, "In config.yaml, choose proper modality_to_use !"

    # load preprocessed(step1) data
    print(f"[trial #{trial_number}] \nstep1 data loading start")
    if cfg.modality_to_use in ["obs", "both"]:
        X_obs, y_obs, cv, meta = load_obs_data(cfg)
    else:
        X_obs, y_obs = None, None

    if cfg.modality_to_use in ["img", "both"]:
        X_img, y_img, cv = load_img_data(cfg)
    else:
        X_img, y_img = None, None

    assert (
        ((X_obs is not None) or (X_img is not None))
        and ((y_obs is not None) or (y_img is not None))
        and cv is not None
    ), "data preparation has some errors !"

    if cfg.labeling_by_cctv_or_vis == "cctv":
        assert cfg.num_class == len(np.unique(y_img.values)), (
            "num_class in config.yaml does not match with actual num_classes. \n"
            "fix config.yaml or recheck label data !"
        )
    else:
        if y_obs.ndim == 1:
            real_num_class = len(y_obs.unique())
        else:
            real_num_class = len(set([item.split("_")[-1] for item in y_obs.columns]))
        assert cfg.num_class == real_num_class, (
            "num_class in config.yaml does not match with actual num_classes. \n"
            "fix config.yaml or recheck label data !"
        )

    # # y가 range라면, multi-output으로 cfg수정
    # if cfg.is_regressor:
    #     cfg.num_outputs = len(y_obs.columns)

    # scaler 저장 위치 설정 (hydra안쓰면서 cfg 없는 항목 추가 가능해짐)
    if cfg.scaler_save_path is None:
        cfg.scaler_save_path = f"{cfg.log_path}"

    # result save 저장 위치 설정
    if cfg.is_singlerun:
        metrics_save_path = f"{cfg.log_path}/metrics.yaml"
    else:  # multirun mode
        metrics_save_path = f"{cfg.log_path}/{trial_number}/metrics.yaml"
        params_save_dir = f"{cfg.log_path}/{trial_number}/params.yaml"
        cfg.params_save_dir = f"{cfg.log_path}/{trial_number}"

    # run 3fold training, evaluation code
    df_debug = pd.DataFrame()
    # 얘는 모든걸 기록하는 놈이라 최상단에서 생성함.
    # 값복사 형식으로 행동하므로, 일단 함수에서 일일이 반환하도록 함
    # https://stackoverflow.com/questions/38895768/python-pandas-dataframe-is-it-pass-by-value-or-pass-by-reference/38925257#38925257
    # 주의 : python list같은경우는 call-by-reference라 다른 함수가 내 변수 바꿔놓음 !
    print("custom cv start")
    if cfg.model_name in cfg.dl_or_ml["ml"]:
        df_debug, scores_dict, obs_pred_allCV, best_model = evaluate_kfoldCV_ML(
            cfg, trial, X_obs, y_obs, X_img, y_img, meta, cv, df_debug
        )
    elif cfg.model_name in cfg.dl_or_ml["dl"]:
        df_debug, scores_dict, obs_pred_allCV = evaluate_kfoldCV_DL(
            cfg, trial, X_obs, y_obs, X_img, y_img, meta, cv, df_debug
        )
    else:
        assert False, (
            "model is unrecognized type."
            "'ml' or 'dl' should be specified in main config file"
        )

    print("\n=========== all port/predH/cv log=========== ")
    print(df_debug)

    # save results (metrics and updated params)
    if not cfg.is_singlerun:
        OmegaConf.save(trial.params, params_save_dir)
    OmegaConf.save(OmegaConf.create(scores_dict), metrics_save_path)

    # trial 0이거나,
    # trial중 best보다 scores_dict[cfg.best_criteria] 가 더 높으면
    #   기존꺼 삭제하고 내꺼 저장하고
    if cfg.save_obs_pred:
        if trial_number == 0:
            obs_pred_allCV.to_csv(f"{cfg.log_path}/obs_pred_allCV_best.csv")

        elif is_improved_score(
            direction=cfg.direction,
            before=trial.study.best_value,
            after=scores_dict[cfg.best_criteria],
        ):
            os.remove(f"{cfg.log_path}/obs_pred_allCV_best.csv")
            obs_pred_allCV.to_csv(f"{cfg.log_path}/obs_pred_allCV_best.csv")

    if cfg.save_model:
        if trial_number == 0:
            joblib.dump(best_model, f"{cfg.log_path}/model.h5")
        elif is_improved_score(
            direction=cfg.direction,
            before=trial.study.best_value,
            after=scores_dict[cfg.best_criteria],
        ):
            joblib.dump(best_model, f"{cfg.log_path}/model.h5")

    return scores_dict[cfg.best_criteria]


def main():
    """KHOA fog prediction, classification training code
    Designed using only Optuna for tuning.

    1. read / select config to read
        The config file contains all parameters needed for an experiments.
        Additionally read another config for each model.
    2. using values in the config,
    """
    parser = argparse.ArgumentParser(description="HTY tuning code")
    parser.add_argument(
        "--config_name",
        type=str,
        default=f"config.yaml",
        help="config for an experiment",
    )
    args = parser.parse_args()

    cfg_base = OmegaConf.load(f"./conf/{args.config_name}")

    # os.system(f'export CUDA_VISIBLE_DEVICES="{cfg_base.gpu_index}"')
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{cfg_base.gpu_index}"

    """ model configure pre-loading
        불러올 cfg들 미리 불러와서 iterable 개체에 넣어두면, 
        나중에 남이 cfg수정해도 내꺼는 유지됨!
    """
    model_cfgs_to_run = []
    for model_name in cfg_base.models:
        _cfg_model = OmegaConf.load(f"./conf/model/{model_name}.yaml")
        model_cfgs_to_run.append(_cfg_model)

    # regressor or classifier flag
    if cfg_base.is_regressor:
        roc = "rgrs"
    else:
        roc = "clsf"
    cfg_base.roc = roc
    cfg_base.best_criteria = cfg_base.best_criteria[roc]

    if cfg_base.best_criteria in cfg_base.metrics[roc]:
        cfg_base.direction = "minimize"
    else:
        cfg_base.direction = "maximize"

    if cfg_base.on_debug:
        cfg_base.n_trials = cfg_base.debug_N_trial

    # total wave height 예측하는 모델이면 바뀌는 / 간단해지는 부분들 !
    if "TWH" in cfg_base.exp_name:
        cfg_base.data_obs_suffix = cfg_base.TWH.data_obs_suffix
        cfg_base.cv_periods = cfg_base.cv_periods_TWH
        # predict only waveheight !
        cfg_base.features = ["wh"]

    # output은 diff일지라도 input은 아닐수도 있잖아 .. ?
    # if "diff" in cfg_base.exp_name:
    #     cfg_base.do_diff_input = True
    # else:
    #     cfg_base.do_diff_input = False

    var_names = [item[:-1] for item in cfg_base.for_loop_items]

    iteration_items = [cfg_base[item] for item in cfg_base.for_loop_items]
    for item in itertools.product(*iteration_items):
        # iteration variable setting
        i_var = DotDict(dict(zip(var_names, item)))

        print(f"\n\n{'=' * 20} now experimenting {'=' * 20}")
        print(f"exp_name : {cfg_base.exp_name}")
        for k, v in i_var.items():
            print(f"{k} : {v}")
        print(f"{'=' * 60}")

        # TODO 밑에 변수들 순서가 좀 의식의 흐름인데, 깔끔하게 정리할 수 있을듯...
        # FIXME 불필요한 config를 함수 호출 깊이 가져갈 필요가 없음.
        # FIXME 필요한 부분에만 쓰고, 사라지도록 할려면 pop을 써아햠.

        log_prefix = (
            f"./outputs/log_{cfg_base.exp_name}/{i_var.station}/{i_var.pred_hour}"
        )

        run_mode = "singlerun" if cfg_base.is_singlerun else "multirun"
        if cfg_base.on_debug:
            run_mode += "_debug"

        # 학습의 시간 흐름을 보기 위해서 for loop 안에서 시간 측정 !
        criteria_time = datetime.today()
        str_YMD = criteria_time.strftime("%Y-%m-%d")
        str_HMS = criteria_time.strftime("%H-%M-%S")

        log_path = (
            f"{log_prefix}/{i_var.feature}/{i_var.model_version}/{i_var.model}_{roc}/{run_mode}/"
            + f"{str_YMD}/{str_HMS}"
        )

        study_name = (
            f"./outputs/log_{cfg_base.exp_name}/"
            f"study_{cfg_base.exp_name}_{run_mode}.db"
        )

        if cfg_base.is_singlerun:
            os.makedirs(log_path)
        else:
            if not os.path.exists(
                f"{log_prefix}/{i_var.feature}/{i_var.model_version}/{i_var.model}_{roc}/{run_mode}"
            ):
                # 시간 빼고 폴더 존재 확인함.
                os.makedirs(log_path)
            else:
                if not cfg_base.on_debug:
                    print(
                        f"\n{log_prefix}/{i_var.feature}/{i_var.model_version}/{i_var.model}_{roc}"
                        + "multirun already done !"
                    )
                    continue
                else:
                    # 디버깅중이면 코드 자주 반복해서 돌릴거니깐...
                    os.makedirs(log_path)

                    # remove existing db for collision error.
                    # reloading 방식이 되면 trial 2부터 시작되서 동작 이상해짐.
                    if os.path.exists(study_name):
                        os.remove(study_name)
                    # shutil.rmtree(f"{log_prefix}/{model}/{run_mode}")

        model_idx = cfg_base.models.index(i_var.model)
        cfg_model = model_cfgs_to_run[model_idx]
        cfg = OmegaConf.merge(cfg_base, cfg_model)
        cfg.log_path = log_path
        cfg.station = i_var.station
        cfg.pred_feature = i_var.pred_feature
        cfg.model_version = i_var.model_version
        cfg.model_name = i_var.model
        cfg.pred_hour = i_var.pred_hour
        cfg.processed_obs_path = (
            f"data/processed/{i_var.station}_{cfg.data_obs_suffix}.pkl"
        )
        # processed_img = f"data/processed/${station}_${cfg.data_img_suffix}.pkl"
        
        if "TWH" in cfg.exp_name:
            assert not cfg.each_input_feature, "일단은 모든 4가지 input feature 쓰기로 함"
            assert cfg.head_mechanism == "once", (
                "TWH은 4가지 특징으로 1가지 특징 예측하는건데, iter / chain 방식으로는 불가능함 !"
                + "즉 each model로 4to1하던지, each feature로 wh2wh하던지"
            )
        
        study = optuna.create_study(
            study_name=(
                f"{i_var.station}_{i_var.pred_hour}_{i_var.feature}_"
                + f"{i_var.model_version}_{i_var.model}_{roc}_{run_mode}"
            ),
            direction=cfg.direction,
            storage=f"sqlite:///{study_name}",
            load_if_exists=True,
        )
        # loaded_study = optuna.load_study(
        #     study_name=f"{station}_{pred_hour}_{iter_var.model}_{run_mode}",
        #     storage=f"sqlite:///{study_name}",
        # )
        # for i in range(len(loaded_study.trials)):
        #     print(loaded_study.trials[i].datetime_start)

        # save current running config.
        OmegaConf.save(cfg, f"{cfg.log_path}/config_params.yaml")

        if cfg.is_singlerun:
            _main_for_optuna(0, cfg)
        else:
            # suppress message printed after each trial finished.
            optuna.logging.set_verbosity(optuna.logging.WARN)

            study.optimize(
                lambda trial: _main_for_optuna(trial, cfg),
                n_trials=cfg.n_trials,
                n_jobs=1,
                gc_after_trial=True,
                timeout=cfg.timeout,
                callbacks=[logging_callback],
            )
            # optuna 는 objective function을 넘겨줘야하는데,
            # 사용자가 추가로 arg넘겨주려면 (나는 cfg 넘겨주고픔)
            # 공식문서에 따르면, 이상한 짓을 해야함.
            # 클래스로 만들던, lambda를 쓰던 해야함. 난 람다함수 씀.

            # save best params and best metrics
            OmegaConf.save(study.best_params, f"{cfg.log_path}/best_params.yaml")
            shutil.copy(
                f"{cfg.log_path}/{study.best_trial.number}/metrics.yaml",
                f"{cfg.log_path}/best_metrics.yaml",
            )
            if cfg.model_name in cfg.dl_or_ml["dl"] and os.path.exists(
                f"{cfg.log_path}/{study.best_trial.number}/best_model.pt"
            ):
                shutil.copy(
                    f"{cfg.log_path}/{study.best_trial.number}/best_model.pt",
                    f"{cfg.log_path}/best_model.pt",
                )

            # pruning 옵션?
            # pruning은 early stop과 거의 유사한듯 함.
            # 더 나은 파라미터 도와주는게 아니라, 엉터리 trial을 빨리 종료하는게 다인듯?
            # 그래서, cv1 돌고나서 early stop 다르게 한번 더 체크하는 코드 추가함.

    # Step3: after tuning, summarize performances
    # HTY는 이코드 아마 안돌아갈거임. 예측시간 대신 feature 이름이 들어가서 ..
    # record_results_using_log(cfg)


if __name__ == "__main__":
    main()
