import os
import argparse
import itertools
import joblib
import pandas as pd
import numpy as np
import torch

from pathlib import Path
from omegaconf import OmegaConf
from utils import DotDict, convert_infer_hours
from utils_preprocess import (
    Custom_kfold_CV,
    preprocess_pipeline_HTY_columnWise_and_save,
)
from utils_train import (
    get_estimator,
    get_evaluation_results,
)
from utils_metrics import (
    merge_all_cv_score,
    record_one_cv_score,
    calculate_metrics_regression,
)


def test_pipeline(cfg: OmegaConf) -> dict:
    """
    1. data loading
    2. tr, val, te 분리
    3. scaling
    4. feed-forward
    5. get scores
    3fold evaluation 방식으로, 3개 지정된 year를 돌아가면서 평가함
    Returns:
        List of calculated scores [ACC, PAG_macro, POD_macro, f1_macro, etc.]

    설계노트: TWH에서는 model을 arg로 줘서, None이면 training하고, is not None이면
    training안하고 바로 inference하게 함.
    여기서는 일단 test
    """

    print(f"step3 data loading start")
    if cfg.test_with_GT:
        preprocess_pipeline_HTY_columnWise_and_save(cfg)
    else:
        assert False, "Write your elegant code here!"

    # otions for dataloader
    options_dataloader = DotDict({})
    options_dataloader = cfg
    options_dataloader.batch_size = cfg.batch_size
    options_dataloader.is_regressor = cfg.is_regressor

    """kfold cv evaluation start"""
    scores_cv_list = []
    obs_infer_allCV = pd.DataFrame()

    if os.path.exists(cfg.processed_obs):
        X, y = joblib.load(cfg.processed_obs)
    else:
        preprocess_pipeline_HTY_columnWise_and_save(cfg)

    cv = Custom_kfold_CV(cfg)
    cv_idx = 0
    for _, _, test_idx in cv.split_using_Xy(X, y):
        cv_idx += 1

        transformer_stack = joblib.load(
            f"{cfg.saved_train_path}/transformer_obs_cv{cv_idx}.h5",
        )

        _, _, test_loader, transformer_stack = get_dataLoader_and_obs_scaler(
            options=options_dataloader,
            X=X,
            y=y,
            num_workers=cfg.num_workers,
            test_idx=test_idx,
            is_train_mode=False,
            transformer_before_or_None=transformer_stack,
        )

        cfg.default_params.update(cfg.fixed_params)
        hparams = get_model_hparams(cfg.default_params, cfg, INPUT_NUM_FEAT)
        model = get_estimator(cfg, hparams)

        with open(f"{cfg.saved_train_path}/best_model.pt", "rb") as f:
            checkpoint = torch.load(f, map_location=lambda storage, loc: storage)
            model.load_state_dict(checkpoint["model"])
        model = model.cuda()

        if isinstance(y_df, pd.DataFrame):
            y_te = y_df.iloc[test_idx]
        else:
            y_te = y_df[test_idx]

        print(f"\n--------start evaluation of cv {cv_idx}--------")

        if cfg.analyze_trainSet:
            # training이라도 제대로 됬는지 확인하기위해
            infer_test = model.predict(np.concatenate([X_tr, X_val], axis=0))
            y_te = np.concatenate([y_tr, y_val], axis=0)
            y_te_dummy = y_obs.iloc[np.concatenate([train_idx, valid_idx])]
            # !! 이거 train, valid 합치면서 instance의 시간순서는 꼬이게 됨.
            # 그래서 나중에 시간 순서 조심해야함
            if cfg.do_diff_input:
                base_te = np.concatenate([base_tr, base_val], axis=0)
        else:
            infer_test = model.predict(X_te)

        # test result sanity check
        if cfg.is_timeseries_forecast:
            assert (
                infer_test.ndim == 3 if cfg.num_outputs > 1 else 2
            ), "Invalid test result shape!"
        else:
            assert (
                infer_test.ndim == 2 if cfg.num_outputs > 1 else 1
            ), "Invalid test result shape!"

        if cfg.do_diff_input:
            infer_test_dummy = infer_test
            infer_test_cumsum = np.cumsum(infer_test_dummy, axis=1)
            infer_test = infer_test_cumsum + base_te

        # inverse transform scaler 먼저, dist_transform 나중에 하도록 구현하기
        for _ in range(len(transformer_stack)):
            # y 가 single feature이고, X안에 있는 특징이라는 가정.
            # FIXME y_obs라는 dataFrame을 가지고 있어서 망정이지,
            # 원래는 y_te를 inverse_scaling해서 써야함.
            # 그리고, 현재 y_te는 스케일링된 상태임. 다시 돌려놔야함
            infer_test = apply_inverse_transform_each_feature(
                transformer_stack.pop(-1), infer_test, y_obs.columns
            )
        obs = y_te_dummy.values

        if "predict" in cfg.exp_name and (
            "obsNMresidual" in cfg.exp_name and cfg.infer_feature in ["ap", "ws", "wh"]
        ):
            if cfg.analyze_trainSet:
                nm_data_future = meta["nm_data_future"].iloc[
                    np.concatenate([train_idx, valid_idx])
                ]
            else:
                nm_data_future = meta["nm_data_future"].iloc[test_idx]

            assert (
                meta["nm_data_future"].iloc[train_idx].isna().any(axis=1).sum() == 0
            ), "nan ......"
            infer_test = infer_test + nm_data_future.values
            obs = obs + nm_data_future.values

        metrics_test = calculate_metrics_regression(y_te, infer_test_label)
        df_debug, scores_cv_list, obs_infer_allCV = record_one_cv_score(
            cfg,
            f"{cfg.station_code}_{cfg.infer_hour}H_cv{cv_idx}",
            metrics_test,
            pd.DataFrame(),
            scores_cv_list,
            y_te,
            infer_test_label,
            obs_infer_allCV,
        )

    # k fold evaluation done. merge cross validation results.
    scores_dict = merge_all_cv_score(
        list(metrics_test.keys()),
        scores_cv_list,
        cfg,
    )

    # 조금 지저분하긴한데, 이렇게 쓰는게 함수 재활용 측면에서 좋음
    if cfg.is_step4:
        return df_debug, scores_dict, obs_infer_allCV, model, X_obs
    else:
        return df_debug, scores_dict, obs_infer_allCV, model


if __name__ == "__main__":
    """KHOA fog prediction, classification test code
    outputs/log에 모델이랑 파라미터 잘 저장되어 있다는 가정하에 작성한 코드
    특히, best parameter를 가지고 있어서, 일일히 best model찾지 않아도 되는 코드!
    가정: 모든 테스트는 cfg파일을 가지고, 이전 학습한 파라미터를 cfg로 따로 가진다
    """
    parser = argparse.ArgumentParser(description="Test code")
    parser.add_argument(
        "--config_name",
        type=str,
        default=f"config.yaml",
        help="config for an experiment",
    )
    args = parser.parse_args()

    cfg_base = OmegaConf.load(f"./conf/{args.config_name}")

    if "obsNMresidual" in cfg_base.exp_name:
        assert "predict" in cfg_base.exp_name, "obsNMresidual is only for predict task!"
        cfg_base.weight_style = "noWeight"

    # 2024년도에는 딥러닝도 포함해서 돌릴것임
    if "DL" in cfg_base.exp_name:
        cfg_base.is_deeplearning = True
        if "predict" not in cfg_base.exp_name:
            cfg_base.exp_name = "predict_" + cfg_base.exp_name

    if "reproduce" in cfg_base.exp_name:
        assert not cfg_base.each_input_feature, "일단은 모든 4가지 input feature 쓰기로 함"
        assert cfg_base.head_mechanism == "once", (
            "reproduce 과정은 N가지 특징으로 1가지 특징 예측하는건데, "
            + "iter / chain 방식으로는 불가능함 ! 즉 each model로 Nto1만 상식적인 구현"
        )
        cfg_base.infer_hours = [0]
        cfg_base.infer_features = ["residual"]
        cfg_base.is_timeseries_forecast = False
        cfg_base.do_diff_input = False
        cfg_base.y_keyword = "residual"
        cfg_base.data_obs_suffix += "_reproduce"

    else:  # prediction
        cfg_base.infer_hours = ["range(1_24_1)"]
        cfg_base.infer_features = ["ap", "wh", "ws", "residual"]
        cfg_base.is_timeseries_forecast = True
        if "obsNMresidual" in cfg_base.exp_name:
            cfg_base.do_diff_input = False
        else:
            cfg_base.do_diff_input = True
        cfg_base.y_keyword = "buoyKMA"
        cfg_base.data_obs_suffix += "_predict"

    # os.system(f'export CUDA_VISIBLE_DEVICES="{cfg_base_base.gpu_index}"')
    os.environ["CUDA_VISIBLE_DEVICES"] = f"{cfg_base.gpu_index}"

    """ model configure pre-loading
        불러올 cfg_base들 미리 불러와서 iterable 개체에 넣어두면, 
        나중에 남이 cfg_base수정해도 내꺼는 유지됨!
    """
    model_cfg_bases_to_run = []
    for model_name in cfg_base.models:
        _cfg_base_model = OmegaConf.load(f"./conf/model/{model_name}.yaml")
        model_cfg_bases_to_run.append(_cfg_base_model)

    roc = "rgrs" if cfg_base.is_regressor else "clsf"
    cfg_base.roc = roc
    cfg_base.best_criteria = cfg_base.best_criteria[roc]

    var_names = [item[:-1] for item in cfg_base.for_loop_items]

    for station in cfg_base.stations:
        # 항별로 예외가 있어서 itertool에서 빼냄

        # main code for iterative run
        # 모든 모델 조합에 대해서 test돌리는 코드지, 하이퍼파라미터 옵션들 중 가장 좋았던거 찾는 코드가 아님!!!
        iteration_items = [cfg_base[item] for item in cfg_base.for_loop_items]
        for item in itertools.product(*iteration_items):
            # iteration variable setting
            i_var = DotDict(dict(zip(var_names, item)))

            # FIXME: model index 찾아서 업데이트하기에는 test는 이미 모델 정해져있는걸 ?
            model_idx = cfg_base.models.index(i_var.model)
            cfg_model = model_cfgs_to_run[model_idx]
            
            cfg = OmegaConf.merge(cfg, cfg_model)
            cfg.station_code = i_var.station
            cfg.infer_hour = i_var.infer_hour
            cfg.model_name = i_var.model
            cfg.data_obs_suffix += f"_y[{cfg.infer_hours[infer_hour_idx]}]"
            cfg.processed_obs_Xy_path = (
                f"data/processed/{station}_{cfg.data_obs_suffix}"
                + f"_removeit.pkl"  # FIXME:!!!!!!!
            )

            # get model object
            path = (
                f"./outputs/log_{cfg.exp_name}/{cfg.station_code}/{cfg.infer_hour}/"
                + f"{cfg.model_name}_{cfg.roc}/multirun"
            )
            used_params_yaml = list((Path(path)).glob("**/used_params.yaml"))
            assert len(used_params_yaml) == 1, "number of used parameters should be 1"
            cfg_used_params = OmegaConf.load(used_params_yaml[0])

            best_params_yaml = list((Path(path)).glob("**/best_params.yaml"))
            assert len(used_params_yaml) == 1, "number of best parameters should be 1"
            cfg_used_params.default_params = OmegaConf.load(best_params_yaml[0])
            cfg_used_params.tunig_params = cfg_used_params.default_params

            cfg_used_params.saved_train_path = best_params_yaml[0].parent

            # 현재 파라미터로 과거 best파라미터 덮어씌울거 선택해서 덮어씌우기
            cfg_used_params.gpu_index = cfg.gpu_index
            cfg_used_params.exp_name = cfg.exp_name

            cfg.update(cfg_used_params)

            print(f"\n\n{'=' * 20} Step3: Test {'=' * 20}")
            print(f"exp_name : {cfg.exp_name}")
            for k, v in i_var.items():
                print(f"{k} : {v}")
            print(f"{'=' * 54}")

            scores_dict = test_pipeline(cfg)

            # TODO do something with the scores_dict
            print(scores_dict)
