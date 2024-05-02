import os
import argparse
import itertools
import joblib
import pandas as pd

from utils import DotDict
from pathlib import Path
from omegaconf import OmegaConf
from utils_infer import pipeline_test_kfoldCV
from utils_preprocess import preprocess_obs_data
from utils_metrics import (
    merge_scores_allCV,
    record_obs_infer_allCV,
    calculate_metrics_regression,
)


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
        default=f"config_test.yaml",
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
        assert (
            not cfg_base.each_input_feature
        ), "일단은 모든 4가지 input feature 쓰기로 함"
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
    model_cfgs_to_run = []
    for model_name in cfg_base.models:
        _cfg_model = OmegaConf.load(f"./conf/model/{model_name}.yaml")
        model_cfgs_to_run.append(_cfg_model)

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

            # training에 돌렸던 모든 모델 후보들 중에서 고름
            # TODO 나중에 여러 모델을 돌리는 거였으면 그 중에서 하나 고르는 로직을
            # 구현해야함. 지금은 하나만 돌리는 걸로 가정
            model_idx = cfg_base.models.index(i_var.model)
            cfg_model = model_cfgs_to_run[model_idx]

            cfg = OmegaConf.merge(cfg_base, cfg_model)
            cfg.station = station
            cfg.infer_feature = i_var.infer_feature
            cfg.model_name = i_var.model
            cfg.infer_hour = i_var.infer_hour
            cfg.processed_obs_Xy_path = (
                cfg.processed_obs_Xy_path + f"/{station}_{cfg.data_obs_suffix}.pkl"
            )

            if "reproduce" in cfg.exp_name or cfg.infer_feature == "residual":
                # predict인데 residual인 경우는 따로 항별로 하나씩만 모델링 가능 ~
                sites = ["allSite"]
            else:
                csvs = os.listdir(f"{cfg.data_path}/{cfg.station}/해양기상부이")
                sites = [item.split("_")[-1][:-4] for item in csvs]

            # =================
            cfg.sites = sites
            for site in sites:
                cfg.site = site
                # get model object
                path = (
                    f"./outputs/log_{cfg.exp_name}/{cfg.station}/{cfg.site}/"
                    + f"{cfg.infer_hour}/{cfg.infer_feature}/{cfg.model_name}_{cfg.roc}/multirun"
                )

                best_params_yaml = list(
                    (Path(path)).glob(f"**/best_params_{cfg.site}.yaml")
                )
                assert (
                    len(best_params_yaml) == 1
                ), "number of best parameters should be 1"

                # model parameter setting
                best_params = OmegaConf.load(best_params_yaml[0])
                cfg.default_params.update(best_params)

                print(f"\n\n{'=' * 20} Step3: Test {'=' * 20}")
                print(f"exp_name : {cfg.exp_name}")
                print(f"station : {cfg.station}")
                for k, v in i_var.items():
                    print(f"{k} : {v}")
                print(f"site : {site}")
                print(f"{'=' * 54}")

                log_path = f"{str(best_params_yaml[0].parent)}"
                cfg.log_path = log_path

                # load datasets
                # TODO 추후 정답 없이 예측하는 코드도 작성하면 좋을듯!
                if not cfg.test_with_GT:
                    assert False, "Write your elegant code here!"
                else:
                    X_obs, y_obs, cv, meta = preprocess_obs_data(cfg)

                # load trained model
                model = joblib.load(f"{cfg.log_path}/model_{cfg.site}.h5")

                df_debug = pd.DataFrame()
                obs_infer_allCV = pipeline_test_kfoldCV(
                    cfg, X_obs, y_obs, meta, cv, df_debug, model
                )

                # TODO: if test with GT: calculate scores
                scores_cv_list = []
                for cv_idx in range(1, cfg.n_splits + 1):
                    
                    #FIXME: GT가 있는 과정이라는 가정하에만!! 아니면 어떤 행동을 할까?

                    # update obs_infer_allCV
                    obs = obs_infer_allCV.fileter(like="obs")
                    infer_test = obs_infer_allCV.filter(like="infer")
                    scores = calculate_metrics_regression(obs=obs, infer=infer_test)

                    # update df_debug
                    for_debug_record = {"name": f"{cfg.station}_{cfg.infer_hour}H_cv{cv_idx}"}
                    for_debug_record.update(scores)
                    df_debug = pd.concat(
                        [df_debug, pd.DataFrame([for_debug_record])], ignore_index=True
                    )

                    # cv 별 성능 모아서 나중에 합침
                    scores_cv_list.append(scores)
                    print(scores)

                # FIXME: scores_cv_list, df_debug, obs_infer_allCV 저장
