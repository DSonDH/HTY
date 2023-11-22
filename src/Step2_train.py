import os
import argparse
import optuna
import shutil
import itertools

from datetime import datetime
from omegaconf import OmegaConf
from utils import logging_callback, DotDict
from Step2_main_for_optuna import _main_for_optuna


def core_manage_folders(
    cfg: OmegaConf,
    log_prefix: str,
    study_name: str,
) -> str:
    # log folder 관리
    if cfg.is_singlerun:
        os.makedirs(cfg.log_path)
    else:
        # 시간 빼고 폴더 존재 확인함.
        if not os.path.exists(
            (
                f"{log_prefix}/{cfg.pred_feature}/{cfg.model_version}/"
                + f"{cfg.model_name}_{cfg.roc}/{cfg.run_mode}"
            )
        ):
            os.makedirs(cfg.log_path)
            return "directory_generated"
        else:
            if not cfg.on_debug:
                print(
                    f"\n{log_prefix}/{cfg.pred_feature}/{cfg.model_version}"
                    + f"/{cfg.model_name}_{cfg.roc} multirun already done !"
                )
                return "skip_loop"
            else:
                # 디버깅중이면 코드 자주 반복해서 돌릴거니깐...
                os.makedirs(cfg.log_path)

                # remove existing db for collision error.
                # reloading 방식이 되면 trial 2부터 시작되서 동작 이상해짐.

                # shutil.rmtree(f"{log_prefix}/{model}/{run_mode}")
                if os.path.exists(study_name):
                    # FIXME 디버깅 모드에서 폴더만 지우고 db안지우면
                    # 다음 디버깅에 0아니라 1부터 trial 폴더 생김
                    os.remove(study_name)
            return "directory_generated"


def core_run_and_save_result(
    cfg: OmegaConf,
    study_name: str,
) -> None:
    study = optuna.create_study(
        study_name=(
            f"{cfg.station}_{cfg.site}_{cfg.pred_hour}_{cfg.pred_feature}_"
            + f"{cfg.model_version}_{cfg.model_name}_{cfg.roc}_{cfg.run_mode}"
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
        OmegaConf.save(
            study.best_params,
            f"{cfg.log_path}/best_params_{cfg.site}.yaml",
        )
        shutil.copy(
            f"{cfg.log_path}/{study.best_trial.number}/metrics_{cfg.site}.yaml",
            f"{cfg.log_path}/best_metrics_{cfg.site}.yaml",
        )
        if cfg.model_name in cfg.dl_or_ml["dl"] and os.path.exists(
            f"{cfg.log_path}/{study.best_trial.number}/best_model_{cfg.site}.pt"
        ):
            shutil.copy(
                f"{cfg.log_path}/{study.best_trial.number}/best_model_{cfg.site}.pt",
                f"{cfg.log_path}/best_model_{cfg.site}.pt",
            )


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

    """
    #TODO
    #TODO:
    #FIXME:
    아래처럼, 주로 쓰는 실험 세팅 두세개에 대해서 미리 명세를 세팅해놓는게
    config.yaml을 일일히 쓰는것 보다 실수가 많이 줄어들고 편하다.
    => 아래처럼 메인함수에 쓰지 말고, 따로 config를 만들어서 관리하는게 나을지 고민해보기
    step2에서 설정한 이런 세팅을 step3, step4에도 불러와서 쓰도록 하려면 따로 파일로 만드는게
    바람직해 보인다.
    각각의 모드? 별로 cfg를 만들면 좀 헷갈릴거 같고, 하나의 스크립트에 관리하는게 일단은 편해보임
    #FIXME:
    #TODO:
    #FIXME
    """

    if "obsNMresidual" in cfg_base.exp_name:
        assert "predict" in cfg_base.exp_name, "obsNMresidual is only for predict task!"
        cfg_base.weight_style = "noWeight"

    if "reproduce" in cfg_base.exp_name:
        assert not cfg_base.each_input_feature, "일단은 모든 4가지 input feature 쓰기로 함"
        assert cfg_base.head_mechanism == "once", (
            "reproduce 과정은 5가지 특징으로 1가지 특징 예측하는건데, "
            + "iter / chain 방식으로는 불가능함 ! 즉 each model로 5to1만 상식적인 구현"
        )
        cfg_base.pred_hours = [0]
        cfg_base.pred_features = ["residual"]
        cfg_base.is_timeseries_forecast = False
        cfg_base.do_diff_input = False
        cfg_base.y_keyword = "residual"
        cfg_base.data_obs_suffix += "_reproduce"
    else:
        cfg_base.pred_hours = ["range(1_24_1)"]
        cfg_base.pred_features = ["ap", "wh", "ws", "residual"]
        cfg_base.is_timeseries_forecast = True
        if "obsNMresidual" in cfg_base.exp_name:
            cfg_base.do_diff_input = False
        else:
            cfg_base.do_diff_input = True
        cfg_base.y_keyword = "buoyKMA"
        cfg_base.data_obs_suffix += "_predict"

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
    roc = "rgrs" if cfg_base.is_regressor else "clsf"
    cfg_base.roc = roc
    cfg_base.best_criteria = cfg_base.best_criteria[roc]

    if cfg_base.best_criteria in ["mae", "mse", "rmse"]:  # FIXME hardcoding?
        cfg_base.direction = "minimize"
    else:
        cfg_base.direction = "maximize"

    if cfg_base.on_debug:
        cfg_base.n_trials = cfg_base.debug_N_trial

    if "reproduce" in cfg_base.exp_name and cfg_base.reproduce.train_with == "step1Te":
        # total wave height에 step1Te로 학습하는 과제면 명세 바뀜.
        cfg_base.cv_periods = cfg_base.reproduce.cv_periods_reproduce
        cfg_base.data_obs_suffix = cfg_base.reproduce.data_obs_suffix

    var_names = [item[:-1] for item in cfg_base.for_loop_items]

    for station in cfg_base.stations:
        # 항별로 예외가 있어서 itertool에서 빼냄

        iteration_items = [cfg_base[item] for item in cfg_base.for_loop_items]
        for item in itertools.product(*iteration_items):
            # iteration variable setting
            i_var = DotDict(dict(zip(var_names, item)))

            # TODO 밑에 변수들 순서가 좀 의식의 흐름인데, 깔끔하게 정리할 수 있을듯...
            # FIXME 불필요한 config를 함수 호출 깊이 가져갈 필요가 없음.
            # FIXME 필요한 부분에만 쓰고, 사라지도록 할려면 pop을 써아햠.

            run_mode = "singlerun" if cfg_base.is_singlerun else "multirun"
            if cfg_base.on_debug:
                run_mode += "_debug"

            model_idx = cfg_base.models.index(i_var.model)
            cfg_model = model_cfgs_to_run[model_idx]
            cfg = OmegaConf.merge(cfg_base, cfg_model)
            cfg.station = station
            cfg.pred_feature = i_var.pred_feature
            cfg.model_version = i_var.model_version
            cfg.model_name = i_var.model
            cfg.pred_hour = i_var.pred_hour
            cfg.processed_obs_path = (
                f"data/processed/{station}_{cfg.data_obs_suffix}.pkl"
            )
            cfg.run_mode = run_mode
            # processed_img = f"data/processed/${station}_${cfg.data_img_suffix}.pkl"

            if "reproduce" in cfg.exp_name or cfg.pred_feature == "residual":
                # predict인데 residual인 경우는 따로 항별로 하나씩만 모델링 가능 ~
                sites = ["allSite"]
            else:
                csvs = os.listdir(f"{cfg.data_path}/{cfg.station}/해양기상부이")
                sites = [item.split("_")[-1][:-4] for item in csvs]

            # =================
            for site in sites:
                print(f"\n\n{'=' * 20} now experimenting {'=' * 20}")
                print(f"exp_name : {cfg.exp_name}")
                print(f"station : {cfg.station}")
                for k, v in i_var.items():
                    print(f"{k} : {v}")
                print(f"site : {site}")
                print(f"{'=' * 60}")

                cfg.sites = sites
                cfg.site = site

                # log path도 추가로 파고 그 아래에 저장하도록 설계해야함 !!
                log_prefix = (
                    f"./outputs/log_{cfg.exp_name}/{cfg.station}/{cfg.site}/"
                    + f"{cfg.pred_hour}"
                )

                # 학습의 시간 흐름을 보기 위해서 for loop 안에서 시간 측정 !
                criteria_time = datetime.today()
                str_YMD = criteria_time.strftime("%Y-%m-%d")
                str_HMS = criteria_time.strftime("%H-%M-%S")

                log_path = (
                    f"{log_prefix}/{cfg.pred_feature}/{cfg.model_version}/"
                    + f"{cfg.model_name}_{cfg.roc}/{cfg.run_mode}/{str_YMD}/{str_HMS}"
                )
                cfg.log_path = log_path
                cfg.scaler_save_path = f"{cfg.log_path}"

                study_name = (
                    f"./outputs/log_{cfg_base.exp_name}/"
                    f"study_{cfg_base.exp_name}_{cfg.run_mode}.db"
                )

                flag = core_manage_folders(cfg, log_prefix, study_name)
                if flag == "skip_loop":
                    continue

                core_run_and_save_result(cfg, study_name)

        if "predict" in cfg_base.exp_name and "Janghang" in cfg_base.stations:
            # FIXME run riverheight trainnig.
            # site의 정의가 KMA가 아니라 river관측소 2군데로 바뀜

            model_idx = cfg_base.models.index("lgb")
            cfg_model = model_cfgs_to_run[model_idx]
            cfg = OmegaConf.merge(cfg_base, cfg_model)
            cfg.station = "Janghang"
            cfg.pred_feature = "riverHeight"

            # FIXME 아래는 아직은 고정값으므로 하드코딩
            cfg.model_version = "both_version"
            cfg.model_name = "lgb"
            cfg.pred_hour = "range(1_24_1)"
            cfg.processed_obs_path = (
                f"data/processed/{station}_{cfg.data_obs_suffix}.pkl"
            )
            run_mode = "singlerun" if cfg.is_singlerun else "multirun"
            if cfg_base.on_debug:
                run_mode += "_debug"
            cfg.run_mode = run_mode

            csvs = os.listdir(f"{cfg.data_path}/{cfg.station}/홍수통제소")
            sites = [item.split("_")[-1][:-4] for item in csvs]
            cfg.sites = sites

            for site in sites:
                print(f"\n\n{'=' * 20} now experimenting {'=' * 20}")
                print(f"exp_name : {cfg_base.exp_name}")
                print(f"feature : {cfg.pred_feature}")
                print(f"site : {site}")
                print(f"{'=' * 60}")

                cfg.site = site
                cfg.riverHeightIdx = cfg.sites.index(cfg.site) + 1

                # log path도 추가로 파고 그 아래에 저장하도록 설계해야함 !!
                log_prefix = (
                    f"./outputs/log_{cfg_base.exp_name}/{station}/{site}/"
                    + f"{cfg.pred_hour}"
                )

                # 학습의 시간 흐름을 보기 위해서 for loop 안에서 시간 측정 !
                criteria_time = datetime.today()
                str_YMD = criteria_time.strftime("%Y-%m-%d")
                str_HMS = criteria_time.strftime("%H-%M-%S")

                log_path = (
                    f"{log_prefix}/{cfg.pred_feature}/{cfg.model_version}/"
                    + f"{cfg.model_name}_{cfg.roc}/{cfg.run_mode}/{str_YMD}/{str_HMS}"
                )
                cfg.log_path = log_path
                cfg.scaler_save_path = f"{cfg.log_path}"

                study_name = (
                    f"./outputs/log_{cfg.exp_name}/"
                    f"study_{cfg.exp_name}_{cfg.run_mode}.db"
                )

                flag = core_manage_folders(cfg, log_prefix, study_name)
                if flag == "skip_loop":
                    continue

                core_run_and_save_result(cfg, study_name)

            # =================
            # site for loop end

    # Step3: after tuning, summarize performances
    # HTY는 이코드 아마 안돌아갈거임. 예측시간 대신 feature 이름이 들어가서 ..
    # record_results_using_log(cfg)


if __name__ == "__main__":
    main()
