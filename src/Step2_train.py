import os
import argparse
import optuna
import shutil
import itertools

from datetime import datetime
from omegaconf import OmegaConf
from utils import logging_callback, DotDict
from utils_train import main_for_optuna


def manage_folders(
    cfg: OmegaConf,
    log_prefix: str,
    study_name: str,
) -> str:
    # log folder 관리
    if cfg.is_singlerun:
        os.makedirs(cfg.log_path)
        return "it's singlerun"

    # multirun: 시간 빼고 폴더 존재 확인함.
    if not os.path.exists(
        f"{log_prefix}/{cfg.infer_feature}/{cfg.model_name}_{cfg.roc}/{cfg.run_mode}"
    ):
        os.makedirs(cfg.log_path)
        return "directory_generated"

    # if folder exist already
    if not cfg.on_debug:
        print(
            f"\n{log_prefix}/{cfg.infer_feature}/"
            + f"/{cfg.model_name}_{cfg.roc} multirun already done !"
        )
        return "skip_loop"

    # 디버깅중이면 코드 자주 반복해서 돌릴거니깐...
    os.makedirs(cfg.log_path)
    if os.path.exists(study_name):
        # 디버깅 모드에서 폴더만 지우고 db안지우면 다음 디버깅에 0아니라 1부터 trial 폴더 생김
        os.remove(study_name)
    return "directory_generated"


def run_and_save_result(
    cfg: OmegaConf,
    study_name: str,
) -> None:
    study = optuna.create_study(
        study_name=(
            f"{cfg.station}_{cfg.site}_{cfg.infer_hour}_{cfg.infer_feature}_"
            + f"{cfg.model_name}_{cfg.roc}_{cfg.run_mode}"
        ),
        direction=cfg.direction,
        storage=f"sqlite:///{study_name}",
        load_if_exists=True,
    )

    # save current running config.
    OmegaConf.save(cfg, f"{cfg.log_path}/config_params.yaml")

    if cfg.is_singlerun:
        main_for_optuna(0, cfg)
        return

    # suppress message printed after each trial finished.
    optuna.logging.set_verbosity(optuna.logging.WARN)

    study.optimize(
        lambda trial: main_for_optuna(trial, cfg),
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

    # 실제 실험 당시 configure 저장
    OmegaConf.save(cfg, f"{cfg.log_path}/used_params.yaml")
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


"""HTY training code for prediction and reproduction using Optuna.

1. read / select config to read
    The config file contains all parameters needed for an experiments.
    Additionally read another config for each model.
2. using values in the config, the training logic changes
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

# caching model configures
model_cfgs_to_run = []
for model_name in cfg_base.models:

    # FIXME: patchtst 모델 configure 살펴보고, 
    argument 쓰는거를 조사해서, 거기서 어떤식으로 데이터 처리하는지, 모델 불러오는지 
    코드 본 다음에 벤치마킹할 수 있는거 있는지 확인해보기
    (여러 데이터셋, 여러 모델, 여러 하이퍼파라미터 조합이 가능한데 이를 어떻게 추상화하고
     어떻게 구현했는지가 궁금함)
    
    _cfg_model = OmegaConf.load(f"./conf/model/{model_name}.yaml")
    model_cfgs_to_run.append(_cfg_model)

# regressor or classifier flag
roc = "rgrs" if cfg_base.is_regressor else "clsf"
cfg_base.roc = roc
cfg_base.best_criteria = cfg_base.best_criteria[roc]

if cfg_base.best_criteria in ["mae", "mse", "rmse"]:
    cfg_base.direction = "minimize"
else:
    cfg_base.direction = "maximize"

if cfg_base.on_debug:
    cfg_base.n_trials = cfg_base.debug_N_trial

var_names = [item[:-1] for item in cfg_base.for_loop_items]

for station in cfg_base.stations:
    # 항별로 예외가 있어서 itertool에서 빼냄

    iteration_items = [cfg_base[item] for item in cfg_base.for_loop_items]
    for item in itertools.product(*iteration_items):
        # iteration variable setting
        i_var = DotDict(dict(zip(var_names, item)))

        run_mode = "singlerun" if cfg_base.is_singlerun else "multirun"
        if cfg_base.on_debug:
            run_mode += "_debug"

        model_idx = cfg_base.models.index(i_var.model)
        cfg_model = model_cfgs_to_run[model_idx]
        cfg = OmegaConf.merge(cfg_base, cfg_model)
        cfg.station = station
        cfg.infer_feature = i_var.infer_feature
        cfg.model_name = i_var.model

        # model에 따른 configure 자동 설정
        assert (
            cfg.model_name in cfg.model_ai_type["DL"]
            or cfg.model_name in cfg.model_ai_type["ML"]
        ), "model name should be in the ML or DL list!"

        # DL model
        if cfg.model_name in cfg.model_ai_type["DL"]:
            cfg.is_deeplearning = True
            # modify here if additional default config setting is needed
            cfg.infer_hours = ["range(1_24_1)"]
            cfg.infer_features = ["residual"]
            cfg.is_timeseries_forecast = True
            cfg.do_diff_input = True
            cfg.y_keyword = "residual"
            cfg.data_obs_suffix += "_end2end"

        # ML model
        elif "reproduce" in cfg.exp_name:
            assert (
                not cfg.each_input_feature
            ), "일단은 모든 4가지 input feature 쓰기로 함"
            assert cfg.head_mechanism == "once", (
                "reproduce 과정은 N가지 특징으로 1가지 특징 예측하는건데, "
                + "iter / chain 방식으로는 불가능함 ! 즉 each model로 Nto1만 상식적인 구현"
            )
            cfg.infer_hours = [0]
            cfg.infer_features = ["residual"]
            cfg.is_timeseries_forecast = False
            cfg.do_diff_input = False
            cfg.y_keyword = "residual"
            cfg.data_obs_suffix += "_reproduce"
        else:  # prediction
            cfg.infer_hours = ["range(1_24_1)"]
            cfg.infer_features = ["ap", "wh", "ws", "residual"]
            cfg.is_timeseries_forecast = True
            cfg.do_diff_input = True
            cfg.y_keyword = "buoyKMA"
            cfg.data_obs_suffix += "_predict"

        cfg.infer_hour = i_var.infer_hour
        cfg.processed_obs_Xy_path = (
            cfg.processed_obs_Xy_path + f"/{station}_{cfg.data_obs_suffix}.pkl"
        )

        cfg.run_mode = run_mode
        # processed_img = f"data/processed/${station}_${cfg.data_img_suffix}.pkl"

        if "reproduce" in cfg.exp_name or cfg.infer_feature == "residual":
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
                + f"{cfg.infer_hour}"
            )

            # 학습의 시간 흐름을 보기 위해서 for loop 안에서 시간 측정 !
            criteria_time = datetime.today()
            str_YMD = criteria_time.strftime("%Y-%m-%d")
            str_HMS = criteria_time.strftime("%H-%M-%S")

            log_path = (
                f"{log_prefix}/{cfg.infer_feature}/{cfg.model_name}_{cfg.roc}/"
                + f"{cfg.run_mode}/{str_YMD}/{str_HMS}"
            )
            cfg.log_path = log_path

            study_name = (
                f"./outputs/log_{cfg_base.exp_name}/"
                f"study_{cfg_base.exp_name}_{cfg.run_mode}.db"
            )

            flag = manage_folders(cfg, log_prefix, study_name)
            if flag == "skip_loop":
                continue

            # run core function
            run_and_save_result(cfg, study_name)

# 예외처리 : 장항 강수위
if (not cfg.is_deeplearning) and "predict" in cfg_base.exp_name and "Janghang" in cfg_base.stations:
    # run riverheight trainnig.
    # site의 정의가 KMA가 아니라 river관측소 2군데로 바뀜
    model_idx = cfg_base.models.index("lgb")
    cfg_model = model_cfgs_to_run[model_idx]

    cfg = OmegaConf.merge(cfg_base, cfg_model)
    cfg.model_name = "lgb"
    cfg.infer_hour = "range(1_24_1)"

    cfg.station = "Janghang"
    cfg.infer_feature = "riverHeight"
    cfg.processed_obs_Xy_path = (
        cfg.processed_obs_Xy_path + f"/{cfg.station}_{cfg.data_obs_suffix}.pkl"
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
        print(f"feature : {cfg.infer_feature}")
        print(f"site : {site}")
        print(f"{'=' * 60}")

        cfg.site = site
        cfg.riverHeightIdx = cfg.sites.index(cfg.site) + 1

        # log path도 추가로 파고 그 아래에 저장하도록 설계해야함 !!
        log_prefix = (
            f"./outputs/log_{cfg_base.exp_name}/{cfg.station}/{site}/"
            + f"{cfg.infer_hour}"
        )

        # 학습의 시간 흐름을 보기 위해서 for loop 안에서 시간 측정 !
        criteria_time = datetime.today()
        str_YMD = criteria_time.strftime("%Y-%m-%d")
        str_HMS = criteria_time.strftime("%H-%M-%S")

        log_path = (
            f"{log_prefix}/{cfg.infer_feature}/{cfg.model_name}_{cfg.roc}/"
            + f"{cfg.run_mode}/{str_YMD}/{str_HMS}"
        )
        cfg.log_path = log_path

        study_name = (
            f"./outputs/log_{cfg.exp_name}/" f"study_{cfg.exp_name}_{cfg.run_mode}.db"
        )

        flag = manage_folders(cfg, log_prefix, study_name)
        if flag == "skip_loop":
            continue

        run_and_save_result(cfg, study_name)

        # =================
        # site for loop end

    # Step3: after tuning, summarize performances
    # HTY는 이코드 아마 안돌아갈거임. 예측시간 대신 feature 이름이 들어가서 ..
    # record_results_using_log(cfg)
