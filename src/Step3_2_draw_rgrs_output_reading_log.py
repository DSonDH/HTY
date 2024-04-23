import os
import pandas as pd
import argparse

from omegaconf import DictConfig, OmegaConf
from utils import convert_infer_hours
from utils_visualize import visualize_using_log


parser = argparse.ArgumentParser(description="HTY result visualization code")
parser.add_argument(
    "--config_name",
    type=str,
    default=f"config.yaml",
    # default=f"config_TWH.yaml",
    help="config for an experiment",
)

args = parser.parse_args()
cfg_base = OmegaConf.load(f"./conf/{args.config_name}")
cfg_base.do_select_targets_and_draw_various_plots = False  # TODO:

if "reproduce" in cfg_base.exp_name:
    infer_hours = [0]
    cfg_base.pred_features = ["residual"]
    cfg_base.is_timeseries_forecast = False
    cfg_base.do_diff_input = False
    cfg_base.y_keyword = "residual"

    if "typhoonV1" in cfg_base.exp_name:
        cfg_base.data_obs_suffix += "_reproduce_TyphoonV1"
    elif "typhoonV2" in cfg_base.exp_name:
        cfg_base.data_obs_suffix += "_reproduce_TyphoonV2"
    elif "typhoonV3" in cfg_base.exp_name:
        cfg_base.data_obs_suffix += "_reproduce_TyphoonV3"

elif "predict" in cfg_base.exp_name:
    infer_hours = ["range(1_24_1)"]
    cfg_base.pred_features = ["ap", "wh", "ws", "residual"]
    cfg_base.is_timeseries_forecast = True
    if "obsNMresidual" in cfg_base.exp_name:
        cfg_base.do_diff_input = False
    else:
        cfg_base.do_diff_input = True
    cfg_base.y_keyword = "buoyKMA"

    if "typhoonV1" in cfg_base.exp_name:
        cfg_base.data_obs_suffix += "_predict_TyphoonV1"
    elif "typhoonV2" in cfg_base.exp_name:
        cfg_base.data_obs_suffix += "_predict_TyphoonV2"
    elif "typhoonV3" in cfg_base.exp_name:
        cfg_base.data_obs_suffix += "_predict_TyphoonV3"

else:
    raise ValueError()

cfg_base.infer_hours_decoded = convert_infer_hours(infer_hours)

# meta_types 이름 수정 (Omegaconfig 문법으로 안되는 부분이 있더라 ...)
if cfg_base.is_regressor:
    roc = "rgrs"
else:
    roc = "clsf"
cfg_base.roc = roc

df_record = pd.DataFrame(
    columns=cfg_base.metrics[roc] + ["model"],
)

cfg_base.best_criteria = cfg_base.best_criteria[roc]

save_dir = cfg_base.save_dir
if not os.path.exists(save_dir):
    os.makedirs(save_dir)

# =================
df_record = pd.DataFrame(
    columns=[
        "station-site-feature",
        "times",
        "dataSet",
        "mae",
        "mse",
        "rmse",
        "corr",
        "r2",
        "model",
    ]
)

for dataSet in [
    "testSet",
    # "trainSet",
]:
    if dataSet == "trainSet":
        cfg_base.analyze_trainSet = True
    else:
        cfg_base.analyze_trainSet = False

    for feature in cfg_base.pred_features:
        cfg_base.pred_feature = feature

        for station in cfg_base.stations:
            cfg_base.station = station

            if "reproduce" in cfg_base.exp_name or cfg_base.pred_feature == "residual":
                sites = ["allSite"]
            else:
                csvs = os.listdir(
                    f"{cfg_base.data_path}/{cfg_base.station}/해양기상부이"
                )
                sites = [item.split("_")[-1][:-4] for item in csvs]
            cfg_base.sites = sites

            for site in sites:
                cfg_base.site = site

                cfg = cfg_base.copy()
                cfg.processed_obs_Xy_path = (
                    f"{cfg.processed_obs_Xy_path}/"
                    + f"{station}_{cfg.data_obs_suffix}.pkl"
                )

                for infer_hour_idx, infer_hour in enumerate(infer_hours):
                    cfg.infer_hour = infer_hour
                    cfg.infer_hour_decoded = cfg.infer_hours_decoded[infer_hour_idx]
                    # if cfg.infer_feature == "residual":
                    #     cfg.infer_hour = 0
                    #     cfg.infer_hour_decoded = [0]
                    df_record = visualize_using_log(cfg, roc, df_record)

    # Janghang riverHeight 예외처리
    if "predict" in cfg_base.exp_name and "Janghang" in cfg_base.stations:
        cfg = cfg_base.copy()
        cfg.infer_feature = "riverHeight"
        cfg.station = "Janghang"
        cfg.processed_obs_Xy_path = (
            f"{cfg.processed_obs_Xy_path}/" + f"{cfg.station}_{cfg.data_obs_suffix}.pkl"
        )

        csvs = os.listdir(f"{cfg.data_path}/{cfg.station}/홍수통제소")
        sites = [item.split("_")[-1][:-4] for item in csvs]
        cfg.sites = sites

        for site in sites:
            cfg.site = site

            for infer_hour_idx, infer_hour in enumerate(infer_hours):
                cfg.infer_hour = infer_hour
                cfg.infer_hour_decoded = cfg.infer_hours_decoded[infer_hour_idx]
                df_record = visualize_using_log(cfg, roc, df_record)

print(df_record)
if df_record is not None:
    df_record.to_csv(f"results/summary_{cfg.exp_name}.csv", encoding="euc-kr")
