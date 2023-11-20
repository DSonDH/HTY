import os
import numpy as np
import argparse
import pandas as pd
from omegaconf import OmegaConf
from Step1_preprocessing_utils import get_tide_pred_TWH
from utils_visualize_HTY import (
    draw_time_series_twoData_and_save,
)

parser = argparse.ArgumentParser(
    description="HTY reproduce by using model prediction output"
)
parser.add_argument(
    "--config_name",
    type=str,
    default=f"config.yaml",
    help="config for an experiment",
)
args = parser.parse_args()

cfg = OmegaConf.load(f"./conf/{args.config_name}")

for station in cfg.stations:
    cfg.station = station

    df = get_tide_pred_TWH(cfg)

    twh = df["TWH"]
    tideA = df["prd_tide"]
    x = np.arange(25)

    count = 0
    for idx in twh.index[::24]:
        if count > 100:
            break
        idx2 = idx + pd.Timedelta("24H")
        save_path = f"results/debug_TWH_tideAstronomical/{cfg.station}_{idx}.jpg"
        draw_time_series_twoData_and_save(
            twh.loc[idx:idx2],
            tideA.loc[idx:idx2],
            x=x,
            title=f"{cfg.station}_{idx}",
            label_infer_name=f"tideAstronomical",
            label_gt_name=f"TWH",
            save_path=save_path,
            dpi=100,
            dot_size=10,
            # y_range=Y_RANGE[target],
            # legend_loc = "upper center"
            # fontsize = 12
        )
        count += 1
