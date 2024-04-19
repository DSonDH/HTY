from typing import Union

import os
import sys
import joblib
import pandas as pd
import numpy as np
import argparse

from pathlib import Path
from omegaconf import DictConfig, OmegaConf

from utils import (
    convert_infer_hours,
    get_singleColName_from_multiCol,
)

sys.path.append("/home/sdh/HTY")
from data.recorded_dates import (
    when_NM_replace_AIpred,
)
from Step2_pre_train_ml import load_obs_data, Custom_kfold_CV
from utils_train import pipeline_ML_kfoldCV
from utils_step4 import (
    replace_yhat_with_NM,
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

cfg_base = OmegaConf.load(f"./conf/{args.config_name}")
cfg_base.is_step4 = True
cfg_base.meta_save_path = f"data/processed/step4_meta/{cfg_base.exp_name}"

assert (
    # "step4" in cfg_base.exp_name
    cfg_base.step4.exp_name_predict is not None
    and cfg_base.step4.exp_name_reproduce is not None
), "this code is only for step4: reproduce TWH with predicted features"
cfg_base.infer_hours = ["range(1_24_1)"]
cfg_base.infer_hours_decoded = convert_infer_hours(cfg_base.infer_hours)

roc = "rgrs"
cfg_base.roc = roc
cfg_base.best_criteria = cfg_base.best_criteria[roc]
cfg_base.model_name = "lgb"
base_exp_name = cfg_base.exp_name
cfg_base.exp_name_step4 = base_exp_name

if not os.path.exists(cfg_base.save_dir):
    os.makedirs(cfg_base.save_dir)

# =================
for dataSet in [
    "trainSet",
    "testSet",
]:
    if dataSet == "trainSet":
        cfg_base.analyze_trainSet = True
    else:
        cfg_base.analyze_trainSet = False

    for station in cfg_base.stations:
        df_record_recored = False
        # for station in ["Janghang"]:
        cfg_base.station = station

        cfg = cfg_base.copy()
        # 어차피 예측시간 1개니깐 하드코딩함
        cfg.infer_hour = cfg.infer_hours[0]
        cfg.infer_hour_decoded = cfg.infer_hours_decoded[0]

        if not os.path.exists(
            f"{cfg.meta_save_path}/df_TWHbyPredAIModel_{cfg.station}_{dataSet}.csv"
        ):
            reproduce_using_prediction_readingLog(cfg, roc)
