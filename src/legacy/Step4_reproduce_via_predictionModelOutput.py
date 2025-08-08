import os
import argparse
from omegaconf import OmegaConf
from utils import convert_forecastingHorizon_str_to_list
from legacy.utils_step4 import reproduce_using_prediction_readingLog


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
cfg_base.infer_hours_decoded = convert_forecastingHorizon_str_to_list(
    cfg_base.infer_hours
)

roc = "rgrs"
cfg_base.roc = roc
cfg_base.best_criteria = cfg_base.best_criteria[roc]
cfg_base.model_name = "lgb"
base_exp_name = cfg_base.exp_name
cfg_base.exp_name_step4 = base_exp_name

if not os.path.exists(cfg_base.save_dir):
    os.makedirs(cfg_base.save_dir)

# =================
"""
Memo of 240501: train set에 대해서 성능 확인하면 2시간 이후부터 굉장히 이상한 성능이 나옴
prediction결과 rescaling한 값이 꽤 크게 나오는 것 같은데, 왜 그런건지는 모르겠음
"""
for dataSet in [
    "testSet",
    "trainSet",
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
        cfg.infer_time = cfg.infer_times[0]
        cfg.infer_time_decoded = cfg.infer_times_decoded[0]

        if not os.path.exists(
            f"{cfg.meta_save_path}/df_TWHbyPredAIModel_{cfg.station}_{dataSet}.csv"
        ):
            reproduce_using_prediction_readingLog(cfg)
