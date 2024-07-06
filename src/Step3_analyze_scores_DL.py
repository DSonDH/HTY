import os
import sys

sys.path.append("/home/sdh/HTY")
import pandas as pd
import joblib
from pathlib import Path
from omegaconf import DictConfig, OmegaConf
from utils_metrics import calculate_metrics_regression
from data.recorded_dates import get_target_times_dict

# Define the three sites
sites = ["Incheon", "Janghang", "Tongyeong"]
exp_name = "log_predict_end2end_patchTST_aug0.5_PEsincos_weightedLoss2"

# Analyze test results for each site
for site in sites:
    _log_path = f"outputs/{exp_name}/{site}/allSite/range(1_24_1)/residual/patchtst_rgrs/multirun/"

    files = [
        config_file
        for config_file in Path(_log_path).glob("**/obs_infer_allCV_best_allSite.csv")
    ]
    assert len(files) == 1, f"Multiple or no files found"

    log_path = files[0].parent

    df_obsInfer = pd.read_csv(files[0], index_col="Unnamed: 0")
    df_obsInfer.index = pd.to_datetime(df_obsInfer.index)

    # # Read YAML file
    # metrics_config = OmegaConf.load(f"{log_path}/best_metrics_allSite.yaml")
    # print(metrics_config)
    """
        _data = joblib.load(f"{log_path}/data_providers_cv1.h5")
        dataset_tr = _data["dataset_tr"]
        dataset_val = _data["dataset_val"]
        dataset_te = _data["dataset_te"]
        dataloader_tr = _data["dataloader_tr"]
        dataloader_val = _data["dataloader_val"]
        dataloader_te = _data["dataloader_te"]

        df_testInput = dataset_te.df.loc[dataset_te.time_indices_final]
    """
    # testset final이랑 test output이랑 shape이 batchsize 영향받아서 조금 다름
    # 마지막 2.5일 날라감
    # 엄밀히는 다시구하긴해야함
    df_allScores = pd.DataFrame()

    metrics = calculate_metrics_regression(
        gt=df_obsInfer.filter(like="obs").values,
        infer=df_obsInfer.filter(like="infer").values,
    )
    df_allScores["allPeriod"] = metrics
    # print(f"all time: , metrics: {metrics}")
    # print()

    # load target times
    times = get_target_times_dict(..., station_or_None=site)

    for target_name, target_times in times.items():
        target_times = pd.to_datetime(target_times)
        times_select = df_obsInfer.index.intersection(target_times)

        # select target times
        df_obsInfer_tmp = df_obsInfer.loc[times_select]
        if len(df_obsInfer_tmp) == 0:
            print(f"{target_name}: No data")
            continue
        gt = df_obsInfer_tmp.filter(like="obs")
        infer = df_obsInfer_tmp.filter(like="infer")

        # calculate metrics
        metrics = calculate_metrics_regression(gt=gt.values, infer=infer.values)
        df_allScores[target_name] = metrics
        # print(f"{target_name}, metrics: {metrics}")
        # print()

        # Visualize the results
        # select_targets_and_draw_various_plots()

    print(site)
    print(df_allScores.T)
