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
sites = ["Incheon", "Janghang", "Tongyeong"]  # FIXME:
exp_name = "predict_end2end_patchTST_2023updated_48h_no3hInterp_MM"  # FIXME:
is_test_year_only = False  # FIXME:

# Analyze test results for each site
for site in sites:
    # TODO: 24시간인지 48시간인지 하드코딩함
    _log_path = f"outputs/log_{exp_name}/{site}/allSite/range(1_48_1)/residual/patchtst_rgrs/multirun/"

    files = [
        config_file
        for config_file in Path(_log_path).glob("**/obs_infer_allCV_best_allSite.csv")
    ]
    assert len(files) == 1, f"Multiple or no files found"

    log_path = files[0].parent

    # load tr, val, te meta as pkl
    if not is_test_year_only and os.path.exists(
        f"./data/Step3/{exp_name}_Step3Meta_{site}.pkl"
    ):
        meta = joblib.load(f"./data/Step3/{exp_name}_Step3Meta_{site}.pkl")
        df_infer_tr = meta["df_infer_tr"]
        df_gt_tr = meta["df_gt_tr"]
        df_infer_val = meta["df_infer_val"]
        df_gt_val = meta["df_gt_val"]
        df_infer_te = meta["df_infer_te"]
        df_gt_te = meta["df_gt_te"]

        input_x_tr = meta["input_x_tr"]
        input_x_val = meta["input_x_val"]
        input_x_te = meta["input_x_te"]
        dataset_tr = meta["dataset_tr"]
        dataset_val = meta["dataset_val"]
        dataset_te = meta["dataset_te"]

        df_infer_tr.columns = df_infer_te.columns
        df_infer_val.columns = df_infer_te.columns

        df_gt_tr.columns = df_gt_te.columns
        df_gt_val.columns = df_gt_te.columns

        df_infer_whole = pd.concat([df_infer_tr, df_infer_val, df_infer_te])
        df_gt_whole = pd.concat([df_gt_tr, df_gt_val, df_gt_te])
        df_obsInfer = pd.concat([df_gt_whole, df_infer_whole], axis=1)
    else:
        # read test results only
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

    # FIXME: 데이터 update하기 전보다 Astro성능이 달라지는데
    # 어떻게 이게 가능해진거지? 2022년 astro 값이 많이 바뀐건가?
    # 백중사리 장항 성능이 안좋은게 좀 이상하게 느껴짐.
    metrics = calculate_metrics_regression(
        gt=df_obsInfer.filter(like="obs").values,
        infer=df_obsInfer.filter(like="infer").values,
        calc_for_each24h=True,  # FIXME hardcoding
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
        metrics = calculate_metrics_regression(
            gt=gt.values, infer=infer.values, calc_for_each24h=True  # FIXME hardcoding
        )
        df_allScores[target_name] = metrics
        # print(f"{target_name}, metrics: {metrics}")
        # print()

        # Visualize the results
        # select_targets_and_draw_various_plots()

    # df_allScores = df_allScores.T
    print("\n\n", site)
    print(df_allScores)
