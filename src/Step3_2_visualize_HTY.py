import os
import sys

sys.path.append("..")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from Step1_preprocessing_sdh import LAT_LON_DICT, calc_typhoon_dist
from utils_metrics import calculate_metrics_regression
from HTY.data.tsunami_dates import METEO


typhoon_times = {  # 상륙 전후 3일로 보는게 좋음
    "BAVI": ["20200825", "20200828"],
    "CHABA": ["20160927", "20161007"],
    "CHAN-HOM": ["20150629", "20150714"],
    "DANAS": ["20131003", "20131010"],
    "HAISHEN": ["20200905", "20200908"],
    "MAYSAK": ["20200901", "20200904"],
    "HINNAMNOR": ["20220903", "20220907"],
    "KONG-REY": ["20180928", "20181008"],
    "LINGLING": ["20190904", "20190909"],
    "MITAG": ["20190929", "20191004"],
    "NAKRI": ["20140729", "20140804"],
    "OMAIS": ["20210821", "20210825"],
    "SOULIK": ["20180815", "20180826"],
    "TAPAH": ["20190921", "20190924"],
}


def get_typhoon_indices(typhoon_csv_path: str, station: str) -> pd.Index:
    csvs = os.listdir(typhoon_csv_path)

    indices = []
    for csv_name in csvs:
        csv = pd.read_csv(f"{typhoon_csv_path}/{csv_name}", encoding="euc-kr")
        time_indices = pd.date_range(csv["분석시간"].min(), csv["분석시간"].max(), freq="60T")

        # change time interval (interpolation)
        typhoon_dist = calc_typhoon_dist(LAT_LON_DICT[station], csv["위도"], csv["경도"])
        csv["typhoon_dist"] = typhoon_dist
        typhoon_center_time = pd.to_datetime(
            csv.iloc[np.argmin(typhoon_dist), :]["분석시간"]
        )
        typhoon_time_start = typhoon_center_time - pd.Timedelta("12H")
        typhoon_time_end = typhoon_center_time + pd.Timedelta("12H")

        time_indices_ver2 = pd.date_range(
            typhoon_time_start, typhoon_time_end, freq="60T"
        )
        indices.extend(time_indices_ver2)

    return indices


def get_tsunami_indices() -> list:
    indices = []
    for i in range(len(METEO)):
        start, end = METEO[i]
        time_indices_ver2 = pd.date_range(start, end, freq="60T")
        indices.extend(time_indices_ver2)

    return indices


def plot_and_save_scatterPlot(
    port_name: str,
    feature_name: str,
    model_version: str,
    df: pd.DataFrame,
    cfg: OmegaConf,
):
    n_rows = 4
    n_cols = (len(df.columns) // 2) // n_rows
    typhoon_indices = get_typhoon_indices(cfg.typhoon_csv_path, cfg.station)
    df.index = pd.to_datetime(df.index)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(42, 21))  # figsize(width, height)

    idx = 1
    for row_idx in range(n_rows):
        for col_idx in range(n_cols):
            obs = df.filter(like=f"obs_{idx:02d}")
            pred = df.filter(like=f"pred_{idx:02d}")

            intersection = obs.index.intersection(typhoon_indices)

            obs_non_typhoon = obs.drop(intersection, axis=0)
            pred_non_typhoon = pred.drop(intersection, axis=0)

            obs_typhoon = obs.loc[intersection, :]
            pred_typhoon = pred.loc[intersection, :]

            # non-typhoon
            axes[row_idx, col_idx].scatter(
                obs_non_typhoon,
                pred_non_typhoon,
                color="gray",
                s=10,
                alpha=1.0,
                zorder=10,
            )

            # typhoon
            axes[row_idx, col_idx].scatter(
                obs_typhoon, pred_typhoon, color="red", s=10, alpha=1.0, zorder=10
            )

            # x, y label setting
            axes[row_idx, col_idx].set_ylabel(df.columns[idx - 1], fontsize=13)

        idx += 1

    plt.suptitle(f"{port_name}_{feature_name}_pred[{cfg.pred_hours}]", fontsize=60)
    fig.tight_layout()
    plt.savefig(
        f"{cfg.save_dir}/{port_name}_{feature_name}_{model_version}_pred[{cfg.pred_hours}].jpg",
        dpi=200,
    )
    plt.close()


def plot_and_save_timeseries(
    port_name: str,
    model_version: str,
    feature: str,
    df: pd.DataFrame,
    cfg: OmegaConf,
    X_input: pd.DataFrame,
    save_suffix: str = "",
) -> None:
    assert len(X_input.columns) > 0, "strange X_input"

    # remove meta data ... 
    X_input = X_input[X_input.columns.drop(list(X_input.filter(regex="weight_by")))]
    
    NROWS = len(set([item.split('_')[0] for item in X_input.columns])) + 1
    FIG_SIZE = (10, NROWS * 3)
    Y_RANGE = {"ap": [950, 1040], "wh": [0, 14], "ws": [0, 24], "wp": [0, 16]}
    legend_loc = "upper center"

    time_indices = df.index
    feature_name = df.columns[0].split('_')[-1]

    x = np.arange(len(df.filter(like="obs").columns))
    x_ticks = x[::4]
    xticklabels_lag = [f"-{i}h" for i in x_ticks[::-1]]
    xticklabels_pred = [f"{i + 1}h" for i in x_ticks]

    for i, idx in enumerate(time_indices):
        # 인접한 시간 너무 많이 뽑아봤자 안보니깐 추출 간격 줄임.
        if not i % (len(cfg.pred_hours_decoded[0]) // 2) == 0:
            continue

        obs = df.filter(like="obs").loc[idx, ::-1]
        pred = df.filter(like="pred").loc[idx, ::-1]

        # if feature == "ws" and (pred < 0).any():
        #     print("")

        assert int(obs.index[0].split('_')[1]) < int(obs.index[-1].split('_')[1]
        ), "TimeSeries order seems to be reversed!"

        assert int(pred.index[0].split('_')[1]) < int(pred.index[-1].split('_')[1]
        ), "TimeSeries order seems to be reversed!"

        fig, axs = plt.subplots(nrows=NROWS, figsize=FIG_SIZE) # , sharex=True

        axs[0].set_title(f"{port_name} {feature_name} prediction from {idx}")
        axs[0].scatter(x, pred, label=f"{feature_name}_pred", c="k")
        axs[0].plot(x, obs, label=f"{feature_name}_obs", c="b")
        axs[0].set_ylabel(feature_name)
        axs[0].set_ylim(Y_RANGE[feature])
        axs[0].set_xticks(x_ticks)
        axs[0].set_xticklabels(xticklabels_pred) # fontsize=12
        axs[0].legend(loc=legend_loc)
        axs[0].grid(which="major", linestyle="-", linewidth="0.5", color="gray")
        axs[0].grid(which="minor", linestyle=":", linewidth="0.1", color="black")
        axs[0].minorticks_on()

        x_input = X_input.loc[idx, :]

        # draw x input features each
        if cfg.each_input_feature:
            ii = 0
            x_input_feat = x_input.filter(like=feature)
            x_input_feat = x_input_feat[::-1]

            assert int(x_input_feat.index[0][-2:]) > int(x_input_feat.index[-1][-2:]
            ), "TimeSeries order seems to be reversed!"

            axs[ii + 1].plot(x, x_input_feat[1:], label=f"{feature}_input", c="b")
            axs[ii + 1].set_ylabel(feature)
            axs[ii + 1].set_ylim(Y_RANGE[feature])
            axs[ii + 1].set_xticks(x_ticks)
            axs[ii + 1].set_xticklabels(xticklabels_lag) # fontsize=12
            axs[ii + 1].legend(loc="lower left")
            axs[ii + 1].grid(
                which="major", linestyle="-", linewidth="0.5", color="gray"
            )
            axs[ii + 1].grid(
                which="minor", linestyle=":", linewidth="0.1", color="black"
            )
            axs[ii + 1].minorticks_on()
        else:
            for ii, feat_str in enumerate(cfg.features):
                x_input_feat = x_input.filter(like=feat_str)
                x_input_feat = x_input_feat[::-1]
                assert int(x_input_feat.index[0][-2:]) > int(x_input_feat.index[-1][-2:]
                ), "TimeSeries order seems to be reversed!"

                # axs[i + 1].set_title(f"input ")
                # axs[i + 1].scatter(x, pred, label=f"{feature_name}_pred", c="k")
                axs[ii + 1].plot(x, x_input_feat[1:], label=f"{feat_str}_input", c="b")
                axs[ii + 1].set_ylabel(feat_str)
                axs[ii + 1].set_ylim(Y_RANGE[feat_str])
                axs[ii + 1].set_xticks(x_ticks)
                axs[ii + 1].set_xticklabels(xticklabels_lag) # fontsize=12
                axs[ii + 1].legend(loc=legend_loc)
                axs[ii + 1].grid(
                    which="major", linestyle="-", linewidth="0.5", color="gray"
                )
                axs[ii + 1].grid(
                    which="minor", linestyle=":", linewidth="0.1", color="black"
                )
                axs[ii + 1].minorticks_on()

        # draw time series
        # fig, axs = plt.subplots(nrows=1, sharex=True)

        # plt.title(f"prediction from {idx}")

        # plt.scatter(x, pred, label=f"{feature_name}_pred", c="k")
        # plt.plot(x, obs, label=f"{feature_name}_obs", c="b")

        # plt.ylabel(feature_name)
        # plt.legend(loc="lower left")
        # plt.grid(which="major", linestyle="-", linewidth="0.5", color="gray")
        # plt.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
        # plt.minorticks_on()

        plt.tight_layout()
        plt.savefig(
            (
                f"{cfg.save_dir}/{port_name}_{feature_name}_{model_version}_"
                + f"timeSeries_from{idx}_pred[{cfg.pred_hours}]_{save_suffix}.jpg"
            ),
            dpi=200,
        )
        plt.close()


def plot_score_per_prediciton_time(
    cfg: OmegaConf,
    port_name: str,
    feature_name: str,
    model_version: str,
    best_csv: pd.DataFrame,
):
    scatter_size = 24
    suptitle_size = 20
    label_size = 15
    r2_list = []
    rmse_list = []

    # FIXME 일단은 단일 특징 예측임을 알고 있으니깐 ...
    # for i in range(cfg.num_outputs):
    df_one_feature = best_csv.filter(like=f"{feature_name}")
    obs = df_one_feature.filter(like="obs")
    pred = df_one_feature.filter(like="pred")

    for i in range(len(pred.columns)):
        obs_one_time = obs.filter(like=f"{i + 1:02d}")
        pred_one_time = pred.filter(like=f"{i + 1:02d}")
        score = calculate_metrics_regression(obs=obs_one_time, pred=pred_one_time)
        r2_list.append(score["r2"])
        rmse_list.append(score["rmse"])

    x = np.arange(len(pred.columns))
    x_ticks = x[::4]
    xticklabels_lag = [f"{i + 1}h" for i in x_ticks]

    fig, axs = plt.subplots(2, 1, figsize=(10, 7))  # figsize(width, height)
    # axs.set_title("rmse, r2 plot")
    axs[0].scatter(
        x, rmse_list, label="rmse", c="gray", alpha=1.0, zorder=1.0, s=scatter_size
    )
    # axs2 = axs.twinx()
    axs[0].set_ylabel("rmse", fontsize=label_size)
    axs[0].legend(loc="center left")
    axs[0].grid(which="major", linestyle="-", linewidth="0.5", color="gray")
    axs[0].grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs[0].minorticks_on()
    axs[0].set_xticks(x_ticks)
    axs[0].set_xticklabels(xticklabels_lag) # fontsize=12

    axs[1].scatter(x, r2_list, label="r2", c="b", alpha=1.0, zorder=1.0, s=scatter_size)
    axs[1].set_ylabel("r2", fontsize=label_size)
    axs[1].legend(loc="center left")
    axs[1].grid(which="major", linestyle="-", linewidth="0.5", color="gray")
    axs[1].grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs[1].minorticks_on()
    axs[1].set_xticks(x_ticks)
    axs[1].set_xticklabels(xticklabels_lag) # fontsize=12

    feature_name_fullname = {
        "ap": "atmospheric pressure",
        "wh": "wave height",
        "ws": "wind speed",
        "wp": "wave period",
    }

    fn = feature_name_fullname[feature_name]

    plt.suptitle(f"{port_name} {fn}", fontsize=suptitle_size)
    fig.tight_layout()
    plt.savefig(
        (
            f"{cfg.save_dir}/metrics_timeSeries_{port_name}_{feature_name}_"
            + f"{model_version}_pred[{cfg.pred_hours}].jpg"
        ),
        dpi=200,
    )
    plt.close()
