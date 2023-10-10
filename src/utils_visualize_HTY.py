from typing import Union
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from utils_metrics import calculate_metrics_regression
from utils import is_df_column_sorted_in_timeOrder

import matplotlib.font_manager

FONT_NAME = "Time_New_Roman"
fe = matplotlib.font_manager.FontEntry(
    fname="/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
    name=FONT_NAME,
)
matplotlib.font_manager.fontManager.ttflist.insert(0, fe)
plt.rcParams["font.family"] = FONT_NAME

TYPHOON_TIMES = {  # 상륙 전후 3일로 보는게 좋음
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


def plot_and_save_scatterPlot(
    port_name: str,
    feature_name: str,
    model_version: str,
    df_typhoon: pd.DataFrame,
    df_non_typhoon: pd.DataFrame,
    cfg: OmegaConf,
    save_suffix: str = "",
):
    n_rows = 4
    n_cols = (len(df_typhoon.columns) // 2) // n_rows

    df_typhoon.index = pd.to_datetime(df_typhoon.index)

    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(42, 21)
    )  # figsize(width, height)

    idx = 1
    for row_idx in range(n_rows):
        for col_idx in range(n_cols):
            obs_typhoon = df_typhoon.filter(like=f"obs_{idx:02d}")
            pred_typhoon = df_typhoon.filter(like=f"pred_{idx:02d}")

            obs_non_typhoon = df_non_typhoon.filter(like=f"obs_{idx:02d}")
            pred_non_typhoon = df_non_typhoon.filter(like=f"pred_{idx:02d}")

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
                obs_typhoon,
                pred_typhoon,
                color="red",
                s=10,
                alpha=1.0,
                zorder=10,
            )

            # x, y label setting
            axes[row_idx, col_idx].set_ylabel(
                df_typhoon.columns[idx - 1], fontsize=13
            )

        idx += 1

    plt.suptitle(
        f"{port_name}_{feature_name}_pred[{cfg.pred_hours}]", fontsize=60
    )
    fig.tight_layout()
    plt.savefig(
        (
            f"{cfg.save_dir}/scatterPlot_{port_name}_{feature_name}_{model_version}_"
            + f"pred[{cfg.pred_hours}]{save_suffix}.jpg"
        ),
        # dpi=200,
    )
    plt.close()


def get_obs_pred(
    cfg: OmegaConf,
    df: pd.DataFrame,
    time_idx: int,
    idx_main: int,
    idx_instance: int,
    tide_pred: pd.DataFrame = None,
    gt_TWH: pd.DataFrame = None,
) -> tuple:
    """
    # tide pred는 조석 예측 인공지능모델 결과가 아니라, 조화상수로 예측조위 만든 값임.
    """
    if "TWH" in cfg.exp_name:
        gt_TWH = gt_TWH[gt_TWH.columns[::-1]]  # FIXME: hardcoding

        if idx_main == 0:
            # 밑에서 여러 시간 뽑힌거 하나씩 인덱싱해서 추리니까 일단 다뽑기
            # read TWH prediction result
            obs = gt_TWH.loc[time_idx]  # TWH_gt
            pred_ = (
                df.loc[time_idx].values + tide_pred.loc[time_idx].values
            )  # TWH_pred

            if cfg.merging_each_site_fashion == "row":
                if is_df_column_sorted_in_timeOrder(cfg, obs, is_future=True):
                    idx = [f"pred_{i:02d}_" for i in range(len(obs.columns))]
                else:
                    idx = [
                        f"pred_{i:02d}_"
                        for i in range(len(obs.columns), 0, -1)
                    ]
            else:
                idx = [f"pred_{i:02d}_" for i in range(len(obs))]

            pred = pd.DataFrame(data=pred_, columns=idx)

        else:
            # read residual prediction result
            obs_ = (
                gt_TWH.loc[time_idx].values[idx_instance]
                - tide_pred.loc[time_idx].values[idx_instance]
            )  # residual_obs

            if is_df_column_sorted_in_timeOrder(cfg, gt_TWH, is_future=True):
                idx = [f"pred_{i:02d}_" for i in range(len(gt_TWH.columns))]
            else:
                idx = [
                    f"pred_{i:02d}_" for i in range(len(gt_TWH.columns), 0, -1)
                ]
            obs = pd.Series(data=obs_, index=idx)

            pred = df.loc[time_idx]
            if pred.ndim > 1:
                pred = df.loc[time_idx].iloc[idx_instance]  # residual_pred

    else:
        obs = df.filter(like="obs").loc[time_idx, ::-1]
        pred = df.filter(like="pred").loc[time_idx, ::-1]

    if obs.ndim > 1:
        # select one instane (choose one instance when multiple item is in a same timepoint)
        obs = obs.iloc[idx_instance, :]
        pred = pred.iloc[idx_instance, :]

    assert obs.ndim == 1, "too much instances are here to draw !"

    if not is_df_column_sorted_in_timeOrder(cfg, obs, is_future=True):
        # !!! 이거는 예측자료니깐 현재부터 미래가 되야해서 index 거꾸로 되야함 !
        obs = obs[::-1]
    if not is_df_column_sorted_in_timeOrder(cfg, pred, is_future=True):
        pred = pred[::-1]

    return obs, pred


def draw_timeseries_one_instance_and_save(
    cfg: OmegaConf,
    idx_instance: int,
    nrows: int,
    FIG_SIZE: int,
    num_main_subplot: int,
    df: pd.DataFrame,
    time_idx: pd.DatetimeIndex,
    save_suffix: str,
    feature_name: str,
    x: list,
    Y_RANGE: dict,
    x_ticks: np.ndarray,
    xticklabels_pred: list,
    legend_loc: str,
    X_input: pd.DataFrame,
    xticklabels_lag: list,
    tide_pred: pd.DataFrame = None,
    gt_TWH: pd.DataFrame = None,
) -> None:
    fig, axs = plt.subplots(nrows=nrows, figsize=FIG_SIZE)  # , sharex=True

    for idx_main in range(num_main_subplot):
        obs, pred = get_obs_pred(
            cfg,
            df.filter(like="pred") if "TWH" in cfg.exp_name else df,
            time_idx,
            idx_main,
            idx_instance,
            tide_pred,
            gt_TWH,
        )

        if nrows == 1:
            axs.set_title(
                f"{cfg.station}_{save_suffix} {feature_name} prediction from {time_idx}"
            )
            if "TWH" in cfg.exp_name and idx_main == 0:
                axs.scatter(
                    x,
                    tide_pred.loc[time_idx].iloc[idx_instance],
                    label=f"tide_pred",
                    c="r",
                )
                axs.scatter(x, obs, label=f"{feature_name}_obs", c="k")
                axs.plot(x, pred, label=f"{feature_name}_pred", c="b")
            else:
                axs.scatter(x, obs, label=f"{cfg.pred_feature}_obs", c="k")
                axs.plot(x, pred, label=f"{cfg.pred_feature}_pred", c="b")

            axs.set_ylabel(feature_name)
            if "TWH" in cfg.exp_name:
                axs.set_ylim(Y_RANGE[cfg.pred_feature])
            else:
                axs.set_ylim(Y_RANGE[cfg.pred_feature])
            axs.set_xticks(x_ticks)
            axs.set_xticklabels(xticklabels_pred)  # fontsize=12
            axs.legend(loc=legend_loc)
            axs.grid(
                which="major", linestyle="-", linewidth="0.5", color="gray"
            )
            axs.grid(
                which="minor", linestyle=":", linewidth="0.1", color="black"
            )
            axs.minorticks_on()
        else:
            axs[idx_main].set_title(
                f"{cfg.station}_{save_suffix} {feature_name} prediction from {time_idx}"
            )
            if "TWH" in cfg.exp_name and idx_main == 0:
                axs[idx_main].scatter(
                    x,
                    tide_pred.loc[time_idx].iloc[idx_instance],
                    label=f"tide_pred",
                    c="r",
                )
                axs[idx_main].scatter(
                    x, obs, label=f"{feature_name}_obs", c="k"
                )
                axs[idx_main].plot(
                    x, pred, label=f"{feature_name}_pred", c="b"
                )
            else:
                axs[idx_main].scatter(
                    x, obs, label=f"{cfg.pred_feature}_obs", c="k"
                )
                axs[idx_main].plot(
                    x, pred, label=f"{cfg.pred_feature}_pred", c="b"
                )

            axs[idx_main].set_ylabel(feature_name)
            if "TWH" in cfg.exp_name:
                axs[idx_main].set_ylim(Y_RANGE[cfg.pred_feature][idx_main])
            else:
                axs[idx_main].set_ylim(Y_RANGE[cfg.pred_feature])
            axs[idx_main].set_xticks(x_ticks)
            axs[idx_main].set_xticklabels(xticklabels_pred)  # fontsize=12
            axs[idx_main].legend(loc=legend_loc)
            axs[idx_main].grid(
                which="major", linestyle="-", linewidth="0.5", color="gray"
            )
            axs[idx_main].grid(
                which="minor", linestyle=":", linewidth="0.1", color="black"
            )
            axs[idx_main].minorticks_on()

    x_input = X_input.loc[time_idx, :]
    x_input = x_input.iloc[idx_instance, :]

    # draw x input features each
    if cfg.each_input_feature:
        idx_sub = 0
        x_input_feat = x_input.filter(like=cfg.pred_feature)

        if not is_df_column_sorted_in_timeOrder(cfg, x_input):
            x_input = x_input[::-1]

        if "TWH" in cfg.exp_name:
            x_to_draw = x_input_feat
        else:
            x_to_draw = x_input_feat[1:]

        axs[idx_sub + num_main_subplot].scatter(
            x, x_to_draw, label=f"{cfg.pred_feature}_input", c="k"
        )
        axs[idx_sub + num_main_subplot].set_ylabel(cfg.pred_feature)
        axs[idx_sub + num_main_subplot].set_ylim(Y_RANGE[cfg.pred_feature])
        axs[idx_sub + num_main_subplot].set_xticks(x_ticks)
        axs[idx_sub + num_main_subplot].set_xticklabels(
            xticklabels_lag
        )  # fontsize=12
        axs[idx_sub + num_main_subplot].legend(loc="lower left")
        axs[idx_sub + num_main_subplot].grid(
            which="major", linestyle="-", linewidth="0.5", color="gray"
        )
        axs[idx_sub + num_main_subplot].grid(
            which="minor", linestyle=":", linewidth="0.1", color="black"
        )
        axs[idx_sub + num_main_subplot].minorticks_on()

    elif not cfg.off_drawing_input:
        for idx_sub, feat_str in enumerate(cfg.input_features):
            x_input_feat = x_input.filter(like=feat_str)

            if not is_df_column_sorted_in_timeOrder(cfg, x_input_feat):
                x_input_feat = x_input_feat[::-1]

            if "TWH" in cfg.exp_name:
                x_to_draw = x_input_feat
            else:
                x_to_draw = x_input_feat[1:]

            # axs[i + 1].set_title(f"input ")
            # axs[i + 1].scatter(x, pred, label=f"{feature_name}_pred", c="k")
            axs[idx_sub + num_main_subplot].scatter(
                x, x_to_draw, label=f"{feat_str}_input", c="k"
            )
            axs[idx_sub + num_main_subplot].set_ylabel(feat_str)
            axs[idx_sub + num_main_subplot].set_ylim(Y_RANGE[feat_str])
            axs[idx_sub + num_main_subplot].set_xticks(x_ticks)
            axs[idx_sub + num_main_subplot].set_xticklabels(
                xticklabels_lag
            )  # fontsize=12
            axs[idx_sub + num_main_subplot].legend(loc=legend_loc)
            axs[idx_sub + num_main_subplot].grid(
                which="major", linestyle="-", linewidth="0.5", color="gray"
            )
            axs[idx_sub + num_main_subplot].grid(
                which="minor", linestyle=":", linewidth="0.1", color="black"
            )
            axs[idx_sub + num_main_subplot].minorticks_on()

    plt.tight_layout()
    plt.savefig(
        (
            f"{cfg.save_dir}/{cfg.station}_{feature_name}_{cfg.model_version}_"
            + f"timeSeries_from{time_idx}_pred[{cfg.pred_hours}]_"
            + f"site{idx_instance}_{save_suffix}.jpg"
        ),
        dpi=200,
    )
    plt.close()


def plot_and_save_timeseries(
    cfg: OmegaConf,
    df: pd.DataFrame,
    X_input: pd.DataFrame,
    save_suffix: str = "",
    tide_pred: pd.DataFrame = None,
    gt_TWH: pd.DataFrame = None,
) -> None:
    """FIXME: too specific function!
    아래서 전처리하는 부분을 함수 호출 전에 처리해야지 재사용 가능한 함수를 만들 수 있음 !
    """

    assert len(X_input.columns) > 0, "strange X_input"

    # remove meta data ...
    if sum(["weight_by" in col for col in X_input.columns]) > 0:
        X_input = X_input[
            X_input.columns.drop(list(X_input.filter(regex="weight_by")))
        ]

    if sum(["is_typhoon" in col for col in X_input.columns]) > 0:
        X_input = X_input[
            X_input.columns.drop(list(X_input.filter(regex="is_typhoon")))
        ]

    if "TWH" in cfg.exp_name and cfg.TWH.train_with != "step1Tr":
        # 맨 위 prediction 그리기 + 잔차(해일고) 행
        n_items = len(set([item.split("_")[-1] for item in X_input.columns]))
    else:
        n_items = len(set([item.split("_")[0] for item in X_input.columns]))

    if "TWH" in cfg.exp_name:
        num_main_subplot = 2
    else:
        num_main_subplot = 1

    nrows = n_items + num_main_subplot

    if cfg.off_drawing_input:
        nrows = nrows - n_items

    FIG_SIZE = (10, nrows * 3)
    Y_RANGE = {
        "ap": [950, 1045],
        "wh": [0, 14],
        "ws": [0, 24],
        "wp": [0, 17],
        "riverHeight": [0, 5],
        "residual": [[-1, 10], [-1, 1]],
    }

    legend_loc = "upper center"

    fontsize = 12

    time_indices = df.index
    feature_name = df.columns[0].split("_")[-1]

    if "TWH" in cfg.exp_name:
        if cfg.merging_each_site_fashion == "row":
            x = np.arange(len(df.filter(like="obs").columns))
        else:
            x = np.arange(len(df.columns))
    else:
        x = np.arange(len(df.filter(like="obs").columns))

    x_ticks = x[::4]
    xticklabels_lag = [f"-{i}h" for i in x_ticks[::-1]]
    xticklabels_pred = [f"{i + 1}h" for i in x_ticks]

    for i, time_idx in enumerate(time_indices):
        # 인접한 시간 너무 많이 뽑아봤자 안보니깐 추출 간격 줄임.
        if not i % (len(cfg.pred_hours_decoded[0]) // 2) == 0:
            continue

        num_instance = df.filter(like="obs").loc[time_idx, :].ndim
        assert num_instance > 0, "invalid instance for drawing !"
        for idx_instance in range(num_instance):
            draw_timeseries_one_instance_and_save(
                cfg,
                idx_instance,
                nrows,
                FIG_SIZE,
                num_main_subplot,
                df,
                time_idx,
                save_suffix,
                feature_name,
                x,
                Y_RANGE,
                x_ticks,
                xticklabels_pred,
                legend_loc,
                X_input,
                xticklabels_lag,
                tide_pred=tide_pred,
                gt_TWH=gt_TWH,
            )


def plot_score_per_prediciton_time_barGraph(
    cfg: OmegaConf,
    port_name: str,
    feature_name: str,
    model_version: str,
    best_csv: pd.DataFrame,
    save_suffix: str = "",
):
    scatter_size = 24
    suptitle_size = 20
    label_size = 15
    r2_list = []
    rmse_list = []

    Y_RANGE = {
        "ap": [0, 5],
        "wh": [0, 1],
        "ws": [0, 3],
        "wp": [0, 2],
        "residual": [-1, 1],
    }

    # FIXME 일단은 단일 특징 예측임을 알고 있으니깐 ...
    # for i in range(cfg.num_outputs):
    df_one_feature = best_csv.filter(like=f"{feature_name}")
    obs = df_one_feature.filter(like="obs")
    pred = df_one_feature.filter(like="pred")

    for i in range(len(pred.columns)):
        obs_one_time = obs.filter(like=f"{i + 1:02d}")
        pred_one_time = pred.filter(like=f"{i + 1:02d}")
        score = calculate_metrics_regression(
            obs=obs_one_time, pred=pred_one_time
        )
        r2_list.append(score["r2"])
        rmse_list.append(score["rmse"])

    x = np.arange(len(pred.columns))
    x_ticks = x[::4]
    xticklabels_lag = [f"{i + 1}h" for i in x_ticks]

    fig, axs = plt.subplots(2, 1, figsize=(10, 7))  # figsize(width, height)
    # axs.set_title("rmse, r2 plot")
    axs[0].bar(
        x, rmse_list, label="rmse", color="gray", alpha=1.0, zorder=10.0
    )
    # axs2 = axs.twinx()
    axs[0].set_ylabel("rmse", fontsize=label_size)
    axs[0].set_ylim(Y_RANGE[feature_name])
    axs[0].legend(loc="center left")
    axs[0].grid(which="major", linestyle="-", linewidth="0.5", color="gray")
    axs[0].grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs[0].minorticks_on()
    axs[0].set_xticks(x_ticks)
    axs[0].set_xticklabels(xticklabels_lag)  # fontsize=12

    axs[1].bar(x, r2_list, label="r2", color="b", alpha=1.0)
    axs[1].set_ylabel("r2", fontsize=label_size)
    axs[1].set_ylim([0, 1])
    axs[1].legend(loc="center left")
    axs[1].grid(which="major", linestyle="-", linewidth="0.5", color="gray")
    axs[1].grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs[1].minorticks_on()
    axs[1].set_xticks(x_ticks)
    axs[1].set_xticklabels(xticklabels_lag)  # fontsize=12

    feature_name_fullname = {
        "ap": "atmospheric pressure",
        "wh": "wave height",
        "ws": "wind speed",
        "wp": "wave period",
        "residual": "residual",
    }

    fn = feature_name_fullname[feature_name]

    plt.suptitle(f"{port_name} {fn}", fontsize=suptitle_size)
    fig.tight_layout()
    plt.savefig(
        (
            f"{cfg.save_dir}/metrics_timeSeries_{port_name}_{feature_name}_"
            + f"{model_version}_pred[{cfg.pred_hours}]{save_suffix}.jpg"
        ),
        dpi=200,
    )
    plt.close()


def plot_score_per_prediciton_time_scatter(
    cfg: OmegaConf,
    port_name: str,
    feature_name: str,
    model_version: str,
    best_csv: pd.DataFrame,
    save_suffix: str = "",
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
        score = calculate_metrics_regression(
            obs=obs_one_time, pred=pred_one_time
        )
        r2_list.append(score["r2"])
        rmse_list.append(score["rmse"])

    x = np.arange(len(pred.columns))
    x_ticks = x[::4]
    xticklabels_lag = [f"{i + 1}h" for i in x_ticks]

    fig, axs = plt.subplots(2, 1, figsize=(10, 7))  # figsize(width, height)
    # axs.set_title("rmse, r2 plot")
    axs[0].scatter(
        x,
        rmse_list,
        label="rmse",
        c="gray",
        alpha=1.0,
        zorder=1.0,
        s=scatter_size,
    )
    # axs2 = axs.twinx()
    axs[0].set_ylabel("rmse", fontsize=label_size)
    axs[0].legend(loc="center left")
    axs[0].grid(which="major", linestyle="-", linewidth="0.5", color="gray")
    axs[0].grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs[0].minorticks_on()
    axs[0].set_xticks(x_ticks)
    axs[0].set_xticklabels(xticklabels_lag)  # fontsize=12

    axs[1].scatter(
        x, r2_list, label="r2", c="b", alpha=1.0, zorder=1.0, s=scatter_size
    )
    axs[1].set_ylabel("r2", fontsize=label_size)
    axs[1].legend(loc="center left")
    axs[1].grid(which="major", linestyle="-", linewidth="0.5", color="gray")
    axs[1].grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs[1].minorticks_on()
    axs[1].set_xticks(x_ticks)
    axs[1].set_xticklabels(xticklabels_lag)  # fontsize=12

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
            + f"{model_version}_pred[{cfg.pred_hours}]{save_suffix}.jpg"
        ),
        dpi=200,
    )
    plt.close()


def draw_time_series_input_and_save(
    cfg: OmegaConf,
    data: pd.DataFrame,
    x: np.ndarray = None,
    label_name: str = None,
    save_path: str = None,
    x_ticks: list = None,
    xticklabels: list = None,
    dpi: int = 100,
    dot_size: float = 10,
) -> None:
    ...
    fig, axs = plt.subplots(nrows=1, figsize=(10, 3))  # , sharex=True

    axs.set_title(f"{cfg.station}")
    axs.set_ylabel(label_name)
    axs.scatter(x, data, label=f"{label_name}_input", c="k", s=dot_size)
    # axs.set_ylim(Y_RANGE[cfg.pred_feature])
    axs.set_xticks(x_ticks)
    axs.set_xticklabels(xticklabels)  # fontsize=12

    axs.legend(loc="upper right")
    axs.grid(which="major", linestyle="-", linewidth="0.5", color="gray")
    axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs.minorticks_on()

    plt.tight_layout()
    
    # TODO: save도 따로 함수로 만들까 .. 저장할 개체, 저장 경로, dpi등 조절할게 나름 있는데
    plt.savefig(save_path, dpi=dpi)
    plt.close()


def draw_time_series_twoData_and_save(
    cfg: OmegaConf,
    data_obs: pd.DataFrame,
    data_pred: pd.DataFrame,
    x: np.ndarray = None,
    label_name: str = None,
    save_path: str = None,
    x_ticks: list = None,
    xticklabels: list = None,
    dpi: int = 100,
    dot_size: float = 10,
) -> None:
    fig, axs = plt.subplots(nrows=1, figsize=(10, 3))  # , sharex=True

    axs.set_title(f"{cfg.station}")
    axs.set_ylabel(label_name)
    axs.scatter(x, data_obs, label=f"{label_name}_pred", c="r", s=dot_size)
    axs.plot(x, data_pred, "--ko", label=f"{label_name}_gt", linewidth=dot_size // 4)
    # axs.scatter(x, data_pred, label=f"{label_name}_gt", c="b", s=dot_size)
    # axs.set_ylim(Y_RANGE[cfg.pred_feature])
    axs.set_xticks(x_ticks)
    axs.set_xticklabels(xticklabels)  # fontsize=12

    axs.legend(loc="upper right")
    axs.grid(which="major", linestyle="-", linewidth="0.5", color="gray")
    axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs.minorticks_on()

    plt.tight_layout()
    
    # TODO: save도 따로 함수로 만들까 .. 저장할 개체, 저장 경로, dpi등 조절할게 나름 있는데
    plt.savefig(save_path, dpi=dpi)
    plt.close()


def draw_ourlier_check_time_series_input_and_save(
    cfg: OmegaConf,
    data1: pd.DataFrame,
    data2: pd.DataFrame,
    data3: pd.DataFrame,
    x: np.ndarray = None,
    label_name: str = None,
    save_path: str = None,
    x_ticks: list = None,
    xticklabels: list = None,
    dpi: int = 100,
    dot_size: float = 10,
) -> None:
    ...
    fig, axs = plt.subplots(nrows=1, figsize=(10, 3))  # , sharex=True

    axs.set_title(f"{cfg.station}")
    axs.set_ylabel(label_name)
    axs.scatter(x, data1, label=f"{data1.name}", c="k", s=dot_size)
    axs.scatter(x, data2, label=f"{data2.name}", c="b", s=dot_size)
    axs.scatter(x, data3, label=f"{data3.name}", c="g", s=dot_size)

    # axs.set_ylim(Y_RANGE[cfg.pred_feature])
    axs.set_xticks(x_ticks)
    axs.set_xticklabels(xticklabels)  # fontsize=12

    axs.legend(loc="upper right")
    axs.grid(which="major", linestyle="-", linewidth="0.5", color="gray")
    axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs.minorticks_on()

    plt.tight_layout()
    
    # TODO: save도 따로 함수로 만들까 .. 저장할 개체, 저장 경로, dpi등 조절할게 나름 있는데
    plt.savefig(save_path, dpi=dpi)
    plt.close()
