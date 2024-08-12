from typing import List, Union
import os
import sys
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.font_manager
import folium
import asyncio

sys.path.append("/home/sdh/HTY")
from data.recorded_dates import TYPHOON, TOHT, METEO
from omegaconf import OmegaConf
from utils_metrics import calculate_metrics_regression
from utils import is_df_column_sorted_in_timeOrder
from folium import utilities
from pyppeteer import launch
from mpl_toolkits.basemap import Basemap


FONT_NAME = "Time_New_Roman"
fe = matplotlib.font_manager.FontEntry(
    # fname="/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
    fname="/usr/share/fonts/nanum/NanumGothic.ttf",
    name=FONT_NAME,
)
matplotlib.font_manager.fontManager.ttflist.insert(0, fe)
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.family"] = FONT_NAME


def draw_timeseries_plots(cfg: OmegaConf, obs_pred_allCV: pd.DataFrame):
    from utils_visualize import draw_time_series_data_and_save

    x_name = [f"{i}h" for i in range(1, cfg.pred_len + 1)]

    def draw_one_type(
        times: list, str_event: str, save_path: str, exp_name: str = None
    ):
        itsct = obs_pred_allCV.index.intersection(times)

        if itsct is None or len(itsct) == 0:
            return

        for time_idx in itsct:
            obs = obs_pred_allCV.filter(like="obs").loc[time_idx]
            infer = obs_pred_allCV.filter(like="infer").loc[time_idx]

            if exp_name is not None:
                save_fileName = f"{save_path}/timeSeries_{cfg.station}_{str_event}_{time_idx}_{exp_name}.png"
            else:
                save_fileName = (
                    f"{save_path}/timeSeries_{cfg.station}_{str_event}_{time_idx}.png"
                )

            # visualize the specified timepoints
            draw_time_series_data_and_save(
                data1=obs,
                data2=infer,
                x=x_name,
                label_name1="obs",
                label_name2="pred",
                save_path=save_fileName,
            )

    # 태풍 시기 이미지 추출
    save_path = f"./results/{cfg.exp_name}"
    if not os.path.exists(save_path):
        os.makedirs(save_path)

    for period in TYPHOON:
        date_range = pd.date_range(start=period[0], end=period[1], freq="H")
        draw_one_type(date_range, "typhoon", save_path)

    # 대표 case이미지 추출
    if cfg.station == "Incheon":
        sample_typhoon = pd.to_datetime(
            ["2022-09-06 09:00:00", "2022-09-05 09:00:00", "2022-09-05 21:00:00"]
        )
        sample_meteo = pd.to_datetime(["2022-03-26 04:00:00", "2022-11-13 20:00:00"])
        sample_toht = pd.to_datetime(["2022-08-11 04:00:00", "2022-08-13 00:00:00"])
        sample_normal = pd.to_datetime(["2022-01-12 00:00:00", "2022-03-01 17:00:00"])
    elif cfg.station == "Janghang":
        sample_typhoon = pd.to_datetime(["2022-09-05 09:00:00", "2022-09-06 00:00:00"])
        sample_meteo = pd.to_datetime(["2022-03-26 04:00:00", "2022-11-13 20:00:00"])
        sample_toht = pd.to_datetime(
            ["2022-08-11 04:00:00", "2022-08-13 00:00:00"]
        )  # 결측때문에 안돌아갈거임
        sample_normal = pd.to_datetime(["2022-01-12 00:00:00", "2022-03-01 17:00:00"])
    elif cfg.station == "Tongyeong":
        sample_typhoon = pd.to_datetime(["2022-09-06 02:00:00", "2022-09-05 13:00:00"])
        sample_meteo = pd.to_datetime(["2022-11-13 00:00:00", "2022-11-13 04:00:00"])
        sample_toht = pd.to_datetime(["2022-08-11 04:00:00", "2022-08-12 00:00:00"])
        sample_normal = pd.to_datetime(["2022-01-01 00:00:00", "2022-03-01 12:00:00"])

    save_path_common = f"./results/pred_TS_allExp"
    if not os.path.exists(save_path_common):
        os.makedirs(save_path_common)

    draw_one_type(sample_typhoon, "typhoon", save_path_common, cfg.exp_name)
    draw_one_type(sample_meteo, "meteo", save_path_common, cfg.exp_name)
    draw_one_type(sample_toht, "toht", save_path_common, cfg.exp_name)
    draw_one_type(sample_normal, "normal", save_path_common, cfg.exp_name)


def draw_tr_val_curve(cfg: OmegaConf, record: dict) -> None:
    line_width = 5
    font_size = 20
    legend_size = 18
    tick_size = 20
    weight = "bold"
    legend_loc = "upper right"

    fig, ax = plt.subplots(figsize=(13, 7), ncols=1, nrows=2, sharex=True)

    ax[0].plot(record["loss_tr"], label="train_loss", linewidth=line_width)
    ax[0].plot(record["loss_val"], label="val_loss", linewidth=line_width)
    # ax[2].plot(record["metric_tr"],label='val_score')
    ax[1].plot(record["metric_val"], label="val_score", linewidth=line_width)

    ax[0].set_ylabel("loss", fontsize=font_size, weight=weight)
    ax[0].yaxis.label.set_color("black")
    ax[0].legend(prop={"size": legend_size, "weight": weight}, loc=legend_loc)
    ax[0].yaxis.set_tick_params(labelsize=tick_size)

    ax[1].set_xlabel("epoch", fontsize=font_size, weight=weight)
    ax[1].set_ylabel("metric", fontsize=font_size, weight=weight)
    ax[1].yaxis.label.set_color("blue")
    ax[1].legend(prop={"size": legend_size, "weight": weight}, loc=legend_loc)
    ax[1].yaxis.set_tick_params(labelsize=tick_size)
    ax[1].xaxis.set_tick_params(labelsize=tick_size)

    plt.savefig(
        f"{cfg.params_save_dir}/loss_metric_plot.jpg",
    )
    plt.close()


def autocorrelation_plot(cfg: OmegaConf):
    def acf_plot(
        data: pd.Series,
        NUM_LAGS: int = 24,
        P_VALUE: float = 0.05,
        save_path: str = "./default_image_name.jpg",
    ):
        from statsmodels.graphics.tsaplots import plot_acf

        series = pd.Series(data.values)
        for i in range(0, NUM_LAGS):
            print(f"lag at {i}'s autocorrelation = ", round(series.autocorr(lag=i), 2))
            scatter = pd.DataFrame()
            scatter["lags"] = [i for i in range(1, NUM_LAGS + 1)]
            scatter["autocorrelation"] = [
                series.autocorr(lag=i) for i in range(1, NUM_LAGS + 1)
            ]

        fig = plot_acf(data, lags=NUM_LAGS, alpha=P_VALUE)
        plt.xlabel(f"Lag at k (0 to {NUM_LAGS})")
        plt.ylabel("lag at k's autocorrelation")
        plt.scatter(
            x=scatter["lags"],
            y=scatter["autocorrelation"],
            edgecolors="red",
            linewidth=1,
            s=200,
            alpha=0.5,
        )
        plt.savefig(save_path, dpi=100)
        plt.close()

    obs = joblib.load(
        f"/home/sdh/HTY/data/processed/{cfg.station}_lag6_predict_TyphoonV2.pkl"
    )["y"]
    obs_select = obs.filter(like="riverHeight2")

    acf_plot(
        # df_whole.filter(like="residual_gt").iloc[:, 0].dropna(),
        obs_select.iloc[:, 0].dropna(),
        save_path=(
            f"results/step4_weightThresh30_typhoonV2/autocorrelation/"
            + f"autocorrelation_{cfg.station}_riverHeight02.jpg"
        ),
    )


def plot_model_out_with_obs_paper_version_janghang_riverHeight(
    twh_gt: pd.DataFrame,
    twh_infer: pd.DataFrame,
    residual_gt: pd.DataFrame = None,
    residual_infer: pd.DataFrame = None,
    x: np.ndarray = None,
    x_ticks: list = None,
    xticklabels: list = None,
    xtick_rotation: int = 0,
    title: str = "",
    y_range_tide: list = None,
    y_range_riverHeight1: list = None,
    y_range_riverHeight2: list = None,
    label_name1: str = None,
    label_name2: str = None,
    label_fontsize: int = 15,
    data_riverHeight1: list = None,
    data_riverHeight2: list = None,
    figsize: tuple = (10, 3),
    draw_legend: bool = True,
    legend_bbox_to_anchor: tuple = (0.5, 1.04),
    legend_ncols: int = 1,
    legend_mode: str = None,
    legend_loc: str = "center left",
    legend_fontsize: int = 15,
    save_path: str = "./default_image_name.jpg",
) -> None:
    # interpolation quality check
    fig, axs = plt.subplots(nrows=3, figsize=figsize)

    # TWH, TWH_ai, residual, residual_ai
    axs[0].set_title(title)
    axs[0].scatter(
        x, twh_gt, label="TWH_obs", c="k", alpha=0.7, zorder=0.1, s=8
    )  # 관측 총수위
    axs[0].plot(x, twh_infer, label="TWH_AI", c="gray")  # AI 총수위
    axs[0].scatter(
        x, residual_gt, label="residual_obs", c="r", alpha=0.7, zorder=0.1, s=8
    )  # 관측 잔차
    axs[0].plot(x, residual_infer, label="residual_AI", c="pink")  # AI 잔차
    axs[0].set_ylabel("Tide (cm)")
    axs[0].legend(
        bbox_to_anchor=legend_bbox_to_anchor,
        loc=legend_loc,
        ncol=4,
        mode=legend_mode,
        fontsize=legend_fontsize,
    )
    axs[0].set_ylim(y_range_tide)
    axs[0].tick_params(axis="both", labelsize=label_fontsize)
    axs[0].grid(which="major", linestyle="-", linewidth="0.5", color="gray")
    axs[0].grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs[0].minorticks_on()
    axs[0].set_xticks(x_ticks)
    axs[0].set_xticklabels([])  # fontsize=12

    # wave height, wind speed
    # axs[1].set_title(f"wind speed, wave height")
    axs[1].scatter(
        x,
        data_riverHeight1,
        label="river height_청양군(백제보상)",
        c="k",
        alpha=0.7,
        zorder=0.1,
        s=8,
    )  # 풍속
    axs[1].set_ylim(y_range_riverHeight1)
    axs[1].set_ylabel("River height (cm)")
    axs[1].legend(
        bbox_to_anchor=legend_bbox_to_anchor,
        loc=legend_loc,
        ncol=1,
        mode=legend_mode,
        fontsize=legend_fontsize,
    )
    axs[1].tick_params(axis="both", labelsize=label_fontsize)
    axs[1].grid(which="major", linestyle="-", linewidth="0.5", color="gray")
    axs[1].grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs[1].minorticks_on()
    axs[1].set_xticks(x_ticks)
    axs[1].set_xticklabels([])  # fontsize=12

    # ap
    # axs[2].set_title("Atmospheric pressure")
    axs[2].scatter(
        x, data_riverHeight2, label="river height_서천군(옥포리)", c="k", s=8
    )
    axs[2].set_ylabel("River height (cm)")
    axs[2].legend(
        bbox_to_anchor=legend_bbox_to_anchor,
        loc=legend_loc,
        ncol=1,
        mode=legend_mode,
        fontsize=legend_fontsize,
    )
    axs[2].set_ylim(y_range_riverHeight2)
    axs[2].tick_params(axis="both", labelsize=label_fontsize)
    axs[2].grid(which="major", linestyle="-", linewidth="0.5", color="gray")
    axs[2].grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs[2].minorticks_on()
    axs[2].set_xticks(x_ticks)
    axs[2].set_xticklabels(xticklabels, rotation=xtick_rotation)  # fontsize=12
    # axs.set_xticklabels(
    #     xticklabels,
    #     fontsize=xtick_fontsize,
    #     rotation=xtick_rotation,
    #     fontweight=fontweight,
    # )
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()


def plot_model_out_with_obs_paper_version(
    twh_gt: pd.DataFrame,
    twh_infer: pd.DataFrame,
    residual_gt: pd.DataFrame = None,
    residual_infer: pd.DataFrame = None,
    x: np.ndarray = None,
    x_ticks: list = None,
    xticklabels: list = None,
    xtick_rotation: int = 0,
    title: str = "",
    y_range_tide: list = None,
    y_range_wh: list = None,
    y_range_ws: list = None,
    y_range_ap: list = None,
    label_fontsize: int = 15,
    data_ws: list = None,
    data_wh: list = None,
    data_ap: list = None,
    figsize: tuple = (10, 3),
    legend_bbox_to_anchor: tuple = (0.5, 1.04),
    legend_ncols: int = 1,
    legend_mode: str = None,
    legend_loc: str = "center left",
    legend_fontsize: int = 15,
    save_path: str = "./default_image_name.jpg",
) -> None:
    # interpolation quality check
    fig, axs = plt.subplots(nrows=3, figsize=figsize)

    # TWH, TWH_ai, residual, residual_ai
    axs[0].set_title(title)
    axs[0].scatter(
        x, twh_gt, label="TWH_obs", c="k", alpha=0.7, zorder=0.1, s=8
    )  # 관측 총수위
    axs[0].plot(x, twh_infer, label="TWH_AI", c="gray")  # AI 총수위
    axs[0].scatter(
        x, residual_gt, label="residual_obs", c="r", alpha=0.7, zorder=0.1, s=8
    )  # 관측 잔차
    axs[0].plot(x, residual_infer, label="residual_AI", c="pink")  # AI 잔차
    axs[0].set_ylabel("Tide (cm)")
    axs[0].legend(
        bbox_to_anchor=legend_bbox_to_anchor,
        loc=legend_loc,
        ncol=4,
        mode=legend_mode,
        fontsize=legend_fontsize,
    )
    axs[0].set_ylim(y_range_tide)
    axs[0].tick_params(axis="both", labelsize=label_fontsize)
    axs[0].grid(which="major", linestyle="-", linewidth="0.5", color="gray")
    axs[0].grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs[0].minorticks_on()
    axs[0].set_xticks(x_ticks)
    axs[0].set_xticklabels([])  # fontsize=12

    # wave height, wind speed
    # axs[1].set_title(f"wind speed, wave height")
    axs1_2 = axs[1].twinx()
    axs[1].scatter(
        x, data_ws, label="wind speed", c="k", alpha=0.7, zorder=0.1, s=8
    )  # 풍속
    axs1_2.scatter(
        x, data_wh, label="wave height", c="b", alpha=1.0, zorder=2.0, s=8
    )  # 파고
    axs1_2.set_ylabel("Wave height (cm)")
    # axs1_2.legend(loc="upper right")

    axs1_2.set_ylim(y_range_wh)
    axs[1].set_ylim(y_range_ws)
    axs[1].set_ylabel("Wind speed (m/s)")

    # added these three lines
    lines1, labels1 = axs[1].get_legend_handles_labels()
    lines2, labels2 = axs1_2.get_legend_handles_labels()
    axs[1].legend(
        lines1 + lines2,
        labels1 + labels2,
        bbox_to_anchor=legend_bbox_to_anchor,
        loc=legend_loc,
        ncol=legend_ncols,
        mode=legend_mode,
        fontsize=legend_fontsize,
    ).set_zorder(20)
    axs[1].tick_params(axis="both", labelsize=label_fontsize)
    axs[1].grid(which="major", linestyle="-", linewidth="0.5", color="gray")
    axs[1].grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs[1].minorticks_on()
    axs[1].set_xticks(x_ticks)
    axs[1].set_xticklabels([])  # fontsize=12

    # ap
    # axs[2].set_title("Atmospheric pressure")
    axs[2].scatter(x, data_ap, label="Atmospheric pressure", c="k", s=8)
    axs[2].set_ylabel("Atmospheric pressure (hPa)")
    axs[2].legend(
        bbox_to_anchor=legend_bbox_to_anchor,
        loc=legend_loc,
        ncol=1,
        mode=legend_mode,
        fontsize=legend_fontsize,
    )
    axs[2].set_ylim(y_range_ap)
    axs[2].tick_params(axis="both", labelsize=label_fontsize)
    axs[2].grid(which="major", linestyle="-", linewidth="0.5", color="gray")
    axs[2].grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs[2].minorticks_on()
    axs[2].set_xticks(x_ticks)
    axs[2].set_xticklabels(xticklabels, rotation=xtick_rotation)  # fontsize=12
    # axs.set_xticklabels(
    #     xticklabels,
    #     fontsize=xtick_fontsize,
    #     rotation=xtick_rotation,
    #     fontweight=fontweight,
    # )
    plt.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()


def draw_time_series_data_as_twinX_and_save(
    data1: pd.DataFrame,
    data2: pd.DataFrame,
    x: np.ndarray = None,
    title: str = "",
    is_twin_x: bool = False,
    x_label_name: str = None,
    y_label_name: str = None,
    y_label_name1: str = None,
    y_label_name2: str = None,
    label_font_size: int = 10,
    figsize: tuple = (10, 3),
    draw_legend: bool = True,
    legend_name1: str = None,
    legend_name2: str = None,
    legend_bbox_to_anchor: tuple = (0.5, 1.04),
    legend_ncols: int = 1,
    legend_mode: str = None,
    legend_loc: str = "center left",
    legend_fontsize: int = 15,
    x_ticks: list = None,
    xticklabels: list = None,
    dpi: int = 100,
    dot_size: float = 10,
    zorder_plot: int = 0,
    zorder_scatter: int = 0,
    y_range: list = None,
    suptitle: str = "",
    suptitle_size: int = 10,
    scatter_color1: str = "b",
    scatter_color2: str = "grean",
    scatter_marker1: str = "d",
    scatter_marker2: str = "X",
    save_path: str = "./default_image_name.jpg",
) -> None:
    fig, axs = plt.subplots(nrows=1, figsize=figsize)  # , sharex=True

    # axs.set_title(title)
    axs.set_xlabel(x_label_name)
    axs.set_ylabel(y_label_name)

    axs.scatter(
        x,
        data1,
        label=f"{legend_name1}",
        c=scatter_color1,
        s=dot_size,
        marker=scatter_marker1,
        zorder=zorder_scatter,
    )
    axs.set_ylabel(y_label_name1, fontsize=label_font_size)

    if is_twin_x:
        axs2 = axs.twinx()
        axs2.scatter(
            x,
            data2,
            label=f"{legend_name2}",
            c=scatter_color2,
            s=dot_size,
            marker=scatter_marker2,
            zorder=zorder_scatter,
        )
        axs2.set_ylabel(y_label_name2, fontsize=label_font_size)

    if y_range is not None:
        axs.set_ylim(y_range)

    if x_ticks is not None:
        axs.set_xticks(x_ticks)

    if xticklabels is not None:
        axs.set_xticklabels(xticklabels)  # fontsize=12

    if draw_legend:
        # added these three lines
        lines1, labels1 = axs.get_legend_handles_labels()
        if is_twin_x:
            lines2, labels2 = axs2.get_legend_handles_labels()
        else:
            lines2 = []
            labels2 = []

        axs.legend(
            lines1 + lines2,
            labels1 + labels2,
            bbox_to_anchor=legend_bbox_to_anchor,
            loc=legend_loc,
            ncol=legend_ncols,
            mode=legend_mode,
            fontsize=legend_fontsize,
        ).set_zorder(20)

    axs.grid(which="major", linestyle="-", linewidth="1.", color="gray")
    axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs.minorticks_on()

    plt.suptitle(suptitle, fontsize=suptitle_size)
    plt.tight_layout()

    # TODO save도 따로 함수로 만들까 .. 저장할 개체, 저장 경로, dpi등 조절할게 나름 있는데
    plt.savefig(save_path, dpi=dpi)
    plt.close()


def plot_and_save_scatterPlot(
    data1,
    data2,
    fig_size: tuple = (10, 10),
    scatter_color: str = "gray",
    scatter_size: int = 10,
    scatter_alpha: float = 1.0,
    scatter_zorder: int = 10,
    font_weight: str = "bold",
    font_size: int = 10,
    title: str = "",
    title_fontSize: int = 10,
    ylabel: str = "",
    tick_size: int = 10,
    legend_size: int = 10,
    legend_weight: str = "bold",
    legend_loc: str = "lower right",
    save_path: str = "./image.jpg",
):
    fig, axes = plt.subplots(1, 1, figsize=fig_size)  # figsize(width, height)

    axes.scatter(
        data1,
        data2,
        color=scatter_color,
        s=scatter_size,
        alpha=scatter_alpha,
        zorder=scatter_zorder,
    )

    # base red line
    axes.plot(axes.get_xlim(), axes.get_ylim(), "r", lw=1, alpha=1.0)

    axes.set_ylabel(ylabel, fontsize=font_size, weight=font_weight)
    axes.set_title(title, fontsize=title_fontSize, weight=font_weight)

    axes.xaxis.set_tick_params(labelsize=tick_size)
    axes.yaxis.set_tick_params(labelsize=tick_size)

    fig.tight_layout()
    plt.savefig(save_path, dpi=100)
    plt.close()


def draw_pcolormesh_map_using_mplToolkits(
    lon,
    lat,
    data,
    font_weight: str = "bold",
    font_size: int = 10,
    title: str = "",
    title_fontSize: int = 10,
    colors: List[tuple] = [],
    legend_size: int = 10,
    legend_weight: str = "bold",
    legend_loc: str = "lower right",
    cbar_label: str = "",
    cbar_min: int = 0,
    cbar_max: int = 50,
    cbar_fraction: float = 0.025,
    cbar_pad: float = 0.02,
    save_path: str = "./image.jpg",
) -> None:
    plt.ioff()
    fig, ax = plt.subplots(nrows=1, ncols=1, dpi=100, figsize=(15, 30))
    ax = plt.gca()
    m = Basemap(
        projection="merc",
        lat_0=37.35,
        lon_0=126.58,
        resolution="l",
        llcrnrlat=31,
        urcrnrlat=39.0,
        llcrnrlon=122,
        urcrnrlon=133,
    )  # peninsula boundary
    m.drawcoastlines()
    m.drawcountries()
    m.drawmapboundary()

    # draw pcolormesh
    x, y = m(lon, lat)

    # x = linspace(0, map.urcrnrx, data.shape[1])
    # y = linspace(0, map.urcrnry, data.shape[0])

    # xx, yy = np.meshgrid(x, y)
    # m.pcolormesh(xx, yy, data)
    pcm = m.pcolormesh(x, y, data)

    ax.set_title(title, fontsize=title_fontSize)
    ax.legend(prop={"size": legend_size, "weight": legend_weight}, loc=legend_loc)
    # plt.scatter(x2,y2, c=perf_spot[:,1], s=1)  # draw MSE

    cbar = fig.colorbar(pcm, ax=ax, fraction=cbar_fraction, pad=cbar_pad)
    cbar.set_label(cbar_label, weight=font_weight, fontsize=font_size)
    plt.clim(cbar_min, cbar_max)
    fig.savefig(save_path, bbox_inches="tight")  # plt.show()
    plt.close()


def draw_scatter_map_using_mplToolkits(
    lon,
    lat,
    title: str = "",
    title_fontSize: int = 10,
    colors: List[tuple] = [],
    legend_size: int = 10,
    legend_weight: str = "bold",
    legend_loc: str = "lower right",
    save_path: str = "./image.jpg",
) -> None:
    plt.ioff()
    fig, ax = plt.subplots(nrows=1, ncols=1, dpi=100, figsize=(15, 30))
    ax = plt.gca()
    m = Basemap(
        projection="merc",
        lat_0=37.35,
        lon_0=126.58,
        resolution="l",
        llcrnrlat=31,
        urcrnrlat=39.0,
        llcrnrlon=122,
        urcrnrlon=133,
    )  # peninsula boundary
    m.drawcoastlines()
    m.drawcountries()
    m.drawmapboundary()

    x1, y1 = m(lon, lat)  # lon lat 순서로 그려야함
    im1 = m.scatter(
        x1, y1, marker="o", color=colors, s=2, label="observation"
    )  # draw MSE

    ax.set_title(title, fontsize=title_fontSize)
    ax.legend(prop={"size": legend_size, "weight": legend_weight}, loc=legend_loc)
    # plt.scatter(x2,y2, c=perf_spot[:,1], s=1)  # draw MSE
    fig.savefig(save_path, bbox_inches="tight")  # plt.show()
    plt.close()


# 만든 지도를 png파일로 캡쳐해서 저장하는 함수
async def map_to_png(save_name: str, map: object) -> None:
    html = map.get_root().render()
    browser = await launch(headless=True)

    page = await browser.newPage()  # linux는 여기서 안되는거같네 .. ?
    with utilities.temp_html_filepath(html) as fname:
        await page.goto("file://{path}".format(path=fname))

    img_data = await page.screenshot(
        {
            "path": f"{save_name}",
            "fullPage": "true",
        }
    )
    await browser.close()


def draw_map(save_path: str, lat: np.ndarray, lon: np.ndarray) -> None:
    myMap = folium.Map(location=[36.85, 127.07], zoom_start=6, tiles="Stamen Terrain")
    for lat, lon in zip(lat, lon):
        # folium.Marker([lat, lon], icon=folium.Icon(color='red')
        #               ).add_to(myMap)
        folium.Circle(
            [lat, lon],
            radius=10_000,
            fill_color="red",
            fill_opacity=1.0,
            color="black",
            weight=1,
        ).add_to(myMap)
    # folium.CircleMarker([36.472, 127.00],
    #                     radius=100,
    #                     color='blue',
    #                     filter = 'skyblue'
    #                     ).add_to(myMap)

    myMap.save(f"{save_path[:-4]}.html")
    asyncio.run(map_to_png(save_path, myMap))
    # img_data = myMap._to_png(5)
    # img = Image.open(io.BytesIO(img_data))
    # img.save("image.png")


def get_obs_pred(
    cfg: OmegaConf,
    df: pd.DataFrame,
    time_idx: int,
    idx_main: int,
    idx_instance: int,
    tidePred: pd.DataFrame = None,
    gt_TWH: pd.DataFrame = None,
) -> tuple:
    """
    # tide pred는 조석 예측 인공지능모델 결과가 아니라, 조화상수로 예측조위 만든 값임.
    """
    if "reproduce" in cfg.exp_name:
        gt_TWH = gt_TWH[gt_TWH.columns[::-1]]  # FIXME hardcoding

        if idx_main == 0:
            # 밑에서 여러 시간 뽑힌거 하나씩 인덱싱해서 추리니까 일단 다뽑기
            # read TWH prediction result
            obs = gt_TWH.loc[time_idx]  # TWH_gt
            pred_ = df.loc[time_idx].values + tidePred.loc[time_idx].values  # TWH_pred
            idx = [f"pred_{i:02d}_" for i in range(len(obs))]

            pred = pd.DataFrame(data=pred_, columns=idx)

        else:
            # read residual prediction result
            obs_ = (
                gt_TWH.loc[time_idx].values[idx_instance]
                - tidePred.loc[time_idx].values[idx_instance]
            )  # residual_obs

            if is_df_column_sorted_in_timeOrder(cfg, gt_TWH, is_future=True):
                idx = [f"pred_{i:02d}_" for i in range(len(gt_TWH.columns))]
            else:
                idx = [f"pred_{i:02d}_" for i in range(len(gt_TWH.columns), 0, -1)]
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
    tidePred: pd.DataFrame = None,
    gt_TWH: pd.DataFrame = None,
) -> None:
    fig, axs = plt.subplots(nrows=nrows, figsize=FIG_SIZE)  # , sharex=True

    for idx_main in range(num_main_subplot):
        obs, pred = get_obs_pred(
            cfg,
            df.filter(like="pred") if "reproduce" in cfg.exp_name else df,
            time_idx,
            idx_main,
            idx_instance,
            tidePred,
            gt_TWH,
        )

        if nrows == 1:
            axs.set_title(
                f"{cfg.station}_{save_suffix} {feature_name} prediction from {time_idx}"
            )
            if "reproduce" in cfg.exp_name and idx_main == 0:
                axs.scatter(
                    x,
                    tidePred.loc[time_idx].iloc[idx_instance],
                    label=f"tidePred",
                    c="r",
                )
                axs.scatter(x, obs, label=f"{feature_name}_obs", c="k")
                axs.plot(x, pred, label=f"{feature_name}_pred", c="b")
            else:
                axs.scatter(x, obs, label=f"{cfg.infer_feature}_obs", c="k")
                axs.plot(x, pred, label=f"{cfg.infer_feature}_pred", c="b")

            axs.set_ylabel(feature_name)
            if "reproduce" in cfg.exp_name:
                axs.set_ylim(Y_RANGE[cfg.infer_feature])
            else:
                axs.set_ylim(Y_RANGE[cfg.infer_feature])
            axs.set_xticks(x_ticks)
            axs.set_xticklabels(xticklabels_pred)  # fontsize=12
            axs.legend(loc=legend_loc)
            axs.grid(which="major", linestyle="-", linewidth="1.", color="gray")
            axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
            axs.minorticks_on()
        else:
            axs[idx_main].set_title(
                f"{cfg.station}_{save_suffix} {feature_name} prediction from {time_idx}"
            )
            if "reproduce" in cfg.exp_name and idx_main == 0:
                axs[idx_main].scatter(
                    x,
                    tidePred.loc[time_idx].iloc[idx_instance],
                    label=f"tidePred",
                    c="r",
                )
                axs[idx_main].scatter(x, obs, label=f"{feature_name}_obs", c="k")
                axs[idx_main].plot(x, pred, label=f"{feature_name}_pred", c="b")
            else:
                axs[idx_main].scatter(x, obs, label=f"{cfg.infer_feature}_obs", c="k")
                axs[idx_main].plot(x, pred, label=f"{cfg.infer_feature}_pred", c="b")

            axs[idx_main].set_ylabel(feature_name)
            if "reproduce" in cfg.exp_name:
                axs[idx_main].set_ylim(Y_RANGE[cfg.infer_feature][idx_main])
            else:
                axs[idx_main].set_ylim(Y_RANGE[cfg.infer_feature])
            axs[idx_main].set_xticks(x_ticks)
            axs[idx_main].set_xticklabels(xticklabels_pred)  # fontsize=12
            axs[idx_main].legend(loc=legend_loc)
            axs[idx_main].grid(
                which="major", linestyle="-", linewidth="1.", color="gray"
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
        x_input_feat = x_input.filter(like=cfg.infer_feature)

        if not is_df_column_sorted_in_timeOrder(cfg, x_input):
            x_input = x_input[::-1]

        if "reproduce" in cfg.exp_name:
            x_to_draw = x_input_feat
        else:
            x_to_draw = x_input_feat[1:]

        axs[idx_sub + num_main_subplot].scatter(
            x, x_to_draw, label=f"{cfg.infer_feature}_input", c="k"
        )
        axs[idx_sub + num_main_subplot].set_ylabel(cfg.infer_feature)
        axs[idx_sub + num_main_subplot].set_ylim(Y_RANGE[cfg.infer_feature])
        axs[idx_sub + num_main_subplot].set_xticks(x_ticks)
        axs[idx_sub + num_main_subplot].set_xticklabels(xticklabels_lag)  # fontsize=12
        axs[idx_sub + num_main_subplot].legend(loc="lower left")
        axs[idx_sub + num_main_subplot].grid(
            which="major", linestyle="-", linewidth="1.", color="gray"
        )
        axs[idx_sub + num_main_subplot].grid(
            which="minor", linestyle=":", linewidth="0.1", color="black"
        )
        axs[idx_sub + num_main_subplot].minorticks_on()

    elif cfg.draw_input:
        for idx_sub, feat_str in enumerate(cfg.input_features):
            x_input_feat = x_input.filter(like=feat_str)

            if not is_df_column_sorted_in_timeOrder(cfg, x_input_feat):
                x_input_feat = x_input_feat[::-1]

            if "reproduce" in cfg.exp_name:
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
                which="major", linestyle="-", linewidth="1.", color="gray"
            )
            axs[idx_sub + num_main_subplot].grid(
                which="minor", linestyle=":", linewidth="0.1", color="black"
            )
            axs[idx_sub + num_main_subplot].minorticks_on()

    plt.tight_layout()
    plt.savefig(
        (
            f"{cfg.save_dir}/{cfg.station}_{feature_name}_"
            + f"timeSeries_from{time_idx}_pred[{cfg.infer_hours}]_"
            + f"site{idx_instance}_{save_suffix}.jpg"
        ),
        dpi=200,
    )
    plt.close()


def plot_3bar_graph_and_save(
    x_labels: list,
    data1: list,
    data2: list,
    data3: list,
    data1_label: str = "",
    data2_label: str = "",
    data3_label: str = "",
    ylabel: str = "",
    title: str = "",
    bar_width: float = 0.35,  # the width of the bars
    save_path: str = "./default_image_name.jpg",
    dpi: int = 100,
    legend_loc: str = "upper left",
) -> None:
    x = np.arange(len(x_labels))  # the label locations

    fig, ax = plt.subplots()
    rects1 = ax.bar(x - bar_width * 1.5, data1, bar_width, label=data1_label)
    rects2 = ax.bar(x + bar_width * 0, data2, bar_width, label=data2_label)
    rects3 = ax.bar(x + bar_width * 1.5, data3, bar_width, label=data3_label)

    # Add some text for labels, title and custom x-axis tick labels, etc.
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels)
    ax.legend(loc=legend_loc)

    def autolabel(rects):
        """Attach a text label above each bar in *rects*, displaying its height."""
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height :.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),  # 3 points vertical offset
                textcoords="offset points",
                ha="center",
                va="bottom",
            )

    autolabel(rects1)
    autolabel(rects2)
    autolabel(rects3)

    fig.tight_layout()
    plt.savefig(save_path, dpi=dpi)
    plt.close()


def plot_2barGraph(
    x: list,
    data: list,
    data2: list,
    data_label1: str = "",
    data_label2: str = "",
    y_label: str = "???",
    figsize: tuple = (10, 7),
    subplot_share_X: bool = True,
    fontweight: str = "bold",
    color_data1: str = "black",
    color_data2: str = "black",
    bar_width: float = 0.35,  # the width of the bars
    annotate_bar_label: bool = False,
    annotate_fontsize: int = 10,
    legend_bbox_to_anchor: tuple = (0.0, 1.04),
    legend_ncols: int = 2,
    legend_mode: str = "expand",
    legend_loc: str = "center left",
    legend_fontsize: int = 15,
    x_ticks: list = None,
    xticklabels: list = None,
    xtick_fontsize: int = 10,
    ytick_fontsize: int = 10,
    xtick_rotation: float = 0.0,
    y_range1: tuple = None,
    ylabel_size: int = 10,
    suptitle: str = "",
    suptitle_size: int = 10,
    save_path: str = "./default_image_name.jpg",
    dpi: int = 100,
):
    def autolabel(rects, ax, annotate_fontsize, fontweight):
        """Attach a text label above each bar in *rects*, displaying its height."""
        for i, rect in enumerate(rects):
            height = rect.get_height()
            ax.annotate(
                f"{height :.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),  # 3 points vertical offset
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=annotate_fontsize,
                fontweight=fontweight,
            )

    fig, axs = plt.subplots(1, 1, figsize=figsize)  # sharex=subplot_share_X
    # axs.set_title("rmse, r2 plot")
    rects1 = axs.bar(
        x - bar_width * 0.5,
        data,
        bar_width,
        label=data_label1,
        color=color_data1,
        alpha=1.0,
        zorder=10.0,
    )
    rects2 = axs.bar(
        x + bar_width * 0.5,
        data2,
        bar_width,
        label=data_label2,
        color=color_data2,
        alpha=1.0,
        zorder=10.0,
    )

    if annotate_bar_label:
        autolabel(rects1, axs, annotate_fontsize, fontweight)
        autolabel(rects2, axs, annotate_fontsize, fontweight)

    axs.set_ylabel(y_label, fontsize=ylabel_size)
    axs.set_ylim(y_range1)
    axs.legend(
        bbox_to_anchor=legend_bbox_to_anchor,
        loc=legend_loc,
        ncol=legend_ncols,
        mode=legend_mode,
        fontsize=legend_fontsize,
    ).set_zorder(20)

    axs.grid(which="major", linestyle="-", linewidth="1.", color="gray")
    axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs.minorticks_on()
    axs.yaxis.set_tick_params(labelsize=ytick_fontsize)
    axs.set_xticks(x_ticks)
    axs.set_xticklabels(
        xticklabels,
        fontsize=xtick_fontsize,
        rotation=xtick_rotation,
        fontweight=fontweight,
    )  #

    plt.suptitle(suptitle, fontsize=suptitle_size)
    fig.tight_layout()
    plt.savefig(save_path, dpi=dpi)
    plt.close()


def plot_barGraph(
    x: list,
    data: list,
    data_label: str = "",
    y_label: str = "???",
    figsize: tuple = (10, 7),
    subplot_share_X: bool = True,
    fontweight: str = "bold",
    color_data1: str = "black",
    bar_width: float = 0.35,  # the width of the bars
    annotate_bar_label: bool = False,
    annotate_fontsize: int = 10,
    legend_bbox_to_anchor: tuple = (0.0, 1.04),
    legend_ncols: int = 1,
    legend_mode: str = "expand",
    legend_loc: str = "center left",
    legend_fontsize: int = 15,
    x_ticks: list = None,
    xticklabels: list = None,
    xtick_fontsize: int = 10,
    ytick_fontsize: int = 10,
    xtick_rotation: float = 0.0,
    y_range1: tuple = None,
    ylabel_size: int = 10,
    suptitle: str = "",
    suptitle_size: int = 10,
    save_path: str = "./default_image_name.jpg",
    dpi: int = 100,
):
    def autolabel(rects, ax, annotate_fontsize, fontweight):
        """Attach a text label above each bar in *rects*, displaying its height."""
        for i, rect in enumerate(rects):
            height = rect.get_height()
            ax.annotate(
                f"{height :.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),  # 3 points vertical offset
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=annotate_fontsize,
                fontweight=fontweight,
            )

    fig, axs = plt.subplots(1, 1, figsize=figsize)  # sharex=subplot_share_X
    # axs.set_title("rmse, r2 plot")
    rects1 = axs.bar(
        x,
        data,
        bar_width,
        label=data_label,
        color=color_data1,
        alpha=1.0,
        zorder=10.0,
    )

    if annotate_bar_label:
        autolabel(rects1, axs, annotate_fontsize, fontweight)

    axs.set_ylabel(y_label, fontsize=ylabel_size)
    axs.set_ylim(y_range1)
    axs.legend(
        bbox_to_anchor=legend_bbox_to_anchor,
        loc=legend_loc,
        ncol=legend_ncols,
        mode=legend_mode,
        fontsize=legend_fontsize,
    ).set_zorder(20)

    axs.grid(which="major", linestyle="-", linewidth="1.", color="gray")
    axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs.minorticks_on()
    axs.yaxis.set_tick_params(labelsize=ytick_fontsize)
    axs.set_xticks(x_ticks)
    axs.set_xticklabels(
        xticklabels,
        fontsize=xtick_fontsize,
        rotation=xtick_rotation,
        fontweight=fontweight,
    )  #

    plt.suptitle(suptitle, fontsize=suptitle_size)
    fig.tight_layout()
    plt.savefig(save_path, dpi=dpi)
    plt.close()


def plot_score_per_prediciton_time_1barGraph(
    x: list,
    data1_ai: list,
    data2_ai: list,
    data1_label: str = "",
    y_label1: str = "RMSE",
    y_label2: str = "Corr.",
    figsize: tuple = (10, 7),
    subplot_share_X: bool = True,
    color_data1: str = "black",
    color_data2: str = "gray",
    bar_width: float = 0.35,  # the width of the bars
    annotate_bar_label: bool = False,
    legend_bbox_to_anchor: tuple = (0.0, 1.04),
    legend_ncols: int = 1,
    legend_mode: str = "expand",
    legend_loc: str = "center left",
    legend_fontsize: int = 15,
    x_ticks: list = None,
    xticklabels: list = None,
    y_range1: tuple = None,
    y_range2: tuple = None,
    ylabel_size: int = 10,
    suptitle: str = "",
    suptitle_size: int = 10,
    save_path: str = "./default_image_name.jpg",
    dpi: int = 100,
):
    def autolabel(rects, ax):
        """Attach a text label above each bar in *rects*, displaying its height."""
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height :.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),  # 3 points vertical offset
                textcoords="offset points",
                ha="center",
                va="bottom",
            )

    fig, axs = plt.subplots(2, 1, figsize=figsize, sharex=subplot_share_X)
    # axs.set_title("rmse, r2 plot")
    rects1 = axs[0].bar(
        x,
        data1_ai,
        bar_width,
        label=data1_label,
        color=color_data1,
        alpha=1.0,
        zorder=10.0,
    )

    if annotate_bar_label:
        autolabel(rects1, axs[0])

    axs[0].set_ylabel(y_label1, fontsize=ylabel_size)
    axs[0].set_ylim(y_range1)
    axs[0].legend(
        bbox_to_anchor=legend_bbox_to_anchor,
        loc=legend_loc,
        ncol=legend_ncols,
        mode=legend_mode,
        fontsize=legend_fontsize,
    ).set_zorder(20)

    axs[0].grid(which="major", linestyle="-", linewidth="1.", color="gray")
    axs[0].grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs[0].minorticks_on()
    axs[0].set_xticks(x_ticks)
    axs[0].set_xticklabels(xticklabels)  # fontsize=12

    # FIXME for loop 돌면서 axs 하나 완성하는 함수 계속 호출해서 모든 subplot완성하게 가능함.
    rects1 = axs[1].bar(
        x,
        data2_ai,
        bar_width,
        label=data1_label,
        color=color_data2,
        alpha=1.0,
        zorder=10.0,
    )
    if annotate_bar_label:
        autolabel(rects1, axs[1])

    axs[1].set_ylabel(y_label2, fontsize=ylabel_size)
    axs[1].set_ylim(y_range2)
    # axs[1].legend(loc="center left").set_zorder(20)
    axs[1].grid(which="major", linestyle="-", linewidth="1.", color="gray")
    axs[1].grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs[1].minorticks_on()
    axs[1].set_xticks(x_ticks)
    axs[1].set_xticklabels(xticklabels)  # fontsize=12

    plt.suptitle(suptitle, fontsize=suptitle_size)
    fig.tight_layout()
    plt.savefig(save_path, dpi=dpi)
    plt.close()


def plot_score_per_prediciton_4barGraph(
    x: list,
    data1: list,
    data2: list,
    data3: list,
    data4_or_none: list,
    data1_label: str = "",
    data2_label: str = "",
    data3_label: str = "",
    data4_label: str = "",
    figsize: tuple = (10, 7),
    fontweight: Union[str, int] = "bold",
    color1: str = "black",
    color2: str = "blue",
    color3: str = "blue",
    color4: str = "blue",
    bar_width: float = 0.35,  # the width of the bars
    annotate_bar_label: bool = True,
    annotate_fontsize: int = 10,
    yrange: tuple = None,
    ylabel: str = "RMSE (cm)",
    ylabel_size: int = 20,
    legend_bbox_to_anchor: tuple = (0.0, 1.04),
    legend_ncols: int = 4,
    legend_mode: str = "expand",
    legend_loc: str = "center left",
    legend_fontsize: int = 15,
    x_ticks: list = None,
    xticklabels: list = None,
    xtick_fontsize: int = 10,
    ytick_fontsize: int = 10,
    xtick_rotation: float = 0.0,
    suptitle: str = "",
    suptitle_size: int = 10,
    do_not_label_index: list = [],
    save_path: str = "./default_image_name.jpg",
    dpi: int = 100,
):
    def autolabel(
        rects, ax, annotate_fontsize, fontweight, do_not_label_index: list = []
    ):
        """Attach a text label above each bar in *rects*, displaying its height."""
        for i, rect in enumerate(rects):
            if i in do_not_label_index:
                continue
            height = rect.get_height()
            ax.annotate(
                f"{height :.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),  # 3 points vertical offset
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=annotate_fontsize,
                fontweight=fontweight,
                zorder=20,
            )

    fig, axs = plt.subplots(1, 1, figsize=figsize)  # figsize(width, height)
    # axs.set_title("rmse, r2 plot")
    bar_position_adjustor = 1.5 if data4_or_none is not None else 1.3
    bar_position_adjustor2 = 0.5 if data4_or_none is not None else 0

    rects1 = axs.bar(
        x - bar_width * bar_position_adjustor,
        data1,
        bar_width,
        label=data1_label,
        color=color1,
        alpha=1.0,
        zorder=10.0,
    )

    rects2 = axs.bar(
        x - bar_width * bar_position_adjustor2,
        data2,
        bar_width,
        label=data2_label,
        color=color2,
        alpha=1.0,
        zorder=10.0,
    )

    if data4_or_none is not None:
        rects3_position = x + bar_width * bar_position_adjustor2
    else:
        rects3_position = x + bar_width * bar_position_adjustor
    rects3 = axs.bar(
        rects3_position,
        data3,
        bar_width,
        label=data3_label,
        color=color3,
        alpha=1.0,
        zorder=10.0,
    )

    if data4_or_none is not None:
        rects4 = axs.bar(
            x + bar_width * bar_position_adjustor,
            data4_or_none,
            bar_width,
            label=data4_label,
            color=color4,
            alpha=1.0,
            zorder=10.0,
        )

    if annotate_bar_label:
        autolabel(
            rects1,
            axs,
            annotate_fontsize,
            fontweight,
            do_not_label_index=do_not_label_index,
        )
        autolabel(
            rects2,
            axs,
            annotate_fontsize,
            fontweight,
            do_not_label_index=do_not_label_index,
        )
        autolabel(
            rects3,
            axs,
            annotate_fontsize,
            fontweight,
            do_not_label_index=do_not_label_index,
        )
        if data4_or_none is not None:
            autolabel(
                rects4,
                axs,
                annotate_fontsize,
                fontweight,
                do_not_label_index=do_not_label_index,
            )

    axs.set_ylabel(ylabel, fontsize=ylabel_size, fontweight=fontweight)
    axs.set_ylim(yrange)
    axs.legend(
        bbox_to_anchor=legend_bbox_to_anchor,
        ncol=legend_ncols,
        mode=legend_mode,
        loc=legend_loc,
        fontsize=legend_fontsize,
    ).set_zorder(20)
    axs.grid(which="major", linestyle="-", linewidth="1.", color="gray")
    axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs.minorticks_on()
    axs.yaxis.set_tick_params(labelsize=ytick_fontsize)
    axs.set_xticks(x_ticks)
    axs.set_xticklabels(
        xticklabels,
        fontsize=xtick_fontsize,
        rotation=xtick_rotation,
        fontweight=fontweight,
    )  #

    plt.suptitle(suptitle, fontsize=suptitle_size, fontweight=fontweight)
    fig.tight_layout()
    plt.savefig(save_path, dpi=dpi)
    plt.close()


def plot_score_per_prediciton_3barGraph(
    x: list,
    data1: list,
    data2: list,
    data3: list,
    data1_label: str = "",
    data2_label: str = "",
    data3_label: str = "",
    figsize: tuple = (10, 7),
    color1: str = "black",
    color2: str = "blue",
    color3: str = "blue",
    bar_width: float = 0.35,  # the width of the bars
    annotate_bar_label: bool = True,
    annotate_fontsize: int = 10,
    ylabel: str = "RMSE (cm)",
    ylabel_size: int = 20,
    legend_bbox_to_anchor: tuple = (0.0, 1.04),
    legend_ncols: int = 3,
    legend_mode: str = "expand",
    legend_loc: str = "center left",
    legend_fontsize: int = 15,
    x_ticks: list = None,
    xticklabels: list = None,
    xtick_fontsize: int = 10,
    ytick_fontsize: int = 10,
    xtick_rotation: float = 0.0,
    suptitle: str = "",
    suptitle_size: int = 10,
    save_path: str = "./default_image_name.jpg",
    dpi: int = 100,
):
    def autolabel(rects, ax, annotate_fontsize):
        """Attach a text label above each bar in *rects*, displaying its height."""
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height :.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),  # 3 points vertical offset
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=annotate_fontsize,
            )

    fig, axs = plt.subplots(1, 1, figsize=figsize)  # figsize(width, height)
    # axs.set_title("rmse, r2 plot")
    rects1 = axs.bar(
        x - bar_width * 1.3,
        data1,
        bar_width,
        label=data1_label,
        color=color1,
        alpha=1.0,
        zorder=10.0,
    )
    rects2 = axs.bar(
        x + bar_width * 0.0,
        data2,
        bar_width,
        label=data2_label,
        color=color2,
        alpha=1.0,
        zorder=10.0,
    )
    rects3 = axs.bar(
        x + bar_width * 1.3,
        data3,
        bar_width,
        label=data3_label,
        color=color3,
        alpha=1.0,
        zorder=10.0,
    )

    if annotate_bar_label:
        autolabel(rects1, axs, annotate_fontsize)
        autolabel(rects2, axs, annotate_fontsize)
        autolabel(rects3, axs, annotate_fontsize)

    axs.set_ylabel(ylabel, fontsize=ylabel_size)
    # axs[0].set_ylim(y_range)
    axs.legend(
        bbox_to_anchor=legend_bbox_to_anchor,
        ncol=legend_ncols,
        mode=legend_mode,
        loc=legend_loc,
        fontsize=legend_fontsize,
    ).set_zorder(20)
    axs.grid(which="major", linestyle="-", linewidth="1.", color="gray")
    axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs.minorticks_on()
    axs.yaxis.set_tick_params(labelsize=ytick_fontsize)
    axs.set_xticks(x_ticks)
    # axs.set_yticklabels(fontsize=ytick_fontsize)
    axs.set_xticklabels(
        xticklabels, fontsize=xtick_fontsize, rotation=xtick_rotation
    )  #

    plt.suptitle(suptitle, fontsize=suptitle_size)
    fig.tight_layout()
    plt.savefig(save_path, dpi=dpi)
    plt.close()


def plot_score_per_prediciton_time_2barGraph(
    x: list,
    data1_ai: list,
    data2_ai: list,
    data1_nm: list,
    data2_nm: list,
    data1_label: str = "",
    data2_label: str = "",
    y_label1: str = "RMSE",
    y_label2: str = "Corr.",
    figsize: tuple = (10, 7),
    subplot_share_X: bool = True,
    color_data1: str = "black",
    color_data2: str = "blue",
    bar_width: float = 0.35,  # the width of the bars
    annotate_bar_label: bool = False,
    legend_bbox_to_anchor: tuple = (0.0, 1.04),
    legend_ncols: int = 1,
    legend_mode: str = "expand",
    legend_loc: str = "center left",
    legend_fontsize: int = 15,
    x_ticks: list = None,
    xticklabels: list = None,
    y_range1: int = None,
    y_range2: int = None,
    ylabel_size: int = 10,
    suptitle: str = "",
    suptitle_size: int = 10,
    save_path: str = "./default_image_name.jpg",
    dpi: int = 100,
):
    def autolabel(rects, ax):
        """Attach a text label above each bar in *rects*, displaying its height."""
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height :.2f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),  # 3 points vertical offset
                textcoords="offset points",
                ha="center",
                va="bottom",
            )

    fig, axs = plt.subplots(2, 1, figsize=figsize, sharex=subplot_share_X)
    # axs.set_title("rmse, r2 plot")
    rects1 = axs[0].bar(
        x - bar_width * 0.5,
        data1_ai,
        bar_width,
        label=data1_label,
        color=color_data1,
        alpha=1.0,
        zorder=10.0,
    )
    rects2 = axs[0].bar(
        x + bar_width * 0.5,
        data1_nm,
        bar_width,
        label=data2_label,
        color=color_data2,
        alpha=1.0,
        zorder=10.0,
    )
    if annotate_bar_label:
        autolabel(rects1, axs[0])
        autolabel(rects2, axs[0])

    axs[0].set_ylabel(y_label1, fontsize=ylabel_size)
    # axs[0].set_ylim(y_range)
    # axs[0].legend(loc="center left").set_zorder(20)
    axs[0].legend(
        bbox_to_anchor=legend_bbox_to_anchor,
        loc=legend_loc,
        ncol=legend_ncols,
        mode=legend_mode,
        fontsize=legend_fontsize,
    ).set_zorder(20)

    axs[0].grid(which="major", linestyle="-", linewidth="1.", color="gray")
    axs[0].grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs[0].minorticks_on()
    axs[0].set_xticks(x_ticks)
    axs[0].set_xticklabels(xticklabels)  # fontsize=12

    # FIXME for loop 돌면서 axs 하나 완성하는 함수 계속 호출해서 모든 subplot완성하게 가능함.
    rects1 = axs[1].bar(
        x - bar_width * 0.5,
        data2_ai,
        bar_width,
        label=data1_label,
        color=color_data1,
        alpha=1.0,
        zorder=10.0,
    )
    rects2 = axs[1].bar(
        x + bar_width * 0.5,
        data2_nm,
        bar_width,
        label=data2_label,
        color=color_data2,
        alpha=1.0,
        zorder=10.0,
    )
    if annotate_bar_label:
        autolabel(rects1, axs[1])
        autolabel(rects2, axs[1])

    axs[1].set_ylabel(y_label2, fontsize=ylabel_size)
    axs[1].set_ylim(y_range2)
    # axs[1].legend(loc="center left").set_zorder(20)
    axs[1].grid(which="major", linestyle="-", linewidth="1.", color="gray")
    axs[1].grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs[1].minorticks_on()
    axs[1].set_xticks(x_ticks)
    axs[1].set_xticklabels(xticklabels)  # fontsize=12

    plt.suptitle(suptitle, fontsize=suptitle_size)
    fig.tight_layout()
    plt.savefig(save_path, dpi=dpi)
    plt.close()


def plot_score_per_prediciton_time_scatter(
    cfg: OmegaConf,
    port_name: str,
    feature_name: str,
    best_csv: pd.DataFrame,
    save_suffix: str = "",
):
    scatter_size = 24
    suptitle_size = 20
    label_size = 15
    corr_list = []
    rmse_list = []

    # for i in range(cfg.num_outputs):
    df_one_feature = best_csv.filter(like=f"{feature_name}")
    obs = df_one_feature.filter(like="obs")
    pred = df_one_feature.filter(like="pred")

    for i in range(len(pred.columns)):
        obs_one_time = obs.filter(like=f"{i + 1:02d}")
        pred_one_time = pred.filter(like=f"{i + 1:02d}")
        score = calculate_metrics_regression(gt=obs_one_time, infer=pred_one_time)
        corr_list.append(score["corr"])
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
    axs[0].grid(which="major", linestyle="-", linewidth="1.", color="gray")
    axs[0].grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs[0].minorticks_on()
    axs[0].set_xticks(x_ticks)
    axs[0].set_xticklabels(xticklabels_lag)  # fontsize=12

    axs[1].scatter(
        x, corr_list, label="corr", c="b", alpha=1.0, zorder=1.0, s=scatter_size
    )
    axs[1].set_ylabel("corr", fontsize=label_size)
    axs[1].legend(loc="center left")
    axs[1].grid(which="major", linestyle="-", linewidth="1.", color="gray")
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
            + f"pred[{cfg.infer_hours}]{save_suffix}.jpg"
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
    # axs.set_ylim(Y_RANGE[cfg.infer_feature])
    axs.set_xticks(x_ticks)
    axs.set_xticklabels(xticklabels)  # fontsize=12

    axs.legend(loc="upper right")
    axs.grid(which="major", linestyle="-", linewidth="1.", color="gray")
    axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs.minorticks_on()

    plt.tight_layout()

    # TODO save도 따로 함수로 만들까 .. 저장할 개체, 저장 경로, dpi등 조절할게 나름 있는데
    plt.savefig(save_path, dpi=dpi)
    plt.close()


def draw_time_series_data_and_save(
    data1: pd.DataFrame,
    data2: pd.DataFrame,
    data_other1: pd.DataFrame = None,
    data_other2: pd.DataFrame = None,
    data_other3: pd.DataFrame = None,
    x: np.ndarray = None,
    title: str = "",
    is_twin_x: bool = False,
    x_label_name: str = None,
    y_label_name: str = None,
    label_name1: str = None,
    label_name2: str = None,
    label_other_name1: str = None,
    label_other_name2: str = None,
    label_other_name3: str = None,
    figsize: tuple = (10, 3),
    draw_legend: bool = True,
    legend_bbox_to_anchor: tuple = (0.5, 0.9),  # 가로 세로
    legend_ncols: int = 2,
    legend_mode: str = None,
    legend_loc: str = "center",
    legend_fontsize: int = 15,
    x_ticks: list = None,
    xticklabels: list = None,
    dpi: int = 100,
    dot_size: float = 10,
    line_alpha: float = 1.0,
    line_width: float = 1.5,
    zorder_plot: int = 0,
    zorder_scatter: int = 0,
    y_range: list = None,
    suptitle: str = "",
    suptitle_size: int = 10,
    plot_marker: str = "--^",
    groundTruth_color: str = "r",
    line_color: str = "black",
    scatter_color1: str = "b",
    scatter_color2: str = "grean",
    scatter_color3: str = "peru",
    scatter_marker1: str = "d",
    scatter_marker2: str = "X",
    scatter_marker3: str = "o",
    scatter_marker4: str = "*",
    save_path: str = "./default_image_name.jpg",
) -> None:
    fig, axs = plt.subplots(nrows=1, figsize=figsize)  # , sharex=True

    # axs.set_title(title)
    axs.set_xlabel(x_label_name)
    axs.set_ylabel(y_label_name)

    axs.scatter(
        x,
        data1,
        label=f"{label_name1}",
        c=groundTruth_color,
        s=dot_size * 2,
        marker=scatter_marker1,
        zorder=zorder_scatter,
    )

    if data2 is not None:
        axs.plot(
            x,
            data2,
            plot_marker,
            label=f"{label_name2}",
            color=line_color,
            alpha=line_alpha,
            linewidth=line_width,
            zorder=zorder_plot,
        )

    if data_other1 is not None:
        axs.scatter(
            x,
            data_other1,
            label=f"{label_other_name1}",
            c=scatter_color1,
            s=dot_size * 2,
            marker=scatter_marker2,
            zorder=zorder_scatter,
        )

    if data_other2 is not None:
        axs.scatter(
            x,
            data_other2,
            label=f"{label_other_name2}",
            c=scatter_color2,
            s=dot_size,
            marker=scatter_marker3,
            zorder=zorder_scatter,
        )

    if data_other3 is not None:
        axs.scatter(
            x,
            data_other3,
            label=f"{label_other_name3}",
            c=scatter_color3,
            s=dot_size,
            marker=scatter_marker4,
            zorder=zorder_scatter,
        )

    if y_range is not None:
        axs.set_ylim(y_range)
    if x_ticks is not None:
        axs.set_xticks(x_ticks)
    if xticklabels is not None:
        axs.set_xticklabels(xticklabels)  # fontsize=12
    
    if draw_legend:
        axs.legend(
            bbox_to_anchor=legend_bbox_to_anchor,
            loc=legend_loc,
            ncol=legend_ncols,
            mode=legend_mode,
            fontsize=legend_fontsize,
        ).set_zorder(20)
    axs.grid(which="major", linestyle="-", linewidth="1.", color="gray")
    axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs.minorticks_on()

    plt.suptitle(suptitle, fontsize=suptitle_size)
    plt.title(title, fontsize=suptitle_size)
    plt.tight_layout()

    # TODO save도 따로 함수로 만들까 .. 저장할 개체, 저장 경로, dpi등 조절할게 나름 있는데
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

    # axs.set_ylim(Y_RANGE[cfg.infer_feature])
    axs.set_xticks(x_ticks)
    axs.set_xticklabels(xticklabels)  # fontsize=12

    axs.legend(loc="upper right")
    axs.grid(which="major", linestyle="-", linewidth="1.", color="gray")
    axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
    axs.minorticks_on()

    plt.tight_layout()

    # TODO save도 따로 함수로 만들까 .. 저장할 개체, 저장 경로, dpi등 조절할게 나름 있는데
    plt.savefig(save_path, dpi=dpi)
    plt.close()


def plot_hist2d_and_save(
    data1: np.ndarray,
    data2: np.ndarray,
    n_fig_row: int = 1,
    n_fig_col: int = 1,
    figsize: tuple = (5, 5),
    font_weight: str = None,
    font_size: int = 10,
    suptitle: str = "",
    hist_bins: int = 100,
    x_range: list = [0, 1],
    y_range: list = [0, 1],
    cbar_min: int = 0,
    cbar_max: int = 50,
    cbar_fraction: float = 0.025,
    cbar_pad: float = 0.02,
    xlabel: str = "",
    ylabel: str = "",
    save_path: str = "./default_image_name.jpg",
    dpi: int = 100,
) -> None:
    fig, ax = plt.subplots(n_fig_row, n_fig_col, figsize=figsize, sharey=True)
    fig.suptitle(suptitle, fontweight=font_weight, fontsize=font_size)

    # c1 = ax[1].hist2d(
    #     data1,
    #     data2,
    #     bins=100,
    #     range=[x_range, y_range],
    #     cmap=plt.cm.jet,
    #     vmin=0,
    #     vmax=50,
    # )
    c1 = np.histogram2d(
        data1,
        data2,
        bins=hist_bins,
        # range=[x_range, y_range],
    )
    c1[0][c1[0] == 0] = np.nan
    x2, y2 = np.meshgrid(c1[2], c1[1])

    if n_fig_row == 1 and n_fig_col == 1:
        cax = ax.pcolor(
            x2, y2, c1[0].transpose(), cmap=plt.cm.jet, vmin=cbar_min, vmax=cbar_max
        )
        cbar = fig.colorbar(cax, ax=ax, fraction=cbar_fraction, pad=cbar_pad)
        cbar.set_label("Number of data", weight=font_weight, fontsize=font_size)
        ax.plot(x_range, y_range, "r", lw=1, alpha=1.0)
        ax.set_xlim(x_range)
        ax.set_ylim(y_range)
        ax.set_xlabel(xlabel, weight=font_weight, fontsize=font_size)
        ax.set_ylabel(ylabel, weight=font_weight, fontsize=font_size)
        ax.axes.set_aspect("equal")
    else:
        assert False, "Modify above code like : ax[i, j]"

    plt.savefig(save_path, dpi=dpi)
