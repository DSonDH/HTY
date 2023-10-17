import os
import argparse
from omegaconf import OmegaConf

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


def draw_histogram_base(
    feature_name: str,
    data: pd.DataFrame,
    site_name: str,
    save_path: str,
    num_bins:int = 20,
    bins_list:list = None,
    is_log_scale:bool = False,
):
    plt.close("all")
    fig, ax = plt.subplots(figsize=(13, 7))
    # ax2 = ax.twinx()

    if bins_list is not None:
        bins = bins_list
    else:
        bins = np.linspace(min(data), max(data), num_bins)
        
    counts, b, patches = ax.hist(
        data,  # bins=bins,
        edgecolor="black",
        bins=bins,
        color="b",
        alpha=0.5,
        linewidth=1,
        align="left",
        log=is_log_scale
    )

    ax.set_xlabel(f"{feature_name}")
    # ax.set_ylabel("all times", color="b")
    # ax2.set_ylabel("typhoon times", color="gray")

    plt.rc("font", size=22)
    ax.set_title(f"{site_name} {feature_name}", fontsize=25, fontweight="bold")

    plt.savefig(f"{save_path}")


def draw_histogram(
    feature_name: str,
    data: pd.DataFrame,
    site_name: str,
    save_path: str,
    is_logScale: bool = False,
) -> None:
    plt.close("all")

    data_all = data[f"{feature_name}_all"]
    data_typhoon = data[f"{feature_name}_typhoon"]

    plt.close("all")
    fig, ax = plt.subplots(figsize=(13, 7))
    ax2 = ax.twinx()

    bins = np.linspace(min(data_all), max(data_all), 20)  # bin 경계선 설정. X range설정 효과도 있음
    counts, b, patches = ax.hist(
        data_all,  # bins=bins,
        edgecolor="black",
        bins=bins,
        color="b",
        alpha=0.5,
        linewidth=1,
        align="left",
        log=is_logScale
    )

    counts, b, patches = ax2.hist(
        data_typhoon,  # bins=bins,
        edgecolor=None,
        bins=bins,
        color="gray",
        alpha=0.8,
        linewidth=0.5,
        align="left",
        log=is_logScale
    )

    ax.set_xlabel(f"{feature_name}")
    ax.set_ylabel("all times", color="b")
    ax2.set_ylabel("typhoon times", color="gray")

    plt.rc("font", size=22)
    ax.set_title(f"{site_name} {feature_name}", fontsize=25, fontweight="bold")

    plt.savefig(f"{save_path}")


LAT_LON_DICT = {
    "Namhae": (34.41, 127.59),
    "Geoje": (34.46, 128.54),
    "Tongyeong": (34.23, 128.13),
}


def calc_typhoon_dist(latlon: tuple, lat: pd.Series, lon: pd.Series) -> list:
    dist = np.sqrt((latlon[0] - lat) ** 2 + (latlon[1] - lon) ** 2)
    return dist


def get_interpolated_csv(
    csv: pd.DataFrame,
    criteria_time_index_str: str,
    items: list = ["typhoon_dist", "중심기압", "최대풍속"],
) -> pd.DataFrame:
    """태풍정보 일치하는곳 추출해서 그 정보를 바탕으로 1시간 간격 interpolate"""
    bool_ = csv["분석시간"] == criteria_time_index_str
    indices_ = csv.index[bool_]
    csv_tmp = csv.iloc[indices_]

    time_indices_interpolated_pred = pd.date_range(
        csv_tmp["예측시간"].min(), csv_tmp["예측시간"].max(), freq="60T"
    )

    df_typhoon_pred_interped = pd.DataFrame(
        index=time_indices_interpolated_pred,
        columns=items,
    )

    for i, idx_ in enumerate(csv_tmp["예측시간"]):
        df_typhoon_pred_interped.loc[idx_, :] = csv_tmp[items].iloc[i]

    # csv_tmp를 보간해서 idx가 포함되는 시간 찾아서 정보 넣기
    df_typhoon_pred_interped = df_typhoon_pred_interped.astype("float64")
    df_typhoon_pred_interped = df_typhoon_pred_interped.interpolate(
        method="linear", limit_direction="forward", axis=0
    )

    return df_typhoon_pred_interped


def preprocess(cfg: OmegaConf) -> None:
    # _csv = pd.read_csv(f"./data/csv_merged/merged_data_{cfg.station}.csv")
    _csv = pd.read_csv(f"./data/csv_qc_ver2/{cfg.station}.csv")
    _csv = _csv.rename(columns={"일시": "time"})
    _csv = _csv.set_index("time")
    _csv.index = pd.to_datetime(_csv.index)

    df = pd.DataFrame(index=_csv.index)

    renamer = cfg.input_features
    for i, feature in enumerate(["기압", "풍속", "파고", "파주기"]):
        csv_dummy = _csv.filter(like=feature)
        csv_dummy = csv_dummy.rename(columns={csv_dummy.columns[0]: renamer[i]})
        df = pd.concat([df, csv_dummy], axis=1)

    df = df.sort_index()

    # do pre-processing if you need it
    df = df.fillna(method="ffill", limit=2).fillna(method="bfill", limit=2)

    if cfg.preprocess_ws_window_in_hour is not None:
        df.ws = df.ws.rolling(
            f"{cfg.preprocess_ws_window_in_hour * 60}T", min_periods=cfg.min_periods
        ).mean()

    # instance extraction
    #FIXME: test3 = test.shift(periods=2, freq="60T")
    x = pd.concat(
        [
            df.shift(lag).add_prefix(f"lag_{lag:02d}_")
            for lag in range(0, cfg.lagging_duration + 1)
        ],
        axis=1,  # column이 늘어남
    )

    if isinstance(cfg.pred_hours[0], str):
        values = cfg.pred_hours[0][6:-1]
        from_ = int(values.split("_")[0])
        to_ = int(values.split("_")[1])
        interval_ = int(values.split("_")[2])
        pred_hours = np.arange(from_, to_ + 1, interval_)
    else:
        pred_hours = cfg.pred_hours

    #FIXME: test3 = test.shift(periods=2, freq="60T")
    y = pd.concat(
        [df.shift(-1 * pred).add_prefix(f"pred_{pred:02d}_") for pred in pred_hours],
        axis=1,  # column이 늘어남
    )

    x.index.name = "datetime"
    y.index.name = "datetime"

    index = [(i.split("_")[0] + i.split("_")[1], i.split("_")[2]) for i in x.columns]
    col1 = [index[i][1] for i in range(len(index))]
    col2 = [index[i][0] for i in range(len(index))]
    x.columns = [col1, col2]  # 2중 column

    foi_for_histogram = {}
    for feature_name in cfg.input_features:
        foi_for_histogram[f"{feature_name}_all"] = []
        foi_for_histogram[f"{feature_name}_typhoon"] = []
    typhoon_csv_path = "./data/typhoon_10year_forecast"
    csvs = os.listdir(typhoon_csv_path)
    x["is_typhoon"] = 0

    for csv_name in csvs:
        csv = pd.read_csv(f"{typhoon_csv_path}/{csv_name}", encoding="euc-kr")

        typhoon_dist = calc_typhoon_dist(
            LAT_LON_DICT[cfg.station], csv["위도"], csv["경도"]
        )
        csv["typhoon_dist"] = typhoon_dist

        time_indices_real_data = pd.date_range(
            csv["분석시간"].min(), csv["분석시간"].max(), freq="360T"
        )
        time_indices_interpolated_pred = pd.date_range(
            csv["분석시간"].min(), csv["분석시간"].max(), freq="60T"
        )

        real_data_bool = csv["예측간격"] == 0
        typhoon_dist_real_data = csv["typhoon_dist"][real_data_bool]

        df_typhoon_dist = pd.DataFrame(
            index=time_indices_interpolated_pred, columns=["typhoon_dist"]
        )

        # feature of interest
        # 태풍시기 가장 높은 파고 기준
        foi = x.loc[time_indices_interpolated_pred]["wh"]["lag00"]
        criteria_time = foi.index[foi.argmax()]

        for i, idx in enumerate(time_indices_real_data):
            df_typhoon_dist.loc[idx, :] = typhoon_dist.values[i]

        time_indices_v2 = pd.date_range(
            criteria_time - pd.Timedelta("12H"),
            criteria_time + pd.Timedelta("12H"),
            freq="60T",
        )

        x.loc[time_indices_v2, "is_typhoon"] = 1

        # nan 제거 후 histogram
        bool1 = x.isna().any(axis=1) if x.ndim > 1 else x.isna()
        bool2 = y.isna().any(axis=1) if y.ndim > 1 else y.isna()
        drop_mask = bool1 | bool2

        time_indices_v2_nonan = [
            item for item in time_indices_v2 if not drop_mask[item]
        ]

        x_nonan = x.iloc[np.flatnonzero(~drop_mask)]
        y_nonan = y[~drop_mask]

        x_for_histogram = x_nonan.loc[time_indices_v2_nonan]
        for feature_name in cfg.input_features:
            foi_for_histogram[f"{feature_name}_typhoon"].extend(
                list(x_for_histogram[f"{feature_name}"]["lag00"].values)
            )
            foi_for_histogram[f"{feature_name}_all"].extend(
                list(x_nonan[f"{feature_name}"]["lag00"].values)
            )
            
    test = x_nonan[f"{feature_name}"]["lag00"]
    x_nonan.iloc[test.argmax()]

    for feature_name in cfg.input_features:
        draw_histogram(
            feature_name,
            foi_for_histogram,
            cfg.station,
            (
                "/home/sdh/HTY/results/statistical_analysis/histogram_typhoonPeriod_"
                + f"{cfg.station}_{feature_name}_QCver2_logScale.jpg"
            ),
            is_logScale=True
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HTY tuning code")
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

        preprocess(cfg)
