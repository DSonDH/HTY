import os
import argparse
from omegaconf import OmegaConf

import pandas as pd
import numpy as np
import joblib


ports_code2en_dict = {
    "SF_0001": "Busan",
    "SF_0002": "NBusan",
    "SF_0003": "Incheon",
    "SF_0004": "PTDJ",
    "SF_0005": "Gunsan",
    "SF_0006": "Daesan",
    "SF_0007": "Mokpo",
    "SF_0008": "Yeosu",
    "SF_0009": "Haeundae",
    "SF_0010": "Ulsan",
    "SF_0011": "Pohang",
}

LAT_LON_DICT = {
    "Namhae": (34.41, 127.59),
    "Geoje": (34.46, 128.54),
    "Tongyeong": (34.23, 128.13),
}


def calc_typhoon_dist(latlon: tuple, lat: pd.Series, lon: pd.Series) -> list:
    dist = np.sqrt((latlon[0] - lat) ** 2 + (latlon[1] - lon) ** 2)
    return dist


def preprocess(cfg: OmegaConf) -> None:
    _csv = pd.read_csv(f"./data/csv_merged/merged_data_{cfg.station}.csv")
    _csv = _csv.rename(columns={"일시": "time"})
    _csv = _csv.set_index("time")
    _csv.index = pd.to_datetime(_csv.index)

    df = pd.DataFrame(index=_csv.index)

    renamer = cfg.features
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

    if cfg.add_typhoon_info:
        """
        TODO:
        연도별 불러올 csv 정하는 로직
        불러와서 정보 가공해서 time point에 넣는 로직
        정보가 없는 기간은 0같은 값으로 채워넣는 로직
        """
        x["is_typhoon"] = 0
        x["typhoon_dist"] = cfg.give_weight_by.default_dist

        typhoon_csv_path = "./data/typhoon_10year_forecast"
        csvs = os.listdir(typhoon_csv_path)
        for csv_name in csvs:
            csv = pd.read_csv(f"{typhoon_csv_path}/{csv_name}", encoding="euc-kr")

            time_indices_real_data = pd.date_range(
                csv["분석시간"].min(), csv["분석시간"].max(), freq="360T"
            )

            time_indices_interpolated_data = pd.date_range(
                csv["분석시간"].min(), csv["분석시간"].max(), freq="60T"
            )

            real_data_bool = csv["예측간격"] == 0
            lat_real_data = csv["위도"][real_data_bool]
            lon_real_data = csv["경도"][real_data_bool]

            # change time interval (interpolation)
            typhoon_dist = calc_typhoon_dist(
                LAT_LON_DICT[cfg.station], lat_real_data, lon_real_data
            )

            df_typhoon_dist = pd.DataFrame(
                index=time_indices_interpolated_data, columns=["typhoon_dist"]
            )

            for i, idx in enumerate(time_indices_real_data):
                df_typhoon_dist.loc[idx, :] = typhoon_dist.values[i]

            # interpolate distance
            # df_typhoon_dist = df_typhoon_dist.reset_index()
            # df_typhoon_dist.drop(columns=["index"], inplace=True)
            df_typhoon_dist = df_typhoon_dist.astype("float64")
            df_typhoon_dist = df_typhoon_dist.interpolate(
                method="linear", limit_direction="forward", axis=0
            )

            critetia_time = df_typhoon_dist.index[
                df_typhoon_dist["typhoon_dist"].argmin()
            ]

            time_indices_v2 = pd.date_range(
                critetia_time - pd.Timedelta("12H"),
                critetia_time + pd.Timedelta("12H"),
                freq="60T",
            )

            x.loc[time_indices_v2, "is_typhoon"] = 1

            real_count = 0
            for i, idx in enumerate(time_indices_v2):
                if idx in df_typhoon_dist.index:
                    x.loc[idx, "typhoon_dist"] = df_typhoon_dist.loc[idx, :].values[0]
                    real_count += 1
                else:
                    if real_count == 0:
                        x.loc[idx, "typhoon_dist"] = df_typhoon_dist.iloc[0][
                            "typhoon_dist"
                        ]
                    else:
                        x.loc[idx, "typhoon_dist"] = df_typhoon_dist.iloc[-1][
                            "typhoon_dist"
                        ]
            # csv["typhoon_dist"] = typhoon_dist
            # typhoon_center_time = pd.to_datetime(
            #     csv.iloc[np.argmin(typhoon_dist), :]["분석시간"]
            # )
            # typhoon_time_start = typhoon_center_time - pd.Timedelta("12H")
            # typhoon_time_end = typhoon_center_time + pd.Timedelta("12H")

            # time_indices_ver2 = pd.date_range(
            #     typhoon_time_start, typhoon_time_end, freq="60T"
            # )

            # # 태풍 여부 boolean
            # x.loc[time_indices_ver2, "is_typhoon"] = 1

            # csv["분석시간"] = pd.to_datetime(csv["분석시간"])
            # intersection = time_indices.intersection(time_indices_ver2)
            # exclude = time_indices_ver2.difference(time_indices)
            # check_exclude = len(exclude) > 0

            # idx = 0
            # for i, time_idx in enumerate(intersection):
            #     if time_idx in csv["분석시간"].unique():
            #         idx += 1

            #         if check_exclude and exclude[-1] < intersection[0] and idx == 1:
            #             for time_idx_side in exclude:
            #                 x.loc[time_idx_side, "typhoon_dist"] = typhoon_dist[idx]

            #     x.loc[time_idx, "typhoon_dist"] = typhoon_dist[idx]

            # if (
            #     check_exclude
            #     and exclude[-1] < intersection[0]
            #     and idx == len(intersection)
            # ):
            #     for time_idx_side in exclude:
            #         x.loc[time_idx_side, "typhoon_dist"] = typhoon_dist[idx]

            print(f"{len(time_indices_v2)} hours of typhoon informations updated !")

    if not cfg.processed_obs_path.endswith(".pkl"):
        save_fullPath = (
            f"{cfg.processed_obs_path}/{cfg.station}_{cfg.data_obs_suffix}.pkl"
        )
    else:
        save_fullPath = cfg.processed_obs_path

    joblib.dump({"x": x, "y": y}, save_fullPath)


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
