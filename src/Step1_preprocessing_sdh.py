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
        x["center_pressure"] = -100
        x["maxWS"] = -100

        typhoon_csv_path = "./data/typhoon_10year_forecast"
        csvs = os.listdir(typhoon_csv_path)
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
                    # TODO: add 중심기압, 최대풍속
                    df_typhoon_pred_interped = get_interpolated_csv(
                        csv, str(csv["분석시간"][i])
                    )
                    x.loc[idx, "center_pressure"] = df_typhoon_pred_interped["중심기압"][
                        idx
                    ]
                    x.loc[idx, "maxWS"] = df_typhoon_pred_interped["최대풍속"][idx]
                    real_count += 1

                else:
                    if real_count == 0:
                        x.loc[idx, "typhoon_dist"] = df_typhoon_dist.iloc[0][
                            "typhoon_dist"
                        ]
                        # 이전 정보는 interpolation할 소스가 하나 없으므로, nearest neighbor로.
                        bool_ = csv["분석시간"] == str(df_typhoon_dist.index[0])
                        index_ = csv.index[bool_][0]
                        x.loc[idx, "center_pressure"] = csv["중심기압"][index_]
                        x.loc[idx, "maxWS"] = csv["최대풍속"][index_]

                    else:
                        x.loc[idx, "typhoon_dist"] = df_typhoon_dist.iloc[-1][
                            "typhoon_dist"
                        ]

                        df_typhoon_pred_interped = get_interpolated_csv(
                            csv, str(df_typhoon_dist.index[-1])
                        )

                        x.loc[idx, "center_pressure"] = df_typhoon_pred_interped[
                            "중심기압"
                        ][idx]
                        x.loc[idx, "maxWS"] = df_typhoon_pred_interped["최대풍속"][idx]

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
