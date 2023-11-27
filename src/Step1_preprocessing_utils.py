from typing import List
import os
import sys
import pandas as pd
import numpy as np
import joblib

from omegaconf import OmegaConf
from pathlib import Path

sys.path.append("/home/sdh/HTY")
from data.recorded_dates import METEO, RIVER_HIGH, TYPHOON, TOHT
from data.recorded_latlon import LAT_LON_DICT, LAT_LON_DICT_tideObservatory
from utils import (
    is_df_column_sorted_in_timeOrder,
    get_intersect_df_of_timeIndexSiteBoundary,
    is_equivalent_time_interval,
    get_multiColName_from_sinlgeCol,
)
from Step1_new_qc_code import merge_observatories_and_qc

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


def get_typhoon_indices_reading_file():
    typhoon_indices = None
    for t1, t2 in TYPHOON:
        indices = pd.date_range(t1, t2, freq="60T")
        if typhoon_indices is None:
            typhoon_indices = indices
        typhoon_indices = typhoon_indices.append(indices)
    return typhoon_indices


def get_typhoon_indices(cfg: OmegaConf, x: pd.DataFrame) -> List[pd.Index]:
    csvs = os.listdir(cfg.typhoon_csv_path)

    if cfg.typhoon_by == "RSMC":
        rsmc_info = joblib.load("data/typhoon_10year_forecast/typhoon_info.pkl")

    records = []
    csvs = [item for item in csvs if item.endswith("csv")]
    for csv_name in csvs:
        name = csv_name.split("_")[-1][:-4]

        if cfg.typhoon_by == "RSMC":
            idx = [i for i in range(len(rsmc_info)) if rsmc_info[i][1] == name][0]

            # year / name / info
            info = np.array(rsmc_info[idx][2])
            # Time of analysis / Indicator / Grade / Latitude / Longitude / ...
            # Central pressure(hPa) / Maximum sustained wind speed(knot)

            # 풍속 0 아닌것으로 추출: 하니까 파고 높은 시기도 날라가네 .. 없애지 말고 길~게 봐야겠다
            # info = np.array([item for item in info if item[-1] != 0])
            df_info = pd.DataFrame(
                columns=["datetime", "lat", "lon", "pressure", "ws"],
                data=info[:, [0, 3, 4, 5, 6]],
            )
            df_info.datetime = pd.to_datetime(df_info.datetime, format="%y%m%d%H")
            df_info.lat = df_info.lat / 10
            df_info.lon = df_info.lon / 10
            df_info.ws = df_info.ws * 0.514444  # knot to m/s

        elif cfg.typhoon_by == "KMA":
            csv = pd.read_csv(f"{cfg.typhoon_csv_path}/{csv_name}", encoding="euc-kr")
            csv_obs = csv[csv["분석예측"] == 0]

            csv_processed = pd.DataFrame(
                index=pd.to_datetime(csv_obs["분석시간"]),
                columns=[
                    "typhoonAP-00",
                    "typhoonAP-12",
                    "typhoonAP-24",
                    "typhoonWS-00",
                    "typhoonWS-12",
                    "typhoonWS-24",
                ],
            )
            time_indices_interpolated = pd.date_range(
                csv_processed.index.min(), csv_processed.index.max(), freq="60T"
            )

            # prepare one typhoon interpolation version
            df_one_typhoon_interpolated = pd.DataFrame(index=time_indices_interpolated)

            # calc typhoon distance
            typhoon_dist = calc_typhoon_dist(
                LAT_LON_DICT_tideObservatory[cfg.station], csv_obs["위도"], csv_obs["경도"]
            )
            typhoon_dist.name = "typhoon_dist"
            typhoon_dist.index = csv_processed.index

            # typhoon record search and record start !
            for toi in csv_obs["분석시간"]:
                toi_tmp = csv["분석시간"] == toi

                idx = csv[toi_tmp].index[0]

                delta_12h = np.flatnonzero(csv[toi_tmp]["예측간격"] == 12)
                delta_24h = np.flatnonzero(csv[toi_tmp]["예측간격"] == 24)

                assert len(delta_12h) < 2 and len(delta_24h) < 2

                idx_12h = None if len(delta_12h) == 0 else idx + delta_12h[0]
                idx_24h = None if len(delta_24h) == 0 else idx + delta_24h[0]

                tmp_time_index = pd.to_datetime(csv.loc[idx, "분석시간"])

                # record 0h data
                csv_processed.loc[tmp_time_index, "typhoonAP-00"] = csv.loc[idx, "중심기압"]
                csv_processed.loc[tmp_time_index, "typhoonWS-00"] = csv.loc[idx, "최대풍속"]

                # record 12h data
                if (
                    idx_12h is not None
                    and csv.loc[idx_12h, "분석예측"] == 1
                    and csv.loc[idx_12h, "예측간격"] == 12
                ):
                    csv_processed.loc[tmp_time_index, "typhoonAP-12"] = csv.loc[
                        idx_12h, "중심기압"
                    ]
                    csv_processed.loc[tmp_time_index, "typhoonWS-12"] = csv.loc[
                        idx_12h, "최대풍속"
                    ]
                else:
                    csv_processed.loc[tmp_time_index, "typhoonAP-12"] = 0  # 결측값
                    csv_processed.loc[tmp_time_index, "typhoonWS-12"] = 0  # 결측값

                # record 24h data
                if (
                    idx_24h is not None
                    and csv.loc[idx_24h, "분석예측"] == 1
                    and csv.loc[idx_24h, "예측간격"] == 24
                ):
                    csv_processed.loc[tmp_time_index, "typhoonAP-24"] = csv.loc[
                        idx_24h, "중심기압"
                    ]
                    csv_processed.loc[tmp_time_index, "typhoonWS-24"] = csv.loc[
                        idx_24h, "최대풍속"
                    ]
                else:
                    csv_processed.loc[tmp_time_index, "typhoonAP-24"] = 0  # 결측값
                    csv_processed.loc[tmp_time_index, "typhoonWS-24"] = 0  # 결측값

            # WS는 나누고 AP는 곱하기 (크고 작음에 따른 의미가 반대이므로)
            APs = csv_processed.filter(like="AP").columns
            WSs = csv_processed.filter(like="WS").columns

            if (
                "typhoonV1" not in cfg.exp_name
                and "typhoonV2" not in cfg.exp_name
                and "typhoonV3" not in cfg.exp_name
            ):
                raise ValueError("cfg.exp_name이 부적절합니다아아아")

            if "typhoonV3" in cfg.exp_name:
                csv_processed.loc[:, "typhoonDist"] = typhoon_dist
            else:
                for idx in csv_processed.index:
                    # 1050 기준으로 얼마나 떨어지는지 보기
                    ap_delta = 1050 - csv_processed.loc[idx, APs]
                    ap_delta[ap_delta == 1050] = 0

                    assert sum(ap_delta < 0) == 0, "ap over 1050 is exist !!!!"

                    if "typhoonV1" in cfg.exp_name:
                        csv_processed.loc[idx, APs] = ap_delta / typhoon_dist[idx]
                        csv_processed.loc[idx, WSs] = (
                            csv_processed.loc[idx, WSs] / typhoon_dist[idx]
                        )

                    elif "typhoonV2" in cfg.exp_name:
                        csv_processed.loc[idx, APs] = ap_delta * (
                            1 + np.exp(-typhoon_dist[idx] / 20)
                        )  # 값 변화를 좀 주기위해 20으로 나눔
                        csv_processed.loc[idx, WSs] = csv_processed.loc[idx, WSs] * (
                            1 + np.exp(-typhoon_dist[idx] / 20)
                        )  # 값 변화를 좀 주기위해 20으로 나눔

            # linear interpolation for one typhoon
            df_one_typhoon_interpolated[csv_processed.columns] = csv_processed
            df_one_typhoon_interpolated = df_one_typhoon_interpolated.astype(float)
            df_one_typhoon_interpolated.interpolate(
                "linear", axis=0, limit=6, inplace=True
            )
            assert sum(df_one_typhoon_interpolated.isna().any(axis=1)) == 0

            assert is_equivalent_time_interval(
                df_one_typhoon_interpolated.index, pd.Timedelta("60T")
            )

            assert cfg.typhoon_period_by == "waveheight"

            intersect = x.index.intersection(df_one_typhoon_interpolated.index)

            assert len(intersect) > 0

            # 태풍시기 가장 높은 파고 기준
            x_tmp = x.loc[intersect].filter(like="wh").filter(like="lag00")

            toi_highWH_all = []
            for x_tmp_col in x_tmp:
                criteria_time = x_tmp.index[x_tmp[x_tmp_col].argmax()]

                toi_highWH = pd.date_range(
                    criteria_time - pd.Timedelta("12H"),
                    criteria_time + pd.Timedelta("12H"),
                    freq="60T",
                )
                toi_highWH_all.extend(toi_highWH)

            toi_highWH_all = sorted(list(set(toi_highWH_all)))

            itsct = df_one_typhoon_interpolated.index.intersection(toi_highWH_all)
            df_one_typhoon_interpolated = df_one_typhoon_interpolated.loc[itsct]
            records.append(df_one_typhoon_interpolated)

        else:
            raise ValueError("specify correct typhoon_by information source !")

    output = pd.concat(records, axis=0).sort_index()
    # index 중복인거 제거하려면 boolean으로 접근해야한다.
    # unique index뽑아 봤자 index사용하려고하면 중복된거 다 뽑아버리므로.
    bool_unique = ~output.index.duplicated(keep="first")
    output = output[bool_unique]
    return output
    # real_data_bool = csv["예측간격"] == 0
    # typhoon_dist_real_data = csv["typhoon_dist"][real_data_bool]

    # df_typhoon_dist = pd.DataFrame(
    #     index=time_indices_interpolated_pred, columns=["typhoon_dist"]
    # )

    # if cfg.typhoon_period_by == "waveheight":
    #     intersect = x.index.intersection(time_indices_interpolated_pred)
    #     # feature of interest
    #     # 태풍시기 가장 높은 파고 기준
    #     if len(intersect) > 0:
    #         foi = x.loc[intersect]["wh"]["lag00"]
    #     else:
    #         foi = []

    #     if len(foi) > 0:
    #         criteria_time = foi.index[foi.argmax()]

    #         time_indices_v2 = pd.date_range(
    #             criteria_time - pd.Timedelta("12H"),
    #             criteria_time + pd.Timedelta("12H"),
    #             freq="60T",
    #         )
    #         indices.extend(time_indices_v2)

    # elif cfg.typhoon_period_by == "distance":
    #     # 태풍시기 가장 가까운 거리 기준
    #     if len(csv) > 0:
    #         foi = csv.typhoon_dist
    #         criteria_time = csv["분석시간"][foi.index[foi.argmin()]]
    #         criteria_time = pd.to_datetime(criteria_time)

    #         time_indices_v2 = pd.date_range(
    #             criteria_time - pd.Timedelta("24H"),
    #             criteria_time + pd.Timedelta("24H"),
    #             freq="60T",
    #         )
    #         indices.extend(time_indices_v2)
    #         # records.append(
    #         #     (
    #         #         str(criteria_time - pd.Timedelta("12H")),
    #         #         str(criteria_time + pd.Timedelta("12H")),
    #         #     )
    #         # )

    # else:
    #     raise ValueError("Unknown typhoon information method!")
    # print(records)


# TOHT: Time of High Tide
def get_TOHT_indices() -> list:  # code 일반화 가능
    indices = []
    for i in range(len(TOHT)):
        start, end = TOHT[i]
        time_indices_ver2 = pd.date_range(start, end, freq="60T")
        indices.extend(time_indices_ver2)

    return indices


def get_riverHeight_indices() -> list:  # code 일반화 가능
    indices = []
    for i in range(len(RIVER_HIGH)):
        start, end = RIVER_HIGH[i]
        time_indices_ver2 = pd.date_range(start, end, freq="60T")
        indices.extend(time_indices_ver2)

    return indices


def get_meteoTsunami_indices() -> list:  # code 일반화 가능
    indices = []
    for i in range(len(METEO)):
        start, end = METEO[i]
        time_indices_ver2 = pd.date_range(start, end, freq="60T")
        indices.extend(time_indices_ver2)

    return indices


def get_x_from_AImodel_pred_output(cfg: OmegaConf) -> pd.DataFrame:
    df_all_features = []
    for feature in cfg.input_features:
        target = (
            f"./outputs/log_{cfg.reproduce.csv_as_input_exp_name}/{cfg.station}/"
            + f"{cfg.pred_hour}/{feature}/{cfg.model_name}_{cfg.roc}"
        )
        csv_path = list((Path(target)).glob("**/obs_pred_allCV_best.csv"))[0]
        csv = pd.read_csv(str(csv_path))
        assert len(csv) > 0, "recorded csv has no informations !"

        csv = csv.set_index(pd.to_datetime(csv.datetime))
        csv = csv.drop(columns=["datetime"])

        feature_pred = csv.filter(like=f"{feature}").filter(like="pred")
        # feature_obs = feature_tmp.filter(like="obs")

        if not is_df_column_sorted_in_timeOrder(cfg, feature_pred, is_future=True):
            feature_pred = feature_pred.iloc[:, ::-1]

        df_all_features.append(feature_pred)

    for i, feat in enumerate(df_all_features):
        # num_sites.append(len(get_timeIndexSiteBoundary(item.index)))
        if i == 0:
            merged_df = feat
        else:
            merged_df = get_intersect_df_of_timeIndexSiteBoundary(merged_df, feat)

    assert merged_df is not None, "None of x information was available !"

    # 시간순서는 합치는 도중에는 안바뀌니깐 추가 체크는 안함
    return merged_df


def get_tide_pred(cfg: OmegaConf) -> pd.DataFrame:
    csvs = os.listdir(f"{cfg.data_path}/{cfg.station}/조위관측소")
    csvs = [item for item in csvs if cfg.station in item]

    assert len(csvs) > 0, "no csv available !"

    INTERVAL = 60

    items = []
    for csv in csvs:
        csv_path = f"{cfg.reproduce.tide_pred_path}/{csv}"

        df = pd.read_csv(csv_path)
        df = df.set_index("record_time")
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()  # 뒤에서 일정 간격으로 리샘플링하므로 시간순서 맞춰야함
        # 1시간 간격 resampling
        # df = df.iloc[::INTERVAL]
        df = df.resample(f"{INTERVAL}T").mean()

        items.append(df)

    df_merged = pd.concat(items, axis=0)
    df_merged = df_merged.sort_index()
    df_merged.tide_level = df_merged.tide_level / 100

    return df_merged


def get_tide_pred_TWH(cfg: OmegaConf) -> pd.DataFrame:
    csvs = os.listdir(f"{cfg.data_path}/{cfg.station}/조위관측소")

    assert len(csvs) > 0, "no csv available !"
    items = []
    for csv in csvs:
        csv_path = f"{cfg.data_path}/{cfg.station}/조위관측소/{csv}"
        df = pd.read_csv(csv_path, encoding="euc-kr")
        df = df.set_index("Time")  # record_time
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()  # 뒤에서 일정 간격으로 리샘플링하므로 시간순서 맞춰야함
        # 1시간 간격 resampling
        # df = df.iloc[::INTERVAL]
        # df = df.resample(f"{INTERVAL}T").mean()

        items.append(df)

    df_merged = pd.concat(items, axis=0)
    df_merged = df_merged.sort_index()
    # df_merged.tide_level = df_merged.tide_level / 100

    assert is_equivalent_time_interval(
        df_merged.index, pd.Timedelta("60T")
    ), "Invalid time interval!"

    df_merged.rename(columns={"조위(cm)": "TWH"}, inplace=True)
    df_merged.TWH = df_merged.TWH / 100
    df_merged.prd_tide = df_merged.prd_tide / 100

    return df_merged


def get_Xlag_Xfuture_after_reading_obs(cfg: OmegaConf) -> tuple:
    """index, column변경하기, lagging 변수 추가 등"""

    df = merge_observatories_and_qc(cfg)

    # do pre-processing if you need it
    df = df.ffill(limit=2).bfill(limit=2)

    # FutureWarning: DataFrame.fillna with 'method' is deprecated and will raise
    # in a future version. Use obj.ffill() or obj.bfill() instead.
    df = df.interpolate(method="linear", limit_direction="both", axis=0, limit=3)

    if cfg.preprocess_ws_window_in_hour is not None:
        for feat in df.columns:
            if "ws" in feat:
                df[feat] = (
                    df[feat]
                    .rolling(
                        f"{cfg.preprocess_ws_window_in_hour * 60}T",
                        min_periods=cfg.min_periods,
                    )
                    .mean()
                )

    x, y = get_Xlag_Xfuture(cfg, df)

    return x, y


def get_Xlag_Xfuture(cfg: OmegaConf, df: pd.DataFrame) -> tuple:
    """index, column변경하기, lagging 변수 추가 등"""

    # assert is_equivalent_time_interval(
    #     df.index, pd.Timedelta("60T")
    # ), "There is missing timepoint. shift method will lead to nonsensical value!"

    idx_original = df.index.copy()
    x = pd.concat(
        [
            df.shift(periods=lag, freq="60T").add_suffix(f"_lag{lag:02d}")
            for lag in range(cfg.lagging_duration, -1, -1)
        ],
        axis=1,  # column이 늘어남
    ).loc[idx_original]

    if isinstance(cfg.pred_hour, str):
        values = cfg.pred_hour[6:-1]
        from_ = int(values.split("_")[0])
        to_ = int(values.split("_")[1])
        interval_ = int(values.split("_")[2])
        pred_hours = np.arange(from_, to_ + 1, interval_)
    else:
        pred_hours = cfg.pred_hours

    # 미래 자료는 낮은 index부터 높은 index가 시간순서에 맞음
    y_dummy = pd.concat(
        [
            df.shift(periods=-pred, freq="60T").add_suffix(f"_future{pred:02d}")
            for pred in pred_hours
        ],
        axis=1,  # column이 늘어남
    )

    if 0 not in pred_hours:
        y_dummy.loc[
            idx_original[-1]
        ] = np.nan  # 현재 정보가 없으면, 마지막 인덱스 자료는 사라지게 되므로. 따로 처리해야함.
    # 마지막 인덱스 외에도, lagging시간보다 더 길게 결측이 연속되면 새로만들어진 y_dummy
    # 에 자료가 없게된다. 이럴경우는 미리 이런 인덱스 찾아서 예외처리 해도되고,
    # 그냥 나중에 결과적으로 나오는 인덱스를 예외처리해도 됨.
    # 일단 후자로 처리함.
    not_exis_idx = df.index.difference(y_dummy.index)
    y = y_dummy.loc[idx_original.difference(not_exis_idx)]
    for idx in not_exis_idx:
        y.loc[idx] = np.nan
    y.sort_index(inplace=True)

    assert (y.index != df.index).sum() == 0, "index processing has some bug !!!"

    x.index.name = "datetime"
    y.index.name = "datetime"

    x.columns = get_multiColName_from_sinlgeCol(x.columns)
    # x.to_csv(
    #     f"data/processed/{cfg.station}_obs_all_observatory_merged_lag.csv",
    #     encoding="euc-kr",
    # )

    assert (y.index != x.index).sum() == 0, "index processing has some bug !!!"

    return x, y


def get_TWHfuture_and_RESfuture(cfg: OmegaConf, x: pd.DataFrame) -> tuple:
    df_tide_pred_TWH = get_tide_pred_TWH(cfg)

    # TWH - 예측천문조 = 잔차(해일고)
    y_residual = pd.DataFrame(
        index=df_tide_pred_TWH.index,
        data=(df_tide_pred_TWH.TWH - df_tide_pred_TWH.prd_tide),
        columns=["residual"],
    )

    if isinstance(cfg.pred_hour, str):
        values = cfg.pred_hour[6:-1]
        from_ = int(values.split("_")[0])
        to_ = int(values.split("_")[1])
        interval_ = int(values.split("_")[2])
        pred_hours = np.arange(from_, to_ + 1, interval_)
        pred_hours = np.concatenate([[0], pred_hours])  # 나중에 0은 diff 역계산 base로 쓰임
    else:
        pred_hours = cfg.pred_hours

    # shift연산 전에 규칙적인 시간간격인지 반드시 check!
    assert is_equivalent_time_interval(
        df_tide_pred_TWH.index, pd.Timedelta("60T")
    ), "There is missing timepoint. shift method will lead to nonsensical value!"

    assert is_equivalent_time_interval(
        y_residual.index, pd.Timedelta("60T")
    ), "There is missing timepoint. shift method will lead to nonsensical value!"

    # if "reproduce" in cfg.exp_name:  ?? reproduce던 predict던 lag00은 모두 씀. reproduce의 residual 하나만 안쓰지.
    #     x_revised = x.drop(columns=list(x.filter(regex="lag00").columns), inplace=False)

    idx_original = y_residual.index.copy()
    y_TWH = pd.concat(
        [
            df_tide_pred_TWH.TWH.to_frame()
            .shift(periods=-pred, freq="60T")
            .add_suffix(f"_future{pred:02d}")
            for pred in pred_hours
        ],
        axis=1,  # column이 늘어남
    ).loc[idx_original]

    y_res = pd.concat(
        [
            y_residual.shift(periods=-pred, freq="60T").add_suffix(
                f"_future{pred:02d}"
            )  # 미래의 정보를 현재로
            for pred in pred_hours
        ],
        axis=1,  # column이 늘어남
    ).loc[idx_original]

    assert len(x) == len(y_TWH), "TWH data X, y length mismatch !"

    if not is_df_column_sorted_in_timeOrder(cfg, y_TWH, is_future=True):
        y_TWH = y_TWH.iloc[:, ::-1]
    if not is_df_column_sorted_in_timeOrder(cfg, y_res, is_future=True):
        y_res = y_res.iloc[:, ::-1]

    # outlier qc
    outlier_value_based = y_residual[y_residual.residual > 2].index
    x.loc[outlier_value_based] = np.nan
    y_TWH.loc[outlier_value_based] = np.nan
    y_res.loc[outlier_value_based] = np.nan

    # diff 연산도 빈거 있으면 이상한 값 나옴 !!
    print(y_res[np.abs(y_res.diff().values) > 1].index)
    mask = list(y_res[np.abs(y_res.diff().values) > 1].index)

    if cfg.station == "Tongyeong":
        mask2 = [
            "2013-01-17 07:00",
            "2013-01-17 08:00",
            "2013-01-17 09:00",
            "2013-03-02 10:00",
            "2013-03-02 11:00",
            "2013-03-02 12:00",
            "2020-10-16 08:00",
            "2020-10-16 09:00",
            "2020-10-16 10:00",
        ]
    elif cfg.station == "Incheon":
        mask2 = [
            "2015-02-10 12:00:00",
            "2015-02-10 13:00:00",
            "2015-02-10 14:00:00",
            "2015-02-10 15:00:00",
            "2015-02-10 16:00:00",
            "2018-01-03 21:00:00",
            "2018-01-03 22:00:00",
            "2018-01-03 23:00:00",
            "2018-01-04 00:00:00",
            "2018-01-04 01:00:00",
            "2018-01-12 14:00:00",
            "2018-01-12 15:00:00",
            "2018-01-15 16:00:00",
            "2018-01-15 17:00:00",
            "2018-05-18 08:00:00",
            "2018-08-05 21:00:00",
            "2018-08-06 08:00:00",
            "2018-08-06 09:00:00",
            "2018-08-06 10:00:00",
            "2018-08-06 12:00:00",
            "2020-08-25 16:00:00",
            "2020-08-25 17:00:00",
            "2020-08-26 15:00:00",
            "2020-08-26 16:00:00",
            "2020-08-26 17:00:00",
            "2020-08-26 18:00:00",
        ]
    elif cfg.station == "Janghang":
        mask2 = ["2022-12-21 04:00"]
    else:
        mask2 = []

    mask.extend(pd.to_datetime(mask2))

    x.loc[mask] = np.nan
    y_TWH.loc[mask] = np.nan
    y_res.loc[mask] = np.nan

    return x, y_TWH, y_res
    """
    df_tide_pred = get_tide_pred(cfg)

    df_TWH = pd.read_csv(f"{cfg.reproduce.TWH_path}/TWH_{cfg.station}.csv")

    # 안쓰는 특징들 버리자. 파주기는 원래 없는듯.
    df_TWH = df_TWH.drop(columns=["풍향(deg)", "풍속(m/s)", "기압(hPa)"])
    df_TWH = df_TWH.rename(
        columns={
            "관측시간": "datetime",
            "조위(cm)": "TWH",
            "풍속(m/s)": "ws",
            "기압(hPa)": "ap",
        }
    )

    # 시간 format이 달라서 변환해야함.
    time_stringFormat_fixed = [
        item.replace("/", "-") if "/" in item else item
        for item in df_TWH.datetime
    ]
    if cfg.station == "Tongyeong":
        # 통영에 특정 시간이 이상하게 기록되어서 하드코딩 조치함.
        idx = [
            i
            for i, item in enumerate(time_stringFormat_fixed)
            if len(item) < 19
        ]
        time_stringFormat_fixed[idx[0]] = "2" + time_stringFormat_fixed[idx[0]]

    df_TWH = df_TWH.set_index(pd.to_datetime(time_stringFormat_fixed))
    df_TWH = df_TWH.sort_index()
    df_TWH = df_TWH.drop(columns=["datetime"])

    # 1시간 간격 resampling
    df_TWH = df_TWH.replace("-", np.nan)
    df_TWH = df_TWH.astype(float)

    df_TWH = df_TWH.resample("60T").mean()
    # df_TWH = df_TWH[::60]

    # 중복 정보가 있어서 중복 제거
    df_TWH = df_TWH[~df_TWH.index.duplicated(keep="last")]
    # TODO 결측시간 보간?

    # x의 여러 지점 각각에 대해서 중복 인덱스 찾고, 그 결과들을 합치기
    # 총수위 중복인덱스 처리
    idx_for_x = []
    idx_for_df_TWH = []
    for i, idx in enumerate(x.index):  # x가 중복있거나 아니거나 작동
        if idx in df_TWH.index:
            idx_for_x.append(i)
            idx_for_df_TWH.append(df_TWH.index.get_loc(idx))

    x_filtered = x.iloc[idx_for_x]
    df_TWH_filtered = df_TWH.iloc[idx_for_df_TWH]

    # TWH 후처리
    df_TWH_filtered.TWH = df_TWH_filtered.TWH / 100  # 단위 변환
    # TODO
    # A value is trying to be set on a copy of a slice from a DataFrame.
    # Try using .loc[row_indexer,col_indexer] = value instead

    # 예측조위 중복인덱스 처리
    idx_for_x2 = []
    idx_for_df_tidePred = []
    for i, idx in enumerate(x_filtered.index):
        if idx in df_tide_pred.index:
            idx_for_x2.append(i)
            idx_for_df_tidePred.append(df_tide_pred.index.get_loc(idx))

    df_tide_pred_filtered = df_tide_pred.iloc[idx_for_df_tidePred]
    x_filtered2 = x_filtered.iloc[idx_for_x2]
    df_TWH_filtered2 = df_TWH_filtered.iloc[idx_for_x2]

    assert (
        sum(df_TWH_filtered2.index != df_tide_pred_filtered.index) == 0
    ), "index filtering is nonsensical !"
    assert (
        sum(x_filtered2.index != df_TWH_filtered2.index) == 0
    ), "index filtering is nonsensical !"

    """


def get_RESlag(
    df: pd.DataFrame,
    lagging_duration: int,
    freq: str = "60T",
    is_lag0_included: bool = False,
) -> pd.DataFrame:
    # -1부터 -6까지 residual 정보 추가하기. 0은 정답이니까 넣으면 안됨
    # FIXME scaling 적용해야하지만, 일단은 once방식이니깐 무시

    if is_lag0_included:
        final_idx = -1
    else:
        final_idx = 0

    dummy = pd.concat(
        [
            df.shift(lag, freq=freq).add_suffix(f"_lag{lag:02d}")
            for lag in range(lagging_duration, final_idx, -1)  # 현재는 제외
        ],
        axis=1,  # column이 늘어남
        # join="inner",
    )
    res_lag = pd.DataFrame(index=df.index, columns=dummy.columns)
    res_lag[dummy.columns] = dummy
    res_lag.fillna(0, inplace=True)

    return res_lag


def replace_Xy_with_numerical_model(
    cfg: OmegaConf,
    X_nm: pd.DataFrame,
    y_nm: pd.DataFrame,
) -> tuple:
    for site in cfg.sites:
        site_idx = cfg.sites.index(site) + 1

        for feat in ["ap", "ws", "wh"]:
            nm_model = "CWW3" if feat == "wh" else "WRF"

            nm_tmp = pd.read_csv(
                f"data/수치모델/processed/{nm_model}_{cfg.station}_{site}_{feat}.csv",
                index_col="Unnamed: 0",
            )
            nm_tmp.index = pd.to_datetime(nm_tmp.index)

            if feat == "wh":
                new_idx = pd.date_range(nm_tmp.index[0], nm_tmp.index[-1], freq="60T")
                nm_tmp_interp = pd.DataFrame(index=new_idx, columns=nm_tmp.columns)
                nm_tmp_interp.loc[nm_tmp.index] = nm_tmp.values
                nm_tmp_interp = nm_tmp_interp.astype(float)
                nm_tmp_interp.interpolate("linear", axis=0, inplace=True, limit=3)
                nm_tmp = nm_tmp_interp.copy()

            # numerical model, X의 intersection
            intersection_tmp = nm_tmp.index.intersection(X_nm.index)
            intersection = X_nm.index.intersection(intersection_tmp)

            nm_tmp = nm_tmp.loc[intersection]
            X_nm = X_nm.loc[intersection]
            y_nm = y_nm.loc[intersection]

            # extract laging and future informations
            nm_data_lag, nm_data_future = get_Xlag_Xfuture(cfg, nm_tmp)

            # 덮어쓸 칼럼 이름 미리 뽑기
            cols_X = X_nm.filter(like=f"{feat}-{cfg.y_keyword}{site_idx}").columns
            if feat == cfg.pred_feature:
                # TODO rename을 하지.. 말자... 나중에 괜히 혼선 생기기 쉬울거 같음.
                # 이미 exp_name에 명시되어있으니까 그거에 의존해보자.
                # new_X_columns = {
                #     col: col.replace("_lag", "-NMresidual_lag") for col in cols_X
                # }
                # new_y_columns = {
                #     col: col.replace("_future", "-NMresidual_future")
                #     for col in cols_y
                # }
                cols_y = y_nm.filter(like=f"{feat}-{cfg.y_keyword}{site_idx}").columns

                # residual 계산
                X_nm[cols_X] -= nm_data_lag.values

                if len(cols_y) != 0:
                    y_nm[cols_y] -= nm_data_future.values

            else:
                # residual 없이 값 자체를 lag에만 덮어쓰기
                X_nm[cols_X] = nm_data_lag.values

    return X_nm, y_nm, nm_data_lag, nm_data_future
