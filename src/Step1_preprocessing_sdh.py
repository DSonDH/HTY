from typing import List
import os
import sys
import argparse
import pandas as pd
import numpy as np
import joblib

from omegaconf import OmegaConf
from pathlib import Path

sys.path.append("/home/sdh/HTY")
from data.tsunami_dates import METEO, RIVER_HIGH
from utils import is_df_column_sorted_in_timeOrder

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


def get_typhoon_indices(cfg: OmegaConf, x: pd.DataFrame) -> List[pd.Index]:
    csvs = os.listdir(cfg.typhoon_csv_path)

    assert ("obs" not in x.columns) or (
        "pred" not in x.columns
    ), "test output should not be here for typhoon judgement. 이미 만들어진거 쓰렴."

    rsmc_info = joblib.load("data/typhoon_10year_forecast/typhoon_info.pkl")

    indices = []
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

            time_indices_interpolated_pred = pd.date_range(
                df_info.datetime.min(), df_info.datetime.max(), freq="60T"
            )

        elif cfg.typhoon_by == "KMA":
            csv = pd.read_csv(f"{cfg.typhoon_csv_path}/{csv_name}", encoding="euc-kr")

            # typhoon_dist = calc_typhoon_dist(
            #     LAT_LON_DICT[cfg.station], csv["위도"], csv["경도"]
            # )
            # csv["typhoon_dist"] = typhoon_dist

            # time_indices_real_data = pd.date_range(
            #     csv["분석시간"].min(), csv["분석시간"].max(), freq="360T"
            # )
            time_indices_interpolated_pred = pd.date_range(
                csv["분석시간"].min(), csv["분석시간"].max(), freq="60T"
            )
        else:
            raise ValueError("specify correct typhoon information source !")

        # real_data_bool = csv["예측간격"] == 0
        # typhoon_dist_real_data = csv["typhoon_dist"][real_data_bool]

        # df_typhoon_dist = pd.DataFrame(
        #     index=time_indices_interpolated_pred, columns=["typhoon_dist"]
        # )

        # feature of interest
        # 태풍시기 가장 높은 파고 기준
        intersect = x.index.intersection(time_indices_interpolated_pred)
        if len(intersect) > 0:
            if ("TWH" in cfg.exp_name) and (cfg.TWH.train_with != "step1Tr"):
                foi = x.loc[intersect][f"pred_01_wh"]
            else:
                foi = x.loc[intersect]["wh"]["lag00"]
                # x.iloc[59162 : 59199]["wh"]["lag00"]
                # x.index.get_loc(intersect[-1])
        else:
            foi = []

        if len(foi) > 0:
            criteria_time = foi.index[foi.argmax()]

            # for i, idx in enumerate(time_indices_real_data):
            #     df_typhoon_dist.loc[idx, :] = typhoon_dist.values[i]
            """ nearest dist 기준 criteria time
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
            """
            time_indices_v2 = pd.date_range(
                criteria_time - pd.Timedelta("12H"),
                criteria_time + pd.Timedelta("12H"),
                freq="60T",
            )

            indices.extend(time_indices_v2)

    return indices


def get_riverHigh_indices() -> list:
    indices = []
    for i in range(len(RIVER_HIGH)):
        start, end = RIVER_HIGH[i]
        time_indices_ver2 = pd.date_range(start, end, freq="60T")
        indices.extend(time_indices_ver2)

    return indices


def get_meteoTsunami_indices() -> list:
    indices = []
    for i in range(len(METEO)):
        start, end = METEO[i]
        time_indices_ver2 = pd.date_range(start, end, freq="60T")
        indices.extend(time_indices_ver2)

    return indices


def get_xy_from_raw(cfg: OmegaConf) -> tuple:
    """전처리 : raw 데이터 가공, lagging 변수 추가 등
    # Warning! row로 여러 지점을 합칠 때 duplicate timestamp들을 만들어놓으면,
    나중에 엉뚱한 시간대를 건드려서 원하지 않는 결과가 나올 수 있음 !!!!!
    """

    csvs = os.listdir(f"{cfg.qc_csv_path}")
    csvs = [item for item in csvs if cfg.station in item]

    sites = [item.split("_")[-1][:-4] for item in csvs]

    x_to_be_merged = []
    y_to_be_merged = []
    for csv in csvs:
        _csv = pd.read_csv(f"{cfg.qc_csv_path}/{csv}")
        _csv = _csv.rename(columns={"일시": "time"})
        _csv = _csv.set_index("time")
        _csv.index = pd.to_datetime(_csv.index)

        df = pd.DataFrame(index=_csv.index)

        renamer = cfg.input_features
        foi = cfg.input_feature_kor.copy()
        if cfg.station == "Janghang":
            # 위에 copy 안하면 cfg원본까지 바뀜 ...
            foi += ["riverHeight"]
            renamer += ["riverHeight"]

        for i, feature in enumerate(foi):
            csv_dummy = _csv.filter(like=feature)
            csv_dummy = csv_dummy.rename(columns={csv_dummy.columns[0]: renamer[i]})
            df = pd.concat([df, csv_dummy], axis=1)

        df = df.sort_index()

        # time index duplication check
        if len(df.index.unique()) != len(df):
            assert False, "어떻게 중복된거 처리할지 고민하기"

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

        if isinstance(cfg.pred_hour, str):
            values = cfg.pred_hour[6:-1]
            from_ = int(values.split("_")[0])
            to_ = int(values.split("_")[1])
            interval_ = int(values.split("_")[2])
            pred_hours = np.arange(from_, to_ + 1, interval_)
        else:
            pred_hours = cfg.pred_hours

        y = pd.concat(
            [
                df.shift(-1 * pred).add_prefix(f"pred_{pred:02d}_")
                for pred in pred_hours
            ],
            axis=1,  # column이 늘어남
        )

        x.index.name = "datetime"
        y.index.name = "datetime"

        index = [
            (i.split("_")[0] + i.split("_")[1], i.split("_")[2]) for i in x.columns
        ]
        col1 = [index[i][1] for i in range(len(index))]
        col2 = [index[i][0] for i in range(len(index))]
        x.columns = [col1, col2]  # 2중 column

        x_to_be_merged.append(x)
        y_to_be_merged.append(y)

    assert (
        len(set([x_to_be_merged[i].shape[1] for i in range(len(x_to_be_merged))])) == 1
    ), "x column size mismatch !"

    assert (
        len(set([y_to_be_merged[i].shape[1] for i in range(len(y_to_be_merged))])) == 1
    ), "y column size mismatch !"

    # merge along row direction with multi-index (site_name, TimeStamp)
    x_merged = pd.concat(x_to_be_merged, axis=0)
    y_merged = pd.concat(y_to_be_merged, axis=0)
    # x_merged = pd.concat(x_to_be_merged, axis=0, keys=sites)
    # y_merged = pd.concat(y_to_be_merged, axis=0, keys=sites)

    # lagging 순서가 중요한 특히 iter, chain 모드에서는
    # lagging끝이 맨 왼쪽, lagging00이 맨 오른쪽에 있어야함.
    if not is_df_column_sorted_in_timeOrder(x_merged):
        x_merged = x_merged.iloc[:, ::-1]
    if not is_df_column_sorted_in_timeOrder(y_merged):
        y_merged = y_merged.iloc[:, ::-1]

    return x_merged, y_merged



def get_x_from_AImodel_pred_output(cfg: OmegaConf) -> pd.DataFrame:
    x = None
    for feature in cfg.input_features:
        target = (
            f"./outputs/log_{cfg.TWH.csv_as_input_exp_name}/{cfg.station}/"
            + f"{cfg.pred_hour}/{feature}/{cfg.model_version}/"
            + f"{cfg.model_name}_{cfg.roc}"
        )
        csv_path = list((Path(target)).glob("**/obs_pred_allCV_best.csv"))[0]
        csv = pd.read_csv(str(csv_path))
        assert len(csv) > 0, "recorded csv has no informations !"

        csv = csv.set_index(pd.to_datetime(csv.datetime))
        csv = csv.drop(columns=["datetime"])

        feature_tmp = csv.filter(like=f"{feature}")
        feature_pred = feature_tmp.filter(like="pred")
        feature_obs = feature_tmp.filter(like="obs")

        if x is None:
            x = pd.DataFrame(index=csv.index)

        # obs로 채워서 pred랑 비교하고싶으면 코드 바꾸기
        x = pd.concat([x, feature_pred], axis=1)
    assert x is not None, "None of x information was available !"

    if not is_df_column_sorted_in_timeOrder(x):
        x = x.iloc[:, ::-1]

    return x


def get_tide_pred(cfg: OmegaConf) -> pd.DataFrame:
    csvs = os.listdir(cfg.TWH.tide_pred_path)
    csvs = [item for item in csvs if cfg.station in item]

    assert len(csvs) > 0, "no csv available !"

    itv = 60

    for i, csv in enumerate(csvs):
        csv_path = f"{cfg.TWH.tide_pred_path}/{csv}"
        if i == 0:
            df = pd.read_csv(csv_path)
            df = df.set_index("record_time")
            df.index = pd.to_datetime(df.index)
            df = df.iloc[::itv]
        else:
            df_tmp = pd.read_csv(csv_path)
            df_tmp = df_tmp.set_index("record_time")
            df_tmp.index = pd.to_datetime(df_tmp.index)

            # 1시간 간격 resampling
            # FIXME 1시간 average하는게 좀 더 통상적이래            
            df_tmp = df_tmp.iloc[::itv]

            assert (
                len(df.index.intersection(df_tmp.index)) == 0
            ), "each csv has duplicated informations !"

            df = pd.concat([df, df_tmp])

    df.tide_level = df.tide_level / 100

    return df


def get_y_TWH_lag_and_y_res_lag(cfg: OmegaConf, x: pd.DataFrame) -> tuple:
    df_tide_pred = get_tide_pred(cfg)

    y_TWH = pd.read_csv(f"{cfg.TWH.TWH_path}/TWH_{cfg.station}.csv")

    # 안쓰는거. 파주기가 있었어야 함.
    y_TWH = y_TWH.drop(columns=["풍향(deg)", "풍속(m/s)", "기압(hPa)"])

    # 1시간 간격 resampling
    # FIXME 1시간 average하는게 좀 더 통상적이래
    y_TWH = y_TWH[::60]

    y_TWH = y_TWH.rename(
        columns={
            "관측시간": "datetime",
            "조위(cm)": "TWH",
            "풍속(m/s)": "ws",
            "기압(hPa)": "ap",
        }
    )

    # 얘 시간이 이상하게 기록되어서 하드코딩 조치함.
    test = [item.replace("/", "-") if "/" in item else item for item in y_TWH.datetime]
    if cfg.station == "Tongyeong":
        test[2880] = "2" + test[2880]

    y_TWH.datetime = pd.to_datetime(test)
    y_TWH = y_TWH.set_index(y_TWH.datetime)
    y_TWH = y_TWH.drop(columns=["datetime"])

    # X 는 2년치 학습기간에서 추출한거고,
    # y 는 10년치 모은 자료라
    # y를 2년치로 줄인다.
    intersection = y_TWH.index.unique().intersection(x.index)
    
    x = x.loc[intersection]
    y_TWH = y_TWH.loc[intersection]
    y_TWH = y_TWH.replace("-", np.nan)
    y_TWH = y_TWH.astype(float)
    y_TWH.TWH = y_TWH.TWH / 100  # 단위 변환

    intersection2 = df_tide_pred.index.intersection(x.index)
    df_tide_pred = df_tide_pred.loc[intersection2]
    x = x.loc[intersection2]
    y_TWH = y_TWH.loc[intersection2]

    # TWH - 예측천문조 = 잔차(해일고)
    y_residual = pd.DataFrame(
        index=y_TWH.index[intersection2],
        data=(y_TWH.TWH - df_tide_pred.tide_level[intersection]),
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

    y_TWH_lag = pd.concat(
        [y_TWH.shift(-1 * pred).add_prefix(f"gt_{pred:02d}_") for pred in pred_hours],
        axis=1,  # column이 늘어남
    )

    y_res_lag = pd.concat(
        [
            y_residual.shift(-1 * pred).add_suffix(f"_{pred:02d}_TWH")
            for pred in pred_hours
        ],
        axis=1,  # column이 늘어남
    )

    assert len(x) == len(y_TWH_lag), "TWH data X, y length mismatch !"

    if not is_df_column_sorted_in_timeOrder(y_TWH_lag):
        y_TWH_lag = y_TWH_lag.iloc[:, ::-1]
    if not is_df_column_sorted_in_timeOrder(y_res_lag):
        y_res_lag = y_res_lag.iloc[:, ::-1]

    return y_TWH_lag, y_res_lag


def get_xy(cfg: OmegaConf) -> tuple:
    """get x from model outputs and get y from GT csv file
    # This function is based on another main file
        that using for loop, specifing study item (pred_hour, model, etc.)
    """
    if "TWH" in cfg.exp_name:
        if cfg.TWH.train_with == "step1Tr":
            x_from_raw, _ = get_xy_from_raw(cfg)
            y_TWH_lag, y_res_lag = get_y_TWH_lag_and_y_res_lag(cfg, x_from_raw)
            return x_from_raw, y_TWH_lag, y_res_lag

        elif cfg.TWH.train_with == "step1Te":
            x_from_model = get_x_from_AImodel_pred_output(cfg)
            y_TWH_lag, y_res_lag = get_y_TWH_lag_and_y_res_lag(cfg, x_from_model)
            return x_from_model, y_TWH_lag, y_res_lag

        else:
            raise ValueError("only step1Tr or step1Te !")
    else:
        x_from_raw, y_from_raw = get_xy_from_raw(cfg)
        
        return x_from_raw, y_from_raw


def preprocess_pipeline(cfg: OmegaConf) -> None:
    """preprocessing whole procedures. get x and y, add meta informations and save"""

    if "TWH" in cfg.exp_name:
        x, y_TWH, y_residual = get_xy(cfg)
    else:
        x, y = get_xy(cfg)

    # additional meta information processing block
    if cfg.give_weight_by is not None:
        if "TWH" in cfg.exp_name:
            dummy = cfg.give_weight_by.criteria
            criteria = dummy.split("_")[0]
            threshold = float(dummy.split("_")[-1])
            boolean = y_TWH["gt_01_TWH"].shift(-1) >= threshold

            x[f"weight_by_{criteria}"] = 0
            x.loc[x.index[boolean], f"weight_by_{criteria}"] = 1

        else:
            dummy = cfg.give_weight_by.criteria
            criteria = dummy.split("_")[0]
            threshold = float(dummy.split("_")[-1])
            boolean = x[criteria]["lag00"] >= threshold

            x[f"weight_by_{criteria}"] = 0

            # FIXME: wrong code !
            x.loc[x.index[boolean], f"weight_by_{criteria}"] = 1  # 4458 
            
            # FIXME: right code !
            # x.iloc[np.where(boolean)][f"weight_by_{criteria}"] = 1
            # x.iloc[np.where(boolean), -1] = 1
            
            # remove it
            # record = []
            # for idx in x.index[boolean]:
            #     print(x.loc[idx, :])
            #     record.append(len(x.loc[idx, :]))
            
    # FIXME weight_by_wh로 찾은 인덱스랑, 실제로 값이 할당된 갯수가 다름.
    # FIXME boolean으로 찾은 인덱스 하나는 높은파고이지만, 같은 익덱스의 다른 지점은
    # 파고가 안높을수도 있으니 boolean 적용하는 조건을 바꿔야함 !!
    # 혹은 boolean true인 iloc으로. loc으로 하면 중복생겨서 안되고.
    # TODO: 항을 추가해서 double index로 만들면 이런 고민 없이 중복 날릴 수 있음
    # 앞으로 double index로 일반화하는 코드로 싹 바꿀까 ...
    # 지금은 한 항 위주로 했지만 앞으로 여러항 합칠수도 있으니

    # x.index[boolean]랑 2229
    # x.index[boolean].unique()랑 2203 길이가 다름...
    # 그 말은, 2229가 실제 파고 > 3인거고
    # 그 중에 같은시기 여러 지점이 다 파고 > 3이어서 중복제거하면 제거되는 경우였던 거임.
    # 실제 바꿔야 했던거는 2229개지, 4458개가 아니었던거임!
    # 즉, 엉뚱한거를 가중치 줬던거임...

    """ code for debugging 
    sum(x.weight_by_wh)  # 4406 !!
    len(x.index.unique()) * 2  # 전체 갯수는 정확히 2배. 2개 지점이 모인 자료임.
    a = x[x.weight_by_wh == 1].index  # 4406 !!
    b = x.loc[x.index[boolean], :].index  # 2229 -> 4458
    
    
    # 그럼, boolean인건 전부 wh > 3이고 boolean 아닌건 전부 wh < 3일까?
    test_bool = x.loc[x.index[boolean], "wh"]["lag00"]
    test_non_bool = x.loc[x.index[~boolean], "wh"]["lag00"]

    test_bool.max()
    test_bool.min()
    test_non_bool.max()
    test_non_bool.min()
    
    # 아니 ... 섞여있네 ... ㅡㅡ
    # boolean으로 찾은 인덱스 하나는 높은파고이지만, 같은 익덱스의 다른 지점은
    # 파고가 안높을수도 있으니 boolean 적용하는 조건을 바꿔야함 !!
    sum(test_bool)
    sum(test_bool > 3)
    sum(test_non_bool > 3)

    # 2022-11-30  # 자정은 이렇게 표기되는건가
    b.difference(a, sort=False)  # None ??!! 갯수는 다르면서 어떻게 ... 중복이 있어서 그런가
    """

    if cfg.add_typhoon_info:
        x["is_typhoon"] = 0
        # x["typhoon_dist"] = cfg.give_weight_by.default_dist
        # x["center_pressure"] = -100
        # x["maxWS"] = -100

        time_indices_v2 = get_typhoon_indices(cfg, x)
        x.loc[time_indices_v2, "is_typhoon"] = 1
        print(f"{len(time_indices_v2)} hours of typhoon informations updated !")

    if not cfg.processed_obs_path.endswith(".pkl"):
        save_fullPath = (
            f"{cfg.processed_obs_path}/{cfg.station}_{cfg.data_obs_suffix}.pkl"
        )
    else:
        save_fullPath = cfg.processed_obs_path

    # save preprocessing results
    if "TWH" in cfg.exp_name:
        joblib.dump({"x": x, "y_TWH": y_TWH, "y_residual": y_residual}, save_fullPath)
    else:
        joblib.dump({"x": x, "y": y}, save_fullPath)

    """legacy : is_typhoon 추가하는 옛날 버전 코드
        # dist 범위랑, 파고 기준 인덱스랑 달라서 없는 시간을 참조하는 일이 발생하는 듯 함.
        # 어차피 성능 얼마 오르지도 않을거, 말도 안되는 방식 고민하느니 그냥
        # 빼버리는게 나을것임...
        # 즉 typhoon dist는 파고 고려하는 순간 뺀다.
        # center_pressure, max wind speed도 동일한 이유로
        # 구할 수 없는(태풍기록 보다 이른 시기) 시기가 += 12시간 범위에 잡히므로
        # 뺀다!

        # real_count = 0
        # for i, idx in enumerate(time_indices_v2):
        #     if idx in df_typhoon_dist.index:
        #         x.loc[idx, "typhoon_dist"] = df_typhoon_dist.loc[idx, :].value
        #         # TODO add 중심기압, 최대풍속
        #         df_typhoon_pred_interped = get_interpolated_csv(
        #             csv, str(csv["분석시간"][i])
        #         )
        #         x.loc[idx, "center_pressure"] = df_typhoon_pred_interped["중심기압"][
        #             idx
        #         ]
        #         x.loc[idx, "maxWS"] = df_typhoon_pred_interped["최대풍속"][idx]
        #         real_count += 1

        #     else:
        #         if real_count == 0:
        #             x.loc[idx, "typhoon_dist"] = df_typhoon_dist.iloc[0][
        #                 "typhoon_dist"
        #             ]
        #             # 이전 정보는 interpolation할 소스가 하나 없으므로, nearest neighbor로.
        #             bool_ = csv["분석시간"] == str(df_typhoon_dist.index[0])
        #             index_ = csv.index[bool_][0]
        #             x.loc[idx, "center_pressure"] = csv["중심기압"][index_]
        #             x.loc[idx, "maxWS"] = csv["최대풍속"][index_]

        #         else:
        #             x.loc[idx, "typhoon_dist"] = df_typhoon_dist.iloc[-1][
        #                 "typhoon_dist"
        #             ]

        #             df_typhoon_pred_interped = get_interpolated_csv(
        #                 csv, str(df_typhoon_dist.index[-1])
        #             )

        #             x.loc[idx, "center_pressure"] = df_typhoon_pred_interped[
        #                 "중심기압"
        #             ][idx]
        #             x.loc[idx, "maxWS"] = df_typhoon_pred_interped["최대풍속"][idx]
    """


# if __name__ == "__main__":
#     parser = argparse.ArgumentParser(description="HTY tuning code")
#     parser.add_argument(
#         "--config_name",
#         type=str,
#         default=f"config_TWH.yaml",
#         help="config for an experiment",
#     )
#     args = parser.parse_args()

#     cfg = OmegaConf.load(f"./conf/{args.config_name}")

#     for station in cfg.stations:
#         cfg.station = station

#         preprocess_pipeline(cfg)
