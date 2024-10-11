from typing import Tuple, Union, Optional, List, Generator, Dict, Any
import os
import sys
import joblib
import pandas as pd
import numpy as np
import torch
import scipy.interpolate

sys.path.append("/home/sdh/HTY")
from torch import Tensor
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from pathlib import Path
from omegaconf import OmegaConf
from typing import List, Union
from sklearn.model_selection import StratifiedGroupKFold, KFold
from data.recorded_latlon import LAT_LON_DICT_tideObservatory
from data.recorded_station_codes import (
    kma_asos_kr2code,
    kma_buoy_kr2code,
    khoa_buoy_kr2code,
    khoa_tideObs_en2kr,
    khoa_tideObs_kr2code,
    hrfco_river_kr2code,
)
from data.recorded_dates import (
    DATES_QC_RESIDUAL,
    get_target_times,
    get_target_times_dict,
    get_endOfMonth_and_fifteenthDayOfMonth,
)
from utils import (
    get_scaler_transformer,
    is_df_column_sorted_in_timeOrder,
    get_intersect_df_of_timeIndexSiteBoundary,
    is_equivalent_time_interval,
    get_multiColName_from_sinlgeCol,
    get_singleColName_from_multiCol,
    get_index_of_matching_substring,
)



def preprocess_pipeline_HTY_columnWise_and_save(cfg: OmegaConf) -> None:
    """preprocessing whole procedures.
    y를 여기서 추출하지 않고, step2 과정에서 뽑는다. 여기서는 전체를 저장하고 반환.
    """
    df_obs = merge_observatories_and_qc(cfg)

    df_typhoon = get_typhoon_information(cfg, df_obs)

    assert (
        len(df_typhoon.index.difference(df_obs.index)) == 0
    ), "df_obs에는 없는 태풍정보 기간이 있으므로 추가처리 필요"

    # merge typhoon information
    for col in df_typhoon.columns:
        df_obs[col] = df_typhoon[col]
        mask = df_obs.index[df_obs[col].isna()]
        df_obs.loc[mask, col] = 0
        assert df_obs[col].isna().sum() == 0

    print(f"{len(df_typhoon)} hours of typhoon informations updated !")

    # save
    if not cfg.processed_obs_Xy_path.endswith(".pkl"):
        save_fullPath = (
            f"{cfg.processed_obs_Xy_path}/{cfg.station}_{cfg.data_obs_suffix}.pkl"
        )
    else:
        save_fullPath = cfg.processed_obs_Xy_path

    joblib.dump({"data": df_obs}, save_fullPath)


def merge_observatories_and_qc(cfg: OmegaConf) -> pd.DataFrame:
    """KMA, ASOS, KHOA, 홍수통제소 순서대로 자료 합치고, 간단한 QC진행.
    그냥 모든 폴더를 recursive하게 읽도록 하면 구현은 깔끔해지지만,
    자료 별 예외처리 등이 달라서 구현 일일히 함
    """
    RENAMER_KMA = {
        "일시": "datetime",
        "풍속(m/s)": "ws",
        "현지기압(hPa)": "ap",
        "유의파고(m)": "wh",  # 단위 체크
        "파주기(sec)": "wp",
    }
    # main csv
    csv = pd.DataFrame(
        index=pd.date_range(
            cfg.experiment_start_date,
            cfg.experiment_end_date,
            freq=cfg.time_interval,
            inclusive="left",
        )
    )
    # laod buoyKMA
    csv_buoyKMA_dirs = os.listdir(f"{cfg.data_path}/{cfg.station}/해양기상부이")
    for csv_buoyKMA in csv_buoyKMA_dirs:
        site_kr = csv_buoyKMA.split("_")[1].split(".")[0]
        code = kma_buoy_kr2code[site_kr]

        csv_buoyKMA_tmp = pd.read_csv(
            f"{cfg.data_path}/{cfg.station}/해양기상부이/{csv_buoyKMA}",
            encoding="euc-kr",
        )

        # rename columns
        new_name_buoyKMA = [
            f"KMA-buoy-{code}-{item}" if item != "datetime" else item
            for item in RENAMER_KMA.values()
        ]
        new_name_buoyKMA_dict = {
            item: value for item, value in zip(RENAMER_KMA.values(), new_name_buoyKMA)
        }
        csv_buoyKMA_tmp = csv_buoyKMA_tmp.rename(columns=RENAMER_KMA)[
            RENAMER_KMA.values()
        ]
        csv_buoyKMA_tmp = csv_buoyKMA_tmp.rename(columns=new_name_buoyKMA_dict)

        # set index as datetime and sort ascending order
        csv_buoyKMA_tmp.datetime = pd.to_datetime(csv_buoyKMA_tmp.datetime)
        csv_buoyKMA_tmp = csv_buoyKMA_tmp.set_index("datetime")
        csv_buoyKMA_tmp.sort_index(inplace=True)

        csv_buoyKMA_tmp.drop_duplicates(keep="last", inplace=True)

        # column 별로 이름 다르게 csv에 합치기
        # ex: KMAbuoy1, KMAbuoy2, ...
        for feat in new_name_buoyKMA[1:]:
            csv[f"{feat}"] = csv_buoyKMA_tmp[feat]

    # load ASOS
    csv_asos_dirs = os.listdir(f"{cfg.data_path}/{cfg.station}/종관기상관측")
    if len(csv_asos_dirs) == 0:
        csv[f"rain"] = 0.0
        csv[f"solarRadiation"] = 0.0
    else:
        for i, csv_asos in enumerate(csv_asos_dirs):
            site_kr = csv_asos.split("_")[1].split(".")[0]
            code = kma_asos_kr2code[site_kr]

            csv_asos_tmp = pd.read_csv(
                f"{cfg.data_path}/{cfg.station}/종관기상관측/{csv_asos}",
                encoding="euc_kr",
            )
            # csv_hongsu.index = pd.to_datetime(csv_hongsu.index)
            csv_asos_tmp = csv_asos_tmp.replace(" ", np.nan)
            csv_asos_tmp.일시 = pd.to_datetime(csv_asos_tmp.일시)
            csv_asos_tmp = csv_asos_tmp.set_index("일시")
            csv_asos_tmp.sort_index(inplace=True)

            assert (
                "강수량(mm)" in csv_asos_tmp.columns
            ), "Another string format is shown!"
            csv[f"KMA-asos-{code}-rain"] = csv_asos_tmp["강수량(mm)"]
            # matching index에만 추가됨
            csv[f"KMA-asos-{code}-rain"] = csv[f"KMA-asos-{code}-rain"].fillna(0.0)

            if "일사량" in csv_asos_tmp.columns:
                csv[f"KMA-asos-{code}-solarRadiation"] = csv_asos_tmp["일사량"]
                # matching index에만 추가됨
            elif "일사(MJ/m2)" in csv_asos_tmp.columns:
                csv[f"KMA-asos-{code}-solarRadiation"] = csv_asos_tmp["일사(MJ/m2)"]
                # matching index에만 추가됨
            else:
                raise ValueError("일사량 column이 없음")

            csv[f"KMA-asos-{code}-solarRadiation"] = csv[
                f"KMA-asos-{code}-solarRadiation"
            ].fillna(0.0)

    # load buoyKHOA
    RENAMER_KHOA = {
        # "관측시간": "datetime",
        "풍속(m/s)": "ws",
        "기압(hPa)": "ap",
        "유의파고(MOSE.HF)(m)": "wh",
        "유의파주기(MOSE.HF)(sec)": "wp",
    }
    csv_buoyKHOA_dirs = os.listdir(f"{cfg.data_path}/{cfg.station}/해양관측부이")
    for csv_buoyKHOA in csv_buoyKHOA_dirs:
        site_kr = csv_buoyKHOA.split("_")[1].split(".")[0]
        code = khoa_buoy_kr2code[site_kr]

        csv_buoyKHOA = pd.read_csv(
            f"{cfg.data_path}/{cfg.station}/해양관측부이/{csv_buoyKHOA}",
            encoding="euc_kr",
            low_memory=False,
        )
        csv_buoyKHOA.관측시간 = pd.to_datetime(csv_buoyKHOA.관측시간)
        csv_buoyKHOA = csv_buoyKHOA.set_index("관측시간")
        csv_buoyKHOA.index = csv_buoyKHOA.index.rename("datetime")
        csv_buoyKHOA.sort_index(inplace=True)

        # FIXME: 이거 일반화되면 이런 예외처리는 없어져야함.

        # 210901 00:00부터 염분이 사라지고 칼럼인덱스가 하나씩 줄어들어서 예외처리.
        index_debug = csv_buoyKHOA.index.get_loc("2021-09-01 00:00:00")
        csv_buoyKHOA_error = csv_buoyKHOA[index_debug:]
        csv_buoyKHOA_normal = csv_buoyKHOA.iloc[:index_debug]

        errorFix_column_index = [
            csv_buoyKHOA_normal.columns.get_loc(item) - 1
            for item in list(RENAMER_KHOA.keys())
        ]

        columns_after = csv_buoyKHOA_error.columns[errorFix_column_index]
        csv_buoyKHOA_error = csv_buoyKHOA_error.loc[:, columns_after]
        RENAMER_KHOA_error = {
            columns_after[i]: list(RENAMER_KHOA.values())[i]
            for i in range(len(RENAMER_KHOA))
        }
        csv_buoyKHOA_error = csv_buoyKHOA_error.rename(columns=RENAMER_KHOA_error)[
            RENAMER_KHOA_error.values()
        ]

        csv_buoyKHOA_normal = csv_buoyKHOA_normal.rename(columns=RENAMER_KHOA)[
            RENAMER_KHOA.values()
        ]

        csv_buoyKHOA_refined = pd.concat(
            [csv_buoyKHOA_normal, csv_buoyKHOA_error], axis=0
        )

        csv_buoyKHOA_refined.drop_duplicates(keep="last", inplace=True)

        # 여기서 30분 간격 -> 1시간 간격으로 변경됨
        csv_buoyKHOA_refined_resampleAvg = (
            csv_buoyKHOA_refined.replace("-", np.nan)
            .astype(float)
            .resample(cfg.time_interval)
            .mean()
        )

        intersection = csv.index.intersection(csv_buoyKHOA_refined_resampleAvg.index)

        for feature in ["ap", "wh", "ws", "wp"]:
            csv[f"KHOA-buoy-{code}-{feature}"] = np.nan
            csv.loc[intersection, f"KHOA-buoy-{code}-{feature}"] = (
                csv_buoyKHOA_refined_resampleAvg.loc[intersection, f"{feature}"]
            )

            # 통영 ws가 이상한 값이므로, -1 값으로 채우기
            if "ws" in feature:
                csv[f"KHOA-buoy-{code}-{feature}"] = -1

    # load 홍수통제소
    csv_hongsu_dirs = os.listdir(f"{cfg.data_path}/{cfg.station}/홍수통제소")
    for csv_hongsu in csv_hongsu_dirs:
        site_kr = csv_hongsu.split("_")[1].split(".")[0]
        code = hrfco_river_kr2code[site_kr]

        csv_hongsu_tmp = pd.read_csv(
            f"{cfg.data_path}/{cfg.station}/홍수통제소/{csv_hongsu}",
            encoding="euc_kr",
            index_col="시간",
        )
        csv_hongsu_tmp.index = pd.to_datetime(csv_hongsu_tmp.index)
        csv_hongsu_tmp.sort_index(inplace=True)
        csv_hongsu_tmp = csv_hongsu_tmp.replace(" ", np.nan).astype(float)
        csv[f"hrfco-riverObs-{code}-river"] = csv_hongsu_tmp.수위

    assert len(csv) > 0, "recorded csv has no informations !"

    # wh값 m를 cm로 변환
    csv[csv.filter(like="wh").columns] *= 100

    # river m를 cm로 변환
    for feat in csv.filter(like="river").columns:
        csv[feat] *= 100

    # =========== qc ===========
    # 기압 튀는값 제거
    csv = csv.replace("-", np.nan)
    csv = csv.astype(float)

    assert is_equivalent_time_interval(
        csv.index, pd.Timedelta(cfg.time_interval)
    ), "There is missing timepoint. diff method will lead to nonsensical value!"

    for feat in csv.filter(like="ap").columns:
        csv.loc[csv[feat].diff().abs() >= 20, feat] = np.nan

    # 풍속 0값 제거
    for feat in csv.filter(like="ws").columns:
        csv.loc[csv[feat] == 0, feat] = np.nan

    # wh 0값 제거
    for feat in csv.filter(like="wh").columns:
        csv.loc[csv[feat] == 0, feat] = np.nan

    # 전후 3시간 선형보간
    csv = csv.interpolate(method="linear", limit_direction="both", axis=0, limit=3)

    # 풍속 moving average처리
    if cfg.preprocess_ws_window_in_hour is not None:
        for feat in csv.columns:
            if "ws" in feat:
                csv[feat] = (
                    csv[feat]
                    .rolling(
                        f"{cfg.preprocess_ws_window_in_hour * 60}T",
                        min_periods=cfg.min_periods,
                    )
                    .mean()
                )

    # 조위관측소 값 추가하기
    csvs = os.listdir(f"{cfg.data_path}/{cfg.station}/조위관측소")

    assert len(csvs) > 0, "no Tide observatory csv available !"
    items = []
    for csv_name in csvs:
        csv_path = f"{cfg.data_path}/{cfg.station}/조위관측소/{csv_name}"
        df_tmp = pd.read_csv(csv_path, encoding="euc-kr")
        df_tmp = df_tmp.set_index("Time")  # record_time
        df_tmp.index = pd.to_datetime(df_tmp.index)
        df_tmp = df_tmp.sort_index()
        # 1시간 간격 resampling
        # df = df.iloc[::INTERVAL]
        # df = df.resample(f"{INTERVAL}T").mean()

        items.append(df_tmp)

    df_tidePred_TWH = pd.concat(items, axis=0)
    df_tidePred_TWH = df_tidePred_TWH.sort_index()
    df_tidePred_TWH.rename(columns={"prd_tide": "predTide"}, inplace=True)

    assert is_equivalent_time_interval(
        df_tidePred_TWH.index, pd.Timedelta(cfg.time_interval)
    ), "Invalid time interval!"

    df_tidePred_TWH.rename(columns={"조위(cm)": "TWH"}, inplace=True)

    # diff 절댓값이 200 이상인 값 nan처리: 그당시 시계열을보니깐
    # 어떤건 날려도되고 어떤건 날리면 안될거같은 시계열이 섞였음.
    # 결국은 수동QC를 13개지점 11년치를 수행해야할거같음.
    if cfg.do_codeBasedQC:
        _df = df_tidePred_TWH["TWH"]
        outlier_idx = _df.index[
            np.abs(_df.diff().values) > 2 * cfg.residual_outlier_threshold
        ]
        df_tidePred_TWH.loc[outlier_idx, "TWH"] = np.nan

    # FIXME incheon 2019-09-07 16:00:00 근처에 빈 기간 interpolation해서 태풍기간
    if cfg.station == "Incheon":
        _tmp = df_tidePred_TWH.loc["2019-09-07 11:00:00":"2019-09-07 21:00:00"]["TWH"]
        _tmp = _tmp.interpolate(method="linear", limit_direction="forward")
        df_tidePred_TWH.loc["2019-09-07 11:00:00":"2019-09-07 21:00:00", "TWH"] = (
            np.expand_dims(_tmp.values, -1)
        )

    # TWH -100 값 제거, 100m 이상값 nan처리
    df_tidePred_TWH.loc[df_tidePred_TWH["TWH"] == -100.0, "TWH"] = np.nan
    df_tidePred_TWH.loc[np.abs(df_tidePred_TWH["TWH"]) >= 10000.0, "TWH"] = np.nan

    # TWH, predTide만 뽑아서 반환
    df_tidePred_TWH_select = df_tidePred_TWH[["TWH", "predTide"]]
    csv = pd.concat([csv, df_tidePred_TWH_select], axis=1)
    return csv


def calc_typhoon_dist_in_kilometer(
    site_latlon: tuple, typhoon_lat: pd.Series, typhoon_lon: pd.Series
) -> list:
    """calculate distance between typhoon and observation site
    : WGS84 좌표계 사용해서 거리 계산, km단위로 반환
    """
    # dist = np.sqrt((latlon[0] - lat) ** 2 + (latlon[1] - lon) ** 2)
    from pyproj import Geod

    geod = Geod(ellps="WGS84")

    lat_site = [site_latlon[0]] * len(typhoon_lat)
    lon_site = [site_latlon[1]] * len(typhoon_lon)

    _, _, distance = geod.inv(lon_site, lat_site, typhoon_lon, typhoon_lat)

    return distance / 1000


def get_typhoon_information(cfg: OmegaConf, x: pd.DataFrame) -> List[pd.Index]:
    """
    read typhoon information and return the DataFrame of all typhoons
    정시 중심 기압, 12시간 예측 중심기압, 24시간 예측 중심기압
    정시 최대 풍속, 12시간 예측 최대 풍속, 24시간 예측 최대 풍속
    """
    assert "typhoon" in cfg.meta_types, "typhoon information is necessary!"

    csvs = os.listdir(cfg.typhoon_csv_path)

    if cfg.typhoon_by == "RSMC":
        rsmc_info = joblib.load("data/typhoon_10year_forecast/typhoon_info.pkl")

    records = []
    csvs = [item for item in csvs if item.endswith("csv")]
    for csv_name in csvs:  # for each typhoon
        if "2023" in csv_name:  # FIXME:TODO: removeit !!!!
            continue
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
                columns=cfg.typhoon_info_to_use,
            )
            time_indices_interpolated = pd.date_range(
                csv_processed.index.min(),
                csv_processed.index.max(),
                freq=cfg.time_interval,
            )

            # prepare one typhoon interpolation version
            df_one_typhoon_interpolated = pd.DataFrame(index=time_indices_interpolated)

            # calc typhoon distance
            kr_name = khoa_tideObs_en2kr[cfg.station]
            code_name = khoa_tideObs_kr2code[kr_name]
            typhoon_dist = calc_typhoon_dist_in_kilometer(
                LAT_LON_DICT_tideObservatory[code_name],
                csv_obs["위도"],
                csv_obs["경도"],
            )

            # 800km 초과면 inf로 처리해서 태풍영향 0로 해보기
            typhoon_dist[typhoon_dist > cfg.typhoon_dist_criteria] = np.inf
            typhoon_dist = pd.Series(typhoon_dist)
            typhoon_dist.name = "typhoon_dist"
            typhoon_dist.index = csv_processed.index

            # typhoon record search and record start !
            for toi in csv_obs["분석시간"]:
                toi_tmp = csv["분석시간"] == toi

                idx = csv[toi_tmp].index[0]

                delta_12h = np.flatnonzero(csv[toi_tmp]["예측간격"] == 12)
                delta_24h = np.flatnonzero(csv[toi_tmp]["예측간격"] == 24)

                assert len(delta_12h) < 2 and len(delta_24h) < 2

                idx_12h_or_None = None if len(delta_12h) == 0 else idx + delta_12h[0]
                idx_24h_or_None = None if len(delta_24h) == 0 else idx + delta_24h[0]

                tmp_time_index = pd.to_datetime(csv.loc[idx, "분석시간"])

                # record 0h data
                csv_processed.loc[tmp_time_index, "typhoon-AP00"] = csv.loc[
                    idx, "중심기압"
                ]
                csv_processed.loc[tmp_time_index, "typhoon-WS00"] = csv.loc[
                    idx, "최대풍속"
                ]

                # record 12h data
                if (
                    idx_12h_or_None is not None
                    and csv.loc[idx_12h_or_None, "분석예측"] == 1
                    and csv.loc[idx_12h_or_None, "예측간격"] == 12
                ):
                    csv_processed.loc[tmp_time_index, "typhoon-AP12"] = csv.loc[
                        idx_12h_or_None, "중심기압"
                    ]
                    csv_processed.loc[tmp_time_index, "typhoon-WS12"] = csv.loc[
                        idx_12h_or_None, "최대풍속"
                    ]
                else:
                    csv_processed.loc[tmp_time_index, "typhoon-AP12"] = 0  # 결측값
                    csv_processed.loc[tmp_time_index, "typhoon-WS12"] = 0  # 결측값

                # record 24h data
                if (
                    idx_24h_or_None is not None
                    and csv.loc[idx_24h_or_None, "분석예측"] == 1
                    and csv.loc[idx_24h_or_None, "예측간격"] == 24
                ):
                    csv_processed.loc[tmp_time_index, "typhoon-AP24"] = csv.loc[
                        idx_24h_or_None, "중심기압"
                    ]
                    csv_processed.loc[tmp_time_index, "typhoon-WS24"] = csv.loc[
                        idx_24h_or_None, "최대풍속"
                    ]
                else:
                    csv_processed.loc[tmp_time_index, "typhoon-AP24"] = 0  # 결측값
                    csv_processed.loc[tmp_time_index, "typhoon-WS24"] = 0  # 결측값

            # WS와 AP는 크고 작음에 따른 물리적 의미가 반대이므로 다르게 처리
            APs = csv_processed.filter(like="AP").columns
            WSs = csv_processed.filter(like="WS").columns

            for idx in csv_processed.index:
                # 1050 기준으로 얼마나 떨어지는지 보기
                ap_delta = 1050 - csv_processed.loc[idx, APs]
                ap_delta[ap_delta == 1050] = 0
                assert sum(ap_delta < 0) == 0, "ap over 1050 is exist !!!!"

                multiplier = 1 + np.exp(
                    -typhoon_dist[idx] / (cfg.typhoon_dist_criteria * 4)
                )
                csv_processed.loc[idx, APs] = ap_delta * multiplier
                csv_processed.loc[idx, WSs] = csv_processed.loc[idx, WSs] * multiplier

            # linear interpolation for one typhoon
            df_one_typhoon_interpolated[csv_processed.columns] = csv_processed
            df_one_typhoon_interpolated = df_one_typhoon_interpolated.astype(float)
            df_one_typhoon_interpolated.interpolate(
                "linear", axis=0, limit=6, inplace=True
            )
            assert sum(df_one_typhoon_interpolated.isna().any(axis=1)) == 0
            assert is_equivalent_time_interval(
                df_one_typhoon_interpolated.index, pd.Timedelta(cfg.time_interval)
            )

            # 일단 이렇게 산정함 이것도 엄밀한 기준은 아니긴 함
            assert cfg.typhoon_period_by == "waveheight"

            intersect = x.index.intersection(df_one_typhoon_interpolated.index)
            assert len(intersect) > 0, "X and typhoon information has no intersection !"

            # 태풍시기 가장 높은 파고 기준
            x_tmp = x.loc[intersect].filter(like="wh")

            toi_highWH_all = []
            for x_tmp_col in x_tmp:
                criteria_time = x_tmp.index[x_tmp[x_tmp_col].argmax()]

                toi_highWH = pd.date_range(
                    criteria_time - pd.Timedelta("12H"),
                    criteria_time + pd.Timedelta("12H"),
                    freq=cfg.time_interval,
                )
                toi_highWH_all.extend(toi_highWH)

            toi_highWH_all = sorted(list(set(toi_highWH_all)))

            itsct = df_one_typhoon_interpolated.index.intersection(toi_highWH_all)
            df_one_typhoon_interpolated = df_one_typhoon_interpolated.loc[itsct]
            records.append(df_one_typhoon_interpolated)

        else:
            raise ValueError("specify correct typhoon_by information source !")

    output = pd.concat(records, axis=0).sort_index()
    # index중복이면 한 기간에 여러 태풍이 관여한 것이므로, 더한다!!
    # ex: 20년 9월 2일이 2개가 곂쳐서 더함!!
    output = output.groupby(output.index).sum()
    return output


def get_Xlag_Xfuture(cfg: OmegaConf, df: pd.DataFrame) -> tuple:
    """index, column변경하기, lagging 변수 추가 등"""

    # assert is_equivalent_time_interval(
    #     df.index, pd.Timedelta(cfg.time_interval)
    # ), "There is missing timepoint. shift method will lead to nonsensical value!"

    idx_original = df.index.copy()

    col_select = get_index_of_matching_substring(cfg.input_features, df.columns)

    # lagging 들어가는게 있고, lagging 안하는게 있고, 아예 빼는게 있고
    df_lag = df.drop(columns=df.columns.drop(df.columns[col_select]))
    df_nolag = df.drop(columns=df.columns[col_select])

    x_lag = pd.concat(
        [
            df_lag.shift(periods=lag, freq=cfg.time_interval).add_suffix(
                f"_lag{lag:02d}"
            )
            for lag in range(cfg.seq_len - 1, -1, -1)
        ],  # 양수 shift는 현재 자료를 미래로 보냄 (미래 입장에서 과거 자료를 가지게 되므로 lagging임)
        axis=1,  # column이 늘어남
    ).loc[idx_original]

    # 미래 자료는 양수에, 낮은 index부터 높은 index가 시간순서에 맞음
    x_future = pd.concat(
        [
            df_lag.shift(periods=-int(pred), freq=cfg.time_interval).add_suffix(
                f"_future{int(pred):02d}"
            )
            for pred in cfg.infer_hour_decoded
        ],
        axis=1,  # column이 늘어남
    )

    if "0" not in cfg.infer_hour_decoded:
        x_future.loc[idx_original[-1]] = np.nan
    # 현재 정보가 없으면, 마지막 인덱스 자료는 따로 처리해야함.
    # 마지막 인덱스 외에도, lagging시간보다 더 길게 결측이 연속되면 새로만들어진 y_dummy
    # 에 자료가 없게된다. 이럴경우는 미리 이런 인덱스 찾아서 예외처리 해도되고,
    # 그냥 나중에 결과적으로 나오는 인덱스를 예외처리해도 됨.
    # 일단 후자로 처리함.
    not_exis_idx = df.index.difference(x_future.index)
    x_future_final = x_future.loc[idx_original.difference(not_exis_idx)]
    for idx in not_exis_idx:
        x_future_final.loc[idx] = np.nan
    x_future_final.sort_index(inplace=True)

    assert (
        x_future_final.index != df.index
    ).sum() == 0, "index processing has some bug !!!"

    x_lag.index.name = "datetime"
    x_future_final.index.name = "datetime"

    # x_lag.columns = get_multiColName_from_sinlgeCol(x_lag.columns)
    assert (
        x_future_final.index != x_lag.index
    ).sum() == 0, "index processing has some bug !!!"

    # no_lag 데이터는 따로 dl model path를 따지 않고, 모든 lagging 시간에 동일하게 넣음
    x_nolag = pd.concat(
        [
            df_nolag.add_suffix(f"_lag{lag:02d}")
            for lag in range(cfg.seq_len - 1, -1, -1)
        ],  # 양수 shift는 현재 자료를 미래로 보냄 (미래 입장에서 과거 자료를 가지게 되므로 lagging임)
        axis=1,  # column이 늘어남
    )

    # x_nolag.columns = get_multiColName_from_sinlgeCol(x_nolag.columns)

    # ML이랑 입력자료 종류 차이를 만들고싶지 않으면 TWH, 예측조위 lagging은 없애야함 !
    x_nolag.drop(columns=list(x_nolag.filter(regex="TWH").columns), inplace=True)
    x_nolag.drop(columns=list(x_nolag.filter(regex="predTide").columns), inplace=True)

    # merge x_lag, x_nolag
    x_lag = pd.concat([x_lag, x_nolag], axis=1)

    # 추후 inverse_scale등 작업 쉽게하려고 column 순서 바로잡기
    new_cols = []
    for i in range(len(df.columns)):
        cols = x_lag.filter(like=df.columns[i]).columns
        cols = sorted(cols, reverse=True)
        new_cols.extend(cols)
    x_lag_columnReordered = x_lag[new_cols]
    assert x_lag.shape == x_lag_columnReordered.shape, "column order has some bug !!!"

    return x_lag_columnReordered, x_future_final


def get_TWHfuture(cfg: OmegaConf, df_TWH_tidePred: pd.DataFrame) -> tuple:
    """TWH: Total Water Height
    TWH를 future로 뽑는 코드임. future를 뽑는 코드를 만들어서 get_Xlag_Xfuture
    랑 공유하면 좋을거같음.

    TideRes: TWH - predTide
    """
    infer_hours = [0] + [int(item) for item in cfg.infer_hour_decoded]

    # shift연산 전에 규칙적인 시간간격인지 반드시 check!
    assert is_equivalent_time_interval(
        df_TWH_tidePred.index, pd.Timedelta(cfg.time_interval)
    ), "There is missing timepoint. shift method will lead to nonsensical value!"

    # assert is_equivalent_time_interval(
    #     residual.index, pd.Timedelta(cfg.time_interval)
    # ), "There is missing timepoint. shift method will lead to nonsensical value!"

    idx_original = df_TWH_tidePred.index.copy()
    y_TWH = pd.concat(
        [
            df_TWH_tidePred.TWH.to_frame()
            .shift(periods=-pred, freq=cfg.time_interval)
            .add_suffix(f"_future{pred:02d}")
            for pred in infer_hours
        ],
        axis=1,  # column이 늘어남
    ).loc[idx_original]

    # y_res = pd.concat(
    #     [
    #         residual.shift(periods=-pred, freq=cfg.time_interval).add_suffix(
    #             f"_future{pred:02d}"
    #         )  # 미래의 정보를 현재로
    #         for pred in infer_hours
    #     ],
    #     axis=1,  # column이 늘어남
    # ).loc[idx_original]

    if not is_df_column_sorted_in_timeOrder(cfg, y_TWH, is_future=True):
        y_TWH = y_TWH.iloc[:, ::-1]
    # if not is_df_column_sorted_in_timeOrder(cfg, y_res, is_future=True):
    #     y_res = y_res.iloc[:, ::-1]

    return y_TWH


# def get_tideRes_lag(
#     df: pd.DataFrame, seq_len: int, freq: str = cfg.time_interval, is_lag0_included: bool = False
# ) -> pd.DataFrame:
#     # 미래 1시간 부터 미래 k시간 까지 residual 정보 추가하기. 0은 정답이니까 넣으면 안됨
#     if is_lag0_included:
#         final_idx = -1
#     else:
#         final_idx = 0

#     dummy = pd.concat(
#         [
#             df.shift(lag, freq=freq).add_suffix(f"_lag{lag:02d}")
#             for lag in range(seq_len, final_idx, -1)
#         ],
#         axis=1,  # column이 늘어남
#         # join="inner",
#     )
#     res_lag = pd.DataFrame(index=df.index, columns=dummy.columns)
#     res_lag[dummy.columns] = dummy

#     return res_lag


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
                new_idx = pd.date_range(
                    nm_tmp.index[0], nm_tmp.index[-1], freq=cfg.time_interval
                )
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
            if feat == cfg.infer_feature:
                cols_y = y_nm.filter(like=f"{feat}-{cfg.y_keyword}{site_idx}").columns

                # residual 계산
                X_nm[cols_X] -= nm_data_lag.values

                if len(cols_y) != 0:
                    y_nm[cols_y] -= nm_data_future.values

            else:
                # residual 없이 값 자체를 lag에만 덮어쓰기
                X_nm[cols_X] = nm_data_lag.values

    return X_nm, y_nm, nm_data_lag, nm_data_future
