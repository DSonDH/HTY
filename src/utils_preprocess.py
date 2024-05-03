from typing import Tuple, Union, Optional, List, Generator
import os
import sys
import joblib
import pandas as pd
import numpy as np

sys.path.append("/home/sdh/HTY")
from pathlib import Path
from omegaconf import OmegaConf
from typing import List, Union
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from data.recorded_latlon import LAT_LON_DICT_tideObservatory
from data.recorded_dates import DATES_QC_RESIDUAL
from utils_load_data import load_and_filter_y
from utils import (
    is_df_column_sorted_in_timeOrder,
    get_intersect_df_of_timeIndexSiteBoundary,
    is_equivalent_time_interval,
    get_multiColName_from_sinlgeCol,
    get_singleColName_from_multiCol,
)


RENAMER_KMA = {
    "일시": "datetime",
    "풍속(m/s)": "ws",
    "현지기압(hPa)": "ap",
    "유의파고(m)": "wh",  # 단위 체크
    "파주기(sec)": "wp",
}

RENAMER_KHOA = {
    # "관측시간": "datetime",
    "풍속(m/s)": "ws",
    "기압(hPa)": "ap",
    "유의파고(MOSE.HF)(m)": "wh",
    "유의파주기(MOSE.HF)(sec)": "wp",
}


def prepare_XCVmeta(cfg: OmegaConf, X_replace: pd.DataFrame = None) -> tuple:
    """load preprocessed observation data, remove nan instances and return cv object"""
    if cfg.is_timeseries_forecast and cfg.num_outputs > 1:
        assert False, "Write your elegant code here!"

    if cfg.model_name in cfg.model_using_3d_obs and not cfg.is_lag_used:
        assert 0, (
            "model and input processing description does not match !!! \n "
            "Example : time series 3D data 뽑아야 하는데 lagging 날리는 옵션 넣는 경우"
        )

    if not os.path.exists(cfg.processed_obs_Xy_path):
        print("Dataset do not exist. Preprocess first!")
        preprocess_pipeline_HTY_columnWise_and_save(cfg)

    if X_replace is not None:
        X = X_replace
    else:
        X = joblib.load(cfg.processed_obs_Xy_path)["x"]

    # 이중 column 처리
    if not (cfg.is_step4 and "reproduce" in cfg.exp_name):
        names = get_singleColName_from_multiCol(X.columns)
        X = X.set_axis(names, axis=1)

    # predict결과 합쳐서 reproduce할때 meta없어서 못돌리면 안되니 추가 처리함
    if cfg.is_step4 and len(X.filter(like="typhoon").columns) == 0:
        X_for_typhoon = joblib.load(cfg.processed_obs_Xy_path)["x"]

        names = get_singleColName_from_multiCol(X_for_typhoon.columns)
        X_for_typhoon = X_for_typhoon.set_axis(names, axis=1)
        X_for_typhoon = X_for_typhoon.filter(like="typhoon")

        itsct = X.index.intersection(X_for_typhoon.index)
        X_for_typhoon = X_for_typhoon.loc[itsct]
        assert sum(X_for_typhoon.index != X.index) == 0
        X = pd.concat([X, X_for_typhoon], axis=1)

    #     # multi-index를 쓰는 경우 어떻게 활용하는지 테스트 잠깐 ...
    #     # test1 = X.loc["2013-01-01 02:00:00" : "2013-01-01 04:00:00"]
    #     # test1 = X.xs("2013-01-01 02:00:00", level=1)
    #     # test2 = X.xs("외연도", level=0)

    #     for site_idx in range(len(site_boundary) - 1):
    #         X_tmp = X.iloc[
    #             :, site_boundary[0 + site_idx] : site_boundary[1 + site_idx]
    #         ]
    #         if X_tmp.site[0] == cfg.site:
    #             break

    # accessory informations for miscellaneous processing
    meta = {}  # datetime, is_typhoon
    for item in cfg.meta_types:
        if "typhoon" in item:
            for item_tmp in X.filter(like=item).columns:
                meta[item_tmp] = X[item_tmp]
        elif not cfg.is_step4:
            meta[item] = X[item]

    # remove meta from X
    if not cfg.is_step4:
        X = X.drop(columns=list(meta.keys()))

    # remove nan for X and y
    drop_mask = X.isna().any(axis=1) if X.ndim > 1 else X.isna()
    X_nonan = X.iloc[np.flatnonzero(~drop_mask)]

    # apply to meta informations
    for key in meta.keys():
        meta[key] = meta[key].loc[~drop_mask]

    if cfg.check_obs_missing_ratio:
        print(f"missing ratio of X : {sum(drop_mask) / len(X) * 100 :.2f}")
        for col in X.columns:
            feat_tmp = X[col]
            missing_one_feat = sum(feat_tmp.isna()) / len(feat_tmp) * 100
            print(f"missing ratio of {col} : {missing_one_feat :.2f}")
        print()

    assert not X_nonan.isna().sum().sum()

    cv = Custom_kfold_CV(cfg)

    return X_nonan, cv, meta


def prepare_XyCVmeta(
    cfg: OmegaConf, X_replace: pd.DataFrame = None, y_replace: pd.DataFrame = None
) -> tuple:
    """load preprocessed observation data, remove nan instances and return cv object"""
    if cfg.is_timeseries_forecast and cfg.num_outputs > 1:
        assert False, "Write your elegant code here!"

    if cfg.model_name in cfg.model_using_3d_obs and not cfg.is_lag_used:
        assert 0, (
            "model and input processing description does not match !!! \n "
            "Example : time series 3D data 뽑아야 하는데 lagging 날리는 옵션 넣는 경우"
        )

    if not os.path.exists(cfg.processed_obs_Xy_path):
        print("Dataset do not exist. Preprocess first!")
        preprocess_pipeline_HTY_columnWise_and_save(cfg)

    if X_replace is not None:
        X = X_replace
    else:
        X = joblib.load(cfg.processed_obs_Xy_path)["x"]

    # 이중 column 처리
    if not (cfg.is_step4 and "reproduce" in cfg.exp_name):
        names = get_singleColName_from_multiCol(X.columns)
        X = X.set_axis(names, axis=1)

    # predict결과 합쳐서 reproduce할때 meta없어서 못돌리면 안되니 추가 처리함
    if cfg.is_step4 and len(X.filter(like="typhoon").columns) == 0:
        X_for_typhoon = joblib.load(cfg.processed_obs_Xy_path)["x"]

        names = get_singleColName_from_multiCol(X_for_typhoon.columns)
        X_for_typhoon = X_for_typhoon.set_axis(names, axis=1)
        X_for_typhoon = X_for_typhoon.filter(like="typhoon")

        itsct = X.index.intersection(X_for_typhoon.index)
        X_for_typhoon = X_for_typhoon.loc[itsct]
        assert sum(X_for_typhoon.index != X.index) == 0
        X = pd.concat([X, X_for_typhoon], axis=1)

    #     # multi-index를 쓰는 경우 어떻게 활용하는지 테스트 잠깐 ...
    #     # test1 = X.loc["2013-01-01 02:00:00" : "2013-01-01 04:00:00"]
    #     # test1 = X.xs("2013-01-01 02:00:00", level=1)
    #     # test2 = X.xs("외연도", level=0)

    #     for site_idx in range(len(site_boundary) - 1):
    #         X_tmp = X.iloc[
    #             :, site_boundary[0 + site_idx] : site_boundary[1 + site_idx]
    #         ]
    #         if X_tmp.site[0] == cfg.site:
    #             break

    if y_replace is not None:
        y = y_replace
    else:
        y = load_and_filter_y(cfg=cfg)

    if cfg.is_timeseries_forecast and not is_df_column_sorted_in_timeOrder(
        cfg, y, is_future=True
    ):
        y = y.iloc[:, ::-1]

    # accessory informations for miscellaneous processing
    meta = {}  # datetime, is_typhoon
    for item in cfg.meta_types:
        if "typhoon" in item:
            for item_tmp in X.filter(like=item).columns:
                meta[item_tmp] = X[item_tmp]
        elif not cfg.is_step4:
            meta[item] = X[item]

    # remove meta from X
    if not cfg.is_step4:
        X = X.drop(columns=list(meta.keys()))

    # remove nan for X and y
    bool1 = X.isna().any(axis=1) if X.ndim > 1 else X.isna()
    bool2 = y.isna().any(axis=1) if y.ndim > 1 else y.isna()
    drop_mask = bool1 | bool2

    X_nonan = X.iloc[np.flatnonzero(~drop_mask)]
    y_nonan = y.iloc[np.flatnonzero(~drop_mask)]

    # apply to meta informations
    for key in meta.keys():
        meta[key] = meta[key].loc[~drop_mask]

    if cfg.check_obs_missing_ratio:
        print(f"missing ratio of X : {sum(drop_mask) / len(X) * 100 :.2f}")
        for col in X.columns:
            feat_tmp = X[col]
            missing_one_feat = sum(feat_tmp.isna()) / len(feat_tmp) * 100
            print(f"missing ratio of {col} : {missing_one_feat :.2f}")
        print()

    if y_nonan.ndim == 1:
        y_nonan = pd.DataFrame(y_nonan)

    assert not X_nonan.isna().sum().sum()

    cv = Custom_kfold_CV(cfg)

    return X_nonan, y_nonan, cv, meta


def preprocess_pipeline_HTY_columnWise_and_save(cfg: OmegaConf) -> None:
    """preprocessing whole procedures.
    각각의 특징용 y는 여기서 pred_feature 필터하지 않고, step2 과정에서 뽑으니
    여기서는 전체를 저장하고 반환하기만 하면 됨
    """
    # 재료 준비
    x_lag_from_raw, x_future = get_Xlag_Xfuture_after_reading_obs(cfg)
    x_lag, TWH_future, res_future = get_TWHfuture_and_RESfuture(cfg, x_lag_from_raw)
    x_future = x_future.loc[x_lag.index]

    # 재료들로 후처리
    if "reproduce" in cfg.exp_name:
        res_lag = get_RESlag(res_future, cfg.lagging_duration, is_lag0_included=False)
        new_col_name = [item.replace("_future00", "") for item in res_lag.columns]
        res_lag = res_lag.set_axis(new_col_name, axis=1)

        names = get_multiColName_from_sinlgeCol(res_lag.columns)
        res_lag = res_lag.set_axis(names, axis=1)
        x_lag = pd.concat([x_lag, res_lag], axis=1)
        y_TWH = TWH_future
        y_residual = res_future
    else:  # predict과정, 딥러닝 과정
        if "residual" in cfg.input_features:
            target = res_future.filter(like="00")
            target = target.rename(columns={target.columns[0]: "residual"})
            res_lag = get_RESlag(target, cfg.lagging_duration, is_lag0_included=True)

            names = get_multiColName_from_sinlgeCol(res_lag.columns)
            res_lag = res_lag.set_axis(names, axis=1)
            x_lag = pd.concat([x_lag, res_lag], axis=1)
        y = pd.concat([x_future, res_future], axis=1)

    # additional meta information processing block
    x_lag["datetime"] = x_lag.index

    if "typhoon" in cfg.meta_types:
        df_typhoon = get_typhoon_information(cfg, x_lag)

        assert (
            len(df_typhoon.index.difference(x_lag.index)) == 0
        ), "x_lag에는 없는 태풍정보 기간이 있으므로 추가처리 필요"

        # update x_lag with typhoon information
        for col in df_typhoon.columns:
            x_lag[col] = df_typhoon[col]
            mask = x_lag.index[x_lag[col].isna()]
            x_lag.loc[mask, col] = 0
            assert x_lag[col].isna().sum() == 0

        print(f"{len(df_typhoon)} hours of typhoon informations updated !")

    # save
    if not cfg.processed_obs_Xy_path.endswith(".pkl"):
        save_fullPath = (
            f"{cfg.processed_obs_Xy_path}/{cfg.station}_{cfg.data_obs_suffix}.pkl"
        )
    else:
        save_fullPath = cfg.processed_obs_Xy_path

    # save preprocessing results
    if "reproduce" in cfg.exp_name:
        joblib.dump(
            {
                "x": x_lag,
                "y_TWH": y_TWH,
                "y_residual": y_residual,
            },
            save_fullPath,
        )
    else:
        joblib.dump({"x": x_lag, "y": y}, save_fullPath)


def merge_observatories_and_qc(cfg: OmegaConf) -> pd.DataFrame:
    """KMA, ASOS, KHOA, 홍수통제소 순서대로 자료 합치고, qc
    그냥 모든 폴더를 recursive하게 읽도록 하면 구현은 깔끔해지지만,
    각 자료별로 예외처리 등이 달라서 각 자료별로, 각 항 별로 다르게 구현함
    """

    # main csv
    csv = pd.DataFrame(
        index=pd.date_range(
            cfg.experiment_start_date,
            cfg.experiment_end_date,
            freq="60T",
            inclusive="left",
        )
    )
    # laod buoyKMA
    csv_buoyKMA_dirs = os.listdir(f"{cfg.data_path}/{cfg.station}/해양기상부이")
    for i, csv_buoyKMA in enumerate(csv_buoyKMA_dirs):
        csv_buoyKMA_tmp = pd.read_csv(
            f"{cfg.data_path}/{cfg.station}/해양기상부이/{csv_buoyKMA}",
            encoding="euc-kr",
        )
        new_name_buoyKMA = [
            item + "-buoyKMA" if item != "datetime" else item
            for item in RENAMER_KMA.values()
        ]
        new_name_buoyKMA_dict = {
            item: value for item, value in zip(RENAMER_KMA.values(), new_name_buoyKMA)
        }
        csv_buoyKMA_tmp = csv_buoyKMA_tmp.rename(columns=RENAMER_KMA)[
            RENAMER_KMA.values()
        ]
        csv_buoyKMA_tmp = csv_buoyKMA_tmp.rename(columns=new_name_buoyKMA_dict)
        csv_buoyKMA_tmp.datetime = pd.to_datetime(csv_buoyKMA_tmp.datetime)
        csv_buoyKMA_tmp = csv_buoyKMA_tmp.set_index("datetime")
        csv_buoyKMA_tmp.sort_index(inplace=True)
        csv_buoyKMA_tmp.drop_duplicates(keep="last", inplace=True)

        # column 별로 이름 다르게 csv에 합치기
        for feat in new_name_buoyKMA[1:]:
            csv[f"{feat}{i + 1}"] = csv_buoyKMA_tmp[feat]

    # load ASOS
    csv_asos_dirs = os.listdir(f"{cfg.data_path}/{cfg.station}/종관기상관측")
    if len(csv_asos_dirs) == 0:
        csv[f"rain"] = -1
        csv[f"solarRadiation"] = -1
    else:
        for i, csv_asos in enumerate(csv_asos_dirs):
            csv_asos_tmp = pd.read_csv(
                f"{cfg.data_path}/{cfg.station}/종관기상관측/{csv_asos}",
                encoding="euc_kr",
            )
            # csv_hongsu.index = pd.to_datetime(csv_hongsu.index)
            csv_asos_tmp = csv_asos_tmp.replace(" ", np.nan)
            csv_asos_tmp.일시 = pd.to_datetime(csv_asos_tmp.일시)
            csv_asos_tmp = csv_asos_tmp.set_index("일시")
            csv_asos_tmp.sort_index(inplace=True)

            if "강수량(mm)" in csv_asos_tmp.columns:
                # matching index에만 강수량 추가되는거 확인함
                csv[f"rain{i + 1}"] = csv_asos_tmp["강수량(mm)"]
                csv[f"rain{i + 1}"].fillna(0.0, inplace=True)
            else:
                csv[f"rain{i + 1}"] = 0

            if "일사량" in csv_asos_tmp.columns:
                csv[f"solarRadiation{i + 1}"] = csv_asos_tmp["일사량"]
                # matching index에만 강수량 추가되는거 확인함
            else:
                csv[f"solarRadiation{i + 1}"] = 0

    # load buoyKHOA
    if cfg.station == "Tongyeong":
        # 통영은 남해동부 하나로 fix되서 하드코딩함
        csv_buoyKHOA = pd.read_csv(
            f"{cfg.data_path}/{cfg.station}/해양관측부이/해양관측부이_남해동부.csv",
            encoding="euc_kr",
            low_memory=False,
        )
        csv_buoyKHOA.관측시간 = pd.to_datetime(csv_buoyKHOA.관측시간)
        csv_buoyKHOA = csv_buoyKHOA.set_index("관측시간")
        csv_buoyKHOA.index = csv_buoyKHOA.index.rename("datetime")
        csv_buoyKHOA.sort_index(inplace=True)
        # 210901 00:00부터 염분이 사라지고 칼럼인덱스가 하나씩 줄어들어서, 예외처리해야함.
        index_debug = csv_buoyKHOA.index.get_loc("2021-09-01 00:00:00")

        # new_name_buoyKHOA = [
        #     item + "-buoyKHOA" if item != "datetime" else item
        #     for item in RENAMER_KHOA.values()
        # ]

        csv_buoyKHOA_normal = csv_buoyKHOA.iloc[:index_debug]
        csv_buoyKHOA_error = csv_buoyKHOA[index_debug:]

        errorFix_column_index = [
            csv_buoyKHOA_normal.columns.get_loc(item) - 1
            for item in list(RENAMER_KHOA.keys())
        ]

        columns_after = csv_buoyKHOA_error.columns[errorFix_column_index]
        # columns_before = csv_buoyKHOA_error.columns[
        #     [item + 1 for item in errorFix_column_index]
        # ]
        csv_buoyKHOA_error = csv_buoyKHOA_error.loc[:, columns_after]

        RENAMER_KHOA_error = {
            columns_after[i]: list(RENAMER_KHOA.values())[i]
            for i in range(len(RENAMER_KHOA))
        }

        csv_buoyKHOA_normal = csv_buoyKHOA_normal.rename(columns=RENAMER_KHOA)[
            RENAMER_KHOA.values()
        ]
        csv_buoyKHOA_error = csv_buoyKHOA_error.rename(columns=RENAMER_KHOA_error)[
            RENAMER_KHOA_error.values()
        ]

        csv_buoyKHOA_refined = pd.concat(
            [csv_buoyKHOA_normal, csv_buoyKHOA_error], axis=0
        )

        csv_buoyKHOA_refined.drop_duplicates(keep="last", inplace=True)

        # 여기서 30분 간격 -> 1시간 간격으로 변경됨
        csv_buoyKHOA_refined_resampleAvg = (
            csv_buoyKHOA_refined.replace("-", np.nan)
            .astype(float)
            .resample("60T")
            .mean()
        )

        intersection = csv.index.intersection(csv_buoyKHOA_refined_resampleAvg.index)

        for feature in ["ap", "wh", "ws", "wp"]:
            csv[f"{feature}-buoyKHOA"] = np.nan
            csv.loc[intersection, f"{feature}-buoyKHOA"] = (
                csv_buoyKHOA_refined_resampleAvg.loc[intersection, f"{feature}"]
            )

            # 통영 ws가 이상한 값이므로, -1 값으로 채우기
            if "ws" in feature:
                csv[f"{feature}-buoyKHOA"] = -1

    # load 홍수통제소
    csv_hongsu_dirs = os.listdir(f"{cfg.data_path}/{cfg.station}/홍수통제소")
    if len(csv_hongsu_dirs) > 0:
        for i, csv_hongsu in enumerate(csv_hongsu_dirs):
            csv_hongsu_tmp = pd.read_csv(
                f"{cfg.data_path}/{cfg.station}/홍수통제소/{csv_hongsu}",
                encoding="euc_kr",
                index_col="시간",
            )
            csv_hongsu_tmp.index = pd.to_datetime(csv_hongsu_tmp.index)
            csv_hongsu_tmp.sort_index(inplace=True)
            csv_hongsu_tmp = csv_hongsu_tmp.replace(" ", np.nan)
            csv[f"riverHeight{i + 1}"] = csv_hongsu_tmp.수위
    else:
        csv[f"riverHeight"] = 1

    assert len(csv) > 0, "recorded csv has no informations !"

    # =========== qc ===========
    # 기압 튀는값 제거
    csv = csv.replace("-", np.nan)
    csv = csv.astype(float)

    assert is_equivalent_time_interval(
        csv.index, pd.Timedelta("60T")
    ), "There is missing timepoint. diff method will lead to nonsensical value!"

    for feat in csv.filter(like="ap").columns:
        csv.loc[csv[feat].diff().abs() >= 20, feat] = np.nan

    # 풍속 0값 제거
    for feat in csv.filter(like="ws").columns:
        csv.loc[csv[feat] == 0, feat] = np.nan

    # wh 0값 제거
    for feat in csv.filter(like="wh").columns:
        csv.loc[csv[feat] == 0, feat] = np.nan

    return csv


def process_obs_3Dreshape(
    is_using_3d_obs: bool,
    X_obs: pd.DataFrame,
    y_obs: pd.Series,
) -> Tuple[Union[np.ndarray, dict], pd.Series]:
    """3D format 처리, img와 obs각각 혹은 합쳐서 최종 X, y 만들어서 반환"""

    # Caution: ==, !=는 값 자체 비교, is, is not 은 개체 비교.
    # a is None 을 쓰고, a == None 를 쓰지 말것!
    X = None
    y = None

    # extract observation data 2D and 3D
    if is_using_3d_obs:
        # transpose 2d obs -> 3d obs
        X_obs_time = X_obs.filter(like="time_")  # 22년과 다름: 쓸모없어보여서 안씀
        X_obs_except_time = X_obs[X_obs.columns.drop(list(X_obs.filter(regex="time_")))]
        columns1 = [item.split("_")[0] for item in X_obs_except_time.columns]
        columns2 = [item.split("_")[1] for item in X_obs_except_time.columns]
        # 다시 multi-index로 만들어서 xarray가 3차원으로 인식하도록 함
        X_obs_except_time.columns = [columns1, columns2]

        X_obs_3d = np.transpose(
            X_obs_except_time.stack(dropna=False).to_xarray().to_array().values,
            [1, 2, 0],
        ).astype(np.float32)
        X_obs_3d = X_obs_3d[:, ::-1, :]  # 뒤집어야지 과거->현재 순서 됨
        # 완성된 3d 값 : 인덱스0이 가장 과거, index12가 현재임

        # error check
        nan_mask = np.isnan(X_obs_3d).any(axis=(1, 2)) | y_obs.isna().values
        assert (
            sum(nan_mask) == 0
        ), "이미 ml함수에서 nan제거했기 때문에, 또 nan 생기면 안됨."

        """ 작년과 다른 시간대 정보 처리
        이 특징을 쓰는 이유는, 새벽에 해무가 잘 발생하므로 
        그 시간대 정보를 주입하기 위함임

        작년 : 
            시간정보를 2d로 가지고 있어서, 특정 timepoint에 대해 
            현재 시간의 scalar값만 가짐. 이로인해 3차원 입력자료로 못넣었음
            다만 classifier로 가기 전 2d로 만드는 과정에서 concat해서 썻을 뿐,
            시계열 처리 encoder에서는 전혀 시간대 정보를 알수 없었음.
                        
        올해 : 
            다른 연구에서는 어떤 방식으로 주고 있을까? 찾아봤더니 잘 안쓰는 듯 함.
            그래서 빼기로 함.
            3D로 넣을려면  lagging 자료 만드는 함수 재활용 해야함.
            (근데 이 방식을 다른 모든 관측자료에 적용하면, 전처리 완료 자료의 
            용량이 1/13(lagging 길이) 만큼 줄겠는데 ..? 처리 시간은 몇초 늘지만)
        """
        X_obs = X_obs_3d
        X = X_obs.values
        y = y_obs

    assert (X is not None) and (y is not None), "obs_reshape_merge failed !"

    return X, y


class Dataset_multimodal(Dataset):
    """Dataset object class."""

    def __init__(self, X_obs: Union[np.ndarray, None], y: list):
        self.X_obs = X_obs.astype(np.float32)

        self.y = y.values.astype(np.float32)

        self.len = self.y.shape[0]

    def __getitem__(self, idx):
        return self.X_obs[idx], 0, self.y[idx], 0

    def __len__(self):
        return self.len


def apply_3d_obs_scaler(X: np.ndarray, scaler: object) -> np.ndarray:
    for i in range(X.shape[1]):
        X[:, i, :] = scaler.transform(X[:, i, :])
    return X


def getDataLoader_and_obs_scaler(
    options: OmegaConf,
    X: Union[np.ndarray, dict],
    y: pd.Series,
    train_idx: list,
    valid_idx: list,
    test_idx: list,
    num_workers: int,
    class_weight: list,
) -> tuple:
    """X_obs, y_obs dataloader setting."""
    assert options != None
    assert len(train_idx) > 0 and len(valid_idx) > 0 and len(test_idx) > 0
    assert options.modality_to_use in [
        "obs",
        "img",
        "both",
    ], "configure modality_to_use should be one of ['obs', 'img', 'both']"

    X_tr_obs = X[train_idx]
    X_val_obs = X[valid_idx]
    X_te_obs = X[test_idx]
    y_tr = y[train_idx]
    y_val = y[valid_idx]
    y_te = y[test_idx]

    """train에서 구한 scaler를 val, test에 적용.
    1. 22년 3d obs scaling 방식과 다름
        올해는 2d면 그냥 scaling, 3d면 lag00 기준으로 scale 적용, 
        나머지 lag에 대해 lag00의 scaler를 적용
    2. 이미지는 image path string이므로 scaling 안함
    """
    scaler = StandardScaler()
    if X_tr_obs.ndim == 2:
        X_tr_obs = scaler.fit_transform(X_tr_obs)
        X_val_obs = scaler.transform(X_val_obs)
        X_te_obs = scaler.transform(X_te_obs)
    elif X_tr_obs.ndim == 3:
        scaler.fit_transform(X_tr_obs[:, -1, :])  # 0이 가장 과거
        X_tr_obs = apply_3d_obs_scaler(X_tr_obs, scaler)
        X_val_obs = apply_3d_obs_scaler(X_val_obs, scaler)
        X_te_obs = apply_3d_obs_scaler(X_te_obs, scaler)
    else:
        raise Exception(f"Unexpected X_tr_obs dimension : {X_tr_obs.ndim}")

    # FIXME: regressor의 경우에는 y도 scaler 적용해야함.
    # scaler2d, scaler3d 함수로 구현해서 ml에 scaler2d적용하기

    # dataset preparation
    train_ds = Dataset_multimodal(X_tr_obs, y_tr)
    val_ds = Dataset_multimodal(X_val_obs, y_val)
    test_ds = Dataset_multimodal(X_te_obs, y_te)

    # multiclass weightedsampler
    weight_for_sampler = np.array([class_weight[i] for i in y_tr], dtype=np.float32)
    """
    weight의 의미가 ml, dl 다름
        ml : tree 분기에 class weight를 주는 의미. label 0인 개체 weight 덜주기
            (간접적으로 1가중치 주는것임)
        dl : 
            1. 클래스 별 loss weight: 1을 틀리면 cost팍팍주기 (hparam으로 조절)
            2. 클래스 1인 개체 더 많이 뽑기 : WeightedRandomSampler로 
               항 별로 정해질 값으로 조절됨
               즉, ml보다 class imbalance 두배로 신경쓰긴 함. 오버피팅 조심할것!
    """

    # dataloader preparation
    train_loader = DataLoader(
        train_ds,
        sampler=WeightedRandomSampler(
            weight_for_sampler, len(weight_for_sampler), replacement=True
        ),
        # 두번째 인자만큼 sampling을 해서 뽑힌 아이의 index를반환.
        batch_size=options.batch_size,
        # shuffle=True,  # 위에 sampler가 알아서 shuffle 해줌.
        drop_last=True,
        persistent_workers=True,  # 켜놔야 좀더 빠름
        pin_memory=True,  # 켜놔야 좀더 빠름
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=options.batch_size,
        shuffle=True,
        persistent_workers=True,
        pin_memory=True,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=options.batch_size,
        shuffle=False,
        persistent_workers=True,
        pin_memory=True,
        num_workers=num_workers,
    )

    assert (
        (train_loader is not None)
        and (val_loader is not None)
        and (test_loader is not None)
    ), "deep learing preprocessing output have some problems !"

    return train_loader, val_loader, test_loader, scaler


class Custom_kfold_CV:
    """Define 3fold evaluation split points using StratifiedGroupKFold

    Args:
        ? (dtype, Optional): Number of splits.
            Default: ?
    Method:
        split
    """

    def __init__(self, cfg: OmegaConf):
        self.cfg = cfg
        self.cv_periods = cfg.cv_periods
        self.SGKFold = StratifiedGroupKFold(n_splits=cfg.val_split_ratio)
        # for validation set extraction
        # StratifiedGroupKFold attempts to create folds which preserve
        # the percentage of samples for each class as much as possible
        # given the constraint of non-overlapping groups between splits.

    def split_using_X(
        self, X: Union[np.ndarray, dict], meta: pd.DataFrame
    ) -> Generator[list, list, list]:
        """Drop nan values and get index of each split
        주로 test할 때 정답모르는거 예측할 때 씀.
        가끔 unsuperviesed learning에 쓸 때도 있음
        X만 있을 때, test기간에 맞는 아이들 골라서 test수행할 수 있도록 함
        X가 ndarray이면, 각 index에 맞는 시간이 뭔지 알 수 있는 meta정보가 있어야 함
        """
        if isinstance(X, dict):
            X = X["X_obs"]

        assert len(X) == len(meta), "X and meta have different length !"

        for period in self.cv_periods:
            test_mask = np.logical_and(period[0] < meta.index, meta.index <= period[1])

            test_idx = np.flatnonzero(test_mask)
            if (
                self.cfg.is_step4
                and not self.cfg.is_step4_predictStep
                and not self.cfg.analyze_trainSet
            ):
                trVal_idx = np.array([0, 1])
            else:
                trVal_idx = np.flatnonzero(~test_mask)

            yield trVal_idx, None, test_idx

    def split_using_Xy(
        self, X: Union[np.ndarray, dict], y: pd.DataFrame
    ) -> Generator[np.ndarray, np.ndarray, np.ndarray]:
        """Drop nan values and get index of each split
        X, y가 같은 길이 가진다는 가정 하에 y의 datetime index가지고 split
        Args:
            X (Union[np.ndarray, dict]): design matrix.
                when 2d, ndarray
                when 3d, dict["X_obs":ndarray, "X_img":list]
            y (pd.Dataframe): label with time information columns.
        """
        if isinstance(X, dict):
            X = X["X_obs"]

        assert len(X) == len(y), "X and y have different length !"

        for period in self.cv_periods:
            test_mask = np.logical_and(period[0] < y.index, y.index <= period[1])
            X_train = X[~test_mask]
            y_train = y[~test_mask]

            indices_test = np.flatnonzero(test_mask)
            trVal_idx = np.flatnonzero(~test_mask)

            if (
                self.cfg.is_step4
                and not self.cfg.is_step4_predictStep
                and not self.cfg.analyze_trainSet
            ):
                idices_train = np.array([0, 1])
                idices_valid = np.array([0, 1])
            else:
                # FIXME 그룹설정은 하고싶고, 클래스 비율은 따질 게 없으니까 .. dummy y만들어서 줌.
                y_dummy = np.random.randint(0, 4, len(y_train))
                groups = y_train.index.year * 366 + y_train.index.dayofyear

                idices_train, idices_valid = list(
                    self.SGKFold.split(X_train, y_dummy, groups=groups)
                )[0]

                idices_train = trVal_idx[idices_train]
                idices_valid = trVal_idx[idices_valid]

                assert len(set(idices_train) & set(idices_valid)) == 0
                assert len(set(idices_train) & set(indices_test)) == 0
                assert len(set(idices_valid) & set(indices_test)) == 0
                assert len(test_mask) == len(set(idices_valid)) + len(
                    set(idices_train)
                ) + len(set(indices_test))

            yield idices_train, idices_valid, indices_test


def calc_typhoon_dist(latlon: tuple, lat: pd.Series, lon: pd.Series) -> list:
    dist = np.sqrt((latlon[0] - lat) ** 2 + (latlon[1] - lon) ** 2)
    return dist


def interpolate_csv(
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


def get_typhoon_information(cfg: OmegaConf, x: pd.DataFrame) -> List[pd.Index]:
    """
    read typhoon information and return the DataFrame of all typhoons
    정시 중심 기압, 12시간 예측 중심기압, 24시간 예측 중심기압
    정시 최대 풍속, 12시간 예측 최대 풍속, 24시간 예측 최대 풍속
    """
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
                columns=cfg.typhoon_info_to_use,
            )
            time_indices_interpolated = pd.date_range(
                csv_processed.index.min(), csv_processed.index.max(), freq="60T"
            )

            # prepare one typhoon interpolation version
            df_one_typhoon_interpolated = pd.DataFrame(index=time_indices_interpolated)

            # calc typhoon distance
            typhoon_dist = calc_typhoon_dist(
                LAT_LON_DICT_tideObservatory[cfg.station],
                csv_obs["위도"],
                csv_obs["경도"],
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

                idx_12h_or_None = None if len(delta_12h) == 0 else idx + delta_12h[0]
                idx_24h_or_None = None if len(delta_24h) == 0 else idx + delta_24h[0]

                tmp_time_index = pd.to_datetime(csv.loc[idx, "분석시간"])

                # record 0h data
                csv_processed.loc[tmp_time_index, "typhoonAP-00"] = csv.loc[
                    idx, "중심기압"
                ]
                csv_processed.loc[tmp_time_index, "typhoonWS-00"] = csv.loc[
                    idx, "최대풍속"
                ]

                # record 12h data
                if (
                    idx_12h_or_None is not None
                    and csv.loc[idx_12h_or_None, "분석예측"] == 1
                    and csv.loc[idx_12h_or_None, "예측간격"] == 12
                ):
                    csv_processed.loc[tmp_time_index, "typhoonAP-12"] = csv.loc[
                        idx_12h_or_None, "중심기압"
                    ]
                    csv_processed.loc[tmp_time_index, "typhoonWS-12"] = csv.loc[
                        idx_12h_or_None, "최대풍속"
                    ]
                else:
                    csv_processed.loc[tmp_time_index, "typhoonAP-12"] = 0  # 결측값
                    csv_processed.loc[tmp_time_index, "typhoonWS-12"] = 0  # 결측값

                # record 24h data
                if (
                    idx_24h_or_None is not None
                    and csv.loc[idx_24h_or_None, "분석예측"] == 1
                    and csv.loc[idx_24h_or_None, "예측간격"] == 24
                ):
                    csv_processed.loc[tmp_time_index, "typhoonAP-24"] = csv.loc[
                        idx_24h_or_None, "중심기압"
                    ]
                    csv_processed.loc[tmp_time_index, "typhoonWS-24"] = csv.loc[
                        idx_24h_or_None, "최대풍속"
                    ]
                else:
                    csv_processed.loc[tmp_time_index, "typhoonAP-24"] = 0  # 결측값
                    csv_processed.loc[tmp_time_index, "typhoonWS-24"] = 0  # 결측값

            # WS와 AP는 크고 작음에 따른 물리적 의미가 반대이므로 다르게 처리
            APs = csv_processed.filter(like="AP").columns
            WSs = csv_processed.filter(like="WS").columns

            for idx in csv_processed.index:
                # 1050 기준으로 얼마나 떨어지는지 보기
                ap_delta = 1050 - csv_processed.loc[idx, APs]
                ap_delta[ap_delta == 1050] = 0
                assert sum(ap_delta < 0) == 0, "ap over 1050 is exist !!!!"

                multiplier = 1 + np.exp(-typhoon_dist[idx] / 20)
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
                df_one_typhoon_interpolated.index, pd.Timedelta("60T")
            )

            # 일단 이렇게 산정함 이것도 엄밀한 기준은 아니긴 함
            assert cfg.typhoon_period_by == "waveheight"

            intersect = x.index.intersection(df_one_typhoon_interpolated.index)
            assert len(intersect) > 0

            # 태풍시기 가장 높은 파고 기준
            # FIXME
            # 이거 수정할 수 도 있는데, 중요한건 이런게 모델 성능을 다이나믹하게 올려주지는 않았음
            # 시계열 패턴을 학습할 수 있는 다른 모델 또는 모듈 /
            # 주요 시기에 대한 가중치를 확실하게 주는게 더 유효한 방법일듯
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
    # unique index뽑아 봤자 index사용하려고하면 중복된것들 모두 선택해버리므로.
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


def get_x_from_AImodel_pred_output(cfg: OmegaConf) -> pd.DataFrame:
    df_all_features = []
    for feature in cfg.input_features:
        target = (
            f"./outputs/log_{cfg.reproduce.csv_as_input_exp_name}/{cfg.station}/"
            + f"{cfg.infer_hour}/{feature}/{cfg.model_name}_{cfg.roc}"
        )
        csv_path = list((Path(target)).glob("**/obs_infer_allCV_best.csv"))[0]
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


def get_tidePred(cfg: OmegaConf) -> pd.DataFrame:
    csvs = os.listdir(f"{cfg.data_path}/{cfg.station}/조위관측소")
    csvs = [item for item in csvs if cfg.station in item]

    assert len(csvs) > 0, "no csv available !"

    INTERVAL = 60

    items = []
    for csv in csvs:
        csv_path = f"{cfg.reproduce.tidePred_path}/{csv}"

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
    df_merged.tide_level = df_merged.tide_level

    return df_merged


def get_tidePred_TWH(cfg: OmegaConf) -> pd.DataFrame:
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

    assert is_equivalent_time_interval(
        df_merged.index, pd.Timedelta("60T")
    ), "Invalid time interval!"

    df_merged.rename(columns={"조위(cm)": "TWH"}, inplace=True)
    df_merged.TWH = df_merged.TWH
    df_merged.prd_tide = df_merged.prd_tide

    return df_merged


def get_Xlag_Xfuture_after_reading_obs(cfg: OmegaConf) -> tuple:
    """index, column변경하기, lagging 변수 추가 등"""

    df = merge_observatories_and_qc(cfg)

    # 전후 3시간 선형보간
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
        ],  # 양수 shift는 현재 자료를 미래로 보냄 (미래 입장에서 과거 자료를 가지게 되므로 lagging임)
        axis=1,  # column이 늘어남
    ).loc[idx_original]

    if isinstance(cfg.infer_hour, str):  # "range(1_6_1) -> [1, 2, 3, 4, 5, 6]"
        values = cfg.infer_hour[6:-1]
        from_ = int(values.split("_")[0])
        to_ = int(values.split("_")[1])
        interval_ = int(values.split("_")[2])
        infer_hours = np.arange(from_, to_ + 1, interval_)
    else:
        infer_hours = cfg.infer_hours

    # 미래 자료는 양수에, 낮은 index부터 높은 index가 시간순서에 맞음
    y_dummy = pd.concat(
        [
            df.shift(periods=-pred, freq="60T").add_suffix(f"_future{pred:02d}")
            for pred in infer_hours
        ],
        axis=1,  # column이 늘어남
    )

    if 0 not in infer_hours:
        y_dummy.loc[idx_original[-1]] = np.nan
    # 현재 정보가 없으면, 마지막 인덱스 자료는 따로 처리해야함.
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
    df_tidePred_TWH = get_tidePred_TWH(cfg)

    y_residual = pd.DataFrame(  # TWH - 예측천문조 = 잔차(해일고)
        index=df_tidePred_TWH.index,
        data=(df_tidePred_TWH.TWH - df_tidePred_TWH.prd_tide),
        columns=["residual"],
    )

    if isinstance(cfg.infer_hour, str):
        values = cfg.infer_hour[6:-1]
        from_ = int(values.split("_")[0])
        to_ = int(values.split("_")[1])
        interval_ = int(values.split("_")[2])
        infer_hours = np.arange(from_, to_ + 1, interval_)
        infer_hours = np.concatenate(
            [[0], infer_hours]
        )  # 나중에 0은 diff 역계산 base로 쓰임
    else:
        infer_hours = cfg.infer_hours

    # shift연산 전에 규칙적인 시간간격인지 반드시 check!
    assert is_equivalent_time_interval(
        df_tidePred_TWH.index, pd.Timedelta("60T")
    ), "There is missing timepoint. shift method will lead to nonsensical value!"

    assert is_equivalent_time_interval(
        y_residual.index, pd.Timedelta("60T")
    ), "There is missing timepoint. shift method will lead to nonsensical value!"

    idx_original = y_residual.index.copy()
    y_TWH = pd.concat(
        [
            df_tidePred_TWH.TWH.to_frame()
            .shift(periods=-pred, freq="60T")
            .add_suffix(f"_future{pred:02d}")
            for pred in infer_hours
        ],
        axis=1,  # column이 늘어남
    ).loc[idx_original]

    y_res = pd.concat(
        [
            y_residual.shift(periods=-pred, freq="60T").add_suffix(
                f"_future{pred:02d}"
            )  # 미래의 정보를 현재로
            for pred in infer_hours
        ],
        axis=1,  # column이 늘어남
    ).loc[idx_original]

    assert len(x) == len(y_TWH), "TWH data X, y length mismatch !"

    if not is_df_column_sorted_in_timeOrder(cfg, y_TWH, is_future=True):
        y_TWH = y_TWH.iloc[:, ::-1]
    if not is_df_column_sorted_in_timeOrder(cfg, y_res, is_future=True):
        y_res = y_res.iloc[:, ::-1]

    # outlier qc
    outlier_value_based = y_residual[
        y_residual.residual > 2 * cfg.residual_outlier_threshold
    ].index
    x.loc[outlier_value_based] = np.nan
    y_TWH.loc[outlier_value_based] = np.nan
    y_res.loc[outlier_value_based] = np.nan

    # diff 연산도 시간 빈거 있으면 엉뚱한 시간끼리 연산한 값 나옴 !!
    print(
        "tide residual outlier check : ",
        y_res[np.abs(y_res.diff().values) > cfg.residual_outlier_threshold].index,
    )
    mask = list(
        y_res[np.abs(y_res.diff().values) > cfg.residual_outlier_threshold].index
    )
    mask2 = DATES_QC_RESIDUAL[cfg.station]
    mask.extend(pd.to_datetime(mask2))
    x.loc[mask] = np.nan
    y_TWH.loc[mask] = np.nan
    y_res.loc[mask] = np.nan

    return x, y_TWH, y_res
    """
    df_tidePred = get_tidePred(cfg)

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
    # TODO
    # A value is trying to be set on a copy of a slice from a DataFrame.
    # Try using .loc[row_indexer,col_indexer] = value instead

    # 예측조위 중복인덱스 처리
    idx_for_x2 = []
    idx_for_df_tidePred = []
    for i, idx in enumerate(x_filtered.index):
        if idx in df_tidePred.index:
            idx_for_x2.append(i)
            idx_for_df_tidePred.append(df_tidePred.index.get_loc(idx))

    df_tidePred_filtered = df_tidePred.iloc[idx_for_df_tidePred]
    x_filtered2 = x_filtered.iloc[idx_for_x2]
    df_TWH_filtered2 = df_TWH_filtered.iloc[idx_for_x2]

    assert (
        sum(df_TWH_filtered2.index != df_tidePred_filtered.index) == 0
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
    # 미래 1시간 부터 미래 k시간 까지 residual 정보 추가하기. 0은 정답이니까 넣으면 안됨
    # FIXME scaling 적용해야하지만, 일단은 once방식에 값의 범위가 그리 크진 않아서 그냥 넣음

    if is_lag0_included:
        final_idx = -1
    else:
        final_idx = 0

    dummy = pd.concat(
        [
            df.shift(lag, freq=freq).add_suffix(f"_lag{lag:02d}")
            for lag in range(lagging_duration, final_idx, -1)
        ],
        axis=1,  # column이 늘어남
        # join="inner",
    )
    res_lag = pd.DataFrame(index=df.index, columns=dummy.columns)
    res_lag[dummy.columns] = dummy
    # res_lag.fillna(0, inplace=True)  # FIXME 이거 왜있는거지 ?!?!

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
            if feat == cfg.infer_feature:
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
