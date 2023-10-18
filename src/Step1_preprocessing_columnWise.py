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
from data.recorded_dates import METEO, RIVER_HIGH
from utils import is_df_column_sorted_in_timeOrder, get_multiColName_from_sinlgeCol
from Step1_preprocessing_utils import (
    get_typhoon_indices,
    get_Xlag_Xfuture_from_obs,
    get_x_from_AImodel_pred_output,
    get_TWHfuture_and_RESfuture,
    get_RESlag,
)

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


def preprocess_pipeline_HTY_columnWise(cfg: OmegaConf) -> None:
    """preprocessing whole procedures.
    각각의 특징용 y는 여기서 pred_feature 필터하지 않고, step2 과정에서 뽑으니
    여기서는 전체를 저장하고 반환하기만 하면 됨
    """
    if "reproduce" in cfg.exp_name and cfg.reproduce.train_with == "step1Te":
        ...
        assert False, "write your elegant code here!"

    # 재료 준비
    if cfg.reproduce.train_with == "step1Tr":
        x_lag_from_raw, x_future = get_Xlag_Xfuture_from_obs(cfg)
        x_lag, TWH_future, res_future = get_TWHfuture_and_RESfuture(cfg, x_lag_from_raw)
        x_future = x_future.loc[x_lag.index]

    elif cfg.reproduce.train_with == "step1Te":
        x_from_model = get_x_from_AImodel_pred_output(cfg)
        x_lag, TWH_future, res_future = get_TWHfuture_and_RESfuture(cfg, x_from_model)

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

    elif "predict" in cfg.exp_name:
        if "residual" in cfg.input_features:
            target = res_future.filter(like="00")
            target = target.rename(columns={target.columns[0]: "residual"})
            res_lag = get_RESlag(target, cfg.lagging_duration, is_lag0_included=True)

            names = get_multiColName_from_sinlgeCol(res_lag.columns)
            res_lag = res_lag.set_axis(names, axis=1)
            x_lag = pd.concat([x_lag, res_lag], axis=1)
        y = pd.concat([x_future, res_future], axis=1)
    else:
        raise ValueError

    # additional meta information processing block
    x_lag["datetime"] = x_lag.index


    # !!! weight주는거는 Step2_kfold_cross_validation코드에서 수행하는걸로 바꿈.
    # weight_item = list(filter(lambda x: x.startswith("weight_by"), cfg.meta_types))
    # if len(weight_item) > 0:
    #     if "reproduce" in cfg.exp_name:
    #         dummy = cfg.give_weight_by.criteria
    #         criteria = dummy.split("_")[0]
    #         threshold = float(dummy.split("_")[-1])
    #         if criteria == "residual":
    #             boolean = y_residual["residual_lag00"] >= threshold

    #         x_lag[f"weight_by_{criteria}"] = 0
    #         x_lag.loc[x_lag.index[boolean], f"weight_by_{criteria}"] = 1

    #     else:
    #         for criteria in cfg.pred_features:
    #             threshold = cfg.give_weight_by.thresh_dict[criteria]
                
    #             #FIXME 00이 아니라, 하나의 값이라도 기준치 이상이면 
    #             threshold_target = x_lag.filter(like=criteria).filter(like="lag00")

    #             if len(threshold_target.columns) > 1:
    #                 threshold_target = threshold_target.iloc[:, 0]

    #             if criteria == "ap":
    #                 boolean = (threshold_target.values <= threshold).squeeze()
    #             else:
    #                 boolean = (threshold_target.values >= threshold).squeeze()

    #             x_lag[f"weight_by_{criteria}"] = 0
    #             x_lag.loc[x_lag.index[boolean], f"weight_by_{criteria}"] = 1  # 4458
    #         # x_lag.iloc[np.where(boolean)][f"weight_by_{criteria}"] = 1

    if "is_typhoon" in cfg.meta_types:
        x_lag["is_typhoon"] = 0
        # x_lag["typhoon_dist"] = cfg.give_weight_by.default_dist
        # x_lag["center_pressure"] = -100
        # x_lag["maxWS"] = -100

        time_indices_v2 = get_typhoon_indices(cfg, x_lag)
        x_lag.loc[time_indices_v2, "is_typhoon"] = 1
        print(f"{len(time_indices_v2)} hours of typhoon informations updated !")

        # record = []
        # for time1, time2 in METEO:
        #     print(time1, time2)
        #     idx = pd.date_range(time1, time2, freq="60T")
        #     foi = x_lag.filter(like="ap-buoyKMA1").filter(like="lag00")
        #     toi_idx = foi.loc[idx].values.argmin()

        #     record.append(
        #         (
        #             str(idx[toi_idx] - pd.Timedelta("12H")),
        #             str(idx[toi_idx] + pd.Timedelta("12H")),
        #         )
        #     )

    if "reproduce" in cfg.exp_name:
        if not is_df_column_sorted_in_timeOrder(cfg, y_TWH, is_future=True):
            y_TWH = y_TWH.iloc[:, ::-1]
        if not is_df_column_sorted_in_timeOrder(cfg, y_residual, is_future=True):
            y_residual_merged = y_residual_merged.iloc[:, ::-1]
    # else: # FIXME residual 추가되면서 시간순서 좀 꼬임
    #     if not is_df_column_sorted_in_timeOrder(cfg, y, is_future=True):
    #         y = y.iloc[:, ::-1]

    # save
    if not cfg.processed_obs_path.endswith(".pkl"):
        save_fullPath = (
            f"{cfg.processed_obs_path}/{cfg.station}_{cfg.data_obs_suffix}.pkl"
        )
    else:
        save_fullPath = cfg.processed_obs_path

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

    """  #FIXME 여러 지점별로 구해서 합치는 방식
        x_merging_all_sites = []
        y_merging_all_sites = []
        y_TWH_merging_all_sites = []
        y_residual_merging_all_sites = []
        # 각 지점별로 구해서 합치는 방식
        for site in sites:
            cfg.site = site

            if "reproduce" in cfg.exp_name:
                x, y_TWH, y_residual = get_xy(cfg)
            else:
                x, y = get_xy(cfg)

            # additional meta information processing block
            x["site"] = site
            x["datetime"] = x.index

            # code내에 하드코딩하지말고,
            # TODO cfg.meta_types에 명시한 정보대로 메타정보 추가

            weight_item = list(
                filter(lambda x: x.startswith("weight_by"), cfg.meta_types)
            )
            if len(weight_item) > 0:
                if "reproduce" in cfg.exp_name:
                    dummy = cfg.give_weight_by.criteria
                    criteria = dummy.split("_")[0]
                    threshold = float(dummy.split("_")[-1])
                    if criteria == "residual":
                        boolean = y_residual["residual_00_TWH"] >= threshold
                    else:
                        boolean = y_TWH["gt_01_TWH"].shift(-1) >= threshold

                    x[f"weight_by_{criteria}"] = 0
                    x.loc[x.index[boolean], f"weight_by_{criteria}"] = 1

                else:
                    dummy = cfg.give_weight_by.criteria
                    criteria = dummy.split("_")[0]
                    threshold = float(dummy.split("_")[-1])
                    boolean = x[criteria]["lag00"] >= threshold

                    x[f"weight_by_{criteria}"] = 0

                    x.loc[
                        x.index[boolean], f"weight_by_{criteria}"
                    ] = 1  # 4458
                    # x.iloc[np.where(boolean)][f"weight_by_{criteria}"] = 1

            if "is_typhoon" in cfg.meta_types:
                x["is_typhoon"] = 0
                # x["typhoon_dist"] = cfg.give_weight_by.default_dist
                # x["center_pressure"] = -100
                # x["maxWS"] = -100

                time_indices_v2 = get_typhoon_indices(cfg, x)
                x.loc[time_indices_v2, "is_typhoon"] = 1
                print(
                    f"{len(time_indices_v2)} hours of typhoon informations updated !"
                )

            # 합치기 전에 개별 site 데이터 시간순서 정렬
            if not is_df_column_sorted_in_timeOrder(cfg, x):
                x = x.iloc[:, ::-1]
            x_merging_all_sites.append(x)

            if "reproduce" in cfg.exp_name:
                if not is_df_column_sorted_in_timeOrder(
                    cfg, y_TWH, is_future=True
                ):
                    y_TWH = y_TWH.iloc[:, ::-1]
                if not is_df_column_sorted_in_timeOrder(
                    cfg, y_residual, is_future=True
                ):
                    y_residual_merged = y_residual_merged.iloc[:, ::-1]
                y_TWH_merging_all_sites.append(y_TWH)
                y_residual_merging_all_sites.append(y_residual)

            else:
                if not is_df_column_sorted_in_timeOrder(
                    cfg, y, is_future=True
                ):
                    y = y.iloc[:, ::-1]
                y_merging_all_sites.append(y)

        # all site merging and save it
        if cfg.merging_each_site_fashion == "column":
            axis = 1
        elif cfg.merging_each_site_fashion == "row":
            axis = 0
        else:
            raise ValueError("Unknown site merging fashion!")

        # merge x
        assert (
            len(set([item.shape[1] for item in x_merging_all_sites])) == 1
        ), "x column size mismatch !"
        x_merged = pd.concat(x_merging_all_sites, axis=axis)

        # merge y
        # 여러 지점 합치는 방식 (column-wise) 구현 고찰
        # column별로 합치면, 모델이 site마다 나와서, 
        # 어떤 경우는 site1의 gt값, 어떤 경우는 site2의 gt값으로 한댔음.
        # 합쳐서 저장하는건 이 함수의 역할의 끝.
        # 사이트 원하는거 추출해서 쓰는거는 pre_train_ml의 역할로 남기자.
        
        if "reproduce" in cfg.exp_name:
            assert (
                len(set([item.shape[1] for item in y_TWH_merging_all_sites]))
                == 1
            ), "y column size mismatch !"
            assert (
                len(
                    set(
                        [
                            item.shape[1]
                            for item in y_residual_merging_all_sites
                        ]
                    )
                )
                == 1
            ), "y column size mismatch !"
            y_TWH_merged = pd.concat(y_TWH_merging_all_sites, axis=axis)
            y_residual_merged = pd.concat(
                y_residual_merging_all_sites, axis=axis
            )
        else:
            assert (
                len(set([item.shape[1] for item in y_merging_all_sites])) == 1
            ), "y column size mismatch !"
            y_merged = pd.concat(y_merging_all_sites, axis=axis)

        # multi-index version merging
        # merge along row direction with multi-index (site_name, TimeStamp)
        # x_merged = pd.concat(x_to_be_merged, axis=0, keys=sites)
        # y_merged = pd.concat(y_to_be_merged, axis=0, keys=sites)

    if not cfg.processed_obs_path.endswith(".pkl"):
        save_fullPath = (
            f"{cfg.processed_obs_path}/{cfg.station}_{cfg.data_obs_suffix}.pkl"
        )
    else:
        save_fullPath = cfg.processed_obs_path

    # save preprocessing results
    if "reproduce" in cfg.exp_name:
        joblib.dump(
            {
                "x": x_merged,
                "y_TWH": y_TWH_merged,
                "y_residual": y_residual_merged,
            },
            save_fullPath,
        )
    else:
        joblib.dump({"x": x_merged, "y": y_merged}, save_fullPath)
    """

    """ debugging code when using duplicated index 
    x.index[boolean]랑 2229
    x.index[boolean].unique()랑 2203 길이가 다름...
    그 말은, 2229가 실제 파고 > 3인거고
    그 중에 같은시기 여러 지점이 다 파고 > 3이어서 중복제거하면 제거되는 경우였던 거임.
    실제 바꿔야 했던거는 2229개지, 4458개가 아니었던거임!
    즉, 엉뚱한거를 가중치 줬던거임...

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
