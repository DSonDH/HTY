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
from utils import (
    is_df_column_sorted_in_timeOrder,
    slice_index_into_timeIndexSiteBoundary,
    get_intersect_df_of_timeIndexSiteBoundary,
    is_equivalent_time_interval,
)
from Step1_new_qc_code import merge_observatories_and_qc

from Step1_preprocessing_utils import (
    get_typhoon_indices,
    get_Xlag_Xfuture_after_reading_obs,
    get_x_from_AImodel_pred_output,
    get_TWHfuture_and_RESfuture,
)


def preprocess_pipeline_HTY_rowWise(cfg: OmegaConf) -> None:
    """preprocessing whole procedures.
    for each site,
        get x and y, add meta informations

    merge all site informations and save

    # Warning! row로 여러 지점을 합칠 때 duplicate timestamp들을 만들어놓으면,
    나중에 엉뚱한 시간대를 건드려서 원하지 않는 결과가 나올 수 있음 !!!!!
        np.where()을 쓰거나, site마다 따로 처리해서 맨 마지막에 합치거나 해야함.
        또는 timestamp_index별 true false로
        합친 후에도 timestamp_index로 개체를 부르면 여러군데 동시에 불러와지므로
        원치않는 결과가 나올 수 있음.
    """
    csvs = os.listdir(f"{cfg.qc_csv_path}")
    csvs = [item for item in csvs if cfg.station in item]
    sites = [item.split("_")[-1][:-4] for item in csvs]

    if "reproduce" in cfg.exp_name and cfg.reproduce.train_with == "step1Te":
        # 이미 지점별로 합쳐짐
        x_merged, y_TWH_merged, y_residual_merged = get_Xlag_TWHlag_RESlag(cfg)
        x_merged["datetime"] = x_merged.index

        indices_each_site, boundaries = slice_index_into_timeIndexSiteBoundary(
            x_merged.index
        )

        # 새로운 칼럼 추가할 때 time index로 하면 안되고,
        # 직접 숫자 index나 value를 건드려야함.
        init_bound = 0
        boundaries.append(len(x_merged))
        site_values = []
        for i, site in enumerate(sites):
            # index에서 갯수를 세는 방식이므로 아래 수식이 맞음
            value = [site] * (boundaries[i] - init_bound)
            site_values.extend(value)
            init_bound = boundaries[i]
        assert len(site_values) == len(x_merged), "bug in site information processing!"
        x_merged.loc[:, "site"] = site_values

        if cfg.add_typhoon_info:
            x_merged["is_typhoon"] = 0

            typhoon_bool_allSites = []
            for site in sites:
                x_one_site = x_merged[x_merged.site == site]

                time_indices_v2 = get_typhoon_indices(cfg, x_one_site)
                typhoon_values_oneSite = [
                    1 if item in time_indices_v2 else 0 for item in x_one_site.index
                ]

                typhoon_bool_allSites.extend(typhoon_values_oneSite)

            x_merged.loc[:, "is_typhoon"] = typhoon_bool_allSites

            print(
                f"{sum(typhoon_bool_allSites)} hours of typhoon informations updated !"
            )

    else:
        x_merging_all_sites = []
        y_merging_all_sites = []
        y_TWH_merging_all_sites = []
        y_residual_merging_all_sites = []
        # 각 지점별로 구해서 합치는 방식
        for site in sites:
            cfg.site = site

            # 이 로직 아닐수도 있는데, 수정필요하면 하기
            if cfg.reproduce.train_with == "step1Tr":
                x_lag_from_raw, y_lag = get_Xlag_Xfuture_after_reading_obs(cfg)
                x_lag, TWH_lag, res_lag = get_TWHfuture_and_RESfuture(
                    cfg, x_lag_from_raw
                )
            elif cfg.reproduce.train_with == "step1Te":
                x_from_model = get_x_from_AImodel_pred_output(cfg)
                x_lag, TWH_lag, res_lag = get_TWHfuture_and_RESfuture(cfg, x_from_model)

            if "reproduce" in cfg.exp_name:
                y_TWH = TWH_lag
                y_residual = res_lag
            elif "predict" in cfg.exp_name:
                if "residual" in cfg.input_features:
                    x_lag = pd.merge([x_lag, res_lag])
            else:
                raise ValueError

            # additional meta information processing block
            x_lag["site"] = site
            x_lag["datetime"] = x_lag.index

            if cfg.give_weight_by is not None:
                if "reproduce" in cfg.exp_name:
                    dummy = cfg.give_weight_by.criteria
                    criteria = dummy.split("_")[0]
                    threshold = float(dummy.split("_")[-1])
                    # FIXME: test3 = test.shift(periods=2, freq="60T")
                    boolean = y_TWH["gt_01_TWH"].shift(-1) >= threshold

                    x_lag[f"weight_by_{criteria}"] = 0
                    x_lag.loc[x_lag.index[boolean], f"weight_by_{criteria}"] = 1

                else:
                    dummy = cfg.give_weight_by.criteria
                    criteria = dummy.split("_")[0]
                    threshold = float(dummy.split("_")[-1])
                    boolean = x_lag[criteria]["lag00"] >= threshold

                    x_lag[f"weight_by_{criteria}"] = 0

                    x_lag.loc[x_lag.index[boolean], f"weight_by_{criteria}"] = 1  # 4458
                    # x.iloc[np.where(boolean)][f"weight_by_{criteria}"] = 1

            if cfg.add_typhoon_info:
                x_lag["is_typhoon"] = 0
                # x["typhoon_dist"] = cfg.give_weight_by.default_dist
                # x["center_pressure"] = -100
                # x["maxWS"] = -100

                time_indices_v2 = get_typhoon_indices(cfg, x_lag)
                x_lag.loc[time_indices_v2, "is_typhoon"] = 1
                print(f"{len(time_indices_v2)} hours of typhoon informations updated !")

            x_merging_all_sites.append(x_lag)
            if "reproduce" in cfg.exp_name:
                y_TWH_merging_all_sites.append(y_TWH)
                y_residual_merging_all_sites.append(y_residual)
            else:
                y_merging_all_sites.append(y_lag)

        # all site merging and save it
        assert (
            len(set([item.shape[1] for item in x_merging_all_sites])) == 1
        ), "x column size mismatch !"
        if "reproduce" in cfg.exp_name:
            assert (
                len(set([item.shape[1] for item in y_TWH_merging_all_sites])) == 1
            ), "y column size mismatch !"
            assert (
                len(set([item.shape[1] for item in y_residual_merging_all_sites])) == 1
            ), "y column size mismatch !"
            y_TWH_merged = pd.concat(y_TWH_merging_all_sites, axis=0)
            y_residual_merged = pd.concat(y_residual_merging_all_sites, axis=0)
        else:
            assert (
                len(set([item.shape[1] for item in y_merging_all_sites])) == 1
            ), "y column size mismatch !"
            y_merged = pd.concat(y_merging_all_sites, axis=0)

        x_merged = pd.concat(x_merging_all_sites, axis=0)
        # merge along row direction with multi-index (site_name, TimeStamp)
        # x_merged = pd.concat(x_to_be_merged, axis=0, keys=sites)
        # y_merged = pd.concat(y_to_be_merged, axis=0, keys=sites)

        # lagging 순서가 중요한 특히 iter, chain 모드에서는
        # lagging끝이 맨 왼쪽, lagging00이 맨 오른쪽에 있어야함.

        if not is_df_column_sorted_in_timeOrder(cfg, x_merged):
            x_merged = x_merged.iloc[:, ::-1]

        if "reproduce" in cfg.exp_name:
            if not is_df_column_sorted_in_timeOrder(cfg, y_TWH_merged, is_future=True):
                y_TWH_merged = y_TWH_merged.iloc[:, ::-1]
            if not is_df_column_sorted_in_timeOrder(
                cfg, y_residual_merged, is_future=True
            ):
                y_residual_merged = y_residual_merged.iloc[:, ::-1]
        else:
            if not is_df_column_sorted_in_timeOrder(cfg, y_merged, is_future=True):
                y_merged = y_merged.iloc[:, ::-1]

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
