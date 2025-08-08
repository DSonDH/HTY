from typing import Tuple, Union, Optional, List, Generator, Dict, Any
import os
import sys
import joblib
import pandas as pd
import numpy as np
import torch
import scipy.interpolate

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from torch import Tensor
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from pathlib import Path
from omegaconf import OmegaConf
from typing import List, Union
from sklearn.model_selection import StratifiedGroupKFold, KFold
from data.recorded_station_codes import LAT_LON_DICT_tideObservatory
from data.recorded_station_codes import (
    kma_asos_kr2code,
    kma_buoy_kr2code,
    khoa_buoy_kr2code,
    khoa_tideObs_en2kr,
    khoa_tideObs_kr2code,
    hrfco_river_kr2code,
)
from data.recorded_dates import (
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
    convert_infer_hourStr,
)
from src.model.utils.timefeatures import time_features

pd.options.mode.copy_on_write = True


class Dataset_HTY_pred(Dataset):
    ...

    # TODO prediction할 때는 tr, val ,te나누거나 할 필요없이 간단한 연산만 수행하면 됨
    def __init__(): ...


class Dataset_HTY_trValTe(Dataset):
    """Dataset object class optimized for HTY project deep learning task!
    Args:
        cfg (OmegaConf): config file
        df (pd.DataFrame): input dataframe
        trValTe_idx (list): train, val, test index
        flag (str): train, val, test flag
        scaler_from_tr (object): scaler object from training set

    Procedure:
        1. split data into tr, val, te
        2. apply scaler
        3. apply lagging and future data
        4. remove nan
        5. make 3d data
    """

    def __init__(
        self,
        cfg: OmegaConf,
        df: pd.DataFrame,
        idx_TrValTe: list,
        flag: str = None,
        scaler_from_tr: object = None,
    ):
        """
        idx_TrValTe: index indicating one of train or val or test set
        """
        assert df.ndim == 2, "X_tr_obs dimension is retricted only 2d! not 3d!"
        assert flag is not None, "flag should be set!"

        self.cfg = cfg
        self.trValTe_idx = idx_TrValTe
        self.flag = flag
        if hasattr(cfg, "clsfPretrain_gen_dataloader"):
            self.clsfPretrain_gen_dataloader = cfg.clsfPretrain_gen_dataloader
        else:
            self.clsfPretrain_gen_dataloader = False

        # 순서주의!
        df = df.iloc[idx_TrValTe]  # 전체에서 범위별(train, val, test) 구분

        if not is_equivalent_time_interval(df.index, pd.Timedelta(cfg.time_interval)):
            # 이제 22년을 test로 쓰고 나머지는 학습으로써서
            # 21년말에서 23년으로 이어지니깐 시간순서가 점프하게 됨.
            # 임시로 빈 시간대 채움
            # CAUTION: random shuffle해서 tr, val 추출하면 tr사이사이가 비어서
            # lagging까지 적용하면 tr전체가 nan이되는 마법을 볼 수 있음.
            df = df.asfreq(pd.Timedelta(cfg.time_interval))

        self.df_TWH_predTide = df.loc[:, ["TWH", "predTide"]]

        df["residual"] = df["TWH"] - df["predTide"]
        # df.describe().round(2).to_csv(f"./data/describe_{cfg.station}.csv")
        self.df = df.drop(columns=["TWH", "predTide"])
        self.__check_outlier_by_residual()  # TODO:FIXME: 실질적으로 하는것 없는것같음.

        self.cols_3d = None

        self.transforms = None
        # scaler아니고 augmentation용 transformation
        if self.flag == "train" and self.cfg.do_augmentation:
            transform_train = [
                GaussianNoise(  # FIXME hardcoding
                    per_feature=False,
                    sigma=0.04,
                    where_to_apply="both",
                    p=self.cfg.aug_prob,
                ),
                MagnitudeWarping(
                    sigma=0.2,
                    n_knots=4,
                    where_to_apply="both",
                    p=self.cfg.aug_prob,
                ),
                WindowWarping(
                    window_ratio=0.2,
                    scales=(0.25, 1.0),
                    where_to_apply="both",
                    p=self.cfg.aug_prob,
                ),
            ]
            self.transforms = transform_train

        # get class weight only from training set
        if self.flag == "train":
            self.class_weight = self.__calc_class_weight(self.df)
        else:
            self.class_weight = None

        # get scaler from only from the training set
        if self.flag == "train":
            self.__set_scaler()
        else:
            assert scaler_from_tr is not None, "scaler should be set in train flag!"
            self.scaler = scaler_from_tr  # TODO:FIXME: standardscalaer
        self.__apply_scaler()  # 스케일링

        self.__set_lag_future_data()  # TODO:FIXME: x_lag, y(residual), TWH_future  => 해수위를 따로 저장한이유

        # fill_missing_modal이더라도 진행은 하되, y에 있는 nan은 허용하지 않음
        self.__remove_nan()

        # ================ 미리 3d reshape하는게 성능상 좋음 ================
        # nan유무 관계없이 3d shape 만들어짐
        X_obs_2d = (
            self.x
        )  # TODO:FIXME: 입력데이터와 타겟 데이터에서 nan이 포함된 행을 모두 삭제(결측치 없는 데이터만 남김)
        self.time_indices_final = X_obs_2d.index

        # xarray 쓰던 시절 (심지어 더 느림)
        # X_obs_2d_dummy = X_obs_2d.copy()
        # X_obs_2d_dummy.columns = get_multiColName_from_sinlgeCol(X_obs_2d.columns)
        # xarray = X_obs_2d_dummy.stack(dropna=False).to_xarray().to_array()
        # X_obs_3d_ = np.transpose(xarray.values, [1, 2, 0])
        # X_obs_3d_ = X_obs_3d_[:, ::-1, :]  # 뒤집어줘야 시간순서 맞음!!
        # cols_3d = list(xarray._indexes["variable"].to_pandas_index())
        # X_obs_3d_ = X_obs_3d_.squeeze()

        feat_uniq = X_obs_2d.filter(like="lag00").columns
        cols_3d = [item.split("_")[0] for item in feat_uniq]  # 3d에 만들 columns값 생성

        assert (
            self.cfg.seq_len * len(cols_3d) == X_obs_2d.shape[1]  # 49*25
        ), "X_obs_2d shape is wrong!"
        # TODO:FIXME: 3차원을 만드는 이유(시간축, 채널축?)
        X_obs_3d = np.zeros(
            (X_obs_2d.shape[0], self.cfg.seq_len, len(cols_3d)), dtype=np.float32
        )
        for i, feat in enumerate(cols_3d):
            feat_cols = [col for col in X_obs_2d.columns if col.startswith(feat)]
            X_obs_3d[:, :, i] = X_obs_2d[feat_cols].values

        # TSF deep learning에서 시간정보를 모델에 주는 방식
        self.x_mark, self.x_mark_colNames = self.__make_time_mark()

        # targetTime 찾기
        targetTime_whole = []
        if "Y" in self.cfg.target_to_XorY:
            _targetTimes = get_target_times(cfg)  # meteo와 총해수위 날짜 병합
            targets1 = []
            for item in _targetTimes:
                _time = [
                    item - pd.Timedelta(hours=i)
                    for i in range(1, self.cfg.pred_len + 1)
                ]
                targets1.extend(_time)
            targets1 = sorted(list(set(targets1)))

            _bool = pd.DatetimeIndex(targets1).isin(
                self.time_indices_final
            )  # 학습데이터에 있는 시간인지
            targets1 = [item for i, item in enumerate(targets1) if _bool[i]]
            targetTime_whole.extend(targets1)

        if "X" in self.cfg.target_to_XorY:
            # y가 target인걸 못살리는 코드임 #TODO:FIXME: <-무슨말인지
            targetTimes2 = get_target_times(cfg)
            testYear = int(
                cfg.cv_periods[cfg.cv_idx - 1][0].split("-")[0]
            )  # 2022년도 테스트 기간 추출
            targetTimes2 = [item for item in targetTimes2 if item.year != testYear]
            targetTime_whole.extend(targetTimes2)

        targetTime_whole = list(set(targetTime_whole))
        self.is_targetTime = self.time_indices_final.isin(targetTime_whole)

        # 대조기 : 그믐ㆍ보름으로부터 2~4일간  (약 15일을 주기로)
        # 4일까지 기간을 range 잡고 매년 가시화해서 residual 튀는거랑 얼마나 일치하는지
        dict_springTide = get_endOfMonth_and_fifteenthDayOfMonth(
            date_start="2013-01-01 00:00", date_last="2024-12-31 23:59"
        )
        dates_springTide = dict_springTide["EoM"]
        dates_springTide.extend(dict_springTide["fifteenthDoLM"])

        merged_springTide = []
        for date in dates_springTide:
            end_date = pd.to_datetime(date) + pd.Timedelta(days=5)
            merged_springTide.extend(pd.date_range(date, end_date, freq="H"))
        merged_springTide = sorted(list(set(merged_springTide)))
        time_indices_springTide = pd.DatetimeIndex(merged_springTide)
        self.is_springTide = self.time_indices_final.isin(time_indices_springTide)

        """
        # residual 시계열이랑 주요시기 함께 가시화
        targetTime_dict = get_target_times_dict(cfg)

        import matplotlib.pyplot as plt

        plt.figure(figsize=(20, 10))
        plt.plot(self.time_indices_final, self.class_weight, label="class_weight")
        plt.plot(
            self.time_indices_final,
            self.time_indices_final.isin(targetTime_dict["TYPHOON"]),
            label="TYPHOON",
        )
        plt.plot(
            self.time_indices_final,
            self.time_indices_final.isin(targetTime_dict["METEO"]),
            label="METEO",
        )
        plt.plot(
            self.time_indices_final,
            self.time_indices_final.isin(targetTime_dict["TOHT"]),
            label="TOHT",
        )
        plt.plot(
            self.time_indices_final,
            self.is_springTide,
            label="SpringTide",
        )

        # plt.plot(self.time_indices_final, self.is_targetTime)
        plt.legend(fontsize=10)
        plt.savefig(f"class_weight_targetTime_{cfg.station}.png")
        plt.close()
        """
        if self.flag == "train":
            # class_weight를 target이면, non-target / target 비율만큼 준다.
            magnitude = (
                (len(self.time_indices_final) - self.is_targetTime.sum())
                / (self.is_targetTime.sum())
            ) * self.cfg.class_weight_regulator
            print(f"magnitude : {magnitude}")

            if not cfg.give_weight_by.weight_style == "noWeight":
                # residual높은거에 가중치 적용됬는데, target이면 추가 가중치 먹음
                mask = (self.class_weight > 1) & self.is_targetTime
                self.class_weight[mask] += magnitude

                if self.cfg.give_weight_by.weight_to_springTide:
                    # springTide이면서 residual높으면 더 가중치!
                    mask = (self.class_weight > 1) & self.is_springTide
                    self.class_weight[mask] += magnitude

                    # springTide이면서 targetTime이면서 residual높으면 더더 가중치!
                    mask_ultamite = mask & self.is_targetTime
                    self.class_weight[mask_ultamite] += magnitude

        if self.cfg.is_diff_residual:
            # self.y become y_diff
            # if should be recovered using recover_diff_residual()
            # which is using self.diff_base
            self.__make_diff_residual()

        # 마무리: dataset에 쓸만한 property들 저장
        if isinstance(self.x, pd.DataFrame):
            self.cols_3d = cols_3d
            self.x = X_obs_3d.astype(np.float32)
            # self.columns_xlag = self.x.columns
            # self.x = self.x.values.astype(np.float32)

        if isinstance(self.y, pd.DataFrame):
            self.columns_ylag = self.y.columns
            self.y = self.y.values.astype(np.float32)

        # if "TyphoonOnly" in self.cfg.exp_name:
        #     # TODO:FIXME: 폭풍해일같은 주요 기간만 추출해서 성능평가하는거
        #     # 이거 학습 잘안됬는데 어떻게든 성공시켜봐야 할듯...
        #     dict_targets = get_target_times_dict(cfg)

        #     _itsct = self.time_indices_final.intersection(dict_targets["TYPHOON"])
        #     new_idx = [
        #         i for i, item in enumerate(self.time_indices_final) if item in _itsct
        #     ]
        #     self.time_indices_final = _itsct
        #     self.x = X_obs_3d[new_idx]
        #     self.y = self.y[new_idx]
        #     self.is_targetTime = self.is_targetTime[new_idx]
        #     self.is_springTide = self.is_springTide[new_idx]
        #     if flag == "train":
        #         self.class_weight = self.class_weight[new_idx]

        # clsfPretrain_gen_dataloader이면 class종류별로 0~4 매기기 #TODO:FIXME: CLASS로 나누는 이유?, class 별 이름?
        if self.clsfPretrain_gen_dataloader:
            self.class_label = np.zeros(len(self.x), dtype=np.float32)
            self.class_label[self.is_targetTime] = 1
            dict_targets = get_target_times_dict(cfg)
            label = 2
            for item in dict_targets.values():
                self.class_label[self.time_indices_final.isin(item)] = label
                label += 1

    def __check_outlier_by_residual(
        self,
    ):  # TODO:FIXME: TWH,predTide가 없어진 상태의 테이블
        df = self.df
        idx_outlier = []

        if self.cfg.do_codeBasedQC:  # TODO:FIXME:False임 언제 쓰는건지?
            # residual 값 자체가 이상한 경우
            criteria = (
                df["residual"].abs() > 2 * self.cfg.residual_outlier_threshold
            )  # outlier_threshold가 100? 근거
            idx_outlier = list(df.index[criteria])

            # residual 값 변화가 이상한 경우
            idx_outlier.extend(
                df.residual[
                    np.abs(df.residual.diff().values)
                    > self.cfg.residual_outlier_threshold
                ].index
            )

        # manual QC가 맞다고 가정해서 삭제함.
        # 혹시 궁금하면 그때 없애기로 한 기간이랑 시계열 비교
        # # 이상한 시기를 사람이 지정해준 경우
        # if self.cfg.station in DATES_QC_RESIDUAL.keys():
        #     mask2 = DATES_QC_RESIDUAL[self.cfg.station]
        #     idx_outlier.extend(pd.to_datetime(mask2))

        self.outlier_value_based = idx_outlier

        # residual은 미리 nan으로 변환해서 scaler구할 때 정상적인 범위만 선택하도록 함
        # idx_outlier에 해당하는 모든 feature를 nan으로 바꾸는것은 나중에 진행함.
        idx_outlier_tmp = self.df.index.intersection(idx_outlier)
        self.df.loc[idx_outlier_tmp] = np.nan

    def __calc_class_weight(
        self, df: pd.DataFrame
    ):  # TODO:FIXME: residual 데이터에 대해서 weight를 계산하는거?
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
        assert self.cfg.give_weight_by.weight_style in [
            "function",
            "constant",
            "noWeight",
        ], "weight style is given wrong!"
        # FIXME 하드코딩: residual만을 대상으로 코딩함.
        # 미래 예측시간대의 residual 최댓값을 가중치 대상으로 삼음!
        df = df.filter(like="residual")  # TODO:FIXME: residual 데이터만을 다룸
        df_target_value = pd.concat(  # TODO:FIXME: df_target_value에서 2021-12-31 23:00:00의 값이 없어짐(feature01 nan이 되어야할텐데) -> 실제로 값은 변함이 없으니 넘어감
            [
                df.shift(periods=-int(pred), freq=self.cfg.time_interval).add_suffix(
                    f"_future{int(pred):02d}"
                )
                for pred in self.cfg.infer_hour_decoded
            ],
            axis=1,
        )
        df_target_value = df_target_value.fillna(
            0
        ).abs()  # 결측값(Nan)을 0으로 바꾸고 절대값취함
        target_value = np.nanmax(
            df_target_value.values, axis=1
        )  # TODO:FIXME:결측값을 제외한 값 중 각 행에서 최댓값 반환하는 이유 -> 미래값을 예측하기 위함

        # give less weight in y==0 samples
        class_weight = np.ones_like(
            df_target_value.iloc[:, 0]
        )  # TODO:FIXME: 기존 residual 값의 2013~2021년까지의 값을 1로? class_weight 기본 가중치를 1로 준건가? 기존의 df를 1로 바꾸는건 아니겠지?

        threshold = self.cfg.give_weight_by.thresh_dict[
            self.cfg.infer_feature
        ]  # residual의 threshold, #TODO:FIXME: residual의 threshold을 구하는 이유는 residual의 값이 30보다 높으면 가중치를 더 주어 특징을 살펴보기 위함?? 근데 왜 30임?
        if (
            self.cfg.give_weight_by.weight_style == "function"
        ):  # TODO:FIXME: 여긴 뭘하는 부분??
            value = np.clip(target_value - threshold, 0, None)
            class_weight = value + 1
            # class_weight = (
            #     value + 1 / self.cfg.give_weight_by.weight
            # ) * self.cfg.give_weight_by.weight
            # class_weight = class_weight.clip(
            #     1, self.cfg.give_weight_by.weight
            # ).squeeze()

        elif self.cfg.give_weight_by.weight_style == "constant":
            mask = target_value > threshold
            class_weight[mask] = self.cfg.give_weight_by.weight

        elif self.cfg.give_weight_by.weight_style == "noWeight":
            pass

        assert len(df_target_value) == len(
            class_weight
        ), "class_weight length is wrong!"

        return class_weight

    def get_class_weight(self) -> np.ndarray:
        return self.class_weight

    def __set_scaler(self):
        """get scaler using df_train"""
        assert self.flag == "train", "scaler should be set only in train flag!"
        scaler = get_scaler_transformer(self.cfg.scaler_type)  # standard

        # 240701일 수정내역: nan있어도 scaler적용됨. self.outlier_value_based를
        # 미리 nan처리해서 outlier없이 scaler를 만드는게 상식적임!
        # before: residual의 mean, var : [2.627, 323.3]
        # after:  residual의 mean, var : [2.616, 277.05]
        scaler.fit(self.df)
        self.scaler = scaler

    def __apply_scaler(self):
        """apply scaler to the df of matching flag"""
        self.df = pd.DataFrame(
            self.scaler.transform(self.df),
            columns=self.df.columns,
            index=self.df.index,
        )

    def __set_lag_future_data(self):
        """get lagging and future data for each flag
        y feature는 residual만 있다고 가정함 (2023년 ML모델 호환은 아직 구현 안함)"""
        df = self.df
        x_lag, x_future = get_Xlag_Xfuture(
            self.cfg, df
        )  # 모든 feature간의 lag/future 생성
        TWH_future = get_TWHfuture(
            self.cfg, self.df_TWH_predTide
        )  # 성능평가용(astro는 더하지않음?)

        # outlier qc
        nan_mask = pd.Index(self.outlier_value_based).intersection(df.index)
        df.loc[nan_mask] = np.nan
        TWH_future.loc[nan_mask] = np.nan

        TWH_future.drop(columns="TWH_future00", inplace=True)
        # TODO 일단은 단일 예측변수만 지원하는 코딩을 했는데, 일반화 되야하면 어떡하지?
        # 그냥 단순히 many-to-many로 입력자료 그대로 예측하는 경우가 대부분일것 같음
        # 그렇다면 단순히 timeIndex만 잘 조정하면 됨
        y = x_future.filter(
            like=self.cfg.infer_features[0]
        )  #'residual'문자열이 포함된 컬럼만 필터링(many to one), #FIXME: 만약 many to many를 하려면 x_future의 모든것을!!

        if self.cfg.is_timeseries_forecast and not is_df_column_sorted_in_timeOrder(
            self.cfg, y, is_future=True
        ):
            y = y.iloc[:, ::-1]
            TWH_future = TWH_future.iloc[:, ::-1]

        assert len(x_lag) == len(
            y
        ), "x_lag, y의 길이가 다름!"  # TODO:FIXME: x_lag는 과거 데이터로 미래 예측할 때 사용, y는 실제 true값?

        # TODO:FIXME: 입력자료에서 빼내기 ('wp','solar(일사량)')
        for col in self.cfg.do_not_use_features:
            for _col in x_lag.columns:
                if col in _col:
                    x_lag = x_lag.drop(columns=_col)

        self.x = x_lag
        self.y = y  # residual만 남은거
        self.TWH_future = TWH_future  # TODO:FIXME: residual과 TWH를 같이 남긴다..?

    def __remove_nan(self):
        # remove nan
        # fill_missing_modal이더라도 진행은 하되, y에 있는 nan은 허용하지 않음
        x = self.x
        y = self.y

        if self.cfg.fill_missing_modal:
            # drop_mask = y.isna().any(axis=1)

            # 250514: TimeXer는 exo에 대한 missing을 0이나 random으로 채워서 씀
            # 다만 residual은 endo이므로 missing 허용하지 않음
            x_dummy = x.filter(like=self.cfg.infer_feature)
            x = x.fillna(0)
            x[x_dummy.columns] = x_dummy.values

        bool1 = x.isna().any(axis=1)
        bool2 = y.isna().any(axis=1)
        drop_mask = bool1 | bool2

        if self.class_weight is not None:  # for only train [1,1,1,1,1,1 ..]
            self.class_weight = self.class_weight[
                np.flatnonzero(~drop_mask)
            ]  # false만 추출하여 1로 반환(15287개)
            assert (
                len(self.class_weight) > 0
            ), "all input data contains nan! Debugging is needed!"

        X_nan_checked = x.iloc[np.flatnonzero(~drop_mask)]
        y_nan_checked = y.iloc[np.flatnonzero(~drop_mask)]

        # TODO:FIXME: 결측에 대한 데이터
        missing_ratio_df = pd.DataFrame(
            {"missing_ratio": [sum(drop_mask) / len(x) * 100]}, index=[self.cfg.station]
        )
        dash_board_path = "/".join(self.cfg.log_path.split("/")[:3])
        missing_ratio_path = os.path.join(dash_board_path, "missing_ratio.csv")
        if os.path.exists(missing_ratio_path):
            existing_df = pd.read_csv(missing_ratio_path, index_col=0)
            missing_ratio_df = pd.concat([existing_df, missing_ratio_df], axis=0)
        missing_ratio_df.to_csv(missing_ratio_path)

        if self.cfg.check_obs_missing_ratio:
            # X 뿐만 아니라 y에 의한 nan도 있음!!
            for col in x.columns:
                feat_tmp = x[col]
                missing_one_feat = feat_tmp.isna().sum().values[0] / len(feat_tmp) * 100
                print(f"missing ratio of {col} : {missing_one_feat :.2f}")

        # check nan
        if self.class_weight is not None:
            assert np.isnan(self.class_weight).sum() == 0, "class_weight has nan!"
        if not self.cfg.fill_missing_modal:
            assert X_nan_checked.isna().sum().sum() == 0, "X has nan!"
        assert y_nan_checked.isna().sum().sum() == 0, "y has nan!"

        self.x = X_nan_checked
        self.y = y_nan_checked

    def __make_time_mark(self) -> Tuple[np.ndarray, List[str]]:
        """TSF DL연구들에서 쓰는 시간정보 주는 방식 추가
        TODO: 이 함수 연산에 몇초나 걸리는데, 미리 저장해서 불러오도록 할까?"""
        assert (
            self.cfg.time_interval[-1] == "T"
        ), "cfg.time_interval should end with 'T'!"

        time_indices_lag = set(self.time_indices_final)
        for i in range(1, self.cfg.seq_len):
            time_indices_lag |= set(
                self.time_indices_final - pd.Timedelta(self.cfg.time_interval) * i
            )
        time_indices_lag = pd.DatetimeIndex(sorted(time_indices_lag))

        if self.cfg.time_interval == "60T":
            freq_option = "h"
        elif self.cfg.time_interval == "10T":
            freq_option = "10min"

        data_stamp = time_features(time_indices_lag, freq=freq_option).T

        features_by_offsets = {
            # this information is from 'time_features' fucntion
            "Week": ["DayOfMonth", "WeekOfYear"],
            "Day": ["DayOfWeek", "DayOfMonth", "DayOfYear"],
            "Hour": ["HourOfDay", "DayOfWeek", "DayOfMonth", "DayOfYear"],
            "Minute": [
                "MinuteOfHour",
                "HourOfDay",
                "DayOfWeek",
                "DayOfMonth",
                "DayOfYear",
            ],
            "Second": [
                "SecondOfMinute",
                "MinuteOfHour",
                "HourOfDay",
                "DayOfWeek",
                "DayOfMonth",
                "DayOfYear",
            ],
        }

        if data_stamp.shape[1] == 2:
            x_mark_2d = pd.DataFrame(
                data_stamp, columns=features_by_offsets["Week"], index=time_indices_lag
            )
        elif data_stamp.shape[1] == 3:
            x_mark_2d = pd.DataFrame(
                data_stamp, columns=features_by_offsets["Day"], index=time_indices_lag
            )
        elif data_stamp.shape[1] == 4:
            x_mark_2d = pd.DataFrame(
                data_stamp, columns=features_by_offsets["Hour"], index=time_indices_lag
            )
        elif data_stamp.shape[1] == 5:
            x_mark_2d = pd.DataFrame(
                data_stamp,
                columns=features_by_offsets["Minute"],
                index=time_indices_lag,
            )
        elif data_stamp.shape[1] == 6:
            x_mark_2d = pd.DataFrame(
                data_stamp,
                columns=features_by_offsets["Second"],
                index=time_indices_lag,
            )
        else:
            raise ValueError(
                f"data_stamp shape {data_stamp.shape[1]} is not supported!"
            )

        x_mark_3d = np.zeros(
            (self.x.shape[0], self.cfg.seq_len, x_mark_2d.shape[1]), dtype=np.float32
        )
        for lag in range(self.cfg.seq_len):
            shifted_index = self.time_indices_final - pd.Timedelta(
                self.cfg.time_interval
            ) * (self.cfg.seq_len - 1 - lag)

            assert set(shifted_index).issubset(
                set(time_indices_lag)
            ), f"Shifted indices at lag {i} are not all in time_indices_lag!"

            # 과거->현재 순서로 정렬 되어야함
            x_mark_3d[:, lag, :] = x_mark_2d.loc[shifted_index].values

        return x_mark_3d, x_mark_2d.columns.tolist()

    def __make_diff_residual(self):
        """nan값 걱정때문에 nan removal후에 처리함"""
        # x는 base는 필요없겠지만 .. 그럼 제일 과거 lag는 사라지게 됨.
        # ML모델때 처럼 y만 diff적용해보자.

        self.diff_base = pd.DataFrame(
            data=self.x["residual"]["lag00"].values,
            columns=["residual_future00"],
            index=self.y.index,
        )
        y_pad = pd.concat([self.diff_base, self.y], axis=1)
        y_diff = y_pad.diff(axis=1)
        self.y = y_diff.iloc[:, 1:]

    def recover_diff_residual(
        self, y_diff: Union[pd.DataFrame, np.ndarray]
    ) -> np.ndarray:
        assert y_diff is not None
        # tr / val / te 에서 drop_last로 인해 자료갯수가 짧아질 수 있으므로
        # 이를 대처하기위해 실시간으로 길이 찾아야함.
        # dataloader에 의한 shuffle false이고, 마지막것만 없어진다고 가정!
        diff_base = self.diff_base.values[: len(y_diff)]

        if isinstance(y_diff, np.ndarray):
            return diff_base + np.cumsum(y_diff, axis=1)
        return diff_base + y_diff.cumsum(axis=1).values

    def inverse_transform(self, data: torch.Tensor) -> np.ndarray:
        """scaler 및 diff recovery도 수행함!"""
        if isinstance(data, torch.Tensor):
            data = data.cpu().detach().numpy()
        elif isinstance(data, np.ndarray) or isinstance(data, pd.DataFrame):
            pass
        else:
            raise ValueError("data should be torch.Tensor or np.ndarray!")

        if data.ndim == 3:
            if self.cfg.is_diff_residual:
                idx_residual = self.cols_3d.index("residual")
                data[..., idx_residual] = self.recover_diff_residual(
                    data[..., idx_residual]
                )

            for i in range(data.shape[1]):
                data[:, i, :] = self.scaler.inverse_transform(data[:, i, :])
            return data
        else:
            if self.cfg.is_diff_residual:
                data = self.recover_diff_residual(data)
            return self.scaler.inverse_transform(data)

    # def __getitems__(self, idices):  # 이 함수는 indices 한번에 받는 함수임.

    def __getitem__(self, idx):
        x = self.x[idx, ...]  # lagging hours x n_features

        accessories = {}

        # missing을 그대로 batch에 살리고 모델 내부에서 자체적으로 보간하는 특이한 방식
        if hasattr(self.cfg, "fill_missing_modal") and self.cfg.fill_missing_modal:
            nan_mask = np.isnan(x)
            accessories["nan_mask"] = nan_mask

            # x: [lagging hours, Channel]
            pairs = ~nan_mask.any(axis=0)  # 이건 torch에서만 가능
            x[:, ~pairs] = 0.0  # nan있는 특징은 모든 시간에 대해서 0으로 덮어버림
            # UserWarning:
            # masked_fill_ received a mask with dtype torch.uint8, this behavior
            # is now deprecated,please use a mask with dtype torch.bool instead.
            # (Triggered internally at ../aten/src/ATen/native/TensorAdvancedIndexing.cpp:1772.)

            # TODO FIXME 이렇게 하나라도 missing이면 아예 날려버렸는데
            # 그거 대신에 nan아닌게 있어도 전체 0으로 덮어버리는게 조금이라도 자료 살림.
            # 더 최적화된 방법은 연구대상!!
            accessories = {"pairs": pairs}

        if self.clsfPretrain_gen_dataloader:
            y = self.class_label[idx]
            return x, y, {}, idx

        y = self.y[idx]
        if (
            self.flag == "train"
            and self.cfg.do_augmentation
            and self.cfg.aug_target
            and self.is_targetTime[idx]
        ):
            for transform in self.transforms:
                # 모든 데이터가 아닌, 일부데이터에만 랜덤으로 적용하고싶음.
                # vision에서 randomflip같은건 미리 확률을 init할 때 걸어두고,
                # 함수 내부에서 call 될때 결정함!
                x, y = transform.generate(x, y)

        # x_mark 로 시간정보를 넘겨주는 경우, accesories["x_mark"]에 저장
        # dictionary 안에서 자동으로 BatchSize x C로 저장됨. 신기신기
        x_mark = self.x_mark[idx]
        accessories["x_mark"] = x_mark
        accessories["x_mark_colNames"] = self.x_mark_colNames

        return x, y, accessories, idx

    def __len__(self):
        return len(self.x)

    def recover_TWH(self, data):
        """TWH 원본 값으로 되돌리는 함수"""
        # FIXME data가 diff_recover, inv_scaler 둘 다 처리된 상태여야 함!
        # FIXME self.TWH_future가 diff, scaler 둘다 처리 안된건지 확인!
        assert False, "check something!"
        return data + self.TWH_future


def data_provider(
    cfg: OmegaConf,
    data_df: pd.DataFrame,
    idx_TrValTe: list,
    flag: str = None,
    scaler_from_tr: object = None,
):
    """input: cfg, data_df, train_idx, valid_idx, test_idx
    -> return dataset, data_loader"""
    assert flag is not None, "flag should be set! [train, val, test, pred]"

    if flag == "train":
        data_set = Dataset_HTY_trValTe(cfg, data_df, idx_TrValTe, flag)
        weight_for_sampler = data_set.get_class_weight()
        sampler = WeightedRandomSampler(
            weight_for_sampler, len(weight_for_sampler), replacement=True
        )
        data_loader = DataLoader(
            data_set,
            sampler=sampler,
            # 두번째 인자만큼 sampling을 해서 뽑힌 아이의 index를반환.
            batch_size=cfg.batch_size,
            # shuffle=True,  # 위에 sampler가 알아서 shuffle 해줌.
            drop_last=True,
            persistent_workers=True,  # 켜놔야 좀더 빠름
            pin_memory=True,  # 켜놔야 좀더 빠름
            num_workers=cfg.num_workers,
        )

    elif flag == "val":
        data_set = Dataset_HTY_trValTe(
            cfg, data_df, idx_TrValTe, flag, scaler_from_tr=scaler_from_tr
        )
        data_loader = DataLoader(
            data_set,
            sampler=None,
            batch_size=cfg.batch_size,
            shuffle=False,
            drop_last=True,
            persistent_workers=True,
            pin_memory=True,
            num_workers=cfg.num_workers,
        )

    elif flag == "test":
        data_set = Dataset_HTY_trValTe(
            cfg, data_df, idx_TrValTe, flag, scaler_from_tr=scaler_from_tr
        )
        data_loader = DataLoader(
            data_set,
            sampler=None,
            batch_size=1,
            shuffle=False,
            drop_last=False,
            persistent_workers=True,
            pin_memory=True,
            num_workers=cfg.num_workers,
        )
    else:
        data_set = None  # FIXME

    return data_set, data_loader


class GaussianNoise:
    """Apply noise to the input time series.
    Args:
        sigma ((float, float) or float): sigma range for noise.
            If var_limit is a single float, the range will be (0, var_limit).
            Default: (10.0, 50.0).
        mean (float): mean of the noise. Default: 0
        per_feature (bool): if set to True, noise will be sampled for each feature independently.
            Otherwise, the noise will be sampled once for all features. Default: True
    """

    def __init__(
        self,
        per_feature: bool = True,
        mean: float = 0,
        sigma: float = 1.0,
        where_to_apply: str = "both",  # "x", "y", "both",
        p: float = 0.5,
    ) -> None:
        assert where_to_apply in ["x", "y", "both"], "where_to_apply is wrong!"

        self.per_channel = per_feature
        self.mean = mean
        self.sigma = sigma
        self.where_to_apply = where_to_apply
        self.p = p

    def generate(self, X: Tensor, y: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        # probabilistic early exit

        if np.random.rand() > self.p:
            return X, y

        if self.where_to_apply in ["x", "both"]:
            if self.per_channel:
                gauss_x = np.random.normal(
                    self.mean, self.sigma, (X.shape[0], X.shape[1])
                )
            else:
                gauss_x = np.expand_dims(
                    np.random.normal(self.mean, self.sigma, (X.shape[0])), -1
                )
            X += gauss_x

        if self.where_to_apply in ["y", "both"]:
            if self.per_channel:
                gauss_y = np.random.normal(
                    self.mean, self.sigma, (y.shape[0], y.shape[1])
                )
            else:
                gauss_y = np.random.normal(self.mean, self.sigma, (y.shape[0]))
            y += gauss_y

        return X.astype(np.float32), y.astype(np.float32)


class MagnitudeWarping:
    """
    Magnitude warping changes the magnitude of each
    sample by convolving the data window with a smooth curve varying around one
    https://dl.acm.org/doi/pdf/10.1145/3136755.3136817

    :param sigma: Standard deviation for the random warping. Default is 0.2.
    :type sigma: float

    :param n_knots: Number of knots used for warping curve. Default is 4.
    :type n_knots: int
    """

    def __init__(
        self,
        sigma: float = 0.2,
        n_knots: int = 4,
        where_to_apply: str = "both",  # "x", "y", "both",
        p: float = 0.5,
    ) -> None:
        assert where_to_apply in ["x", "y", "both"], "where_to_apply is wrong!"
        self.sigma = sigma
        self.n_knots = n_knots
        self.where_to_apply = where_to_apply
        self.p = p

    def _warp(self, X):
        n_timesteps = X.shape[0]
        if X.ndim == 1:
            n_features = 1
        else:
            n_features = X.shape[1]

        orig_steps = np.arange(n_timesteps)
        random_warps = np.random.normal(
            loc=1.0, scale=self.sigma, size=(self.n_knots + 2, n_features)
        )
        warp_steps = (
            np.ones((n_features, 1))
            * (np.linspace(0, n_timesteps - 1.0, num=self.n_knots + 2))
        ).T

        warper_x = np.array(
            [
                scipy.interpolate.CubicSpline(warp_steps[:, dim], random_warps[:, dim])(
                    orig_steps
                )
                for dim in range(n_features)
            ]
        ).T.squeeze()
        return X * warper_x

    def generate(self, X: Tensor, y: Optional[Tensor] = None) -> Tuple[Tensor, Tensor]:
        # probabilistic early exit
        if np.random.rand() > self.p:
            return X, y

        if self.where_to_apply in ["x", "both"]:
            X = self._warp(X)
        if self.where_to_apply in ["y", "both"]:
            y = self._warp(y)

        return X.astype(np.float32), y.astype(np.float32)


class WindowWarping:
    """
    https://halshs.archives-ouvertes.fr/halshs-01357973/document
    :param window_ratio: The ratio of the window size relative to the total number of timesteps.
        Default is 0.2.
    :type window_ratio: float

    :param scale: A tuple specifying the scale range for warping.
        Default is (0.25, 1.0).
    :type scale: tuple
    """

    def __init__(
        self,
        window_ratio: float = 0.2,
        scales: Tuple = (0.25, 1.0),
        where_to_apply: str = "both",  # "x", "y", "both",
        p: float = 0.5,
    ) -> None:
        self.window_ratio = window_ratio
        self.scales = scales
        self.where_to_apply = where_to_apply
        self.p = p

    def _warp(self, X):
        n_timesteps = X.shape[0]
        if X.ndim == 1:
            is_X_1d = True
            X = X.reshape(-1, 1)
        else:
            is_X_1d = False
        n_features = X.shape[1]

        scales = np.random.choice(self.scales)
        warp_size = max(np.round(self.window_ratio * n_timesteps).astype(np.int64), 1)

        result = np.zeros((n_timesteps, n_features))

        window_start = np.random.randint(low=0, high=n_timesteps - warp_size)
        window_end = window_start + warp_size
        for dim in range(n_features):
            start_seg = X[:window_start, dim]
            warp_ts_size = max(round(warp_size * scales), 1)
            window_seg = np.interp(
                x=np.linspace(0, warp_size - 1, num=warp_ts_size),
                xp=np.arange(warp_size),
                fp=X[window_start:window_end, dim],
            )
            end_seg = X[window_end:, dim]
            warped = np.concatenate((start_seg, window_seg, end_seg))
            result[:, dim] = np.interp(
                np.arange(n_timesteps),
                np.linspace(0, n_timesteps - 1.0, num=warped.size),
                warped,
            ).T

        return result.squeeze()

    def generate(
        self,
        X: Tensor,
        y: Optional[Tensor] = None,
    ) -> Union[Tensor, Tuple[Tensor, Tensor]]:
        """
        Generates augmented samples via MagnitudeWarping for (X, y)

        :param X: Input data tensor of shape (n_data, n_timesteps, n_features).
        :type X: Tensor

        :param y: Optional labels tensor. If provided, labels will also be returned
        :type y: Optional[Tensor]
        """
        # probabilistic early exit
        if np.random.rand() > self.p:
            return X, y

        if self.where_to_apply in ["x", "both"]:
            X = self._warp(X)
        if self.where_to_apply in ["y", "both"]:
            y = self._warp(y)

        return X.astype(np.float32), y.astype(np.float32)


def preprocess_pipeline_HTY_and_save(cfg: OmegaConf):
    """preprocessing whole procedures.
    23년에는 한 함수에서 일괄처리했는데,
    올해는 각 feature별로 함수를 나눠서 처리함.
    """
    dict_features = cfg.data_resources[
        cfg.station
    ]  # 지점에 대한 정보(조위관측소, 해양관측부이, 해양기상부이, 종관기상관측, 홍수통제소 )

    # main csv
    df = pd.DataFrame(
        index=pd.date_range(
            cfg.experiment_start_date,
            cfg.experiment_end_date,
            freq=cfg.time_interval,
            inclusive="left",
        )
    )

    # 전체 csv에 일일히 합치는것으로 생각하고 있는데,
    # 아래에서 ws, wh 같은것도 쪼개서 넣고있어서 헷갈림. 그냥 df통째로 합치면 안되나?

    year = cfg.data_collection_until
    items_input_all = []
    for key in dict_features.keys():
        if key == "kma_buoy":  # 1분간격 데이터, 1시간 평균, 유의파고 단위 수정
            for code_kmaBuoy in dict_features["kma_buoy"]:
                kma_buoys = read_kma_buoy(cfg, str(code_kmaBuoy), year=year)
                items_input_all.append(kma_buoys)

        elif key == "kma_asos_rain":
            for code_asos in dict_features["kma_asos_rain"]:
                df_kma_asos = read_kma_asos(cfg, str(code_asos), year=year)
                items_input_all.append(df_kma_asos)

        elif key == "river":
            for code_river in dict_features["river"]:
                df_river = read_river(cfg, str(code_river), year=year)
                items_input_all.append(df_river)

        elif key == "khoa_buoyNtide":
            for code_buoy in dict_features["khoa_buoyNtide"]:
                khoa_buoy = read_khoa_buoy(cfg, str(code_buoy), year=year)
                items_input_all.append(khoa_buoy)

        elif key == "tide_station":
            assert (
                isinstance(dict_features["tide_station"], str)
                and len(dict_features["tide_station"]) == 7
            ), "tide_station은 하나여야 함"

            khoa_tide, khoa_tide_astro = read_khoa_tide_and_astro(
                cfg, year=year
            )  # TODO:FIXME: 함수에서 residual에 대해서 데이터 만들었는데 왜 return안했는지 추후에 만들텐데?
            items_input_all.append(khoa_tide)
            items_input_all.append(
                khoa_tide_astro
            )  # TODO:FIXME: read_khoa_tide_and_astro 함수에서 predtide와 TWH를 return했는데 predTide변수명이 astro라고 해서 헷갈림

        else:
            raise ValueError(f"Unknown type {key}")

    df = pd.concat(items_input_all, axis=1)

    # =========== qc ===========
    df = df.replace("-", np.nan)
    df = df.astype(float)

    # FIXME incheon 2019-09-07 16:00:00 근처에 빈 기간 interpolation해서 태풍기간
    if cfg.station == "Incheon":
        _tmp = df.loc["2019-09-07 11:00:00":"2019-09-07 21:00:00"][
            "TWH"
        ]  # 각 기간의 태풍
        _tmp = _tmp.interpolate(
            method="linear", limit_direction="forward"
        )  # 결측값을 보간 법 interpolate사용하여 보간
        df.loc["2019-09-07 11:00:00":"2019-09-07 21:00:00", "TWH"] = _tmp.values

    """ residual statistical analysis
    # ADG 검정 (Augmented Dickey-Fuller test)
    from statsmodels.tsa.stattools import adfuller
    def print_adfuller (x):
        result = adfuller(x)
        print(f'ADF Statistic: {result[0]:.3f}')
        print(f'p-value: {result[1]:.3f}')
        print('Critical Values:')
        for key, value in result[4].items():
            print('\t%s: %.3f' % (key, value))
    
    print_adfuller(df["residual"].dropna())
    
    # ACF plot (AutoCorrelation Function)
    import matplotlib.pyplot as plt
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    # Plot and save ACF plot for residuals
    plt.figure(figsize=(10, 6))
    plot_acf(df["residual"].dropna(), lags=70)
    plt.title("ACF Plot for Residuals")
    plt.savefig(f"data_analysis_acf_plot_residuals_{cfg.station}.png")
    plt.close()

    # PACF plot (Partial AutoCorrelation Function)
    # Plot and save PACF plot for residuals
    plt.figure(figsize=(10, 6))
    plot_pacf(df["residual"].dropna(), lags=70)
    plt.title("PACF Plot for Residuals")
    plt.savefig(f"data_analysis_pacf_plot_residuals_{cfg.station}.png")
    plt.close()
    """
    residual = (
        df["TWH"] - df["predTide"]
    )  # 조위 - 예측조위: residual, #TODO:FIXME: def read_khoa_tide_and_Astro에서 return으로 residual가져왔음 되지않나? 결측치 대체하는것때문인가? residual 값이 다르긴함
    print("residual statistics:\n", residual.describe())

    assert is_equivalent_time_interval(
        df.index, pd.Timedelta(cfg.time_interval)
    ), "There is missing timepoint. diff method will lead to nonsensical value!"

    # 전후 3시간 선형보간
    # !!!! TWH와 predTide는 보간하니깐 residual이 매우 미쳐날뛰더라
    # 게다가 3시간 선형보간해서 ap, wh, ws를 살리는게 의미가 있을지는
    # 추가 데이터분석이 필요한데 시간이 걸릴듯함.
    # df = df.interpolate(method="linear", limit_direction="both", axis=0, limit=3)

    # if "debug" in cfg.exp_name:
    #     df.loc[:, df.columns.str.contains("solar|rain")] = df.loc[
    #         :, df.columns.str.contains("solar|rain")
    #     ].fillna(0)

    # # 풍속 moving average처리 FIXME 이 코드 없애고도 성능 비슷하게 나오면 이 코드 삭제하기
    # if cfg.preprocess_ws_window_in_hour is not None:
    #     for feat in df.columns:
    #         if "ws" in feat:
    #             df[feat] = (
    #                 df[feat]
    #                 .rolling(
    #                     f"{cfg.preprocess_ws_window_in_hour * 60}T",
    #                     min_periods=cfg.min_periods,
    #                 )
    #                 .mean()
    #             )

    # add typhoon information
    df_typhoon = get_typhoon_information(cfg, df)

    assert (
        len(df_typhoon.index.difference(df.index)) == 0
    ), "df에는 없는 태풍정보 기간이 있으므로 추가처리 필요"

    for col in df_typhoon.columns:
        df[col] = df_typhoon[col]
        mask = df.index[df[col].isna()]
        df.loc[mask, col] = 0  # loc[행,열]확인
        assert df[col].isna().sum() == 0

    print(f"{len(df_typhoon)} hours of typhoon informations updated !")

    # save
    if not cfg.processed_obs_Xy_path.endswith(".pkl"):  # ./data/processed
        save_fullPath = (
            f"{cfg.processed_obs_Xy_path}/{cfg.station}_{cfg.data_obs_suffix}.pkl"
        )
    else:
        save_fullPath = cfg.processed_obs_Xy_path

    #  데이터 저장시 폴더가 없으므로 에러, 폴더 없을경우 생성하는 코드로 수정
    save_dir = os.path.dirname(save_fullPath)

    # 디렉토리 없으면 생성
    os.makedirs(save_dir, exist_ok=True)

    # 데이터 저장
    joblib.dump({"data": df}, save_fullPath)


def read_kma_buoy(cfg: OmegaConf, code: str, year: int = 2023):
    # if "debug" in cfg.exp_name:
    #     RENAMER_KMA = {
    #         "일시": "datetime",
    #         "풍속(m/s)": "ws",
    #         "현지기압(hPa)": "ap",
    #         "유의파고(m)": "wh",
    #     }
    # else:
    RENAMER_KMA = {
        "시간": "datetime",  # "일시": "datetime",
        "풍속": "ws",  # "풍속(m/s)": "ws"
        "기압": "ap",  # "현지기압(hPa)": "ap",
        "유의파고": "wh",  # "유의파고(m)": "wh",
    }

    # laod buoyKMA
    csvs = os.listdir(f"{cfg.data_path}/{year}")  # 학습 데이터 폴더
    csvs = [csv for csv in csvs if "해양기상부이" in csv]  # 해양기상부이 파일
    csvs = [csv for csv in csvs if code in csv]  # 해양기상부이 파일 중 코드파일 추출

    assert len(csvs) == 1, "Invalid number of buoyKMA csv files!"

    csv_buoyKMA = pd.read_csv(f"{cfg.data_path}/{year}/{csvs[0]}", encoding="euc-kr")

    # rename columns
    new_name_buoyKMA = [
        f"KMA-buoy-{code}-{item}" if item != "datetime" else item
        for item in RENAMER_KMA.values()
    ]
    new_name_buoyKMA_dict = {
        item: value for item, value in zip(RENAMER_KMA.values(), new_name_buoyKMA)
    }
    csv_buoyKMA = csv_buoyKMA.rename(columns=RENAMER_KMA)[
        RENAMER_KMA.values()
    ]  # 한국어 -> 영어
    csv_buoyKMA = csv_buoyKMA.rename(
        columns=new_name_buoyKMA_dict
    )  # 영어 => ex) KMA-buoy-22101-ws

    # set index as datetime and sort ascending order
    csv_buoyKMA.datetime = pd.to_datetime(csv_buoyKMA.datetime)
    csv_buoyKMA = csv_buoyKMA.set_index("datetime")
    csv_buoyKMA.sort_index(inplace=True)
    csv_buoyKMA = csv_buoyKMA[~csv_buoyKMA.index.isna()]
    # TODO:FIXME: 이거 왜 필요하지?

    # if "debug" in cfg.exp_name:
    #     csv_buoyKMA = csv_buoyKMA.drop_duplicates()

    assert len(csv_buoyKMA.index) == len(
        csv_buoyKMA.index.drop_duplicates(keep="last")
    ), "There are duplicated index!"

    csv_buoyKMA = csv_buoyKMA.resample(cfg.time_interval).mean()  # 1시간 평균
    for ft in csv_buoyKMA.columns:
        if "wh" in ft:  # m to cm (유의파고)
            csv_buoyKMA[ft] = csv_buoyKMA[ft] * 100

    return csv_buoyKMA


def read_kma_asos(cfg: OmegaConf, code: str, year: int = 2023):
    # laod buoyKMA
    csvs = os.listdir(f"{cfg.data_path}/{year}")
    csvs = [csv for csv in csvs if "ASOS" in csv]  # 파일에서 ASOS 파일 찾기
    csvs = [
        csv for csv in csvs if f"({code})" in csv
    ]  # ASOS파일에서 CODE있는 파일 찾기

    assert len(csvs) == 1, "Invalid number of buoyKMA csv files!"

    csv_asos = pd.read_csv(f"{cfg.data_path}/{year}/{csvs[0]}", encoding="euc_kr")
    # csv_hongsu.index = pd.to_datetime(csv_hongsu.index)
    csv_asos = csv_asos.replace(" ", np.nan)  # 비어있는 값 => NAN값으로 변경
    # if "debug" in cfg.exp_name:
    #     csv_asos.일시 = pd.to_datetime(csv_asos.일시)
    #     csv_asos.rename(columns={"일시": "시간"}, inplace=True)
    # else:
    csv_asos.시간 = pd.to_datetime(csv_asos.시간)
    csv_asos.rename(columns={"시간": "datetime"}, inplace=True)
    csv_asos = csv_asos.set_index("datetime")
    csv_asos.sort_index(inplace=True)

    # 이상하게 nan index가 있네(nan인덱스 없애기)
    csv_asos = csv_asos[~csv_asos.index.isna()]

    # rename columns
    # if "debug" in cfg.exp_name:
    #     csv_asos.rename(columns={"강수량(mm)": f"KMA-asos-{code}-rain"}, inplace=True)
    # else:
    csv_asos.rename(columns={"강수량": f"KMA-asos-{code}-rain"}, inplace=True)

    # matching index에만 추가됨, nan값 -> 0.0으로 수정
    csv_asos[f"KMA-asos-{code}-rain"] = csv_asos[f"KMA-asos-{code}-rain"].fillna(0.0)

    if "일사" in csv_asos.columns:
        csv_asos[f"KMA-asos-{code}-solarRadiation"] = csv_asos["일사"]
    elif "일사량" in csv_asos.columns:
        csv_asos[f"KMA-asos-{code}-solarRadiation"] = csv_asos["일사량"]
        # matching index에만 추가됨
    elif "일사(MJ/m2)" in csv_asos.columns:
        csv_asos[f"KMA-asos-{code}-solarRadiation"] = csv_asos["일사(MJ/m2)"]
        # matching index에만 추가됨
    else:
        csv_asos[f"KMA-asos-{code}-solarRadiation"] = 0.0

    csv_asos[f"KMA-asos-{code}-rain"] = csv_asos[f"KMA-asos-{code}-rain"].fillna(0.0)
    csv_asos[f"KMA-asos-{code}-solarRadiation"] = csv_asos[
        f"KMA-asos-{code}-solarRadiation"
    ].fillna(0.0)
    # if "debug" in cfg.exp_name:
    #     csv_asos = csv_asos.drop(
    #         columns=[
    #             col
    #             for col in csv_asos.columns
    #             if "rain" not in col and "solar" not in col
    #         ]
    #     )

    assert len(csv_asos.index) == len(
        csv_asos.index.drop_duplicates(keep="last")
    ), "There are duplicated index!"

    csv_asos = csv_asos.resample(cfg.time_interval).mean()

    cols = [col for col in csv_asos.columns if "KMA-asos" in col]
    csv_asos = csv_asos[cols]  # 거의 다 nan값인데 모델에 도움이 될까?
    return csv_asos


def read_river(cfg: OmegaConf, code: str, year: int = 2023):
    csvs = os.listdir(f"{cfg.data_path}/{year}")
    csvs = [csv for csv in csvs if "홍수통제소" in csv]
    csvs = [csv for csv in csvs if code in csv]

    assert len(csvs) == 1, "Invalid number of buoyKMA csv files!"

    csv_hongsu = pd.read_csv(f"{cfg.data_path}/{year}/{csvs[0]}", encoding="euc_kr")
    csv_hongsu.rename(columns={"시간": "datetime"}, inplace=True)
    csv_hongsu.set_index("datetime", inplace=True)
    csv_hongsu.index = pd.to_datetime(csv_hongsu.index)
    csv_hongsu.sort_index(inplace=True)
    csv_hongsu = csv_hongsu.replace(" ", np.nan).astype(float)
    csv_hongsu = csv_hongsu[~csv_hongsu.index.isna()]

    csv_hongsu.rename(columns={"수위": f"hrfco-riverObs-{code}-river"}, inplace=True)

    assert len(csv_hongsu.index) == len(
        csv_hongsu.index.drop_duplicates(keep="last")
    ), "There are duplicated index!"

    csv_hongsu = csv_hongsu.resample(cfg.time_interval).mean()

    # convert m to cm
    csv_hongsu[f"hrfco-riverObs-{code}-river"] = (
        csv_hongsu[f"hrfco-riverObs-{code}-river"] * 100
    )
    csv_hongsu = csv_hongsu.filter(like="hrfco-riverObs")
    return csv_hongsu


def read_khoa_buoy(cfg: OmegaConf, code, year: int = 2023):
    # if "debug" in cfg.exp_name:
    #     RENAMER_KHOA = {
    #         # "관측시간": "datetime",
    #         "풍속(m/s)": "ws",
    #         "기압(hPa)": "ap",
    #         "유의파고(MOSE.HF)(m)": "wh",
    #         "유의파주기(MOSE.HF)(sec)": "wp",
    #     }
    # else:
    RENAMER_KHOA = {
        "시간": "datetime",
        "풍속": "ws",
        "기압": "ap",
        "유의파고": "wh",
        "유의파주기": "wp",
    }
    csvs = os.listdir(f"{cfg.data_path}/{year}")
    csvs = [csv for csv in csvs if "부이" in csv]
    csvs = [csv for csv in csvs if code in csv]

    assert len(csvs) == 1, "Invalid number of buoyKHOA csv files!"

    # if "debug" in cfg.exp_name:
    #     csv_buoyKHOA = pd.read_csv(
    #         f"{cfg.data_path}/{year}/{csvs[0]}", encoding="euc_kr", low_memory=False
    #     )
    #     csv_buoyKHOA.관측시간 = pd.to_datetime(csv_buoyKHOA.관측시간)
    #     csv_buoyKHOA = csv_buoyKHOA.set_index("관측시간")
    #     csv_buoyKHOA.index = csv_buoyKHOA.index.rename("datetime")
    #     csv_buoyKHOA.sort_index(inplace=True)

    #     # 210901 00:00부터 염분이 사라지고 칼럼인덱스가 하나씩 줄어들어서 예외처리.
    #     index_debug = csv_buoyKHOA.index.get_loc("2021-09-01 00:00:00")
    #     csv_buoyKHOA_error = csv_buoyKHOA[index_debug:]
    #     csv_buoyKHOA_normal = csv_buoyKHOA.iloc[:index_debug]

    #     errorFix_column_index = [
    #         csv_buoyKHOA_normal.columns.get_loc(item) - 1
    #         for item in list(RENAMER_KHOA.keys())
    #     ]

    #     columns_after = csv_buoyKHOA_error.columns[errorFix_column_index]
    #     csv_buoyKHOA_error = csv_buoyKHOA_error.loc[:, columns_after]
    #     RENAMER_KHOA_error = {
    #         columns_after[i]: list(RENAMER_KHOA.values())[i]
    #         for i in range(len(RENAMER_KHOA))
    #     }
    #     csv_buoyKHOA_error = csv_buoyKHOA_error.rename(columns=RENAMER_KHOA_error)[
    #         RENAMER_KHOA_error.values()
    #     ]

    #     csv_buoyKHOA_normal = csv_buoyKHOA_normal.rename(columns=RENAMER_KHOA)[
    #         RENAMER_KHOA.values()
    #     ]

    #     csv_buoyKHOA_refined = pd.concat(
    #         [csv_buoyKHOA_normal, csv_buoyKHOA_error], axis=0
    #     )

    #     csv_buoyKHOA_refined.drop_duplicates(keep="last", inplace=True)

    #     # 여기서 30분 간격 -> 1시간 간격으로 변경됨
    #     csv_buoyKHOA = (
    #         csv_buoyKHOA_refined.replace("-", np.nan)
    #         .astype(float)
    #         .resample(cfg.time_interval)
    #         .mean()
    #     )

    #     # 통영 ws가 이상한 값이므로, -1 값으로 채우기
    #     csv_buoyKHOA["ws"] = -1

    # else:
    csv_buoyKHOA = pd.read_csv(
        f"{cfg.data_path}/{year}/{csvs[0]}", encoding="euc_kr", low_memory=False
    )
    csv_buoyKHOA.rename(columns=RENAMER_KHOA, inplace=True)
    csv_buoyKHOA = csv_buoyKHOA[RENAMER_KHOA.values()]
    csv_buoyKHOA.datetime = pd.to_datetime(csv_buoyKHOA.datetime)
    csv_buoyKHOA = csv_buoyKHOA.set_index("datetime")
    csv_buoyKHOA.sort_index(inplace=True)
    csv_buoyKHOA = csv_buoyKHOA[~csv_buoyKHOA.index.isna()]

    assert len(csv_buoyKHOA.index) == len(
        csv_buoyKHOA.index.drop_duplicates(keep="last")
    ), "There are duplicated index!"

    # 여기서 30분 간격 -> 1시간 간격
    csv_buoyKHOA = (
        csv_buoyKHOA.replace("-", np.nan)
        .astype(float)
        .resample(cfg.time_interval)
        .mean()
    )

    # wh m to cm
    csv_buoyKHOA["wh"] = csv_buoyKHOA["wh"] * 100

    # rename columns
    code_fixed = code.replace("_", "")
    csv_buoyKHOA.columns = [
        f"KHOA-buoy-{code_fixed}-{col}" for col in csv_buoyKHOA.columns
    ]

    return csv_buoyKHOA


def read_khoa_tide_and_astro(cfg: OmegaConf, year: int = 2023):
    csvs = os.listdir(f"{cfg.data_path}/{year}")
    csvs = [csv for csv in csvs if "조위관측소" in csv]
    csvs = [csv for csv in csvs if khoa_tideObs_en2kr[cfg.station] in csv]
    assert len(csvs) == 1, "Tide observatory should be one!"

    df = pd.read_csv(f"{cfg.data_path}/{year}/{csvs[0]}", encoding="euc-kr")
    # if "debug" in cfg.exp_name:
    #     df = df[["Time", "조위(cm)", "prd_tide"]]
    #     df.rename(
    #         columns={"Time": "시간", "조위(cm)": "조위", "prd_tide": "예측조위"},
    #         inplace=True,
    #     )
    # else:
    df = df[["시간", "조위", "예측조위"]]

    df.rename(columns={"시간": "timestamp"}, inplace=True)
    df = df.set_index("timestamp")  # record_time
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()
    print(df.describe().round(3))  # 세번째 자리 올림

    residual = df["조위"] - df["예측조위"]
    import matplotlib.pyplot as plt

    # 연도별 그림으로 residual 데이터 표출
    unique_years = residual.index.year.unique()  # residual 변수에서 연도만 추출
    for year in unique_years:
        plt.ioff()
        plt.figure(figsize=(20, 10))
        residual_year = residual[residual.index.year == year]
        plt.plot(residual_year, label="Residual")
        plt.xlabel("Date")
        plt.ylabel("Residual")
        plt.title(
            f"Residual {cfg.station} year:{year}, minMax:{residual_year.min(), residual_year.max()}",
            fontsize=20,
        )
        plt.legend()
        # 저장경로 구성
        save_fig_dir = "/home/kjh/share/HTY/results/residual_plot_each_year"
        os.makedirs(save_fig_dir, exist_ok=True)
        save_fig_dir_path = os.path.join(save_fig_dir, f"{cfg.station}_{year}.jpg")
        # plt.savefig(save_fig_dir_path)
        # plt.savefig(f"./results/residual_plot_each_year/{cfg.station}_{year}.jpg") #FIXME 폴더가 없는데 무시?
        plt.close()

    to_remove = (
        []
    )  # TODO:FIXME: 각 지역에 residual thereshold 범위 밖이면 nan값으로 처리?  값 산정 기준?
    if cfg.station == "Incheon":
        times_below_threshold = residual[(residual <= -100) | (residual >= 400)].index
        to_remove.extend(times_below_threshold)
    elif cfg.station == "Janghang":
        to_remove.extend(
            pd.date_range("2022-04-02 15:00:00", "2022-04-04 09:00:00", freq="T")
        )
        residual_2022 = residual["2022"]
        times_below_threshold = residual_2022[residual_2022 > 150].index
        to_remove.extend(times_below_threshold)
    elif cfg.station == "Tongyeong":
        times_below_threshold = residual[residual < -50].index
        to_remove.extend(times_below_threshold)
    elif cfg.station == "Yeonggwang":
        times_below_threshold = residual[(residual < -150) | (residual > 200)].index
        to_remove.extend(times_below_threshold)
    elif cfg.station == "Mokpo":
        times_below_threshold = residual[(residual < -100)].index
        to_remove.extend(times_below_threshold)
    elif cfg.station == "Jindo":
        times_below_threshold = residual[(residual < -100)].index
        to_remove.extend(times_below_threshold)
    elif cfg.station == "Wando":
        times_below_threshold = residual[(residual < -100) | (residual > 200)].index
        to_remove.extend(times_below_threshold)
    elif cfg.station == "Yeosu":
        ...
    elif cfg.station == "Busan":
        ...
    elif cfg.station == "Sokcho":
        ...
    elif cfg.station == "Jeju":
        times_below_threshold = residual[(residual > 220)].index
        to_remove.extend(times_below_threshold)
    elif cfg.station == "Seongsanpo":
        times_below_threshold = residual[(residual < -80) | (residual > 100)].index
        to_remove.extend(times_below_threshold)
    elif cfg.station == "Seogwipo":
        times_below_threshold = residual[(residual < -75)].index
        to_remove.extend(times_below_threshold)
    else:
        raise ValueError("Unknown station!")

    # if "debug" in cfg.exp_name:
    #     to_remove = [item for item in to_remove if item in df.index]

    df.loc[to_remove] = np.nan
    # 한시간 resample
    df = df.resample(cfg.time_interval).mean()
    # window size에 아무 index도 매칭되지 않으면 nan처리됨

    assert is_equivalent_time_interval(
        df.index, pd.Timedelta(cfg.time_interval)
    ), "Invalid time interval!"

    df.rename(columns={"예측조위": "predTide", "조위": "TWH"}, inplace=True)

    df_TWH = df[["TWH"]]
    df_predTide = df[["predTide"]]

    return df_TWH, df_predTide


class Custom_kfold_CV:
    """Define kfold evaluation split points using StratifiedGroupKFold"""

    def __init__(self, cfg: OmegaConf):
        self.cfg = cfg
        self.cv_periods = (
            cfg.cv_periods
        )  # 2022년 1월1일~2022년 12월31일까지(테스트 기간)

        # validation set도 마찬가지로, 1년치 혹은 1 / 5 로 통째로 나누는게
        # 시계열 추세를 헝크리지 않고 확인하기 좋은것같다.
        # 그러면 shuffle = False로 놓기
        # 하루단위로 group나눠서 random split하는건 선행연구에서 못 본듯한 방법임.
        # 그리고 하루 이상 lagging이나 future가 세팅되버리면 사용하기 어려운듯.

        # 하지만, trVal이 매년 업데이트되는 과정에서 validation group이 계속 바껴서
        # 모델의 학습 상태가 좋거나 나빠질 수 있다는 단점이 있음.

        # FIXME hardcoding !!!
        # self.split_method = KFold(
        #     n_splits=self.cfg.val_split_ratio,
        #     shuffle=False,  # FIXME
        #     # random_state=cfg.random_seed,
        # )

        self.split_method = "lastYear"
        # self.split_method = "debug"

    def split_kfold(
        self,
        indices: pd.core.indexes.datetimes.DatetimeIndex,
        X: pd.DataFrame = None,
        y_dummy: pd.DataFrame = None,
    ) -> Generator[list, list, list]:
        for period in self.cv_periods:
            test_mask = np.logical_and(
                period[0] <= indices, indices <= period[1]
            )  # 96408개

            indices_test = np.flatnonzero(test_mask)  # 2022년 기간
            indices_trVal = np.flatnonzero(~test_mask)  # 2013년~2023년(2022년 제외)

            if isinstance(self.split_method, StratifiedGroupKFold):
                X_trainVal = X.iloc[indices_trVal]
                # class없는 regression task에서 그룹설정 하기위한 꼼수
                y_dummy = np.random.randint(0, 4, len(indices))
                groups = indices.year * 366 + indices.dayofyear

                idices_train, idices_valid = list(
                    self.split_method.split(X_trainVal, y_dummy, groups=groups)
                )[0]
            elif isinstance(self.split_method, KFold):
                idices_train, idices_valid = list(
                    self.split_method.split(indices_trVal)
                )[
                    -1
                ]  # 마지막 split만 사용
            elif self.split_method == "lastYear":
                lastYear = sorted(indices[indices_trVal].year.unique())[-1]
                idices_train = np.flatnonzero(
                    indices[indices_trVal].year != lastYear
                )  # 2013~2022년
                idices_valid = np.flatnonzero(
                    indices[indices_trVal].year == lastYear
                )  # 2023년

            elif self.split_method == "debug":
                remaining_years = sorted(indices[indices_trVal].year.unique())
                # remaining_years.remove(2023)
                remaining_indices = indices[indices_trVal][
                    indices[indices_trVal].year.isin(remaining_years)
                ]
                idices_train, idices_valid = list(
                    KFold(
                        n_splits=self.cfg.val_split_ratio,
                        shuffle=False,
                    ).split(remaining_indices)
                )[-1]
            else:
                raise ValueError("Unkown split method !")

            newIdices_train = indices_trVal[idices_train]
            newIdices_valid = indices_trVal[idices_valid]
            assert len(set(newIdices_train) & set(newIdices_valid)) == 0
            assert len(set(newIdices_train) & set(indices_test)) == 0
            assert len(set(newIdices_valid) & set(indices_test)) == 0
            if not self.split_method == "debug":
                assert len(test_mask) == len(set(idices_valid)) + len(
                    set(newIdices_train)
                ) + len(set(indices_test))

        yield newIdices_train, newIdices_valid, indices_test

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
                # class없는 regression task에서 그룹설정 하기위한 꼼수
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

    TODO:FIXME: 태풍정보 팍팍 추가하기
    """
    assert "typhoon" in cfg.meta_types, "typhoon information is necessary!"

    csvs = os.listdir(cfg.typhoon_csv_path)

    # if "debug" in cfg.exp_name:  # TODO FIXME
    #     csvs = [csv for csv in csvs if "2023" not in csv]

    csvs = [item for item in csvs if item.endswith("csv")]

    if cfg.typhoon_by == "RSMC":  # RSMC는 세계기상기구에서 지정한 지역별 전문 기상센터
        rsmc_info = joblib.load(
            "data/typhoon_10year_forecast/typhoon_info.pkl"
        )  # FIXME hardcoding!!!

    records = []
    for csv_name in csvs:  # for each typhoon
        name = csv_name.split("_")[-1][:-4]

        # if cfg.typhoon_by == "RSMC":
        #     idx = [i for i in range(len(rsmc_info)) if rsmc_info[i][1] == name][0]

        #     # year / name / info
        #     info = np.array(rsmc_info[idx][2])
        #     # Time of analysis / Indicator / Grade / Latitude / Longitude / ...
        #     # Central pressure(hPa) / Maximum sustained wind speed(knot)

        #     # 풍속 0 아닌것으로 추출: 하니까 파고 높은 시기도 날라가네 .. 없애지 말고 길~게 봐야겠다
        #     # info = np.array([item for item in info if item[-1] != 0])
        #     df_info = pd.DataFrame(
        #         columns=["datetime", "lat", "lon", "pressure", "ws"],
        #         data=info[:, [0, 3, 4, 5, 6]],
        #     )
        #     df_info.datetime = pd.to_datetime(df_info.datetime, format="%y%m%d%H")
        #     df_info.lat = df_info.lat / 10
        #     df_info.lon = df_info.lon / 10
        #     df_info.ws = df_info.ws * 0.514444  # knot to m/s

        assert cfg.typhoon_by == "KMA", "Unknown typhoon information source!"
        csv = pd.read_csv(f"{cfg.typhoon_csv_path}/{csv_name}", encoding="euc-kr")
        csv_obs = csv[csv["분석예측"] == 0]
        times = convert_infer_hourStr(
            cfg.typhoon_times_to_use
        )  # ['0', '12', '24', '36', '48', '60', '72']
        features = cfg.typhoon_info_to_use + ["lat", "lon"]
        # 리스트 comprehension 방식
        columns = [
            f"typhoon-{feature}{int(time):02d}"
            for feature in features
            for time in times
        ]
        csv_processed = pd.DataFrame(
            index=pd.to_datetime(csv_obs["분석시간"]),
            columns=columns,
        )
        # csv_processed[:] = 0, 데이터의 값이 다 nan값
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

        # TODO:FIXME: 800km 초과면 inf로 처리해서 태풍영향 0로 해보기 => 이 기준은 어떤 래퍼런스인지?
        typhoon_dist[typhoon_dist > cfg.typhoon_dist_criteria] = (
            np.inf
        )  # cfg.typhoon_dist_criteria= 800km
        typhoon_dist = pd.Series(typhoon_dist)
        typhoon_dist.name = "typhoon_dist"
        typhoon_dist.index = csv_processed.index

        # typhoon record search and record start !
        times_future = [int(time) for time in times]
        for toi in csv_obs["분석시간"]:
            toi_tmp = csv["분석시간"] == toi

            idx = csv[toi_tmp].index[0]
            tmp_time_index = pd.to_datetime(csv.loc[idx, "분석시간"])

            # record 0h data
            csv_processed.loc[tmp_time_index, "typhoon-AP00"] = csv.loc[idx, "중심기압"]
            csv_processed.loc[tmp_time_index, "typhoon-WS00"] = csv.loc[idx, "최대풍속"]
            csv_processed.loc[tmp_time_index, "typhoon_lat00"] = csv.loc[idx, "위도"]
            csv_processed.loc[tmp_time_index, "typhoon_lon00"] = csv.loc[idx, "경도"]

            # record delta hour data
            times_future = [int(time) for time in times if time != "0"]
            for delta in times_future:  # 원하는 시간대 추가
                if len(np.flatnonzero(csv[toi_tmp]["예측간격"] == delta)) != 0:
                    idx_delta = (
                        idx + np.flatnonzero(csv[toi_tmp]["예측간격"] == delta)[0]
                    )

                    if (
                        csv.loc[idx_delta, "분석예측"] == 1
                        and csv.loc[idx_delta, "예측간격"] == delta
                    ):
                        csv_processed.loc[tmp_time_index, f"typhoon-AP{delta}"] = (
                            csv.loc[idx_delta, "중심기압"]
                        )
                        csv_processed.loc[tmp_time_index, f"typhoon-WS{delta}"] = (
                            csv.loc[idx_delta, "최대풍속"]
                        )
                        csv_processed.loc[tmp_time_index, f"typhoon_lat{delta}"] = (
                            csv.loc[idx_delta, "위도"]
                        )
                        csv_processed.loc[tmp_time_index, f"typhoon_lon{delta}"] = (
                            csv.loc[idx_delta, "경도"]
                        )

        csv_processed = csv_processed.astype(float)

        # WS와 AP는 크고 작음에 따른 물리적 의미가 반대이므로 다르게 처리
        APs = csv_processed.filter(like="AP").columns  # AP관련된 컬럼
        WSs = csv_processed.filter(like="WS").columns
        lats = csv_processed.filter(like="lat").columns
        lons = csv_processed.filter(like="lon").columns

        # Apply linear interpolation for each row #결측값을 선형보간법으로 채움
        for row in csv_processed.index:
            if sum(~csv_processed.loc[row, APs].isna()) > 1:
                csv_processed.loc[row, APs] = csv_processed.loc[row, APs].interpolate(
                    method="linear",
                    limit=1,  # limit 1은 연속된 nan값을 하나까지만 보간하겠다. 하나만 nan값이면 추정하지않고 부분적 보간만 허용
                )  # limit을 안쓸경우 모든 값이 보간됨.
            if sum(~csv_processed.loc[row, WSs].isna()) > 1:
                csv_processed.loc[row, WSs] = csv_processed.loc[row, WSs].interpolate(
                    method="linear", limit=1
                )
            if sum(~csv_processed.loc[row, lats].isna()) > 1:
                csv_processed.loc[row, lats] = csv_processed.loc[row, lats].interpolate(
                    method="linear", limit=1
                )
            if sum(~csv_processed.loc[row, lons].isna()) > 1:
                csv_processed.loc[row, lons] = csv_processed.loc[row, lons].interpolate(
                    method="linear", limit=1
                )

        for idx in csv_processed.index:
            # 1050 기준으로 얼마나 떨어지는지 보기
            ap_delta = (
                1050 - csv_processed.loc[idx, APs]
            )  # TODO:FIXME: 1050은 뭐지? 기준기압? 최대? 모르겠다.. #태풍의 강도 정량화, 다른 변수와 조합하여 활용?
            ap_delta[ap_delta == 1050] = 0
            assert sum(ap_delta < 0) == 0, "ap over 1050 is exist !!!!"
            # TODO:FIXME: 태풍 거리에 따른 가중치? 가까울수록 커짐, 래퍼런스..
            multiplier = 1 + np.exp(
                -typhoon_dist[idx]
                / (
                    cfg.typhoon_dist_criteria * 4
                )  # TODO:FIXME: 4를 곱한이유, 가중치가 급격하기 줄지 않기를 위함?
            )
            csv_processed.loc[idx, APs] = ap_delta * multiplier

            # ws는 그대로 적용
            csv_processed.loc[idx, WSs] = csv_processed.loc[idx, WSs] * multiplier

            # 좌반구 우반구 고려해서 영향력 2배 곱하기
            for col in csv_processed[lons].columns:
                # 현재던 미래던 우반구여야 2배해야지, 미래엔 아니라고 했는데 2배하면 엉터리. #TODO:FIXME: 2배
                if (
                    csv_processed.loc[idx, col]
                    <= LAT_LON_DICT_tideObservatory[code_name][1]
                ):
                    delta = col[-2:]
                    col_ws = f"typhoon-WS{delta}"
                    col_ap = f"typhoon-AP{delta}"
                    csv_processed.loc[idx, col_ws] *= 2
                    csv_processed.loc[idx, col_ap] *= 2

        # linear interpolation for one typhoon
        df_one_typhoon_interpolated[csv_processed.columns] = csv_processed
        df_one_typhoon_interpolated.drop(
            columns=df_one_typhoon_interpolated.filter(like="lat").columns, inplace=True
        )
        df_one_typhoon_interpolated.drop(
            columns=df_one_typhoon_interpolated.filter(like="lon").columns, inplace=True
        )
        df_one_typhoon_interpolated.interpolate("linear", axis=0, limit=6, inplace=True)

        # 아래 assertion은 0, 12, 24시간예측만 가져올때 유효했지만,
        # 72시간까지 보는 경우에는 결측이 있을 수 있음
        # assert sum(df_one_typhoon_interpolated.isna().any(axis=1)) == 0
        assert is_equivalent_time_interval(
            df_one_typhoon_interpolated.index, pd.Timedelta(cfg.time_interval)
        )
        df_one_typhoon_interpolated.fillna(0, inplace=True)

        intersect = x.index.intersection(df_one_typhoon_interpolated.index)
        assert len(intersect) > 0, "X and typhoon information has no intersection !"

        x["residual"] = x["TWH"] - x["predTide"]
        x_tmp = x.loc[intersect].filter(like="residual")

        toi_highRes_all = []
        for x_tmp_col in x_tmp:  # x_tmp: 태풍 residual
            criteria_time = x_tmp.index[
                x_tmp[x_tmp_col].argmax()
            ]  # residual이 가장 클떄? 왜

            toi_highWH = pd.date_range(
                criteria_time - pd.Timedelta("12H"),
                criteria_time + pd.Timedelta("12H"),
                freq=cfg.time_interval,
            )
            toi_highRes_all.extend(toi_highWH)

        toi_highRes_all = sorted(list(set(toi_highRes_all)))

        itsct = df_one_typhoon_interpolated.index.intersection(toi_highRes_all)
        df_one_typhoon_interpolated = df_one_typhoon_interpolated.loc[itsct]
        records.append(df_one_typhoon_interpolated)

    output = pd.concat(records, axis=0).sort_index()
    # index중복이면 한 기간에 여러 태풍이 관여한 것이므로, 더한다!!
    # ex: 20년 9월 2일이 2개가 곂쳐서 더함!!
    output = output.groupby(output.index).sum()
    return output


def get_Xlag_Xfuture(cfg: OmegaConf, df: pd.DataFrame) -> tuple:
    """index, column변경하기, lagging 변수 추가 등"""
    idx_original = df.index.copy()
    # cfg.input_features=['ap', 'ws', 'wh', 'rain', 'river', 'residual']
    col_select = get_index_of_matching_substring(
        cfg.input_features, df.columns
    )  # TODO:FIXME: cfg에 작성한 입력 파라미터들 선택(인덱스로)하여 내생변수,외생변수 구별? 과거 참고할자료인지 아닌지 구분?

    # lagging 들어가는게 있고, lagging 안하는게 있고, 아예 빼는게 있고  #TODO:FIXME: 이유
    df_lag = df.drop(
        columns=df.columns.drop(df.columns[col_select])
    )  # col_select 변수, df[df.columns[col_select]] 이게 더 직관적
    df_nolag = df.drop(columns=df.columns[col_select])  # col_select 제외 변수

    x_lag = pd.concat(
        [
            df_lag.shift(periods=lag, freq=cfg.time_interval).add_suffix(
                f"_lag{lag:02d}"  # 새로운 컬럼명에 _lag명 추가
            )
            for lag in range(cfg.seq_len - 1, -1, -1)
        ],  # 양수 shift는 현재 자료를 미래로 보냄 (미래 입장에서 과거 자료를 가지게 되므로 lagging임)
        axis=1,
    ).loc[
        idx_original
    ]  # 시간은 그대로,

    # 미래 자료는 양수에, 낮은 index부터 높은 index가 시간순서에 맞음
    x_future = pd.concat(
        [
            df_lag.shift(periods=-int(pred), freq=cfg.time_interval).add_suffix(
                f"_future{int(pred):02d}"
            )
            for pred in cfg.infer_hour_decoded
        ],
        axis=1,
    )  # TODO:FIXME: => x_future는 2021/12/31 23:00 데이터가 없음. 그 이유는 cfg.infer_hour_decoded에서 현재 입력값을 주지 않았기 때문에 왜냐면 현재값은 기본 입력값으로 들어오기때문에

    if (
        "0" not in cfg.infer_hour_decoded
    ):  # 현재는 이미 입력으로 들어오기때문에 0은 제외
        x_future.loc[idx_original[-1]] = (
            np.nan
        )  # 2021/12/31 23:00 데이터가 없으므로 추가
    # 현재 정보가 없으면, 마지막 인덱스 자료는 따로 처리해야함.
    # 마지막 인덱스 외에도, lagging시간보다 더 길게 결측이 연속되면 새로만들어진 y_dummy에 자료가 없게된다. 이럴경우는 미리 이런 인덱스 찾아서 예외처리 해도되고,
    # 그냥 나중에 결과적으로 나오는 인덱스를 예외처리해도 됨.
    # 일단 후자로 처리함.
    not_exis_idx = df.index.difference(x_future.index)
    x_future_final = x_future.loc[
        idx_original.difference(not_exis_idx)
    ]  # 가공하기 전 df의 index를 x_future에 적용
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
        axis=1,
    )

    # x_nolag.columns = get_multiColName_from_sinlgeCol(x_nolag.columns)

    # ML이랑 입력자료 종류 차이를 만들고싶지 않으면 TWH, 예측조위 lagging은 없애야함 !
    x_nolag.drop(columns=list(x_nolag.filter(regex="TWH").columns), inplace=True)
    x_nolag.drop(columns=list(x_nolag.filter(regex="predTide").columns), inplace=True)

    # merge x_lag, x_nolag
    x_lag = pd.concat([x_lag, x_nolag], axis=1)

    # 추후 inverse_scale등 작업 쉽게하려고 column 순서 바로잡기, 각 특징의 과거 데이터 48-> 1시간 순서로 나열
    new_cols = []
    for i in range(len(df.columns)):  # 26
        cols = x_lag.filter(like=df.columns[i]).columns
        cols = sorted(cols, reverse=True)
        new_cols.extend(cols)
    x_lag_columnReordered = x_lag[new_cols]
    assert x_lag.shape == x_lag_columnReordered.shape, "column order has some bug !!!"

    return (
        x_lag_columnReordered,
        x_future_final,
    )


def get_TWHfuture(cfg: OmegaConf, df_TWH_tidePred: pd.DataFrame) -> tuple:
    """TWH: Total Water Height(총해수위를 의미함)
    TWH를 future로 뽑는 코드임. future를 뽑는 코드를 만들어서 get_Xlag_Xfuture
    랑 공유하면 좋을거같음.

    TideRes: TWH - predTide
    """
    infer_hours = [0] + [
        int(item) for item in cfg.infer_hour_decoded
    ]  # 1 +전체 시간(0~72)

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
        axis=1,
    ).loc[idx_original]

    # y_res = pd.concat(
    #     [
    #         residual.shift(periods=-pred, freq=cfg.time_interval).add_suffix(
    #             f"_future{pred:02d}"
    #         )  # 미래의 정보를 현재로
    #         for pred in infer_hours
    #     ],
    #     axis=1,
    # ).loc[idx_original]

    if not is_df_column_sorted_in_timeOrder(cfg, y_TWH, is_future=True):
        y_TWH = y_TWH.iloc[:, ::-1]
    # if not is_df_column_sorted_in_timeOrder(cfg, y_res, is_future=True):
    #     y_res = y_res.iloc[:, ::-1]

    return y_TWH


def _get_ap_argmax_argmin(df: pd.DataFrame, ap_criteria: float = 1.5):
    if df.isna().all():
        return None, None  # 전부 다 NaN이면 ValueError 발생하여 예외처리

    ap_argmax = np.nanargmax(df.values)

    if ap_argmax == -1:  # ?
        return None, None

    ap_tmp = df.iloc[ap_argmax : ap_argmax + 4]  # 3시간 이내로 제한
    ap_min_idx = ap_tmp.index[np.nanargmin(ap_tmp.values)]
    ap_argmin = df.index.get_loc(ap_min_idx)

    # 1시간 ~ 3시간 간격에 기준 hPa만큼 떨어지면 통과
    ap_diff = df.iloc[ap_argmax] - df.iloc[ap_argmin]
    if ap_diff < ap_criteria:  # 1.5 hPa
        return None, None

    return ap_argmax, ap_argmin


def _find_meteo_or_None(
    cfg: OmegaConf,
    df_tmp: pd.DataFrame,
    dates_typhoon: list,
    ap_criteria: float = 1.5,
    wh_criteria: float = 10,
    wind_criteria: float = None,
    residual_criteria: float = 10,
):
    """
    1일씩 잘라서 그 안에 meteo tsunami가 있는지 확인하는 함수
    그래서 meteo tsunami 패턴 시작하는 기간 자체가 아니라, 그 패턴을 가지고 있는
    기간의 시작 시간을 반환함
    왜냐면, meteo tsunami패턴을 조잡하게 구현해놔서 확실치 않거든 ...ㅠ
    """
    # 1. 기압 고려
    # 그래프의 아래볼록, 위로볼록 및 최댓값/최솟값이 극대/극소의 왼/오른쪽이냐에 따라
    # argmin 단순하게 쓰면 안되는 경우가 생김
    ap_argmax, ap_argmin = _get_ap_argmax_argmin(df_tmp[f"ap"], ap_criteria=ap_criteria)

    if ap_argmax is None:
        return None

    # 2. 태풍인 아닌 날
    if (
        df_tmp.index[ap_argmax] in dates_typhoon
        or df_tmp.index[ap_argmin] in dates_typhoon
    ):
        return None

    df_tmp_target = df_tmp.loc[df_tmp.index[ap_argmax] : df_tmp.index[ap_argmin]]

    # 3. 파고 조건: 있는 조위관측소도 있고 없는곳도 있어서
    # 자료수집이 잘못된건지 아닌지 내년에 파악하고, 올해(24년)는 무시
    # 기압 떨어지고 파고가 올라가는건 1시간 에서 3시간의 delay가 있을 수 있다고 논문에 나옴
    # merged로 처리한 이유는 24window 밖에서 파고가 높아져도 3시간 이내기만하면 기압점프로 인정하겠다는 의미
    # if "wh" in df_tmp.columns:
    #     wh_tmp = df_tmp["wh"].loc[
    #         df_tmp.index[ap_argmax] : df_tmp.index[ap_argmin] + pd.Timedelta("3h")
    #     ]
    #     if wh_tmp.isna().all():
    #         return None
    #     wh_argmin = np.nanargmin(wh_tmp.values)
    #     wh_tmp2 = wh_tmp.iloc[wh_argmin:]
    #     # wh최대가 wh최소보다 나중에 나오는 경우 찾으려고 함
    #     wh_diff = np.nanmax(wh_tmp2.values) - wh_tmp.iloc[wh_argmin]

    #     if (
    #         wh_diff < wh_criteria
    #     ):  # 10 cm 시간당 10cm차이고, 최소를 보는거라 시간을 곱하지 않아도 됨.
    #         return None

    if wind_criteria is not None:
        ws_tmp = df_tmp["ws"].loc[df_tmp.index[ap_argmax] : df_tmp.index[ap_argmin]]
        if ws_tmp.isna().all():
            return None

        ws_max = np.nanmax(ws_tmp.values)
        if ws_max < wind_criteria:
            return None

    # residual의 argmax 이전 기간의 argmin과의 차이가 10cm 이상이면 통과
    residual = df_tmp_target.residual
    if residual.isna().all():
        return None
    residual_argmax = np.nanargmax(residual.values)
    if residual_argmax == 0:  # 내리막길 residual은 무시
        return None
    residual_tmp = residual.iloc[:residual_argmax]
    if residual_tmp.isna().all():
        return None
    residual_argmin = np.nanargmin(residual_tmp.values)
    residual_diff = residual.iloc[residual_argmax] - residual.iloc[residual_argmin]

    # t_delta = residual_argmax - residual_argmin
    # t_delta를 곱해서 기준을 엄격히 가져갈까 ... ?
    if residual_diff < residual_criteria:  # 10cm/h
        return None

    # 풍향이 60 ~ 120도 사이인 경우도 우리나라 서남해의 meteo tsunami 발생 사례에서 보인다고 하는듯?

    # Plot the meteo with other observations
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(3, 1, figsize=(10, 5), sharex=True)
    fig.suptitle(f"Meteo Tsunami at {cfg.station} {df_tmp.index[0]}", fontsize=16)
    axs[0].plot(
        df_tmp_target.index,
        df_tmp_target[f"ap"],
        label="Air Pressure (hPa)",
        color="tab:blue",
    )
    axs[0].set_ylabel("AP(hPa)")

    # axs[1].plot(
    #     df_tmp_target.index,
    #     df_tmp_target[f"wh"],
    #     label="Wave Height (cm)",
    #     color="tab:orange",
    # )
    # axs[1].set_ylabel("Wave Height (cm)")

    axs[1].plot(
        df_tmp_target.index,
        df_tmp_target[f"ws"],
        label="Wind Speed (m/s)",
        color="tab:green",
    )
    axs[1].set_ylabel("WS(m/s)")

    axs[2].plot(residual.index, residual, label="Residual (cm)", color="tab:red")
    axs[2].set_ylabel("Residual(cm)")

    axs[-1].set_xlabel("Time")
    for ax in axs:
        ax.grid(True)
        ax.legend(loc="upper right")

    # 폴더 생성
    newMeteo_save_dir = "/home/kjh/share/HTY/results/newMeteo"
    os.makedirs(newMeteo_save_dir, exist_ok=True)

    plt.savefig(f"./results/newMeteo/meteo_event_{cfg.station}_{df_tmp.index[0]}.png")
    plt.close()
    # timestamp_str = df_tmp.index[0].strftime("%Y-%m-%d_%H-%M-%S")
    # newMeteo_save_fig = os.path.join(
    #     newMeteo_save_dir, f"meteo_event_{cfg.station}_{timestamp_str}.png"
    # )

    # 디버깅 모드에만 사용
    # if not os.path.exists(newMeteo_save_fig):
    #     # plt.savefig(newMeteo_save_fig)
    #     print(f"Figure saved as {newMeteo_save_fig}")
    # else:
    #     print(f"File {newMeteo_save_fig} already exists. Skipping save.")

    # plt.savefig(newMeteo_save_fig)
    # plt.close()

    # residual이 높아지는 순간까지 포함시키자
    assert df_tmp.index[0] < residual.index[residual_argmax]

    timstamps = pd.date_range(
        df_tmp.index[0], residual.index[residual_argmax], freq="1H"
    )  # FIXME hard coding!!
    return list(timstamps)


# TODO: FIXME: Wavelet transform을 이용할거기에 상관 x
def get_meteo_using_code(cfg: OmegaConf, df_preprocessed: pd.DataFrame):
    """
    241111일 작업: 조위관측조 해당지점의 ws, ap, wh, residual만으로 판단하기로 함 => residual 1과 residual 차이
    KMAbuoy랑 거리가 멀다보니깐 물리적으로 정확한 매칭이 안됨
    TODO 물리적으로 기압이 낮아지고 나서 residual이 높아져야하는데
    이런 복잡한 선행관계는 아직 구현하지 않음!!! => 추후 구현을 해야하는건가?
    """
    # FIXME: 10분에 기준만큼 떨어지는걸로 해야할듯?
    ap_criteria = 1.5  # hPa
    wh_criteria = 10  # cm
    wind_criteria = 10  # m/s
    # 이론적으로는 20 m/s 어야하는데, 내가가진 자료로 20넘는게 손에꼽을정도임
    residual_criteria = 5  # cm  # ws기준을 낮추는 대신, residual 조건 추가

    csvs = os.listdir(f"{cfg.data_path}/{cfg.data_collection_until}")
    csvs = [csv for csv in csvs if "조위관측소" in csv]
    csvs = [csv for csv in csvs if khoa_tideObs_en2kr[cfg.station] in csv]
    assert len(csvs) == 1, "Tide observatory should be one!"

    df_tideStation = pd.read_csv(
        f"{cfg.data_path}/{cfg.data_collection_until}/{csvs[0]}", encoding="euc-kr"
    )
    RENAMER = {
        "시간": "timestamp",
        "유의파고": "wh",
        # "조위": "TWH",
        # "예측조위": "predTide",
        "기압": "ap",
        "풍향": "wd",
        "풍속": "ws",
    }
    for k, v in RENAMER.items():
        if k == "유의파고" and k not in df_tideStation.columns:
            df_tideStation["wh"] = np.nan
            continue

        if k == "풍향" and k not in df_tideStation.columns:
            df_tideStation["wd"] = np.nan
            continue

        assert (
            len([col for col in df_tideStation.columns if k in col]) == 1
        ), f"Column containing {k} should be unique!"

        for col in df_tideStation.columns:
            if k in col:
                df_tideStation.rename(columns={col: v}, inplace=True)

    # df_tideStation = df_tideStation.rename(columns=RENAMER)
    df_tideStation.timestamp = pd.to_datetime(df_tideStation.timestamp)
    df_tideStation.set_index("timestamp", inplace=True)

    # wh, ap, ws자료는 1시간간격 샘플링
    df_tideStation = df_tideStation.resample("1H").mean()
    # df_tideStation = df_tideStation.asfreq(cfg.time_interval)
    df_wsapwh = df_tideStation[["ws", "ap", "wh"]]

    # residual 전처리 귀찮으니깐 이미 되어있는거 받기
    df_twh_astro = df_preprocessed[["TWH", "predTide"]]

    assert len(df_wsapwh) == len(
        df_twh_astro
    ), "Length of tideStation and astro should be same!"

    df_merged = df_wsapwh.copy(deep=True)
    df_merged["TWH"] = df_twh_astro["TWH"]
    df_merged["predTide"] = df_twh_astro["predTide"]
    df_merged["residual"] = df_merged["TWH"] - df_merged["predTide"]
    df_merged["wh"] = df_merged["wh"] * 100  # m to cm

    meteos = []
    for i in range(len(df_merged) - 24):
        df_tmp = df_merged.iloc[i : i + 24]

        dates_typhoon = get_target_times_dict(cfg)["TYPHOON"]

        timestamps_or_None = _find_meteo_or_None(  # 기상해일 발생 여부 판단?
            cfg,
            df_tmp,
            dates_typhoon,
            ap_criteria=ap_criteria,
            wh_criteria=wh_criteria,
            wind_criteria=wind_criteria,
            residual_criteria=residual_criteria,
        )

        if timestamps_or_None is not None:
            meteos.extend(timestamps_or_None)

    meteos = list(set(meteos))
    meteos.sort()

    df_meteos = pd.DataFrame(data=meteos, columns=["timestamp"])
    df_meteos.to_csv(
        f"/home/kjh/share/HTY/data/processed/meteo_{cfg.station}.csv", index=False
    )
