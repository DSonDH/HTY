from typing import Union
import os

import joblib
import numpy as np
import pandas as pd

from omegaconf import OmegaConf
from sklearn.model_selection import StratifiedGroupKFold
from Step1_preprocessing_sdh import ports_code2en_dict


class Custom_kfold_CV:
    """Define 3fold evaluation split points using StratifiedGroupKFold

    Args:
        ? (dtype, Optional): Number of splits.
            Default: ?
    Method:
        split
    """
    def __init__(self, cfg: OmegaConf):
        self.cv_periods = cfg.cv_periods
        self.SGKFold = StratifiedGroupKFold(n_splits=cfg.val_split_ratio)
        # for validation set extraction
        # StratifiedGroupKFold attempts to create folds which preserve
        # the percentage of samples for each class as much as possible
        # given the constraint of non-overlapping groups between splits.

    def split(self, X: Union[np.ndarray, dict], y: pd.DataFrame) -> tuple:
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

            test_idx = np.flatnonzero(test_mask)
            trVal_idx = np.flatnonzero(~test_mask)

            groups = y_train.index.year * 366 + y_train.index.dayofyear
            train_idx, valid_idx = list(
                self.SGKFold.split(X_train, y_train, groups=groups)
            )[0]

            train_idx = trVal_idx[train_idx]
            valid_idx = trVal_idx[valid_idx]

            assert len(set(train_idx) & set(valid_idx)) == 0
            assert len(set(train_idx) & set(test_idx)) == 0
            assert len(set(valid_idx) & set(test_idx)) == 0
            assert len(test_mask) == len(set(valid_idx)) + len(set(train_idx)) + len(
                set(test_idx)
            )

            yield train_idx, valid_idx, test_idx


def load_obs_data(cfg: OmegaConf) -> tuple:
    """load preprocessed observation data, remove nan instances and return cv object
    Args:
    """
    source = cfg.processed_obs

    X = joblib.load(source)["x"]
    X = X.set_axis([f"{c1}_{c2}" for c1, c2 in X.columns], axis=1)
    y = joblib.load(source)["y"].reset_index()
    y = y.set_index("datetime")
    X.index = y.index

    X = X.join(
        y[
            [
                "time_day_sin",
                "time_day_cos",
                "time_year_sin",
                "time_year_cos",
            ]
        ]
    )

    if cfg.model_name in cfg.model_using_3d_obs and not cfg.is_lag_used:
        assert 0, (
            "model and input processing description does not match !!! \n "
            "Example : time series 3D data 뽑아야 하는데 lagging 날리는 옵션 넣는 경우"
        )

    X = X[X.columns.drop(list(X.filter(regex="station_code")))]

    if not cfg.is_lag_used:
        X = X.filter(like="lag00")

    if not cfg.is_trend_used:
        X = X[X.columns.drop(list(X.filter(regex="trend")))]

    elif cfg.is_trend_feature_only:
        X = X.filter(like="trend")

    if not cfg.is_empirical_feature_used:
        X = X[X.columns.drop(list(X.filter(regex="visRUN")))]
        X = X[X.columns.drop(list(X.filter(regex="visFSL")))]

    if (cfg.is_new_feature_used) and (cfg.new_obsfeature is not None):
        new_feat_method = ["mean", "var", "diff1", "diff2"]
        new_feat_target = ["sst", "temp", "ASTD", "rh", "vis"]
        for method in new_feat_method:
            for target in new_feat_target:
                item = f"{target}{method.upper()}"
                if item == cfg.new_obsfeature:
                    continue
                X = X[X.columns.drop(list(X.filter(regex=item)))]
                
    if not cfg.is_deltaFeatureUesed:
        X = X[X.columns.drop(list(X.filter(regex="delta")))]

    y = y[f"y_{cfg.pred_hour}"]

    drop_mask = X.isna().any(axis=1) | y.isna()
    X_nonan = X.iloc[np.flatnonzero(~drop_mask)]
    y_nonan = y[~drop_mask]

    assert not X_nonan.isna().sum().sum()

    print(
        f"port {cfg.station_code} pred_{cfg.pred_hour} "
        f"fog count all year: {sum(y_nonan)} (only current time)"
    )
    cv = Custom_kfold_CV(cfg)

    return X_nonan, y_nonan, cv


def load_img_data(cfg: OmegaConf) -> tuple:
    """laod image data list
    TODO 3fold cv를 적용할 수 있을까 ... ?
    multimodal에서는 obs, img 교집합 timepoint를 선택하는 방법을 사용 중.
    """
    station_code = cfg.station_code
    port_name = ports_code2en_dict[station_code]
    # if cfg.catalogue.processed_img != None:
    #     # laod processed image data
    #     assert 0, "write your elegant code here !"
    #     return 0, 0, 0

    img_path = cfg.data_img_path

    # TODO: CCTV 이미지 경로는 나중에 잘 합쳐놔야함 !
    # FIXME: 일단 4년치 합쳐지기 전에는 하드코딩 해놓겠음

    full_names = []
    full_labels = []
    for label in [0, 1, 2]:
        path_2021 = f"{img_path}/cctv_test/seafog_{port_name}/{label}"
        path_2022 = f"{img_path}/cctv_train/seafog_{port_name}/{label}"
        img_names_2021 = os.listdir(path_2021)
        img_names_2022 = os.listdir(path_2022)

        # 이미지 이름에 full_path 더함
        img_names_2021 = list(map(lambda x: f"{path_2021}/{x}", img_names_2021))
        img_names_2022 = list(map(lambda x: f"{path_2022}/{x}", img_names_2022))
        full_names.extend(img_names_2021)
        full_names.extend(img_names_2022)
        full_labels.extend([label] * len(img_names_2021))
        full_labels.extend([label] * len(img_names_2022))

    cctv_times = pd.to_datetime(
        [item.split("_")[-1][:-4] for item in full_names], format="%Y%m%d%H%M%S"
    )
    X_img = pd.DataFrame(
        data={"cctv_path": full_names},
        index=cctv_times,
    )
    y_img = pd.DataFrame(
        data={"cctv_gt": full_labels},
        index=cctv_times,
    )

    # test = y_img.index + pd.Timedelta(hours=cfg.pred_hour)
    # 현재 cctv를 보고 미래 cctv가 있어서 라벨링 된 라벨값을 예측
    # 각 timepoint별로, 미래 예측시간이 있으면 그 timepoint select.
    select_idx = []
    new_labels = []
    for i in range(len(y_img)): 
        future = y_img.index[i] + pd.Timedelta(hours=cfg.pred_hour)
        if future in y_img.index:
            select_idx.append(i)
            idx = y_img.index.get_loc(future)
            new_labels.append(y_img.iloc[idx]["cctv_gt"])

    # 현재 CCTV와 미래 CCTV 모두 있는 timepoint만 선택함
    # 미래껀 label을 위해 존재해야함.
    # TODO label 없어도 학습되도록 하려면 코드 수정 필요
    X_img2 = X_img.iloc[select_idx]
    y_img2 = y_img.iloc[select_idx].copy()
    y_img2["cctv_gt"] = new_labels
    
    cv = Custom_kfold_CV(cfg)

    return X_img2, y_img2, cv
