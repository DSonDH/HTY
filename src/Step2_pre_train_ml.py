from typing import Union
import os
import joblib
import numpy as np
import pandas as pd

from omegaconf import OmegaConf
from sklearn.model_selection import StratifiedGroupKFold
from Step1_preprocessing_columnWise import (
    preprocess_pipeline_HTY_columnWise,
)
from Step1_preprocessing_utils import replace_Xy_with_numerical_model
from utils import (
    get_singleColName_from_multiCol,
    is_df_column_sorted_in_timeOrder,
)
from utils_analysis import check_obs_by_drawying, check_y_by_drawing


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

            if (
                self.cfg.is_step4
                and not self.cfg.is_step4_predictStep
                and not self.cfg.analyze_trainSet
            ):
                train_idx = np.array([0, 1])
                valid_idx = np.array([0, 1])
            else:
                # FIXME 그룹설정은 하고싶고, 클래스 비율은 따질 게 없으니까 .. dummy y만들어서 줌.
                y_dummy = np.random.randint(0, 4, len(y_train))
                groups = y_train.index.year * 366 + y_train.index.dayofyear

                train_idx, valid_idx = list(
                    self.SGKFold.split(X_train, y_dummy, groups=groups)
                )[0]

                train_idx = trVal_idx[train_idx]
                valid_idx = trVal_idx[valid_idx]

                assert len(set(train_idx) & set(valid_idx)) == 0
                assert len(set(train_idx) & set(test_idx)) == 0
                assert len(set(valid_idx) & set(test_idx)) == 0
                assert len(test_mask) == len(set(valid_idx)) + len(
                    set(train_idx)
                ) + len(set(test_idx))

            yield train_idx, valid_idx, test_idx


def load_obs_data(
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
        preprocess_pipeline_HTY_columnWise(cfg)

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

    if "obsNMresidual" in cfg.exp_name and cfg.pred_feature in ["ap", "ws", "wh"]:
        # load Numerical Model data and make it as residual
        # 각 residual을 예측하는데 그 자료만 수치모델이면 또 말이 안되는게
        # 대체할거면 싹 대체해야지 ... 안그러면 어차피 관측자료 모두 필요해서 결측생기면 모델 못돌리게 됨
        # ap, ws, wh모두 수치모델로 대체하되, 예측하려는 특징의 입력특징도 residual인걸로 하자.
        X_nm, y_nm, nm_data_lag, nm_data_future = replace_Xy_with_numerical_model(
            cfg, X.copy(), y.copy()
        )

        for key in meta.keys():
            meta[key] = meta[key].loc[X_nm.index]
        meta["nm_data_lag"] = nm_data_lag
        meta["nm_data_future"] = nm_data_future

        X = X_nm.copy()
        y = y_nm.copy()

    # remove nan for X and y
    if "obsNMresidual" in cfg.exp_name and cfg.pred_feature in ["ap", "ws", "wh"]:
        bool1 = X.isna().any(axis=1) if X.ndim > 1 else X.isna()
        bool2 = y.isna().any(axis=1) if y.ndim > 1 else y.isna()
        bool3 = meta["nm_data_lag"].isna().any(axis=1) if y.ndim > 1 else y.isna()
        bool4 = meta["nm_data_future"].isna().any(axis=1) if y.ndim > 1 else y.isna()
        drop_mask = bool1 | bool2 | bool3 | bool4
    else:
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

    # 태풍, 기상해일 시기 잔차 시계열 그림 -> 최대, 최소 파악하기위함
    if cfg.check_y_by_drawing:
        check_y_by_drawing(cfg, y, y_nonan)

    if cfg.check_obs_by_drawing:
        check_obs_by_drawying(cfg, X)

    if y_nonan.ndim == 1:
        y_nonan = pd.DataFrame(y_nonan)

    assert not X_nonan.isna().sum().sum()

    cv = Custom_kfold_CV(cfg)

    return X_nonan, y_nonan, cv, meta


def load_and_filter_y(cfg: OmegaConf):
    if "reproduce" in cfg.exp_name:
        _y = joblib.load(cfg.processed_obs_Xy_path)["y_residual"]
    else:
        _y = joblib.load(cfg.processed_obs_Xy_path)["y"]
        _y = _y[_y.columns.drop(list(_y.filter(regex="00")))]

    site_idx = cfg.sites.index(cfg.site) + 1

    # feature prediction 단계에서는 어려 KMAbuoy 중에 한 지점 골라야 함.
    # residual은 station안에 sites마다 동일하므로 다르게 처리
    if "predict" in cfg.exp_name:
        if cfg.pred_feature != "residual":
            if cfg.pred_feature == "riverHeight":
                y = _y.filter(like=f"{cfg.pred_feature}{site_idx}")
            else:
                y = _y.filter(like=cfg.pred_feature).filter(
                    like=f"{cfg.y_keyword}{site_idx}"
                )
        else:
            y = _y.filter(like=cfg.pred_feature)

    else:
        # 조위는 site별로 동일하므로
        y = _y

    return y
