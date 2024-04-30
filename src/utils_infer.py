import os
import joblib
import pandas as pd
import numpy as np

from omegaconf import OmegaConf
from sklearn import linear_model
from utils import apply_Scaler_timeSeries, apply_inverse_transform_each_feature
from utils_preprocess import (
    Custom_kfold_CV,
    preprocess_pipeline_HTY_columnWise_and_save,
)
from utils_metrics import (
    merge_all_cv_score,
    record_one_cv_score,
    calculate_metrics_regression,
)


def pipeline_test_kfoldCV(
    cfg: OmegaConf,
    X_obs: pd.DataFrame,
    y_obs: pd.DataFrame,
    meta: dict,
    cv: Custom_kfold_CV,
    df_debug: pd.DataFrame,
    model: object = None,
) -> tuple:
    """ """
    assert (
        X_obs is not None and y_obs is not None and cv is not None and model is not None
    ), "data X & y, cv object and a trained model should not be None!"

    assert X_obs.dtypes.value_counts().size > 0, "No any feature is remained !"
    try:
        assert ~np.isnan(X_obs).any(), "nan wasn't removed in X_obs!"
        assert ~np.isnan(y_obs).any(), "nan wasn't removed in y_obs!"
    except:
        assert pd.isnull(X_obs).any().sum() == 0, "nan wasn't removed in X_obs!"
        assert pd.isnull(y_obs).any().sum() == 0, "nan wasn't removed in y_obs!"

    # filter X_obs
    column_select = []
    for col in X_obs.columns:
        for item in cfg.input_features:
            if item in col:
                column_select.append(col)
                break
    X_obs = X_obs[column_select]

    # kfold cv evaluation start
    scores_cv_list = []
    obs_infer_allCV = pd.DataFrame()
    cv_idx = 0
    for train_idx, valid_idx, test_idx in cv.split_using_Xy(X_obs, y_obs):
        cv_idx += 1

        if cfg.is_regressor or ("xgb" in cfg.model_name):
            X_tr = X_obs.iloc[train_idx].values
            y_tr = y_obs.iloc[train_idx].values
            X_val = X_obs.iloc[valid_idx].values
            y_val = y_obs.iloc[valid_idx].values
            X_te = X_obs.iloc[test_idx].values
            y_te = y_obs.iloc[test_idx].values
        else:
            X_tr = X_obs.iloc[train_idx]
            y_tr = y_obs.iloc[train_idx]
            X_val = X_obs.iloc[valid_idx]
            y_val = y_obs.iloc[valid_idx]
            X_te = X_obs.iloc[test_idx]
            y_te = y_obs.iloc[test_idx]

        # extra original test label with timestamp, label name informations
        y_te_dummy = y_obs.iloc[test_idx]

        # distribution conversion
        # transform도 cv evaluation loop 안에서 진행해야 독립적으로 생성됨.
        assert X_te.ndim == 2, "only 2d obs data is considered for ml"

        transformer_stack = []  # scaler, distribution transformer
        if cfg.scaler_type is not None:
            scaler_path = f"{cfg.log_path}/scaler_X_cv{cv_idx}.h5"
            is_scaler_exist = os.path.exists(scaler_path)
            assert is_scaler_exist, "scaler should be exist for test!"

            fn_scale = joblib.load(scaler_path)

            columns_X = list(X_obs.columns)
            columns_y = list(y_obs.columns)

            (fn_scale, X_tr, y_tr) = apply_Scaler_timeSeries(
                cfg, X_tr, columns_X, y_tr, columns_y, given_scaler=fn_scale
            )
            (fn_scale, X_val, y_val) = apply_Scaler_timeSeries(
                cfg, X_val, columns_X, y_val, columns_y, given_scaler=fn_scale
            )
            if not cfg.analyze_trainSet:
                (fn_scale, X_te, y_te) = apply_Scaler_timeSeries(
                    cfg, X_te, columns_X, y_te, columns_y, given_scaler=fn_scale
                )
            transformer_stack.append(fn_scale)

        # 전 step과의 차이를 입력/출력값으로 설정
        if cfg.do_diff_input:
            assert "reproduce" not in cfg.exp_name, "Non sensical experiment setting!"
            idx = [
                i
                for i, item in enumerate(X_obs.filter(like="lag00").columns)
                if cfg.infer_feature in item
            ][0]

            # y_tr_pad = np.pad(y_tr, ((0, 0), (1, 0)), constant_values=0)  # 위, 아래, 좌, 우
            base_tr = np.expand_dims(X_tr[:, idx], axis=1)
            base_val = np.expand_dims(X_val[:, idx], axis=1)
            base_te = np.expand_dims(X_te[:, idx], axis=1)
            y_te_pad = np.concatenate([base_te, y_te], axis=1)
            y_te = np.diff(y_te_pad, axis=1)
        else:
            y_tr = y_tr.squeeze()
            y_val = y_val.squeeze()
            y_te = y_te.squeeze()

        # typhoon 정보 나중에 합침. 시계열 처리 편할려고 빼놨으니
        # 이 정보는 scaler적용이 안되야 하므로 scaler 작업 이후에 여기서 추가함.
        typhoon_cols = [item for item in meta.keys() if "typhoon" in item]
        for typhoon_col in typhoon_cols:
            X_tr = np.append(
                X_tr,
                np.expand_dims(meta[typhoon_col].iloc[train_idx].values, axis=1),
                axis=1,
            )
            X_val = np.append(
                X_val,
                np.expand_dims(meta[typhoon_col].iloc[valid_idx].values, axis=1),
                axis=1,
            )
            X_te = np.append(
                X_te,
                np.expand_dims(meta[typhoon_col].iloc[test_idx].values, axis=1),
                axis=1,
            )

            typhoon_info = pd.Series(
                index=X_obs.index,
                data=meta[typhoon_col].copy().values,
                name=typhoon_col,
            )  # returning-a-view-versus-a-copy warining없애려고 이짓 함...
            X_obs = pd.concat([X_obs, typhoon_info], axis=1)

        if cfg.analyze_trainSet:
            # training이라도 제대로 됬는지 확인하기위해
            infer_test = model.predict(np.concatenate([X_tr, X_val], axis=0))
            y_te = np.concatenate([y_tr, y_val], axis=0)
            y_te_dummy = y_obs.iloc[np.concatenate([train_idx, valid_idx])]
            # !! 이거 train, valid 합치면서 instance의 시간순서는 꼬이게 됨.
            # 그래서 나중에 시간 순서 조심해야함
            if cfg.do_diff_input:
                base_te = np.concatenate([base_tr, base_val], axis=0)
        else:
            infer_test = model.predict(X_te)

        # test result sanity check
        if cfg.is_timeseries_forecast:
            assert (
                infer_test.ndim == 3 if cfg.num_outputs > 1 else 2
            ), "Invalid test result shape!"
        else:
            assert (
                infer_test.ndim == 2 if cfg.num_outputs > 1 else 1
            ), "Invalid test result shape!"

        if cfg.do_diff_input:
            infer_test_dummy = infer_test
            infer_test_cumsum = np.cumsum(infer_test_dummy, axis=1)
            infer_test = infer_test_cumsum + base_te

        # inverse transform scaler 먼저, dist_transform 나중에 하도록 구현하기
        for _ in range(len(transformer_stack)):
            # y 가 single feature이고, X안에 있는 특징이라는 가정.
            # FIXME y_obs라는 dataFrame을 가지고 있어서 망정이지,
            # 원래는 y_te를 inverse_scaling해서 써야함.
            # 그리고, 현재 y_te는 스케일링된 상태임. 다시 돌려놔야함
            infer_test = apply_inverse_transform_each_feature(
                transformer_stack.pop(-1), infer_test, y_obs.columns
            )
        obs = y_te_dummy.values

        if "predict" in cfg.exp_name and (
            "obsNMresidual" in cfg.exp_name and cfg.infer_feature in ["ap", "ws", "wh"]
        ):
            if cfg.analyze_trainSet:
                nm_data_future = meta["nm_data_future"].iloc[
                    np.concatenate([train_idx, valid_idx])
                ]
            else:
                nm_data_future = meta["nm_data_future"].iloc[test_idx]

            assert (
                meta["nm_data_future"].iloc[train_idx].isna().any(axis=1).sum() == 0
            ), "nan ......"
            infer_test = infer_test + nm_data_future.values
            obs = obs + nm_data_future.values

        # calculate metrics !!
        scores = calculate_metrics_regression(obs=obs, infer=infer_test)
        df_debug, scores_cv_list, obs_infer_allCV = record_one_cv_score(
            cfg,
            f"{cfg.station}_{cfg.infer_hour}H_cv{cv_idx}",
            scores,
            df_debug,
            scores_cv_list,
            y_te_dummy,
            infer_test,
            obs_infer_allCV,
        )

    # k fold evaluation done. merge cross validation results.
    scores_dict = merge_all_cv_score(list(scores.keys()), scores_cv_list, cfg)

    # 조금 지저분하긴한데, 이렇게 쓰는게 함수 재활용 측면에서 좋음
    if cfg.is_step4:
        return df_debug, scores_dict, obs_infer_allCV, model, X_obs
    else:
        return df_debug, scores_dict, obs_infer_allCV, model


def record_postive_label_duration_time(df: pd.DataFrame) -> list:
    result = []
    count = 0
    for i in range(len(df)):
        if df[i] > 0:
            count += 1
        elif count > 0:
            result.append(count)
            count = 0
            # date.append(df['시간'][i])
    if count > 0:
        result.append(count)
    return result


def record_nan_duration_time(df: pd.DataFrame) -> list:
    result = []
    count = 0
    for i in range(len(df)):
        if np.isnan(df[i]):
            count += 1
        elif count > 0:
            result.append(count)
            count = 0
    if count > 0:
        result.append(count)
    return result


def get_linear_regression_model(X: list, y: list) -> object:
    """get linear regression fitted model"""
    regressor = linear_model.LinearRegression()
    regressor.fit(X, y)
    return regressor
