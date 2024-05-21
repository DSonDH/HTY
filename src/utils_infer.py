import os
import joblib
import pandas as pd
import numpy as np

from omegaconf import OmegaConf
from utils import apply_Scaler_timeSeries_2D, apply_inverse_transform_each_feature
from utils_preprocess import Custom_kfold_CV
from utils_metrics import record_obs_infer_allCV


def pipeline_test_kfoldCV_DL(
    cfg: OmegaConf,
    XObs: pd.DataFrame,
    yObs_or_None: pd.DataFrame,
):
    """ training 과정에선 필요했던 일부 과정들이 빠짐
    그러나 training에서 사용한 scaler는 반드시 사용되어야 함"""
    
    ...



def pipeline_test_kfoldCV_ML(
    cfg: OmegaConf,
    XObs: pd.DataFrame,
    yObs_or_None: pd.DataFrame,
    meta: dict,
    cv: Custom_kfold_CV,
    trainedModel: object = None,
) -> tuple:
    """
    input: test inputs (original scale), and a trained model
    split train, validation, test set
    apply scaler
    more pre-process is do_diff_input
    with trained model, do inference!
    rescale infered results
    return infered results
    """

    assert (
        XObs is not None and cv is not None and trainedModel is not None
    ), "data X, cv object and a trained model should not be None!"

    assert XObs.dtypes.value_counts().size > 0, "No any feature is remained !"
    try:
        assert ~np.isnan(XObs).any(), "nan wasn't removed in X_obs!"
        if yObs_or_None is not None:
            assert ~np.isnan(yObs_or_None).any(), "nan wasn't removed in y_obs!"
    except:
        assert pd.isnull(XObs).any().sum() == 0, "nan wasn't removed in X_obs!"
        if yObs_or_None is not None:
            assert (
                pd.isnull(yObs_or_None).any().sum() == 0
            ), "nan wasn't removed in y_obs!"

    # filter X_obs
    column_select = []
    for col in XObs.columns:
        for item in cfg.input_features:
            if item in col:
                column_select.append(col)
                break
    XObs = XObs[column_select]
    # 이걸 하게되면 외부 X_obs가.. 안바뀜!
    # 새로운 짤린게 값복사처럼 내부 스코프에 생기고 이걸 할당하니까 외부는 안바뀌는듯

    # kfold cv evaluation start
    testOutputs_allCV = pd.DataFrame()
    cv_idx = 0
    # Step4에서는 meta에 datetime이 없이 세팅됨. 그래서 예외로 아래처럼 하드코딩함
    for trainVal_idx, _, test_idx in cv.split_kfold(XObs, meta["typhoonAP-00"]):
        cv_idx += 1

        # test과정에서는 validation 뽑는게 이상함
        X_trval = XObs.iloc[trainVal_idx]
        X_te = XObs.iloc[test_idx]
        if yObs_or_None is not None:
            y_trVal = yObs_or_None.iloc[trainVal_idx]
            y_te = yObs_or_None.iloc[test_idx]
        else:
            y_trVal = None
            y_te = None

        if cfg.is_regressor or ("xgb" in cfg.model_name):
            X_trval = X_trval.values
            X_te = X_te.values
            if yObs_or_None is not None:
                y_trVal = y_trVal.values
                y_te = y_te.values

        if yObs_or_None is not None:
            # extra original test label with timestamp, label name informations
            y_te_dummy = yObs_or_None.iloc[test_idx]

        # distribution conversion
        # transform도 cv evaluation loop 안에서 진행해야 독립적으로 생성됨.
        assert X_te.ndim == 2, "only 2d obs data is considered for ml"

        transformer_stack = []  # scaler, distribution transformer
        if cfg.scaler_type is not None:
            scaler_path = f"{cfg.log_path}/scaler_X_cv{cv_idx}.h5"
            is_scaler_exist = os.path.exists(scaler_path)
            assert is_scaler_exist, "scaler should be exist for test!"

            fn_scale = joblib.load(scaler_path)

            columns_X = list(XObs.columns)
            columns_y = list(yObs_or_None.columns) if yObs_or_None is not None else None

            (fn_scale, X_trval, y_trVal) = apply_Scaler_timeSeries_2D(
                cfg, X_trval, columns_X, y_trVal, columns_y, given_scaler=fn_scale
            )
            if not cfg.analyze_trainSet:
                (fn_scale, X_te, y_te) = apply_Scaler_timeSeries_2D(
                    cfg, X_te, columns_X, y_te, columns_y, given_scaler=fn_scale
                )
            transformer_stack.append(fn_scale)

        # 전 step과의 차이를 입력/출력값으로 설정
        if cfg.do_diff_input:
            assert "reproduce" not in cfg.exp_name, "Non sensical experiment setting!"
            idx = [
                i
                for i, item in enumerate(XObs.filter(like="lag00").columns)
                if cfg.infer_feature in item
            ][0]

            # y_tr_pad = np.pad(y_tr, ((0, 0), (1, 0)), constant_values=0)  # 위, 아래, 좌, 우
            base_tr = np.expand_dims(X_trval[:, idx], axis=1)
            base_te = np.expand_dims(X_te[:, idx], axis=1)
            if y_te is not None:
                _y_te_pad = np.concatenate([base_te, y_te], axis=1)
                y_te = np.diff(_y_te_pad, axis=1)
        else:
            if y_te is not None:
                y_trVal = y_trVal.squeeze()
                y_te = y_te.squeeze()

        # typhoon 정보 나중에 합침. 시계열 처리 편할려고 빼놨으니
        # 이 정보는 scaler적용이 안되야 하므로 scaler 작업 이후에 여기서 추가함.
        typhoon_cols = [item for item in meta.keys() if "typhoon" in item]
        for typhoon_col in typhoon_cols:
            X_trval = np.append(
                X_trval,
                np.expand_dims(meta[typhoon_col].iloc[trainVal_idx].values, axis=1),
                axis=1,
            )
            X_te = np.append(
                X_te,
                np.expand_dims(meta[typhoon_col].iloc[test_idx].values, axis=1),
                axis=1,
            )

            typhoon_info = pd.Series(
                index=XObs.index,
                data=meta[typhoon_col].copy().values,
                name=typhoon_col,
            )  # returning-a-view-versus-a-copy warining없애려고 이짓 함...
            X_obs_with_meta = pd.concat([XObs, typhoon_info], axis=1)

        if cfg.analyze_trainSet:
            # training이라도 제대로 됬는지 확인하기위해
            assert (
                yObs_or_None is not None
            ), "yObs_or_None should not be None in the training set!"
            infer_test = trainedModel.predict(X_trval)
            y_te_dummy = yObs_or_None.iloc[trainVal_idx]
            if cfg.do_diff_input:
                base_te = base_tr
        else:
            infer_test = trainedModel.predict(X_te)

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
            # 현재 y_te는 스케일링된 상태임. infer_test를 다시 돌려놔야함
            infer_test = apply_inverse_transform_each_feature(
                transformer_stack.pop(-1), infer_test, yObs_or_None.columns
            )

        # record all prediction results (and Obs)
        testOutputs_allCV = record_obs_infer_allCV(
            cfg,
            y_te_dummy if cfg.test_with_GT else None,
            infer_test,
            testOutputs_allCV,
            cv_idx,
        )

    if cfg.is_step4:
        # 입력 X_obs가 아니라, 수정된 X_obs를 Step_4에서 사용하고자 하는 것임.
        return testOutputs_allCV, X_obs_with_meta
    else:
        return testOutputs_allCV
