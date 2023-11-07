from typing import Union
import os
import numpy as np
import pandas as pd
import joblib
import optuna

from omegaconf import OmegaConf
from Step2_pre_train_ml import Custom_kfold_CV
from lightgbm import log_evaluation

# from torch.utils.tensorboard import SummaryWriter
from model.load_model import (
    get_estimator,
    load_multioutput_ML,
    load_iterative_ML,
    load_chain_ML,
)
from utils import (
    edit_params_to_optuna_style,
    apply_transformer,
    apply_fn_each_feature_inverse,
    is_df_column_sorted_in_timeOrder,
)

from utils_metrics import (
    calculate_metrics_classification,
    calculate_metrics_regression,
    record_one_cv_score,
    merge_all_cv_score,
)


def get_class_weight(cfg: OmegaConf, y_obs: pd.DataFrame) -> np.ndarray:
    # give less weight in y==0 samples
    class_weight = np.ones_like(y_obs.iloc[:, 0])

    if cfg.give_weight_by is not None:
        if len(y_obs.columns) > 0:
            target_value = y_obs.values.max(axis=1)  # instance별로 계산
        else:
            target_value = y_obs.values

        if "obsNMresidual" in cfg.exp_name and cfg.pred_feature in ["ap", "ws", "wh"]:
            threshold = cfg.give_weight_by.thresh_NMresidual_dict[cfg.pred_feature]
        else:
            threshold = cfg.give_weight_by.thresh_dict[cfg.pred_feature]

        if cfg.give_weight_by.weight_style == "function":
            # residual 높을수록 가중치 높게 주기
            # if cfg.pred_feature == "ap":
            #     value = threshold - target_value
            # else:
            #     value = target_value - threshold
            value = np.abs(target_value - threshold)

            class_weight = (
                (value).clip(0) + 1 / cfg.give_weight_by.weight
            ) * cfg.give_weight_by.weight
            class_weight = class_weight.clip(1, cfg.give_weight_by.weight).squeeze()

        elif cfg.give_weight_by.weight_style == "constant":
            if cfg.pred_feature == "ap":
                mask = target_value < threshold
            else:
                mask = target_value > threshold
            class_weight[mask] = cfg.give_weight_by.weight
        elif cfg.give_weight_by.weight_style == "noWeight":
            ...
        else:
            raise ValueError("weight option is given wrong !")

    # is_weighted = class_weight > 1

    return class_weight


def evaluate_kfoldCV_DL(
    cfg: OmegaConf,
    trial: optuna.trial._trial.Trial,
    X_obs: Union[pd.DataFrame, None],
    y_obs: Union[pd.Series, None],
    X_img: Union[pd.DataFrame, None],
    y_img: Union[pd.DataFrame, None],
    meta: dict,
    cv: Custom_kfold_CV,
    df_debug: pd.DataFrame,
) -> tuple:
    return None, None, None


def evaluate_kfoldCV_ML(
    cfg: OmegaConf,
    trial: optuna.trial._trial.Trial,
    X_obs: pd.DataFrame,
    y_obs: pd.DataFrame,
    X_img: list,
    y_img: pd.DataFrame,
    meta: dict,
    cv: Custom_kfold_CV,
    df_debug: pd.DataFrame,
    trained_model: object = None,
) -> tuple:
    """
    kfold evaluation 방식이므로, k개 연도를 돌아가면서 평가함
    """
    if "reproduce" in cfg.exp_name:
        assert len(X_obs.filter(like="lag00").columns) == 0, "lag00 should be only in y"

    if X_obs is not None:
        assert X_obs.dtypes.value_counts().size > 0, "No any feature is remained !"

        if not cfg.is_regressor:
            y_obs = y_obs.astype(int)

    if trained_model is None:
        if cfg.is_singlerun:
            edited_params = cfg.default_params
        else:
            # new suggested hparams는 cv밖에서 만들어서 cv별 동일하게 적용
            edited_params = edit_params_to_optuna_style(trial, cfg.tuning_params.copy())

        edited_params.update(cfg.fixed_params)
        edited_params["num_outputs"] = cfg.num_outputs
        edited_params["is_regressor"] = cfg.is_regressor

    class_weight = get_class_weight(cfg, y_obs)

    # mask2 = meta["is_typhoon"] != 0
    # class_weight[mask2] = cfg.give_weight_by.weight_typhoon

    # class_weight[mask] = (
    #     1 / X_obs[mask]["typhoon_dist"] * cfg.give_weight_by.weight_numerator
    # )

    if cfg.model_version == "typhoon_version":
        mask = meta["is_typhoon"] == 1
        X_obs = X_obs[mask]
        y_obs = y_obs[mask]

    elif cfg.model_version == "non_typhoon_version":
        mask = meta["is_typhoon"] == 0
        X_obs = X_obs[mask]
        y_obs = y_obs[mask]

        # add month onehot
        df_month_onehot = pd.DataFrame(
            data=pd.get_dummies(X_obs.index.month),
            index=X_obs.index,
        )
        df_month_onehot = df_month_onehot.rename(
            columns={item: f"month{item}" for item in df_month_onehot.columns}
        )

        X_obs = pd.concat([X_obs, df_month_onehot], axis=1)

    # lagging 순서가 중요한 특히 iter, chain 모드에서는
    # lagging끝이 맨 왼쪽, lagging00이 맨 오른쪽에 있어야함.
    # FIXME load_obs_data에서 cfg.input_features에 맞게 필터링 안한걸 받아야 함
    for in_feat in cfg.input_features:
        # 특징별로 시간순서 정렬이 다르다면, 그 특징만 재정렬해서 합치면 되는데
        # 귀찮아서 일단 전처리 코드 탓으로 돌림. 일단 내 코드에서는 문제 안생김
        X_obs_tmp = X_obs.filter(like=in_feat)
        if "reproduce" in cfg.exp_name and cfg.reproduce.train_with == "step1Te":
            assert is_df_column_sorted_in_timeOrder(
                cfg, X_obs_tmp, is_future=True
            ), f"time series '{in_feat}' order should be reordered!"
        elif cfg.merging_each_site_fashion == "column":
            assert cfg.head_mechanism not in [
                "iterative",
                "chain",
            ], "this experiment only supports 'once' head mechanism"

    # filter X_obs
    column_select = []
    for col in X_obs.columns:
        for item in cfg.input_features:
            if item in col:
                column_select.append(col)
                break
    X_obs = X_obs[column_select]

    fit_params = {}
    obs_infer_allCV = pd.DataFrame()
    scores_cv_list = []
    # iterate over split
    cv_idx = 0
    for train_idx, valid_idx, test_idx in cv.split(X_obs, y_obs):
        cv_idx += 1

        for pred_feat in cfg.pred_feature:
            y_df_tmp = y_obs.filter(like=pred_feat)
            assert is_df_column_sorted_in_timeOrder(
                cfg, y_df_tmp, is_future=True
            ), f"time series '{in_feat}' order should be reordered!"

        if cfg.is_regressor or ("xgb" in cfg.model_name):
            X_tr = X_obs.iloc[train_idx].values
            y_tr = y_obs.iloc[train_idx].values
            X_val = X_obs.iloc[valid_idx].values
            y_val = y_obs.iloc[valid_idx].values
            X_te = X_obs.iloc[test_idx].values
            y_te = y_obs.iloc[test_idx].values
        else:
            X_tr = X_obs.iloc[
                train_idx
            ]  # FIXME load_obs_data에서 cfg.input_features에 맞게 필터링 안한걸 받아야 함
            y_tr = y_obs.iloc[train_idx]
            X_val = X_obs.iloc[valid_idx]
            y_val = y_obs.iloc[valid_idx]
            X_te = X_obs.iloc[test_idx]
            y_te = y_obs.iloc[test_idx]

        # extra original test label with timestamp, label name informations
        y_te_dummy = y_obs.iloc[test_idx]
        y_tr_dummy = y_obs.iloc[train_idx]

        if "reproduce" in cfg.exp_name and cfg.is_timeseries_forecast:
            # FIXME 이런경우가 없을거 같은데 ,, 삭제할까 ?
            y_te_dummy = y_te_dummy.drop(columns=[f"{cfg.pred_feature}_00_TWH"])

        # distribution conversion
        # transform도 cv evaluation loop 안에서 진행해야 독립적으로 생성됨.
        assert X_tr.ndim == 2, "only 2d obs data is considered for ml"

        # TODO deep learning 에서는 필요할지 모르겠지만, tree based model에서는 없어도 됨.
        # 있으면 .. 직관적이긴 하겠지만, tree분기 규칙상 큰 의미는 없어보임.
        # 그러나 모름. xgb, lgb학습 알고리즘 상 분포가 중요하게 작용할지 안할지는 ...
        # if cfg.is_regressor and not cfg.do_distribution_convert and not cfg.do_scaling:
        #     assert False, "At least one transform for regressor is needed!"

        # aaply_transformer : scaler or distribution-transformer
        transformer_stack = []
        if cfg.do_distribution_convert:
            if os.path.exists(
                f"{cfg.dist_transformer_save_path}/dist_transformer_X_cv{cv_idx}.h5"
            ):
                # FIXME apply_transformer함수는 이미 있는 scaler / transformer를 적용하는건 아니라...
                # 이 경우에 사용이 불편하네
                # fn_scale = joblib.load(f"./{cfg.scaler_save_path}")
                (fn_dist, X_tr, X_val, X_te, y_tr, y_val, y_te) = apply_transformer(
                    cfg,
                    "distribution_convert",
                    X_obs,
                    y_obs,
                    X_tr,
                    X_val,
                    X_te,
                    y_tr,
                    y_val,
                    y_te,
                )
            else:
                (fn_dist, X_tr, X_val, X_te, y_tr, y_val, y_te) = apply_transformer(
                    cfg,
                    "distribution_convert",
                    X_obs,
                    y_obs,
                    X_tr,
                    X_val,
                    X_te,
                    y_tr,
                    y_val,
                    y_te,
                )
                joblib.dump(
                    fn_dist,
                    f"{cfg.dist_transformer_save_path}/dist_transformer_X_cv{cv_idx}.h5",
                )
            transformer_stack.append(fn_dist)

        if cfg.do_scaling:
            if os.path.exists(f"{cfg.scaler_save_path}/scaler_X_cv{cv_idx}.h5"):
                # FIXME apply_transformer함수는 이미 있는 scaler / transformer를 적용하는건 아니라...
                # 이 경우에 사용이 불편하네
                fn_scale = joblib.load(
                    (f"{cfg.scaler_save_path}/scaler_X_cv{cv_idx}.h5")
                )

                (fn_scale, X_tr, X_val, X_te, y_tr, y_val, y_te) = apply_transformer(
                    cfg,
                    "scaling",
                    X_obs,
                    y_obs,
                    X_tr,
                    X_val,
                    X_te,
                    y_tr,
                    y_val,
                    y_te,
                    given_transformers=fn_scale,
                )
            else:
                (fn_scale, X_tr, X_val, X_te, y_tr, y_val, y_te) = apply_transformer(
                    cfg, "scaling", X_obs, y_obs, X_tr, X_val, X_te, y_tr, y_val, y_te
                )
                joblib.dump(
                    fn_scale,
                    f"{cfg.scaler_save_path}/scaler_X_cv{cv_idx}.h5",
                )

            transformer_stack.append(fn_scale)

        # When using sklearn pipeline
        # fit_params[f"{model.steps[-1][0]}__sample_weight"] = class_weight[
        #     train_idx
        # ]  # when class weight is applied
        # if cfg.model_name in ["lgb", "rf"]:
        #     fit_params[f"{model.steps[-1][0]}__eval_set"] = [
        #         (X_tr, y_tr),
        #         (X_val, y_val),
        #     ]
        #     fit_params[f"{model.steps[-1][0]}__callbacks"] = [log_evaluation(-1)]
        # else:
        #     fit_params[f"{model.steps[-1][0]}__eval_set"] = [(X_val, y_val)]
        # model.fit(X_tr, y_tr, **fit_params)

        if cfg.do_diff_input:
            assert "reproduce" not in cfg.exp_name, "None sensical experiment setting!"

            idx = [
                i
                for i, item in enumerate(X_obs.filter(like="lag00").columns)
                if cfg.pred_feature in item
            ][0]

            base_tr = np.expand_dims(X_tr[:, idx], axis=1)
            base_val = np.expand_dims(X_val[:, idx], axis=1)
            base_te = np.expand_dims(X_te[:, idx], axis=1)

            # y_tr_pad = np.pad(y_tr, ((0, 0), (1, 0)), constant_values=0)  # 위, 아래, 좌, 우
            y_tr_pad = np.concatenate([base_tr, y_tr], axis=1)
            y_tr = np.diff(y_tr_pad, axis=1)

            y_val_pad = np.concatenate([base_val, y_val], axis=1)
            y_val = np.diff(y_val_pad, axis=1)

            # 이건 궂이 만들 필요 없음
            # y_te_pad = np.concatenate([base_te, y_te], axis=1)
            # y_te_scaled = y_te
            # y_te = np.diff(y_te_pad, axis=1)
            """
            time series forecasting : 
                X_tr, y_tr, X_val, y_val, X_te, y_te 모두 diff 계산.
            multi-output regression :
                lagging 변수만 diff 계산
            """
        else:
            y_tr = y_tr.squeeze()
            y_val = y_val.squeeze()

        """ legacy : residual을 나중에 합치는 방식
        if cfg.add_residual_to_input:
            # -1부터 -6까지 residual 정보 추가하기. 0은 정답이니까 넣으면 안됨
            # FIXME scaling 적용해야하지만, 일단은 once방식이니깐 무시
            dummy = pd.concat(
                [
                    y_obs.shift(lag, freq="60T").add_prefix(f"lag_{lag:02d}_")
                    for lag in range(cfg.lagging_duration, 0, -1)  # 현재는 제외
                ],
                axis=1,  # column이 늘어남
                # join="inner",
            )
            residual_for_input = pd.DataFrame(index=y_obs.index, columns=dummy.columns)
            residual_for_input[dummy.columns] = dummy
            residual_for_input.fillna(0, inplace=True)
            # X_tr = residual_for_input.values[train_idx]
            # X_val = residual_for_input.values[valid_idx]
            # X_te = residual_for_input.values[test_idx]
            # X_obs = residual_for_input
            X_tr = np.append(
                X_tr,
                residual_for_input.values[train_idx],
                axis=1,
            )
            X_val = np.append(
                X_val,
                residual_for_input.values[valid_idx],
                axis=1,
            )
            X_te = np.append(
                X_te,
                residual_for_input.values[test_idx],
                axis=1,
            )
            X_obs = pd.concat([X_obs, residual_for_input], axis=1)        
        """

        # typhoon 정보 나중에 합침. 시계열 처리 편할려고 빼놨으니
        # 이 정보는 scaler적용이 안되야 하므로 scaler 작업 이후에 여기서 추가함.
        X_tr = np.append(
            X_tr,
            np.expand_dims(meta["is_typhoon"].iloc[train_idx].values, axis=1),
            axis=1,
        )
        X_val = np.append(
            X_val,
            np.expand_dims(meta["is_typhoon"].iloc[valid_idx].values, axis=1),
            axis=1,
        )
        X_te = np.append(
            X_te,
            np.expand_dims(meta["is_typhoon"].iloc[test_idx].values, axis=1),
            axis=1,
        )
        X_obs2 = X_obs.copy()  # returning-a-view-versus-a-copy warining없애려고 이짓 함...
        X_obs2.loc[:, "is_typhoon2"] = meta["is_typhoon"].copy().values
        X_obs = X_obs2

        # fit 과정에 사용할 값들 적용
        fit_params["sample_weight"] = class_weight[train_idx]
        if cfg.is_regressor:
            fit_params["eval_set"] = [(X_val, y_val)]
        else:
            # classifier
            if cfg.model_name in ["lgb", "rf"]:
                fit_params["eval_set"] = [
                    (X_tr, y_tr),
                    (X_val, y_val),
                ]
            else:
                fit_params["eval_set"] = [(X_val, y_val)]

        if not cfg.watch_validation_log_ml:
            if cfg.model_name == "lgb":
                fit_params["callbacks"] = [log_evaluation(-1)]
            elif cfg.model_name == "xgb":
                fit_params[f"verbose"] = False

        # loop안에서 모델 빌드해야 model cv독립적으로 생성됨
        # FIXME regressor, time_series, multi-output 분류계통에 따라 모델불러오기
        # FIXME fogTotal과 통합 ... 고난도일듯
        # TODO chain이 multioutput까지 할려면 nested가 되어야할거같은데 모델 호출 순서가 중요할듯함.
        if cfg.analyze_trainSet or cfg.is_step4:
            # use trained model!
            model = trained_model
        else:
            # load model and try training from scratch!
            if cfg.head_mechanism == "iterative":
                model = load_iterative_ML(cfg.model_name, edited_params)

            elif cfg.head_mechanism == "chain":
                model = load_chain_ML(cfg.model_name, edited_params)

            elif (
                cfg.num_outputs > 1 or isinstance(cfg.pred_hour, str)
            ) and cfg.head_mechanism == "once":
                model = load_multioutput_ML(cfg.model_name, edited_params)

            else:
                model = get_estimator(cfg.model_name, edited_params)
                # model = load_pipe(cfg.model_name, edited_params)

            # pipeline 안쓰고 하는 방법
            # 헐 .. multi-output이 단순히 output별로 모델 만들고 그걸 한번에 가지고 있다가 병렬처리하는 개념이었음...
            try:
                model.fit(X_tr, y_tr, **fit_params)
            except:
                """
                File "/home/sdh/miniconda3/envs/hty/lib/python3.9/site-packages/lightgbm/basic.py", line 237, in _safe_call
                raise LightGBMError(_LIB.LGBM_GetLastError().decode('utf-8'))
                lightgbm.basic.LightGBMError: Check failed: (best_split_info.left_count) > (0) at /__w/1/s/lightgbm-python/src/treelearner/serial_tree_learner.cpp, line 845 .
                """
                print("ML learning got error! skip this case")
                if cfg.is_regressor:
                    return (
                        df_debug,
                        {cfg.best_criteria: np.inf},
                        obs_infer_allCV,
                        model,
                    )
                return df_debug, {cfg.best_criteria: 0}, obs_infer_allCV, model

        if cfg.check_feature_importance:
            # fi_dict = {k: v for k, v in zip(X_obs.columns, model.feature_importances_)}
            df_fi = pd.DataFrame.from_dict(
                {
                    "feature_name": X_obs.columns,
                    "importance": model.feature_importances_,
                },
            )
            df_fi.importance = df_fi.importance / df_fi.importance.sum() * 100
            df_fi.sort_values(by="importance", ascending=False, inplace=True)
            df_fi.to_csv(
                f"results/feature_importance/feature_importance_{cfg.station}_{cfg.exp_name}.csv"
            )

            dict_sum = {}
            sum = 0
            items = []
            cols = list(X_obs.filter(like="01").columns)
            cols = cols + ["is_typhoon"]
            for col_name in cols:
                if "lag" in col_name.split("_")[-1]:
                    col = col_name.split("_")[0]
                elif "lag" in col_name.split("_")[0]:
                    col = col_name.split("_")[2]
                else:
                    col = col_name

                indices = [
                    i for i, name in enumerate(df_fi.feature_name) if col in name
                ]
                dict_sum.update({col: df_fi.iloc[indices].importance.sum()})
                items.extend(df_fi.iloc[indices].feature_name.values)
                sum += df_fi.iloc[indices].importance.sum()

            df_fi_sum = pd.DataFrame.from_dict(
                {
                    "feature_name": dict_sum.keys(),
                    "importance": dict_sum.values(),
                },
            )
            df_fi_sum.sort_values(by="importance", ascending=False, inplace=True)

            if df_fi_sum.importance.sum() < 100:
                print(set(X_obs.columns) - set(items))

            df_fi_sum.to_csv(
                f"results/feature_importance/feature_importance_sum_{cfg.station}_{cfg.exp_name}.csv"
            )

        if cfg.analyze_trainSet:
            # training이라도 제대로 됬는지 확인하기위해
            infer_test = model.predict(np.concatenate([X_tr, X_val], axis=0))
            y_te = np.concatenate([y_tr, y_val], axis=0)
            y_te_dummy = y_obs.iloc[np.concatenate([train_idx, valid_idx])]
            if cfg.do_diff_input:
                base_te = np.concatenate([base_tr, base_val], axis=0)
        else:
            infer_test = model.predict(X_te)

        if cfg.is_timeseries_forecast:
            if cfg.num_outputs > 1:
                assert infer_test.ndim == 3, "Invalid test result shape!"
            else:
                assert infer_test.ndim == 2, "Invalid test result shape!"
        else:
            if cfg.num_outputs > 1:
                assert infer_test.ndim == 2, "Invalid test result shape!"
            else:
                assert infer_test.ndim == 1, "Invalid test result shape!"

        # get test score
        try:
            assert ~np.isnan(y_te).any(), "nan wasn't removed !"
        except:
            assert ~pd.isnull(y_te).any(), "nan wasn't removed !"

        if cfg.do_diff_input:
            infer_test_dummy = infer_test
            infer_test_cumsum = np.cumsum(infer_test_dummy, axis=1)
            infer_test = infer_test_cumsum + base_te

        # TODO 이 밑에 코드는 나중에 dl과 합치는 접점 중 하나임.
        if cfg.is_regressor:
            # inverse transform scaler 먼저, dist_transform 나중에 하도록 구현하기

            for _ in range(len(transformer_stack)):
                # y 가 single feature이고, X안에 있는 특징이라는 가정.
                infer_test = apply_fn_each_feature_inverse(
                    cfg, transformer_stack.pop(-1), infer_test, y_obs.columns
                )

            if "reproduce" in cfg.exp_name and cfg.is_timeseries_forecast:
                obs = y_te_dummy[
                    y_te_dummy.columns.drop(list(y_te_dummy.filter(regex="00")))
                ]
            else:
                obs = y_te_dummy.values

        if "predict" in cfg.exp_name and (
            "obsNMresidual" in cfg.exp_name and cfg.pred_feature in ["ap", "ws", "wh"]
        ):
            nm_data_future = meta["nm_data_future"].iloc[test_idx]
            infer_test = infer_test + nm_data_future.values
            obs = obs + nm_data_future.values

        # calculate metrics !!
        if cfg.is_regressor:
            scores = calculate_metrics_regression(obs=obs, infer=infer_test)

        else:
            scores = calculate_metrics_classification(
                obs=y_te,
                infer=infer_test,
                num_class=cfg.num_class,
            )

        df_debug, scores_cv_list, obs_infer_allCV = record_one_cv_score(
            cfg,
            f"{cfg.station}_{cfg.pred_hour}H_cv{cv_idx}",
            scores,
            df_debug,
            scores_cv_list,
            y_te_dummy,
            infer_test,
            obs_infer_allCV,
        )

        if cfg.is_regressor and (scores["mae"] >= 0.99):
            ...
            # FIXME regression early stop 기준 ??

        elif not cfg.is_regressor and (scores["F1_macro"] <= (1 / cfg.num_class) * 100):
            # early stop when f1-macro <= (100 / num_class)%
            print("performance not good !! do ML early stop !!")
            return df_debug, scores, obs_infer_allCV, model

    # 3 fold evaluation done. merge cross validation results.
    """ df_debug과 scores_dict의 차이점
        debug는 cv별 모든 confusion matrix 성분도 다 볼 수 있어야 진정한 디버깅임.
            따라서, configure로 별도 제어하지 않고  무조건 모든 성능, 
            confusion matrix 성분 가짐. 그리고 dataframe으로 저장됨.
        scores_dict는 지금은 df_debug와 같지만,
        나중에 보고싶은 metric만 yaml로 저장하기 위한 변수임. 
        즉 나중에 다시 train refitting 돌리지 않고 yaml에서 성능 뽑아 확인 함. 
        config에서 제어받아야 할 것임.
    """
    scores_dict = merge_all_cv_score(list(scores.keys()), scores_cv_list, cfg)

    if cfg.is_step4:
        return df_debug, scores_dict, obs_infer_allCV, model, X_obs
    else:
        return df_debug, scores_dict, obs_infer_allCV, model
