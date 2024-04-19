import joblib
import pandas as pd
import numpy as np

from omegaconf import OmegaConf
from sklearn import linear_model
from utils_load_data import load_obs_data
from utils_train import pipeline_ML_kfoldCV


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


def get_train_result(cfg: OmegaConf, study_path_to_date: str):
    X_obs, y_obs, cv, meta = load_obs_data(cfg)
    df_debug = pd.DataFrame()

    if cfg.scaler_save_path is None:
        cfg.scaler_save_path = f"{study_path_to_date}"

    if cfg.refit:
        """FIXME 재학습을 위한 코드. split이 랜덤하므로, 이걸로 성능이 살짝 달라질 수 있음.
        이 외에 성능이 달라질 요인이 있나 ... ?
        """
        cfg_model = OmegaConf.load(f"./conf/model/{cfg.model_name}.yaml")
        cfg = OmegaConf.merge(cfg, cfg_model)

        best_params_str = f"{study_path_to_date}/best_params.yaml"
        best_params = OmegaConf.load(best_params_str)

        cfg.is_singlerun = True
        cfg.default_params = best_params

        # do training - test pipeline
        _, scores_refit, obs_pred_allCV, _ = pipeline_ML_kfoldCV(
            cfg, 0, X_obs, y_obs, meta, cv, df_debug
        )
        print(f"refit result: {scores_refit}")

    else:
        model_load = joblib.load(f"{study_path_to_date}/model_{cfg.site}.h5")

        # check feature importance
        # each feature 로 계산하는거라 ... 어느 시간이 중요한지정도만 알 수 있음.
        # for model_tmp in model_load.estimators_:
        #     print(model_tmp.n_features_in_)
        #     print(model_tmp.feature_importances_)
        #     print()

        # do training -test(via trainset) pipeline

        """
        Traceback (most recent call last):
        File "/home/sdh/HTY/src/Step3_2_draw_rgrs_output_reading_log.py", line 367, in <module>
            visualize_timeSeries_using_log(cfg, roc, df_record)
        File "/home/sdh/HTY/src/Step3_2_draw_rgrs_output_reading_log.py", line 246, in visualize_timeSeries_using_log
            best_csv = get_train_result(cfg, best_metric_yaml)
        File "/home/sdh/HTY/src/Step3_3_get_train_results.py", line 59, in get_train_result
            _, _, obs_pred_allCV, _ = evaluate_kfoldCV_ML(
        File "/home/sdh/HTY/src/Step2_kfold_cross_validation.py", line 411, in evaluate_kfoldCV_ML
            df_debug, scores_cv_list, obs_pred_allCV = record_one_cv_score(
        File "/home/sdh/HTY/src/utils_metrics.py", line 353, in record_one_cv_score
            ] = test_outputs[:, i]
        IndexError: index 24 is out of bounds for axis 1 with size 24
        """
        _, _, obs_pred_allCV, _ = pipeline_ML_kfoldCV(
            cfg,
            0,
            X_obs,
            y_obs,
            meta,
            cv,
            df_debug,
            trained_model=model_load,
        )

    return obs_pred_allCV
