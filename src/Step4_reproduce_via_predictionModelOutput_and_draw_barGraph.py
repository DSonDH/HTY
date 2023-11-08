from typing import Union

import os
import joblib
import pandas as pd
import numpy as np
import argparse

from pathlib import Path
from omegaconf import DictConfig, OmegaConf

from utils import (
    convert_pred_hours,
    get_singleColName_from_multiCol,
    apply_fn_each_feature_inverse,
)
from utils_metrics import calculate_metrics_regression

from Step1_preprocessing_utils import (
    get_meteoTsunami_indices,
    get_riverHeight_indices,
    get_x_from_AImodel_pred_output,
    replace_Xy_with_numerical_model,
)

from Step2_pre_train_ml import load_obs_data
from Step2_kfold_cross_validation import evaluate_kfoldCV_ML


def reproduce_using_prediction_readingLog(
    cfg: Union[DictConfig, OmegaConf],
    roc: str,
) -> None:
    """
    reproduce best 모델 불러오기
    TWH 정답자료 가지고 있기

    predict best모델 불러오기
    predict best 입력자료, 출력자료 가지기

    predict_best자료를 reproduce_best에 주입해서
    결과 뽑고
    TWH정답자료랑 성능계산,
    bar-graph 그리기
    """

    # =====================================
    # cfg.station에 해당하는 모든 site추려서 for loop으로 불러오기
    pred_feature_list = ["ap", "wh", "ws", "residual"]

    processed_obs_path = cfg.processed_obs_path

    if cfg.station == "Janghang":
        pred_feature_list.append("riverHeight")

    cfg.is_timeseries_forecast = True
    cfg.model_name = "lgb"
    cfg.processed_obs_path = (
        f"{processed_obs_path}/{cfg.station}_" + f"{cfg.data_obs_suffix}_predict.pkl"
    )
    exp_name = cfg.exp_name
    cfg.exp_name = cfg.step4.exp_name_predict
    if "obsNMresidual" in cfg.exp_name:
        cfg.do_diff_input = False
    else:
        cfg.do_diff_input = True

    if not os.path.exists(
        f"data/processed/step4_meta/X_predict_dict_{cfg.station}.pkl"
    ):
        X_predict_dict = {}
        for feature in pred_feature_list:
            cfg.pred_feature = feature
            cfg.pred_features = feature

            if feature == "residual":
                sites = ["allSite"]
            else:
                csvs = os.listdir(f"{cfg_base.data_path}/{cfg_base.station}/해양기상부이")
                sites = [item.split("_")[-1][:-4] for item in csvs]
                cfg.y_keyword = "buoyKMA"

            cfg.sites = sites
            for site_idx, site in enumerate(sites):
                cfg.site = site

                target_predict = (
                    f"./outputs/log_{cfg.step4.exp_name_predict}/{cfg.station}/{site}/"
                    + f"{cfg.pred_hour}/{feature}/{cfg.model_version}/"
                )
                target_predict += f"{cfg.models[0]}_{roc}"

                # model
                model_predict_path = list(
                    (Path(target_predict)).glob(f"**/model_{site}.h5")
                )[0]
                model_predict = joblib.load(model_predict_path)

                # scaler
                scaler_predict_path = list(
                    (Path(target_predict)).glob("**/scaler_X_cv1.h5")
                )[0]
                cfg.scaler_save_path = scaler_predict_path.parent

                # data load
                X_obs, y_obs, cv, meta = load_obs_data(cfg)
                (
                    df_debug,
                    scores_dict,
                    obs_pred_allCV,
                    best_model,
                    X_obs_one_feature_predict,
                ) = evaluate_kfoldCV_ML(
                    cfg,
                    0,
                    X_obs,
                    y_obs,
                    None,
                    None,
                    meta,
                    cv,
                    pd.DataFrame(),
                    trained_model=model_predict,
                )

                if feature == "residual":
                    X_obs_one_feature_predict_select = X_obs_one_feature_predict.filter(
                        like=feature
                    ).loc[obs_pred_allCV.index]
                else:
                    X_obs_one_feature_predict_select = (
                        X_obs_one_feature_predict.filter(like=feature)
                        .filter(like=f"{cfg.y_keyword}{site_idx + 1}")
                        .loc[obs_pred_allCV.index]
                    )
                model_predict_out = obs_pred_allCV.filter(like="infer")

                oneFeat_oneSite = pd.concat(
                    [X_obs_one_feature_predict_select, model_predict_out], axis=1
                )
                X_predict_dict.update(
                    {f"{cfg.station}_{site}_{feature}": oneFeat_oneSite}
                )
                assert (
                    len(oneFeat_oneSite.columns) == 31
                ), "input or inference time has missing informations!"

        joblib.dump(
            X_predict_dict,
            f"data/processed/step4_meta/X_predict_dict_{cfg.station}.pkl",
        )
    else:
        X_predict_dict = joblib.load(
            f"data/processed/step4_meta/X_predict_dict_{cfg.station}.pkl"
        )

    #
    # ==========================================================================
    # TODO reproduction 작업
    # ==========================================================================
    #

    cfg.is_timeseries_forecast = False
    cfg.do_diff_input = False

    # 요소 인덱스가 조금씩 달라서 맞추는 작업
    itsct = None
    for key in X_predict_dict.keys():
        if itsct is None:
            itsct = X_predict_dict[key].index
        else:
            itsct = itsct.intersection(X_predict_dict[key].index)

    for key in X_predict_dict.keys():
        X_predict_dict[key] = X_predict_dict[key].loc[itsct]

    cfg.exp_name = exp_name
    csvs = os.listdir(f"{cfg_base.data_path}/{cfg_base.station}/해양기상부이")
    sites = [item.split("_")[-1][:-4] for item in csvs]
    # =====================================
    # best reproduce model 추려서 결과 확인
    target_reproduce = (
        f"./outputs/log_{cfg.step4.exp_name_reproduce}/{cfg.station}/allSite/0/"
        + f"residual/{cfg.model_version}/{cfg.models[0]}_{roc}"
    )

    model_reproduce_path = list((Path(target_reproduce)).glob("**/model_allSite.h5"))[0]
    model_reproduce = joblib.load(model_reproduce_path)

    # scaler
    scaler_reproduce_path = list((Path(target_reproduce)).glob("**/scaler_X_cv1.h5"))[0]
    scaler_reproduce = joblib.load(scaler_reproduce_path)

    # laod reproduce data
    Xy_reproduce = joblib.load(
        f"{processed_obs_path}/{cfg.station}_{cfg.data_obs_suffix}_reproduce.pkl"
    )

    X_reproduce = Xy_reproduce["x"]
    names = get_singleColName_from_multiCol(X_reproduce.columns)
    X_reproduce = X_reproduce.set_axis(names, axis=1)

    # 실제 reproduce 전처리 과정 중 하나 : 불필요한 입력 자료 제거
    column_select = []
    for col in X_reproduce.columns:
        for item in cfg.input_features:
            if item in col:
                column_select.append(col)
                break
    X_reproduce = X_reproduce[column_select]

    y_reproduce = Xy_reproduce["y_residual"]
    gt_TWH = Xy_reproduce["y_TWH"].reset_index().set_index("Time")

    intersect = X_reproduce.index.intersection(
        X_predict_dict[list(X_predict_dict.keys())[0]].index
    )

    # X_dump에 예측자료 함께 쌓을것임
    X_dump = X_reproduce.copy().loc[intersect]
    lagging_features = X_dump.filter(like="lag06").columns
    for feat in lagging_features:
        if "buoyKMA" in feat:
            site_kor = sites[int(feat.split("_")[0][-1]) - 1]
            feature = feat.split("_")[0].split("-")[0]
            data = X_predict_dict[f"{cfg.station}_{site_kor}_{feature}"].loc[intersect]
            data = data.filter(like=f"future")  # future 정보 선택

            site_idx = sites.index(site_kor) + 1
            toBeAppended = pd.DataFrame(
                index=data.index,
                data=data.values.squeeze(),
                columns=[
                    f"{feature}-buoyKMA{site_idx}_future{i:02d}" for i in range(1, 25)
                ],
            )

            X_dump = pd.concat([X_dump, toBeAppended], axis=1)

        else:
            feature = feat.split("_")[0]
            """
            rain1_lag06
            rain2_lag06
            solarRadiation1_lag06
            solarRadiation2_lag06
            riverHeight_lag06
            residual_lag06
            """
            if "residual" in feat:
                data = X_predict_dict[f"{cfg.station}_allSite_residual"].loc[intersect]

                # lag00에 해당하는 residual값 X_reproduce2에 추가
                data_lag00 = data.filter(like=f"lag00")  # future 정보 선택
                toBeAppended = pd.DataFrame(
                    index=data_lag00.index,
                    data=data_lag00.values.squeeze(),
                    columns=[f"{feature}_lag00"],
                )
                X_dump = pd.concat([X_dump, toBeAppended], axis=1)

                # future inferenced residual값 X_reproduce2에 추가
                data_future = data.filter(like=f"future")  # future 정보 선택
                toBeAppended = pd.DataFrame(
                    index=data_future.index,
                    data=data_future.values.squeeze(),
                    columns=[f"{feature}_future{i:02d}" for i in range(1, 25)],
                )
                X_dump = pd.concat([X_dump, toBeAppended], axis=1)
            else:
                toBeAppended = pd.DataFrame(
                    index=X_dump.index,
                    data=np.zeros((len(X_dump), 24)),
                    columns=[f"{feature}_future{i:02d}" for i in range(1, 25)],
                )
                X_dump = pd.concat([X_dump, toBeAppended], axis=1)

    # merging finished!
    # feedforward !
    columns_lagging = [f"lag{i:02d}" for i in range(5, -1, -1)]
    columns = columns_lagging + [f"future{i:02d}" for i in range(1, 25, 1)]
    columns_reproduce = [f"lag{i:02d}" for i in range(6, -1, -1)]

    y_reproduce = y_reproduce.loc[X_dump.index]
    gt_TWH = gt_TWH.loc[X_dump.index]

    # remove nan
    mask = np.flatnonzero(~y_reproduce.isna())
    y_reproduce = y_reproduce.iloc[mask]
    X_dump = X_dump.iloc[mask]
    gt_TWH = gt_TWH.iloc[mask]

    df_final = pd.DataFrame(index=y_reproduce.index)
    for pred_idx in range(0, 24):
        X_reproduce_tmp = pd.DataFrame(index=X_dump.index, columns=X_reproduce.columns)

        columns_tmp = columns[pred_idx : pred_idx + 7]

        for col in X_reproduce_tmp.columns:
            # lag 몇인지 따라서 col_tmp에서 선택
            idx = columns_reproduce.index(col.split("_")[-1])
            col_from = f"{col.split('_')[0]}_{columns_tmp[idx]}"

            X_reproduce_tmp[col] = X_dump[col_from]

        # 학습당시 돌렸던 column순서랑 정확히 일치해야함
        assert (
            len(X_reproduce_tmp.filter(like="residual_lag00").columns) == 0
        ), "residual lag00은 고려 안함!"
        assert (
            X_reproduce_tmp.isna().any(axis=1).sum() == 0
        ), "nan was generated from mysterious source ..."

        # scaler for each feature
        for scaler_key in scaler_reproduce.keys():
            key = str(scaler_key)

            if key == "residual":
                # FIXME: remove it after retraining...
                continue

            idxes_x = [
                i for i, item in enumerate(X_reproduce_tmp.columns) if key in item
            ]

            for i in idxes_x:
                X_reproduce_tmp.iloc[:, i] = (
                    scaler_reproduce[scaler_key]
                    .transform(np.expand_dims(X_reproduce_tmp.iloc[:, i], axis=1))
                    .squeeze()
                )

        # 태풍정보
        X_reproduce_tmp.loc[:, "isTyphoon"] = 0

        # do inference!
        infer_tmp = model_reproduce.predict(X_reproduce_tmp.values)

        # inverse transform !
        infer_tmp2 = apply_fn_each_feature_inverse(
            cfg, scaler_reproduce, infer_tmp, y_reproduce.columns
        )

        # metric calculation
        y_reproduce_tmp = y_reproduce.shift(periods=-(pred_idx + 1), freq="60T")

        intersection_y = y_reproduce.index.intersection(y_reproduce_tmp.index)

        y_reproduce_tmp = y_reproduce_tmp.loc[intersection_y]
        print(len(intersection_y))

        itsct_yIdx = [y_reproduce.index.get_loc(item) for item in intersection_y]

        assert len(itsct_yIdx) == len(intersection_y)
        infer_tmp2 = infer_tmp2[itsct_yIdx]

        scores = calculate_metrics_regression(obs=y_reproduce_tmp, infer=infer_tmp2)
        
        # record final scores
        df_final.loc[
            y_reproduce_tmp.index, f"residual_gt{pred_idx + 1:02d}"
        ] = y_reproduce_tmp.values
        df_final.loc[
            y_reproduce_tmp.index, f"residual_infer{pred_idx + 1:02d}"
        ] = infer_tmp2
        df_final.loc[
            y_reproduce_tmp.index, f"TWH_infer{pred_idx + 1:02d}"
        ] = gt_TWH.loc[intersection_y].values

        print(f"pred hour {pred_idx + 1} : {scores}")

    df_final.to_csv("data/processed/step4_meta/df_final.csv")
    
    # TODO: bar graph drawing

    print(df_final)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="HTY reproduce by using model prediction output"
    )
    parser.add_argument(
        "--config_name",
        type=str,
        default=f"config.yaml",
        help="config for an experiment",
    )
    args = parser.parse_args()

    cfg_base = OmegaConf.load(f"./conf/{args.config_name}")
    cfg_base.is_step4 = True
    assert (
        # "step4" in cfg_base.exp_name
        cfg_base.step4.exp_name_predict is not None
        and cfg_base.step4.exp_name_reproduce is not None
    ), "this code is only for step4: reproduce TWH with predicted features"
    cfg_base.pred_hours = ["range(1_24_1)"]
    cfg_base.pred_hours_decoded = convert_pred_hours(cfg_base.pred_hours)

    roc = "rgrs"
    cfg_base.roc = roc
    cfg_base.best_criteria = cfg_base.best_criteria[roc]

    save_dir = cfg_base.save_dir
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # =================
    for dataSet in [
        "trainSet",
        "testSet",
    ]:
        if dataSet == "trainSet":
            cfg_base.analyze_trainSet = True
        else:
            cfg_base.analyze_trainSet = False

        for station in cfg_base.stations:
            cfg_base.station = station

            # for feature in ["residual"]:
            #     cfg_base.pred_feature = feature

            cfg = cfg_base.copy()
            for pred_hour_idx, pred_hour in enumerate(cfg.pred_hours):
                cfg.pred_hour = pred_hour
                cfg.pred_hour_decoded = cfg.pred_hours_decoded[pred_hour_idx]
                cfg.model_version = "both_version"
                reproduce_using_prediction_readingLog(cfg, roc)
