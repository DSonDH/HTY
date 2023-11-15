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
from Step2_pre_train_ml import load_obs_data
from Step2_kfold_cross_validation import evaluate_kfoldCV_ML
from utils_visualize_HTY import (
    plot_score_per_prediciton_time_2barGraph,
    plot_score_per_prediciton_time_1barGraph,
)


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
    # prediction 결과 뽑는 단계
    if not os.path.exists(cfg.meta_save_path):
        os.makedirs(cfg.meta_save_path)

    if cfg.analyze_trainSet:
        train_or_test = "trainSet"
    else:
        train_or_test = "testSet"

    pickle_fileName = f"X_predict_dict_{cfg.station}_{train_or_test}.pkl"

    processed_obs_path = cfg.processed_obs_path

    pred_feature_list = ["ap", "wh", "ws", "residual"]
    if cfg.station == "Janghang":
        pred_feature_list.append("riverHeight")

    cfg.is_timeseries_forecast = True
    cfg.processed_obs_path = (
        f"{processed_obs_path}/{cfg.station}_" + f"{cfg.data_obs_suffix}_predict.pkl"
    )
    cfg.exp_name = cfg.step4.exp_name_predict
    if "obsNMresidual" in cfg.exp_name:
        cfg.do_diff_input = False
    else:
        cfg.do_diff_input = True

    if not os.path.exists(f"{cfg.meta_save_path}/{pickle_fileName}"):
        X_predict_dict = {}
        for feature in pred_feature_list:
            cfg.pred_feature = feature
            cfg.pred_features = feature

            if feature == "residual":
                sites = ["allSite"]
            else:
                csvs = os.listdir(f"{cfg.data_path}/{cfg.station}/해양기상부이")
                sites = [item.split("_")[-1][:-4] for item in csvs]
                cfg.y_keyword = "buoyKMA"

            if cfg.station == "Janghang" and feature == "riverHeight":
                # 장항 riverHeight 예외처리
                csvs = os.listdir(f"{cfg.data_path}/{cfg.station}/홍수통제소")
                sites = [item.split("_")[-1][:-4] for item in csvs]
                cfg.sites = sites
            else:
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

                elif cfg.station == "Janghang" and feature == "riverHeight":
                    X_obs_one_feature_predict_select = (
                        X_obs_one_feature_predict.filter(like=feature)
                        .filter(like=f"riverHeight{site_idx + 1}")
                        .loc[obs_pred_allCV.index]
                    )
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

        joblib.dump(X_predict_dict, f"{cfg.meta_save_path}/{pickle_fileName}")
    else:
        X_predict_dict = joblib.load(f"{cfg.meta_save_path}/{pickle_fileName}")

    #
    # ==========================================================================
    # TODO merge X_reproduce with y_predicted each feature
    # ==========================================================================
    #
    cfg.is_timeseries_forecast = False
    cfg.do_diff_input = False
    cfg.exp_name = cfg.step4.exp_name_reproduce
    cfg.processed_obs_path = (
        f"{processed_obs_path}/{cfg.station}_" + f"{cfg.data_obs_suffix}_reproduce.pkl"
    )
    sites = ["allSite"]
    cfg.sites = sites
    cfg.site = sites[0]
    cfg.pred_feature = "residual"
    cfg.pred_hour = 0

    target_predict = (
        f"./outputs/log_{cfg.step4.exp_name_reproduce}/{cfg.station}/{cfg.site}/"
        + f"{cfg.pred_hour}/{cfg.pred_feature}/{cfg.model_version}/"
    )
    target_predict += f"{cfg.models[0]}_{roc}"

    # model
    model_predict_path = list((Path(target_predict)).glob(f"**/model_{cfg.site}.h5"))[0]
    model_predict = joblib.load(model_predict_path)

    # scaler
    scaler_predict_path = list((Path(target_predict)).glob("**/scaler_X_cv1.h5"))[0]
    cfg.scaler_save_path = scaler_predict_path.parent

    # 요소 인덱스가 조금씩 달라서 맞추는 작업
    itsct = None
    for key in X_predict_dict.keys():
        if itsct is None:
            itsct = X_predict_dict[key].index
        else:
            itsct = itsct.intersection(X_predict_dict[key].index)

    for key in X_predict_dict.keys():
        X_predict_dict[key] = X_predict_dict[key].loc[itsct]

    csvs = os.listdir(f"{cfg.data_path}/{cfg.station}/해양기상부이")
    sites = [item.split("_")[-1][:-4] for item in csvs]

    # =====================================
    # laod reproduce data
    Xy_reproduce = joblib.load(
        f"{processed_obs_path}/{cfg.station}_{cfg.data_obs_suffix}_reproduce.pkl"
    )

    y_reproduce_gt = Xy_reproduce["y_residual"]

    gt_TWH = Xy_reproduce["y_TWH"].reset_index().set_index("Time")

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

    # X_dump에 예측자료 함께 쌓을것임
    intersect = X_reproduce.index.intersection(
        X_predict_dict[list(X_predict_dict.keys())[0]].index
    )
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

            print(X_dump.filter(like=f"{feature}-buoyKMA{site_idx}").iloc[0])
            print(toBeAppended.iloc[0])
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
                print(X_dump.filter(like=f"{feature}").iloc[0])
                print(toBeAppended.iloc[0])
                X_dump = pd.concat([X_dump, toBeAppended], axis=1)
            else:
                toBeAppended = pd.DataFrame(
                    index=X_dump.index,
                    data=np.zeros((len(X_dump), 24)),
                    columns=[f"{feature}_future{i:02d}" for i in range(1, 25)],
                )
                print(X_dump.filter(like=f"{feature}").iloc[0])
                print(toBeAppended.iloc[0])
                X_dump = pd.concat([X_dump, toBeAppended], axis=1)
    #
    # ==========================================================================
    # TODO final reproduction 작업
    # ==========================================================================
    # merging finished!
    # reproduction model do inference !
    columns_lagging = [f"lag{i:02d}" for i in range(5, -1, -1)]
    columns = columns_lagging + [f"future{i:02d}" for i in range(1, 25, 1)]
    columns_reproduce = [f"lag{i:02d}" for i in range(6, -1, -1)]

    # idx of X_dump == y_reproduce_gt == gt_TWH
    y_reproduce_gt = y_reproduce_gt.loc[X_dump.index]
    gt_TWH = gt_TWH.loc[X_dump.index]

    # remove nan
    mask = np.flatnonzero(~y_reproduce_gt.isna())
    y_reproduce_gt = y_reproduce_gt.iloc[mask]
    X_dump = X_dump.iloc[mask]
    gt_TWH = gt_TWH.iloc[mask]

    # residual prediction 성능 확인 결과 : 이상 없음
    # residuals = X_dump.filter(like="residual")
    # for pred_idx in range(0, 24):
    #     residual_infer_tmp = residuals.filter(like=f"future{pred_idx + 1:02d}")

    #     y_reproduce_gt_shifted = y_reproduce_gt.shift(
    #         periods=-(pred_idx + 1), freq="60T"
    #     )
    #     intersection_y = y_reproduce_gt.index.intersection(y_reproduce_gt_shifted.index)

    #     y_reproduce_gt_shifted = y_reproduce_gt_shifted.loc[intersection_y]
    #     residual_infer_tmp = residual_infer_tmp.loc[intersection_y]

    #     scores = calculate_metrics_regression(
    #         obs=y_reproduce_gt_shifted, infer=residual_infer_tmp
    #     )
    #     print(scores)

    # best reproduce model불러와서 결과 확인
    target_reproduce = (
        f"./outputs/log_{cfg.step4.exp_name_reproduce}/{cfg.station}/allSite/0/"
        + f"residual/{cfg.model_version}/{cfg.models[0]}_{roc}"
    )
    model_reproduce_path = list((Path(target_reproduce)).glob("**/model_allSite.h5"))[0]
    model_reproduce = joblib.load(model_reproduce_path)

    # scaler
    scaler_reproduce_path = list((Path(target_reproduce)).glob("**/scaler_X_cv1.h5"))[0]
    scaler_reproduce = joblib.load(scaler_reproduce_path)

    df_final = pd.DataFrame(index=y_reproduce_gt.index)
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

        # TODO: Compare1 infer with model by myself
        # scaler for each feature
        for scaler_key in scaler_reproduce.keys():
            key = str(scaler_key)

            idxes_x = [
                i for i, item in enumerate(X_reproduce_tmp.columns) if key in item
            ]

            for i in idxes_x:
                X_reproduce_tmp.iloc[:, i] = (
                    scaler_reproduce[scaler_key]
                    .transform(np.expand_dims(X_reproduce_tmp.iloc[:, i], axis=1))
                    .squeeze()
                )

        # 태풍정보 추가
        typhoon_info = pd.Series(index=X_reproduce_tmp.index, data=0)
        X_reproduce_tmp = pd.concat([X_reproduce_tmp, typhoon_info], axis=1)

        # do residual inference!
        infer_tmp = model_reproduce.predict(X_reproduce_tmp.values)

        # inverse transform !
        infer_tmp_scaled = apply_fn_each_feature_inverse(
            cfg, scaler_reproduce, infer_tmp.copy(), y_reproduce_gt.columns
        )

        infer_tmp_scaled2 = apply_fn_each_feature_inverse(
            cfg, scaler_reproduce, infer_tmp_scaled.copy(), y_reproduce_gt.columns
        )

        infer_tmp_scaled3 = apply_fn_each_feature_inverse(
            cfg, scaler_reproduce, infer_tmp_scaled2.copy(), y_reproduce_gt.columns
        )

        # metric calculation
        # 미래의 재현성능이니까, 현재의 재현정답을 shift시킨다.
        y_reproduce_gt_shifted = y_reproduce_gt.shift(
            periods=-(pred_idx + 1), freq="60T"
        )
        intersection_y = y_reproduce_gt.index.intersection(y_reproduce_gt_shifted.index)

        y_reproduce_gt_shifted = y_reproduce_gt_shifted.loc[intersection_y]

        itsct_yIdx = [y_reproduce_gt.index.get_loc(item) for item in intersection_y]

        assert len(itsct_yIdx) == len(intersection_y)
        infer_tmp_scaled = infer_tmp_scaled[itsct_yIdx]
        infer_tmp_scaled2 = infer_tmp_scaled2[itsct_yIdx]
        infer_tmp_scaled3 = infer_tmp_scaled3[itsct_yIdx]




        # TODO: Compare2 infer using function
        meta = {
            "is_typhoon": pd.Series(
                index=y_reproduce_gt_shifted.index, data=0, name="is_typhoon"
            )
        }

        from Step2_pre_train_ml import Custom_kfold_CV

        cv = Custom_kfold_CV(cfg)
        X_edited = X_reproduce_tmp.loc[y_reproduce_gt_shifted.index]
        (
            df_debug_compare,
            scores_dict_compare,
            obs_pred_reproduce_compare,
            best_model_compare,
            X_obs_one_feature_predict_compare,
        ) = evaluate_kfoldCV_ML(
            cfg,
            0,
            X_edited[X_edited.columns[:-1]],
            y_reproduce_gt_shifted,
            None,
            None,
            meta,
            cv,
            pd.DataFrame(),
            trained_model=model_reproduce,
        )




        # FIXME: step2 reproduce 결과랑 step4 future1 변환한거랑
        # 입력값, 출력값 차이가 얼마나 되는지 데이터 직접 까보기
        X_obs, y_obs, cv, meta = load_obs_data(cfg)
        (
            df_debug,
            scores_dict,
            obs_pred_reproduce_debug,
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
            trained_model=model_reproduce,
        )













        obs_pred_reproduce_debug = obs_pred_reproduce_debug.loc[
            y_reproduce_gt_shifted.index
        ]

        obs_pred_reproduce_debug_shifted = obs_pred_reproduce_debug.shift(
            periods=-(pred_idx + 1), freq="60T"
        )
        intersection_y = obs_pred_reproduce_debug.index.intersection(
            obs_pred_reproduce_debug_shifted.index
        )
        obs_pred_reproduce_debug_shifted = obs_pred_reproduce_debug_shifted.loc[
            intersection_y
        ]

        obs_pred_reproduce_debug_shifted_infer = (
            obs_pred_reproduce_debug_shifted.filter(like="infer")
        )
        y_reproduce_gt_shifted_debug = y_reproduce_gt_shifted.loc[
            obs_pred_reproduce_debug_shifted_infer.index
        ]

        itsct_yIdx_debug = [
            y_reproduce_gt_shifted.index.get_loc(item)
            for item in obs_pred_reproduce_debug_shifted_infer.index
        ]

        assert (
            sum(
                y_reproduce_gt_shifted_debug.index
                != obs_pred_reproduce_debug_shifted_infer.index
            )
            == 0
        )

        # model output vs gt : OK
        calculate_metrics_regression(  # index추려냈으므로 성능 사알짝 달라질 수 있음
            obs=obs_pred_reproduce_debug_shifted_infer.squeeze(),
            infer=y_reproduce_gt_shifted_debug.squeeze(),
        )

        # 1h model output vs gt : Failed! (very high correlation but low r2)
        calculate_metrics_regression(  # index추려냈으므로 성능 사알짝 달라질 수 있음
            obs=obs_pred_reproduce_debug_shifted_infer.squeeze(),
            # infer=infer_tmp_scaled[itsct_yIdx_debug].squeeze(),
            infer=infer_tmp[itsct_yIdx][itsct_yIdx_debug].squeeze(),
        )
        infer_tmp
        infer_tmp_scaled

        scores = calculate_metrics_regression(
            obs=y_reproduce_gt_shifted, infer=infer_tmp_scaled
        )

        scores2 = calculate_metrics_regression(
            obs=y_reproduce_gt_shifted, infer=infer_tmp_scaled2
        )

        scores3 = calculate_metrics_regression(
            obs=y_reproduce_gt_shifted, infer=infer_tmp_scaled3
        )

        # 시간별로 reproduce하면서 residual_gt, residual_infer, TWH_gt 저장하기

        # record final scores
        df_final.loc[
            y_reproduce_gt_shifted.index, f"residual_gt{pred_idx + 1:02d}"
        ] = y_reproduce_gt_shifted.values
        df_final.loc[
            y_reproduce_gt_shifted.index, f"residual_infer{pred_idx + 1:02d}"
        ] = infer_tmp_scaled
        df_final.loc[
            y_reproduce_gt_shifted.index, f"TWH_gt{pred_idx + 1:02d}"
        ] = gt_TWH.loc[intersection_y].values

        print(f"pred hour {pred_idx + 1} : {scores}")

    df_final.to_csv(
        f"{cfg.meta_save_path}/df_TWHbyPredAIModel_{cfg.station}_{train_or_test}.csv"
    )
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
    cfg_base.meta_save_path = f"data/processed/step4_meta/{cfg_base.exp_name}"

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
    cfg_base.model_name = "lgb"

    cfg_base.save_dir = f"{cfg_base.save_dir}/metrics_finalStep"
    if not os.path.exists(cfg_base.save_dir):
        os.makedirs(cfg_base.save_dir)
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

            cfg = cfg_base.copy()
            for pred_hour_idx, pred_hour in enumerate(cfg.pred_hours):
                cfg.pred_hour = pred_hour
                cfg.pred_hour_decoded = cfg.pred_hours_decoded[pred_hour_idx]
                cfg.model_version = "both_version"

                # if score is exist :
                print(f"\n\n{'=' * 60}")
                print(f"dataset : {dataSet}")
                print(f"station : {cfg.station}")
                print(f"site : {pred_hour}")
                print(f"{'=' * 60}")

                if not os.path.exists(
                    f"{cfg.meta_save_path}/df_TWHbyPredAIModel_{cfg.station}_{dataSet}.csv"
                ):
                    reproduce_using_prediction_readingLog(cfg, roc)

                # ==============================================================
                # draw somethings !!
                # bar graph drawing

                cfg.site = "allSite"
                cfg.pred_feature = "residual"

                df = pd.read_csv(
                    f"{cfg.meta_save_path}/df_TWHbyPredAIModel_{cfg.station}_{dataSet}.csv",
                    index_col="Unnamed: 0",
                )
                df.index = pd.to_datetime(df.index)

                residual_gt = df.filter(like="residual_gt")
                residual_infer = df.filter(like="residual_infer")
                TWH_gt = df.filter(like="TWH_gt")

                for target in ["residual", "TWH"]:
                    rmse_list = []
                    corr_list = []
                    for time_idx in range(24):
                        # FIXME: 수치모델 결과가 너무 안나와서 확인해봐야함.
                        # 이것도 scaler관련 문제려나 ... ??
                        if target == "residual":
                            gt_tmp = residual_gt.filter(like=f"{time_idx + 1 :02d}")
                            infer_tmp = residual_infer.filter(
                                like=f"{time_idx + 1 :02d}"
                            )
                        else:
                            gt_residual = residual_gt.filter(
                                like=f"{time_idx + 1 :02d}"
                            )
                            gt_tmp = TWH_gt.filter(like=f"{time_idx + 1 :02d}")

                            infer_tmp = residual_infer.filter(
                                like=f"{time_idx + 1 :02d}"
                            )
                            infer_tmp += gt_tmp.values - gt_residual.values

                        # remove nan
                        mask = gt_tmp.isna().any(axis=1) | infer_tmp.isna().any(axis=1)

                        # get scores
                        scores = calculate_metrics_regression(
                            obs=gt_tmp.loc[~mask],
                            infer=infer_tmp.loc[~mask],
                        )
                        print(scores)
                        rmse_list.append(scores["rmse"])
                        corr_list.append(scores["corr"])

                    Y_RANGE = {
                        "ap": [-0.1, 5.1],
                        "wh": [-0.1, 1.1],
                        "ws": [-0.1, 3.1],
                        "wp": [-0.1, 2.1],
                        "residual": [-0.1, 0.5],
                    }

                    feature_name_fullname = {
                        "ap": "atmospheric pressure",
                        "wh": "wave height",
                        "ws": "wind speed",
                        "wp": "wave period",
                        "residual": "residual",
                    }

                    x = np.arange(24)
                    x_ticks = x[::4]
                    x_ticks = np.append(x_ticks, 23)
                    xticklabels = [f"{i + 1}h" for i in x_ticks]

                    # 흠 .. kma obs만으로 변환한거랑, 수치모델로 변환한거랑 크게 달라보이진 않음.
                    # 직접 확인해볼것.
                    save_path = (
                        f"{cfg.save_dir}/metrics_timeSeries_{cfg.station}-{cfg.site}"
                        + f"_{target}_pred[{cfg.pred_hour}]_{dataSet}.jpg"
                    )

                    # plot_score_per_prediciton_time_1barGraph(
                    #     x,
                    #     rmse_list,
                    #     corr_list,
                    #     data1_label="AImodel",
                    #     x_ticks=x_ticks,
                    #     xticklabels=xticklabels,
                    #     y_range=Y_RANGE[cfg.pred_feature],
                    #     color_data1="gray",
                    #     y_label1="rmse",
                    #     y_label2="corr",
                    #     ylabel_size=15,
                    #     suptitle=f"{cfg.station} {target}",
                    #     suptitle_size=20,
                    #     save_path=save_path,
                    # )
