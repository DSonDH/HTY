from typing import Union

import os
import sys
import joblib
import pandas as pd
import numpy as np
import argparse

from pathlib import Path
from omegaconf import DictConfig, OmegaConf

from utils import (
    convert_pred_hours,
    get_singleColName_from_multiCol,
    get_ordinary_time_indices,
)
from utils_metrics import calculate_metrics_regression

sys.path.append("/home/sdh/HTY")
from data.recorded_dates import (
    METEO,
    RIVER_HIGH,
    TYPHOON,
    TOHT,
    TYPHOON_NAMES,
    ORDINARY,
)
from Step1_preprocessing_utils import (
    get_typhoon_indices_reading_file,
    get_meteoTsunami_indices,
    get_riverHeight_indices,
    get_TOHT_indices,
)
from Step2_pre_train_ml import load_obs_data, Custom_kfold_CV
from Step2_kfold_cross_validation import evaluate_kfoldCV_ML
from utils_visualize_HTY import (
    draw_time_indices,
    plot_score_per_prediciton_time_2barGraph,
    plot_score_per_prediciton_time_1barGraph,
    draw_time_series_twoData_and_save,
    plot_score_per_prediciton_3barGraph,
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

    cfg.is_step4_predictStep = True  # 중요한 변수임. 이걸로 데이터 쓸데없이 날라가지 않게 제어해야함.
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
        pickle_fileName = f"X_predict_dict_{cfg.station}_{train_or_test}_obsNM.pkl"
    else:
        cfg.do_diff_input = True
        pickle_fileName = f"X_predict_dict_{cfg.station}_{train_or_test}.pkl"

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
                    + f"{cfg.pred_hour}/{feature}/"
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
    cfg.is_step4_predictStep = False  # 중요한 변수임. 이걸로 데이터 쓸데없이 날라가지 않게 제어해야함.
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
        + f"{cfg.pred_hour}/{cfg.pred_feature}/"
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
    idx_original = gt_TWH.index.copy()
    gt_TWH_lag = pd.concat(
        [
            gt_TWH.shift(periods=-pred, freq="60T").add_suffix(f"_future{pred:02d}")
            for pred in range(1, 25)
        ],
        axis=1,  # column이 늘어남
    )
    gt_TWH_lag.loc[idx_original[-1]] = np.nan
    gt_TWH_lag = gt_TWH_lag.loc[idx_original]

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
    gt_TWH_lag = gt_TWH_lag.loc[X_dump.index]

    # remove nan
    mask = np.flatnonzero(~y_reproduce_gt.isna())
    y_reproduce_gt = y_reproduce_gt.iloc[mask]
    X_dump = X_dump.iloc[mask]
    gt_TWH_lag = gt_TWH_lag.iloc[mask]

    # best reproduce model불러와서 결과 확인
    target_reproduce = (
        f"./outputs/log_{cfg.step4.exp_name_reproduce}/{cfg.station}/allSite/0/"
        + f"residual/{cfg.models[0]}_{roc}"
    )
    model_reproduce_path = list((Path(target_reproduce)).glob("**/model_allSite.h5"))[0]
    model_reproduce = joblib.load(model_reproduce_path)

    df_final = pd.DataFrame(index=y_reproduce_gt.index)
    for pred_idx in range(0, 24):
        X_reproduce_tmp = pd.DataFrame(index=X_dump.index, columns=X_reproduce.columns)

        columns_tmp = columns[pred_idx : pred_idx + 7]

        for col in X_reproduce_tmp.columns:
            # lag 몇인지 따라서 col_tmp에서 선택
            idx = columns_reproduce.index(col.split("_")[-1])
            col_from = f"{col.split('_')[0]}_{columns_tmp[idx]}"
            X_reproduce_tmp[col] = X_dump[col_from]

        # X index는 유지하고, 모델 infer결과 칼럼을 future??번으로 설정한다.
        assert (
            len(X_reproduce_tmp.filter(like="residual_lag00").columns) == 0
        ), "residual lag00은 고려 안함!"
        assert (
            X_reproduce_tmp.isna().any(axis=1).sum() == 0
        ), "nan was generated from mysterious source ..."

        # metric calculation
        # 미래의 재현성능이니까, 현재의 재현정답을 shift시킨다.
        step4_gt_shifted = y_reproduce_gt.shift(periods=-(pred_idx + 1), freq="60T")
        intersection_y = y_reproduce_gt.index.intersection(step4_gt_shifted.index)
        step4_gt_shifted = step4_gt_shifted.loc[intersection_y]
        gt_TWH_lag_tmp = gt_TWH_lag.loc[intersection_y]

        X_edit, y_edit, cv, meta = load_obs_data(
            cfg,
            X_replace=X_reproduce_tmp.loc[intersection_y],
            y_replace=step4_gt_shifted,
        )
        (
            df_debug,
            scores_step4,
            obs_infer_step4,
            best_model,
            X_obs_step4,
        ) = evaluate_kfoldCV_ML(
            cfg,
            0,
            X_edit,
            y_edit,
            None,
            None,
            meta,
            cv,
            pd.DataFrame(),
            trained_model=model_reproduce,
        )
        print(f"pred hour {pred_idx + 1} : {scores_step4}")

        # residual_gt, residual_infer, TWH_gt 저장
        # inference 시간대마다 instance수가 달라질 수 있음 : nan으로 남음

        obs_infer_step4_sorted = obs_infer_step4.sort_index()

        # df에 column만 지정하고 대입을 pd.Series로 하면
        # 인덱스 알아서 찾고, 빈데는 nan으로 채워서 새로운 칼럼 생성됨!
        df_final[f"residual_gt{pred_idx + 1:02d}"] = obs_infer_step4[
            obs_infer_step4.filter(like="obs").columns[0]
        ]

        df_final[f"residual_infer{pred_idx + 1:02d}"] = obs_infer_step4[
            obs_infer_step4.filter(like="infer").columns[0]
        ]

        df_final[f"TWH_gt{pred_idx + 1:02d}"] = gt_TWH_lag_tmp[
            gt_TWH_lag_tmp.filter(like=f"_future{pred_idx + 1:02d}").columns[0]
        ]

        assert (
            sum(df_final.sort_index().index != df_final.index) == 0
        ), "time index become distorted somewhere !!"
        # print(f"pred hour {pred_idx + 1} : {scores}")

    df_final.to_csv(
        f"{cfg.meta_save_path}/df_TWHbyPredAIModel_{cfg.station}_{train_or_test}.csv"
    )
    print()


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
    base_exp_name = cfg_base.exp_name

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

                # if score is exist :
                print(f"\n\n{'=' * 60}")
                print(f"!! Step 4 !!")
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
                cfg.exp_name = base_exp_name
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

                for target in [
                    # "TWH",
                    "residual",
                ]:
                    # draw1 : 24시간 별 예측 성능 막대그래프
                    rmse_list = []
                    corr_list = []
                    for time_idx in range(24):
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
                            obs=gt_tmp.loc[~mask].squeeze(),
                            infer=infer_tmp.loc[~mask].squeeze(),
                        )
                        print(scores)
                        rmse_list.append(scores["rmse"] * 100)  # meter to cm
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

                    print(
                        f"{cfg.station} {dataSet} {target} step4 final rmse is {np.mean(rmse_list)}"
                    )
                    print(
                        f"{cfg.station} {dataSet} {target} step4 final corr is {np.mean(corr_list)}"
                    )

                    x = np.arange(24)
                    x_ticks = x[::4]
                    x_ticks = np.append(x_ticks, 23)
                    xticklabels = [f"{i + 1}h" for i in x_ticks]
                    save_path = (
                        f"{cfg.save_dir}/metrics_timeSeries_{cfg.station}-allSite"
                        + f"_{target}_pred[range(1_24_1)]_{dataSet}.jpg"
                    )

                    plot_score_per_prediciton_time_1barGraph(
                        x,
                        rmse_list,
                        corr_list,
                        data1_label="AImodel",
                        x_ticks=x_ticks,
                        xticklabels=xticklabels,
                        y_range=Y_RANGE[cfg.pred_feature],
                        color_data1="gray",
                        y_label1="rmse",
                        y_label2="corr",
                        ylabel_size=15,
                        suptitle=f"{cfg.station} {target}",
                        suptitle_size=20,
                        save_path=save_path,
                    )

                    for flag in ["typhoon", "meteo", "riverHeight", "TOHT", "ordinary"]:
                        if not os.path.exists(f"{cfg.save_dir}/timeSeriesPlot/{flag}"):
                            os.makedirs(f"{cfg.save_dir}/timeSeriesPlot/{flag}")

                    indices_typhoon = get_typhoon_indices_reading_file()
                    indices_meteo = get_meteoTsunami_indices()
                    indices_river = get_riverHeight_indices()
                    indices_TOHT = get_TOHT_indices()
                    indices_ordinary = get_ordinary_time_indices(
                        "2013-01-01",
                        "2023-01-01",
                        exclude_events=[TYPHOON, METEO, TOHT, RIVER_HIGH],
                    )

                    # ===========================================================
                    # for each typhoon time, calc scores
                    # !!!! train, test set merged !!!!

                    theOtherSet = "trainSet" if dataSet == "testSet" else "testSet"
                    df_otherSet = pd.read_csv(
                        f"{cfg.meta_save_path}/df_TWHbyPredAIModel_{cfg.station}_{theOtherSet}.csv",
                        index_col="Unnamed: 0",
                    )
                    df_otherSet.index = pd.to_datetime(df_otherSet.index)

                    # merge into whole dataset
                    df_whole = pd.concat([df, df_otherSet], axis=0)
                    df_whole.sort_index(inplace=True)

                    itsct_typhoon_whole = df_whole.index.intersection(indices_typhoon)
                    itsct_meteo_whole = df_whole.index.intersection(indices_meteo)
                    itsct_river_whole = df_whole.index.intersection(indices_river)
                    itsct_TOHT_whole = df_whole.index.intersection(indices_TOHT)
                    itsct_ordinary_whole = df_whole.index.intersection(indices_ordinary)

                    residual_gt_whole = df_whole.filter(like="residual_gt")
                    residual_infer_whole = df_whole.filter(like="residual_infer")
                    TWH_gt_whole = df_whole.filter(like="TWH_gt")

                    # read MOHID data
                    timeSeries_mohid = pd.read_csv(
                        "data/수치모델/processed/processed_tide_from_MOHID_allStations.csv",
                        index_col="Unnamed: 0",
                    ).filter(like=cfg.station)
                    timeSeries_mohid.index = pd.to_datetime(timeSeries_mohid.index)
                    timeSeries_mohid.rename(
                        columns={cfg.station: "mohid"}, inplace=True
                    )

                    y_mohid_future = pd.concat(
                        [
                            timeSeries_mohid.shift(
                                periods=-pred, freq="60T"
                            ).add_suffix(
                                f"_future{pred:02d}"
                            )  # 미래의 정보를 현재로
                            for pred in range(1, 25)
                        ],
                        axis=1,  # column이 늘어남
                    )
                    itsct_mohid_future = y_mohid_future.index.intersection(
                        timeSeries_mohid.index
                    )
                    y_mohid_future = y_mohid_future.loc[itsct_mohid_future]

                    # # 천문조를 더할거냐 말거냐를 처리해줘야함 !
                    # # MOHID는 이미 천문조 더할걸 가정한 값이므로,
                    # # residual 분석단계라면 천문조 빼줘야함.
                    # itsct_mohid_ai = y_mohid_future.index.intersection(
                    #     residual_gt_whole.index
                    # )
                    # TWH_gt_whole = TWH_gt_whole.loc[itsct_mohid_ai]
                    # residual_gt_whole = residual_gt_whole.loc[itsct_mohid_ai]
                    # residual_infer_whole = residual_infer_whole.loc[itsct_mohid_ai]
                    # y_mohid_future = y_mohid_future.loc[itsct_mohid_ai]

                    # timeSeries_tideAstro_whole = TWH_gt_whole.copy()
                    # timeSeries_tideAstro_whole[:] = (
                    #     TWH_gt_whole.values - residual_gt_whole.values
                    # )

                    # if target == "residual":
                    #     timeSeries_gt_whole = residual_gt_whole.copy()
                    #     timeSeries_infer_whole = residual_infer_whole.copy()
                    #     y_mohid_future[:] = (
                    #         y_mohid_future.values - timeSeries_tideAstro_whole.values
                    #     )
                    # else:
                    #     timeSeries_gt_whole = TWH_gt_whole.copy()

                    #     timeSeries_infer_whole = residual_infer_whole.copy()
                    #     timeSeries_infer_whole[:] = (
                    #         timeSeries_infer_whole.values
                    #         + timeSeries_tideAstro_whole.values
                    #     )

                    # # final 그림
                    # for event_name, event_name_kor, event in zip(
                    #     ["TYPHOON", "METEO", "TOHT", "RIVER_HIGH", "ORDINARY"],
                    #     ["태풍", "기상해일", "백중사리", "강수위", "평상시"],
                    #     [TYPHOON, METEO, TOHT, RIVER_HIGH, ORDINARY],
                    # ):
                    #     if event_name == "RIVER_HIGH" and cfg.station != "Janghang":
                    #         continue

                    #     infos = {}
                    #     # event 모두 통째로 보는게 아니라, 개개 사건별로 보는것이므로,
                    #     # 다시 시기를 일일이 불러와서 계산하는것임.
                    #     for i, (t1, t2) in enumerate(event):
                    #         year = t1.split("-")[0]

                    #         if event == TYPHOON:
                    #             name = f"{TYPHOON_NAMES[i]}({year})"
                    #         elif event == METEO:
                    #             name = f"기상해일({year})"
                    #         elif event == TOHT:
                    #             name = f"백중사리({year})"
                    #         elif event == RIVER_HIGH:
                    #             name = f"강수위({year})"
                    #         elif event == ORDINARY:
                    #             name = f"평상시({year})"

                    #         indices = pd.date_range(t1, t2, freq="60T")

                    #         itsct = y_mohid_future.index.intersection(indices)

                    #         if len(itsct) == 0:
                    #             continue

                    #         gt = timeSeries_gt_whole.loc[itsct]
                    #         infer = timeSeries_infer_whole.loc[itsct]
                    #         mohid = y_mohid_future.loc[itsct]
                    #         astro = timeSeries_tideAstro_whole.loc[itsct]

                    #         mask = (
                    #             gt.isna().any(axis=1)
                    #             | infer.isna().any(axis=1)
                    #             | mohid.isna().any(axis=1)
                    #             | astro.isna().any(axis=1)
                    #         )

                    #         if len(gt) == sum(mask):  # all data includes nan
                    #             continue

                    #         score_gt_ai = calculate_metrics_regression(
                    #             obs=gt[~mask], infer=infer[~mask]
                    #         )
                    #         score_gt_mohid = calculate_metrics_regression(
                    #             obs=gt[~mask], infer=mohid[~mask]
                    #         )
                    #         score_gt_astro = calculate_metrics_regression(
                    #             obs=TWH_gt_whole.loc[itsct][~mask], infer=astro[~mask]
                    #         )

                    #         infos.update(
                    #             {
                    #                 name: [
                    #                     score_gt_ai["rmse"],
                    #                     score_gt_mohid["rmse"],
                    #                     score_gt_astro["rmse"],
                    #                 ]
                    #             }
                    #         )

                    #     x = np.arange(len(infos))
                    #     x_ticks = x
                    #     xticklabels = list(infos.keys())
                    #     rmses_ai = [val1 for val1, _, _ in infos.values()]
                    #     rmses_mohid = [val2 for _, val2, _ in infos.values()]
                    #     rmses_astro = [val3 for _, _, val3 in infos.values()]

                    #     # sort ascending years
                    #     sort_idx = np.argsort(
                    #         [int(item[-5:-1]) for item in list(infos.keys())]
                    #     )
                    #     xticklabels = [xticklabels[idx] for idx in sort_idx]
                    #     rmses_ai = [rmses_ai[idx] for idx in sort_idx]
                    #     rmses_mohid = [rmses_mohid[idx] for idx in sort_idx]
                    #     rmses_astro = [rmses_astro[idx] for idx in sort_idx]

                    #     save_path = (
                    #         f"/home/sdh/HTY/results/step4/"
                    #         + f"final_scores_{event_name}_{cfg.station}_{target}.jpg"
                    #     )

                    #     plot_score_per_prediciton_3barGraph(
                    #         x,
                    #         np.array(rmses_ai) * 100,
                    #         np.array(rmses_mohid) * 100,
                    #         np.array(rmses_astro) * 100,
                    #         figsize=(12, 7),
                    #         data1_label="AI",
                    #         data2_label="MOHID",
                    #         data3_label="ASTRO",
                    #         x_ticks=x_ticks,
                    #         xticklabels=xticklabels,
                    #         xtick_fontsize=15,
                    #         xtick_rotation=90,
                    #         ytick_fontsize=15,
                    #         y_range=[0, 1.0],
                    #         color1="navajowhite",
                    #         color2="silver",
                    #         color3="lavender",
                    #         bar_width=0.2,
                    #         annotate_fontsize=12,
                    #         ylabel="RMSE (cm)",
                    #         ylabel_size=20,
                    #         legend_fontsize=15,
                    #         legend_loc="center left",
                    #         suptitle=f"{cfg.station} {event_name_kor}",
                    #         suptitle_size=20,
                    #         save_path=save_path,
                    #     )
                    #     # print(infos)

                    # draw 24h prediction instances
                    # ===========================================================
                    if target == "residual":
                        timeSeries_gt = residual_gt.copy()
                        timeSeries_infer = residual_infer.copy()
                        timeSeries_tideAstro = None
                    else:
                        timeSeries_gt = TWH_gt.copy()
                        timeSeries_tideAstro = TWH_gt.copy()
                        timeSeries_tideAstro[:] = TWH_gt.values - residual_gt.values

                        timeSeries_infer = residual_infer.copy()
                        timeSeries_infer[:] = (
                            timeSeries_infer.values + timeSeries_tideAstro.values
                        )

                    itsct_typhoon = timeSeries_gt.index.intersection(indices_typhoon)
                    itsct_meteo = timeSeries_gt.index.intersection(indices_meteo)
                    itsct_river = timeSeries_gt.index.intersection(indices_river)
                    itsct_TOHT = timeSeries_gt.index.intersection(indices_TOHT)
                    itsct_ordinary = timeSeries_gt.index.intersection(indices_ordinary)

                    x = np.arange(24)
                    x_ticks = x[::4]
                    x_ticks = np.append(x_ticks, 23)
                    xticklabels = [f"{i + 1}h" for i in x_ticks]
                    for event_name, itsct_event in zip(
                        ["typhoon", "meteo", "riverHeight", "TOHT", "ordinary"],
                        [
                            itsct_typhoon,
                            itsct_meteo,
                            itsct_river,
                            itsct_TOHT,
                            itsct_ordinary,
                        ],
                    ):
                        if event_name == "RIVER_HIGH" and cfg.station != "Janghang":
                            continue

                        draw_time_indices(
                            cfg,
                            event_name,
                            timeSeries_gt.loc[itsct_event],
                            timeSeries_infer.loc[itsct_event],
                            target,
                            dataSet,
                            time_idx,
                            x,
                            x_ticks,
                            xticklabels,
                            tide_astronomical=timeSeries_tideAstro
                            if target == "TWH"
                            else None,
                        )
