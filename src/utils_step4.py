from typing import Union, Dict, List
import os
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from omegaconf import DictConfig, OmegaConf
from utils_metrics import calculate_metrics_regression
from utils_visualize import (
    plot_2barGraph,
    plot_score_per_prediciton_4barGraph,
    draw_time_series_data_and_save,
    draw_time_series_data_as_twinX_and_save,
    plot_model_out_with_obs_paper_version,
    plot_model_out_with_obs_paper_version_janghang_riverHeight,
)
from utils import get_intersection_fill_nan

from utils_load_data import preprocess_obs_data
from utils_train import pipeline_ML_kfoldCV
from utils_preprocess import (
    get_typhoon_indices_reading_file,
    get_meteoTsunami_indices,
    get_riverHeight_indices,
    get_TOHT_indices,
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

    cfg.is_step4_predictStep = (
        True  # 중요한 변수임. 이걸로 데이터 쓸데없이 날라가지 않게 제어해야함.
    )
    processed_obs_Xy_path = cfg.processed_obs_Xy_path

    pred_feature_list = ["ap", "wh", "ws", "residual"]
    if cfg.station == "Janghang":
        pred_feature_list.append("riverHeight")

    cfg.is_timeseries_forecast = True
    cfg.processed_obs_Xy_path = (
        f"{processed_obs_Xy_path}/{cfg.station}_"
        + f"{cfg.data_obs_suffix}_predict_TyphoonV2.pkl"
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
            cfg.infer_feature = feature
            cfg.infer_features = feature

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
                    + f"{cfg.infer_hour}/{feature}/"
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
                X_obs, y_obs, cv, meta = preprocess_obs_data(cfg)
                (
                    df_debug,
                    scores_dict,
                    obs_pred_allCV,
                    best_model,
                    X_obs_one_feature_predict,
                ) = pipeline_ML_kfoldCV(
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
    cfg.is_step4_predictStep = (
        False  # 중요한 변수임. 이걸로 데이터 쓸데없이 날라가지 않게 제어해야함.
    )
    cfg.is_timeseries_forecast = False
    cfg.do_diff_input = False
    cfg.exp_name = cfg.step4.exp_name_reproduce
    cfg.processed_obs_Xy_path = (
        f"{processed_obs_Xy_path}/{cfg.station}_"
        + f"{cfg.data_obs_suffix}_reproduce_TyphoonV2.pkl"
    )
    sites = ["allSite"]
    cfg.sites = sites
    cfg.site = sites[0]
    cfg.infer_feature = "residual"
    cfg.infer_hour = 0

    target_predict = (
        f"./outputs/log_{cfg.step4.exp_name_reproduce}/{cfg.station}/{cfg.site}/"
        + f"{cfg.infer_hour}/{cfg.infer_feature}/"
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
        f"{processed_obs_Xy_path}/{cfg.station}_{cfg.data_obs_suffix}_reproduce_TyphoonV2.pkl"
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

            # 수치모델로 덮어쓰는 옵션이면 원하는 예측 시간대 선택해서 덮어씌우기
            if "replaceObs2NM" in cfg.exp_name_step4:
                data = replace_yhat_with_NM(cfg, data.copy(), when_NM_replace_AIpred)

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
                # FIXME : 실수로 통영 KHOA3개 특징 이지만 ws는 거지같아서 -1로 넣기로 했고
                # 다른 특징의 KHOA예측모델을 만들었어야하는데 빼먹었엇네 ...
                # 일단 0으로 해도 성능상에 문제는 없다는게 보고서 만들면서 알게됬으니
                # 일단은 KHOA값 0으로 넣고 현업화 하자 ...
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
    print(f"\n {cfg.station} {train_or_test} step4 final prediction score !!!!")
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

        X_edit, y_edit, cv, meta = preprocess_obs_data(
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
        ) = pipeline_ML_kfoldCV(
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
        f"{cfg.meta_save_path}/df_TWHbyPredAIModel_{cfg.station}_{train_or_test}.csv",
        encoding="euc-kr",
    )


def calc_24h_avg_rmse_corr(
    gt: pd.DataFrame,
    infer: pd.DataFrame,
):
    """gt, infer는 cm단위로 서로 동일해야함 !!!"""

    rmse_list = []
    corr_list = []
    for time_idx in range(24):
        # select one prediction time
        gt_tmp = gt.filter(like=f"{time_idx + 1 :02d}")
        infer_tmp = infer.filter(like=f"{time_idx + 1 :02d}")

        # remove nan
        mask_gt_infer = gt_tmp.isna().any(axis=1) | infer_tmp.isna().any(axis=1)

        # get scores
        scores = calculate_metrics_regression(
            obs=gt_tmp.loc[~mask_gt_infer].squeeze(),
            infer=infer_tmp.loc[~mask_gt_infer].squeeze(),
        )

        rmse_list.append(scores["rmse"])
        corr_list.append(scores["corr"])

    return rmse_list, corr_list


def record_scores_with_obs_infer_mohid_kma(
    cfg: OmegaConf,
    df_record: pd.DataFrame,
    dataSet: str,
    target: str,
    residual_gt,
    residual_infer,
    twh_gt,
    y_mohid_future,
    y_kma_future,
) -> pd.DataFrame:
    # meter to cm
    residual_gt *= 100
    residual_infer *= 100
    twh_gt *= 100
    y_mohid_future *= 100
    y_kma_future *= 100

    astro = twh_gt.copy()
    astro[:] = twh_gt.values - residual_gt.values

    # 각 조합별로 intersection구해서 24시 평균 성능 계산하기

    # gt infer
    rmse_list_gtInfer, corr_list_gtInfer = calc_24h_avg_rmse_corr(
        residual_gt, residual_infer
    )
    df_record.loc[len(df_record)] = [
        f"{cfg.station}-{dataSet}-{target}_gtInfer",
        np.mean(rmse_list_gtInfer),
        np.mean(corr_list_gtInfer),
    ]

    # gt astro
    rmse_list_gtAstro, corr_list_gtAstro = calc_24h_avg_rmse_corr(twh_gt, astro)
    df_record.loc[len(df_record)] = [
        f"{cfg.station}-{dataSet}-{target}_gtAstro",
        np.mean(rmse_list_gtAstro),
        np.mean(corr_list_gtAstro),
    ]

    # ==========================================================================
    # gt infer mohid 교집합
    itsct_mohid = residual_gt.index.intersection(y_mohid_future.index)
    residual_gt_v2 = residual_gt.loc[itsct_mohid]
    residual_infer_v2 = residual_infer.loc[itsct_mohid]
    twh_gt_v2 = twh_gt.loc[itsct_mohid]
    astro_v2 = astro.loc[itsct_mohid]
    y_mohid_future_v2 = y_mohid_future.loc[itsct_mohid]

    # gt infer
    rmse_list_mohidTime_gtInfer, corr_list_mohidTime_gtInfer = calc_24h_avg_rmse_corr(
        residual_gt_v2, residual_infer_v2
    )
    df_record.loc[len(df_record)] = [
        f"{cfg.station}-{dataSet}-{target}_mohidTime_gtInfer",
        np.mean(rmse_list_mohidTime_gtInfer),
        np.mean(corr_list_mohidTime_gtInfer),
    ]

    # gt astro
    rmse_list_mohidTime_gtAstro, corr_list_mohidTime_gtAstro = calc_24h_avg_rmse_corr(
        twh_gt_v2, astro_v2
    )
    df_record.loc[len(df_record)] = [
        f"{cfg.station}-{dataSet}-{target}_mohidTime_gtAstro",
        np.mean(rmse_list_mohidTime_gtAstro),
        np.mean(corr_list_mohidTime_gtAstro),
    ]

    # gt mohid
    rmse_list_mohidTime_gtMOHID, corr_list_mohidTime_gtMOHID = calc_24h_avg_rmse_corr(
        twh_gt_v2, y_mohid_future_v2
    )
    df_record.loc[len(df_record)] = [
        f"{cfg.station}-{dataSet}-{target}_mohidTime_gtMOHID",
        np.mean(rmse_list_mohidTime_gtMOHID),
        np.mean(corr_list_mohidTime_gtMOHID),
    ]

    # ==========================================================================
    # gt infer mohid kma 교집합
    itsct_kma = y_kma_future.index.intersection(itsct_mohid)
    residual_gt_v3 = residual_gt.loc[itsct_kma]
    residual_infer_v3 = residual_infer.loc[itsct_kma]
    twh_gt_v3 = twh_gt.loc[itsct_kma]
    astro_v3 = astro.loc[itsct_kma]
    y_mohid_future_v3 = y_mohid_future.loc[itsct_kma]
    y_kma_future_v3 = y_kma_future.loc[itsct_kma]

    # gt infer
    rmse_list_kmaTime_gtInfer, corr_list_kmaTime_gtInfer = calc_24h_avg_rmse_corr(
        residual_gt_v3, residual_infer_v3
    )
    df_record.loc[len(df_record)] = [
        f"{cfg.station}-{dataSet}-{target}_kmaTime_gtInfer",
        np.mean(rmse_list_kmaTime_gtInfer),
        np.mean(corr_list_kmaTime_gtInfer),
    ]

    # gt astro
    rmse_list_kmaTime_gtAstro, corr_list_kmaTime_gtAstro = calc_24h_avg_rmse_corr(
        twh_gt_v3, astro_v3
    )
    df_record.loc[len(df_record)] = [
        f"{cfg.station}-{dataSet}-{target}_kmaTime_gtAstro",
        np.mean(rmse_list_kmaTime_gtAstro),
        np.mean(corr_list_kmaTime_gtAstro),
    ]

    # gt mohid
    rmse_list_kmaTime_gtMOHID, corr_list_kmaTime_gtMOHID = calc_24h_avg_rmse_corr(
        twh_gt_v3, y_mohid_future_v3
    )
    df_record.loc[len(df_record)] = [
        f"{cfg.station}-{dataSet}-{target}_kmaTime_gtMOHID",
        np.mean(rmse_list_kmaTime_gtMOHID),
        np.mean(corr_list_kmaTime_gtMOHID),
    ]

    # gt kma
    rmse_list_kmaTime_gtKMA, corr_list_kmaTime_gtKMA = calc_24h_avg_rmse_corr(
        twh_gt_v3, y_kma_future_v3
    )
    df_record.loc[len(df_record)] = [
        f"{cfg.station}-{dataSet}-{target}_kmaTime_gtKMA",
        np.mean(rmse_list_kmaTime_gtKMA),
        np.mean(corr_list_kmaTime_gtKMA),
    ]

    return df_record, rmse_list_gtInfer, corr_list_gtInfer


def get_selected_time_from_2d_df(
    data_other: pd.DataFrame,
    initial_time: pd.DatetimeIndex,
    initial_time2_2_or_None: pd.DatetimeIndex,
    initial_time3_2_or_None: pd.DatetimeIndex,
    nonOverlap_12: float,
    nonOverlap_23: float,
) -> pd.Series:
    seq_other1 = data_other.loc[initial_time]

    seq_other1_2 = None
    seq_other1_3 = None
    if initial_time2_2_or_None is not None:
        seq_other1_2 = data_other.loc[initial_time2_2_or_None]
        seq_other1 = seq_other1[: int(nonOverlap_12)]

    if initial_time3_2_or_None is not None:
        seq_other1_3 = data_other.loc[initial_time3_2_or_None]
        seq_other1_2 = seq_other1_2[: int(nonOverlap_23)]

    data_other1_edited = pd.concat([seq_other1, seq_other1_2, seq_other1_3])
    return data_other1_edited


def get_nearest_time_or_None(df: pd.DataFrame, criteria_time: pd.Timestamp):
    # initial_time2의 과거로 23시간 까지 먼저 찾고, 미래로 23시간까지 찾기
    if criteria_time in df.index:
        return criteria_time

    # 과거 23시간 찾기
    for i in range(1, 24):
        time_tmp = criteria_time - pd.Timedelta(f"-{i}H")
        if time_tmp in df.index:
            return time_tmp

    # 미래 23시간 찾기
    for i in range(1, 24):
        time_tmp = criteria_time - pd.Timedelta(f"+{i}H")
        if time_tmp in df.index:
            return time_tmp

    return None


def draw_time_indices_obs_pred_and_others_reportVersion(
    cfg,
    flag,
    timeSeries_gt_residual,
    timeSeries_infer_residual,
    timeSeries_gt_twh,
    timeSeries_infer_twh,
    target,
    dataSet_name,
    obs: pd.DataFrame = None,
    tide_astronomical: pd.DataFrame = None,
    y_mohid_future: pd.DataFrame = None,
    timeSeries_kma: pd.DataFrame = None,
):
    before_time = None

    if flag == "ordinary":
        timeSeries_gt_residual = timeSeries_gt_residual[::100]
        timeSeries_infer_residual = timeSeries_infer_residual[::100]
        timeSeries_gt_twh = timeSeries_gt_twh[::100]
        timeSeries_infer_twh = timeSeries_infer_twh[::100]

    # draw for each time index!
    for i, time_idx in enumerate(timeSeries_gt_residual.index):
        # 인접한 시간 너무 많이 뽑아봤자 안보니깐 추출 간격 줄임.
        # i 인덱스가 아니라 실제 시간 기준으로 걸러야 뜨문뜨문 시간대에 자료를 안날리게 됨.
        if before_time is not None and time_idx - before_time < pd.Timedelta("4H"):
            continue

        flag_kor_dict = {
            "TOHT": "백중사리",
            "typhoon": "태풍기간",
            "meteo": "기상해일",
            "riverHeight": "강수위",
            "ordinary": "평상시",
        }

        flag_kor = flag_kor_dict[flag]

        # bgk's order : 3일 씩 묶어서 그리라고 함
        # 적당히 3일 간격 내에 있는 자료들 추리고,
        # 처음 인덱스에서 24시간 뒤에 자료가 있으면 쓰고,
        # 없으면 근처의 자료를 (앞, 뒤 모두 고려해야함)
        # 이를 하나의 시계열로 합쳐서 그린다
        init_t = time_idx
        init_t2 = init_t + pd.Timedelta("24H")
        init_t3 = init_t2 + pd.Timedelta("24H")

        init_t2_2 = get_nearest_time_or_None(timeSeries_gt_residual, init_t2)
        init_t3_2 = get_nearest_time_or_None(timeSeries_gt_residual, init_t3)

        # get sequences
        seq1_gt_residual = timeSeries_gt_residual.loc[init_t]
        seq1_infer_residual = timeSeries_infer_residual.loc[init_t]
        seq1_gt_twh = timeSeries_gt_twh.loc[init_t]
        seq1_infer_twh = timeSeries_infer_twh.loc[init_t]

        if init_t2_2 is not None:
            noOverlap12 = (init_t2_2 - init_t) / pd.Timedelta("1H")
            seq2_gt_residual = timeSeries_gt_residual.loc[init_t2_2]
            seq2_infer_residual = timeSeries_infer_residual.loc[init_t2_2]
            seq2_gt_twh = timeSeries_gt_twh.loc[init_t2_2]
            seq2_infer_twh = timeSeries_infer_twh.loc[init_t2_2]

            seq1_gt_residual = seq1_gt_residual[: int(noOverlap12)]
            seq1_infer_residual = seq1_infer_residual[: int(noOverlap12)]
            seq1_gt_twh = seq1_gt_twh[: int(noOverlap12)]
            seq1_infer_twh = seq1_infer_twh[: int(noOverlap12)]
        else:
            noOverlap12 = None
            seq2_gt_residual = None
            seq2_infer_residual = None
            seq2_gt_twh = None
            seq2_infer_twh = None

        if init_t3_2 is not None and seq2_gt_residual is not None:
            # initialtime2가 어디에 세팅될지에 따라서 seq2의 overlap도 달라져야함
            noOverlap23 = (init_t3_2 - init_t2_2) / pd.Timedelta("1H")
            seq3_gt_residual = timeSeries_gt_residual.loc[init_t3_2]
            seq3_infer_residual = timeSeries_infer_residual.loc[init_t3_2]
            seq3_gt_twh = timeSeries_gt_twh.loc[init_t3_2]
            seq3_infer_twh = timeSeries_infer_twh.loc[init_t3_2]

            seq2_gt_residual = seq2_gt_residual[: int(noOverlap23)]
            seq2_infer_residual = seq2_infer_residual[: int(noOverlap23)]
            seq2_gt_twh = seq2_gt_twh[: int(noOverlap23)]
            seq2_infer_twh = seq2_infer_twh[: int(noOverlap23)]
        else:
            noOverlap23 = None
            seq3_gt_residual = None
            seq3_infer_residual = None
            seq3_gt_twh = None
            seq3_infer_twh = None

        gt_twh_merged = pd.concat([seq1_gt_twh, seq2_gt_twh, seq3_gt_twh])
        infer_twh_merged = pd.concat([seq1_infer_twh, seq2_infer_twh, seq3_infer_twh])
        gt_residual_merged = pd.concat(
            [seq1_gt_residual, seq2_gt_residual, seq3_gt_residual]
        )
        infer_residual_merged = pd.concat(
            [seq1_infer_residual, seq2_infer_residual, seq3_infer_residual]
        )

        toi_merged = pd.date_range(
            init_t,
            init_t + len(gt_residual_merged) * pd.Timedelta("1h"),
            freq="1h",
            inclusive="left",
        )
        # note about inclusive="right"
        # !!! 1시간 뒤 정보를 가진 아이들이었으므로, initial_time을 가지면 안됬었음!
        # 1시간 뒤가 아니라 n시간 뒤 였으면, 더 복잡한 처리를 해야했음

        x = np.arange(len(gt_residual_merged))
        itv = len(gt_residual_merged) // 3
        x_ticks = x[::itv]
        if x[-1] - x_ticks[-1] > itv // 2:  # tick 너무 가까이 잡으면 글씨 곂침
            x_ticks = np.append(x_ticks, x[-2])
        # FIXME 하드코딩 : 1시간 뒤부터 예측했므로, 시간 맞추기 위해서 하드코딩함
        xticklabels = toi_merged[x_ticks] + pd.Timedelta("1h")

        # convert m to cm
        gt_twh_merged_in_cm = gt_twh_merged * 100
        infer_twh_merged_in_cm = infer_twh_merged * 100
        gt_residual_merged_in_cm = gt_residual_merged * 100
        infer_residual_merged_in_cm = infer_residual_merged * 100

        if target == "residual":
            target_kor = "조위잔차"
        elif target == "TWH":
            target_kor = "총수위"

        # 예측천문조, 기상청해일고 함께 그릴 준비
        data_other1 = None
        label_other_name1 = None
        data_other2 = None
        label_other_name2 = None

        legend_ncols = 2
        if tide_astronomical is not None:
            tide_astronomical_in_cm = tide_astronomical * 100
            itsct2 = timeSeries_gt_residual.index.intersection(
                tide_astronomical_in_cm.index
            )
            tide_astronomical_in_cm = tide_astronomical_in_cm.loc[itsct2]
            data_other1 = get_intersection_fill_nan(tide_astronomical_in_cm, toi_merged)
            legend_ncols += 1
            label_other_name1 = "예측천문조"

        if timeSeries_kma is not None:
            itsct1 = timeSeries_kma.index.intersection(timeSeries_gt_residual.index)
            itsct2 = itsct1.intersection(tide_astronomical.index)
            timeSeries_kma_in_cm = timeSeries_kma.loc[itsct2] * 100

            data_other2 = get_intersection_fill_nan(timeSeries_kma_in_cm, toi_merged)
            legend_ncols += 1
            label_other_name2 = "기상청해일고"

        if tide_astronomical is not None or timeSeries_kma is not None:
            timeSeries_gt_residual = timeSeries_gt_residual.loc[itsct2]
            timeSeries_infer_residual = timeSeries_infer_residual.loc[itsct2]

        # mohid 그리기위한 전처리
        if y_mohid_future is not None and time_idx in y_mohid_future.index:
            mohid_in_cm = y_mohid_future.loc[time_idx] * 100

            if target == "residual" and tide_astronomical is not None:
                mohid_in_cm -= tide_astronomical_in_cm.loc[time_idx].values

            legend_ncols += 1
            label_other_name3 = "MOHID"
        else:
            mohid_in_cm = None
            label_other_name3 = None

        # 예측천문조 2차원으로 접힘거 중에서 필요한것만 뽑아서 1d로 만들기
        data_other1_edited = None
        if data_other1 is not None and target != "residual":
            data_other1_edited = get_selected_time_from_2d_df(
                data_other1, init_t, init_t2_2, init_t3_2, noOverlap12, noOverlap23
            )

        data_other2_edited = None
        if data_other2 is not None:
            data_other2_edited = get_selected_time_from_2d_df(
                data_other2, init_t, init_t2_2, init_t3_2, noOverlap12, noOverlap23
            )

        if cfg.station == "Janghang" and flag == "riverHeight":
            riverHeight = obs.filter(like="riverHeight")
            riverHeight1_edited = (
                get_selected_time_from_2d_df(
                    riverHeight.filter(like="riverHeight1"),
                    init_t,
                    init_t2_2,
                    init_t3_2,
                    noOverlap12,
                    noOverlap23,
                )
                * 100
            )
            riverHeight2_edited = (
                get_selected_time_from_2d_df(
                    riverHeight.filter(like="riverHeight2"),
                    init_t,
                    init_t2_2,
                    init_t3_2,
                    noOverlap12,
                    noOverlap23,
                )
                * 100
            )

        ws = obs.filter(like="ws-buoyKMA1")
        ws_edited = get_selected_time_from_2d_df(
            ws, init_t, init_t2_2, init_t3_2, noOverlap12, noOverlap23
        )

        wh = obs.filter(like="wh-buoyKMA1")
        wh_edited = (
            get_selected_time_from_2d_df(
                wh, init_t, init_t2_2, init_t3_2, noOverlap12, noOverlap23
            )
            * 100
        )

        ap = obs.filter(like="ap-buoyKMA1")
        ap_edited = get_selected_time_from_2d_df(
            ap, init_t, init_t2_2, init_t3_2, noOverlap12, noOverlap23
        )

        y_range_tide = [-100, 710]
        y_range_wh = [0, None]
        y_range_ws = [0, None]
        y_range_ap = None  # [950, 1050]

        save_path = (
            f"{cfg.save_dir}/timeSeriesPlot/{flag}/timeSeries_{flag}"
            + f"_{cfg.station}-{cfg.site}_{target}"
            + f"_pred[{cfg.infer_hour}]_{dataSet_name}_{time_idx}.jpg"
        )

        if cfg.station == "Janghang" and flag == "riverHeight":
            plot_model_out_with_obs_paper_version_janghang_riverHeight(
                gt_twh_merged_in_cm,
                infer_twh_merged_in_cm,
                gt_residual_merged_in_cm,
                infer_residual_merged_in_cm,
                figsize=(9, 6),
                x=x,
                x_ticks=x_ticks,
                xticklabels=xticklabels,
                xtick_rotation=0,
                title=f"{cfg.station}_{time_idx} {flag_kor}\n\n",
                y_range_tide=y_range_tide,
                y_range_riverHeight1=[0, None],
                y_range_riverHeight2=[0, None],
                label_name1=f"{target}_obs",
                label_name2=f"{target}_AI",
                label_fontsize=10,
                data_riverHeight1=riverHeight1_edited,
                data_riverHeight2=riverHeight2_edited,
                legend_bbox_to_anchor=(0.5, 1.1),
                legend_ncols=legend_ncols,
                legend_loc="center",
                legend_fontsize=10,
                save_path=save_path,
            )

        else:
            plot_model_out_with_obs_paper_version(
                gt_twh_merged_in_cm,
                infer_twh_merged_in_cm,
                gt_residual_merged_in_cm,
                infer_residual_merged_in_cm,
                figsize=(9, 6),
                x=x,
                x_ticks=x_ticks,
                xticklabels=xticklabels,
                xtick_rotation=0,
                title=f"{cfg.station}_{time_idx} {flag_kor}\n\n",
                y_range_tide=y_range_tide,
                y_range_wh=y_range_wh,
                y_range_ws=y_range_ws,
                y_range_ap=y_range_ap,
                label_fontsize=10,
                data_ws=ws_edited,
                data_wh=wh_edited,
                data_ap=ap_edited,
                legend_bbox_to_anchor=(0.5, 1.1),
                legend_ncols=legend_ncols,
                legend_loc="center",
                legend_fontsize=10,
                save_path=save_path,
            )

        before_time = time_idx


def draw_time_indices_obs_pred_and_others_presentationVer(
    cfg,
    flag,
    timeSeries_gt,
    timeSeries_infer,
    target,
    dataSet,
    time_idx,
    x,
    x_ticks,
    xticklabels,
    y_mohid_future: pd.DataFrame = None,
    tide_astronomical: pd.DataFrame = None,
    timeSeries_kma: pd.DataFrame = None,
    obs: pd.DataFrame = None,
):
    before_time = None

    if flag == "ordinary":
        timeSeries_gt = timeSeries_gt[::100]
        timeSeries_infer = timeSeries_infer[::100]

    legend_ncols = 2
    if target == "TWH":
        if tide_astronomical is not None:
            tide_astronomical_in_cm = tide_astronomical * 100
            itsct2 = timeSeries_gt.index.intersection(tide_astronomical_in_cm.index)
        if timeSeries_kma is not None:
            itsct1 = timeSeries_kma.index.intersection(timeSeries_gt.index)
            itsct2 = itsct1.intersection(tide_astronomical.index)

        timeSeries_gt = timeSeries_gt.loc[itsct2]
        timeSeries_infer = timeSeries_infer.loc[itsct2]
        if tide_astronomical is not None:
            tide_astronomical_in_cm = tide_astronomical_in_cm.loc[itsct2]
            legend_ncols += 1
        if timeSeries_kma is not None:
            timeSeries_kma_in_cm = timeSeries_kma.loc[itsct2] * 100
            legend_ncols += 1

    for i, time_idx in enumerate(timeSeries_gt.index):
        # 인접한 시간 너무 많이 뽑아봤자 안보니깐 추출 간격 줄임.
        # i인덱스가 아니라 실제 시간 기준으로 걸러야 뜨문뜨문 시간대에 자료를 안날리게 됨.
        if before_time is not None and time_idx - before_time < pd.Timedelta("4H"):
            continue

        flag_kor_dict = {
            "TOHT": "백중사리",
            "typhoon": "태풍기간",
            "meteo": "기상해일",
            "riverHeight": "강수량",
            "ordinary": "평상시",
        }

        flag_kor = flag_kor_dict[flag]

        # convert m to cm
        gt_in_cm = timeSeries_gt.loc[time_idx] * 100
        infer_in_cm = timeSeries_infer.loc[time_idx] * 100

        if target == "residual":
            target_kor = "조위잔차"
        elif target == "TWH":
            target_kor = "총수위"

        data_other1 = None
        label_other_name1 = None
        data_other2 = None
        label_other_name2 = None
        if tide_astronomical is not None:
            data_other1 = tide_astronomical_in_cm.loc[time_idx]
            label_other_name1 = "예측천문조"

        if timeSeries_kma is not None:
            data_other2 = timeSeries_kma_in_cm.loc[time_idx]
            label_other_name2 = "기상청해일고"

        # mohid 그리기위한 전처리
        if y_mohid_future is not None and time_idx in y_mohid_future.index:
            mohid_in_cm = y_mohid_future.loc[time_idx] * 100

            if target == "residual" and tide_astronomical is not None:
                try:
                    mohid_in_cm -= tide_astronomical_in_cm.loc[time_idx].values
                except:
                    print("error of 'mohid -= tide_astronomical.loc[time_idx]' ")
            legend_ncols += 1
            label_other_name3 = "MOHID"
        else:
            mohid_in_cm = None
            label_other_name3 = None

        value = np.max([infer_in_cm.abs().max(), gt_in_cm.abs().max()])
        if mohid_in_cm is not None:
            value = np.max([value, mohid_in_cm.abs().max()])

        if target == "residual":
            if value <= 50:
                y_range = [-51.0, 51.0]
            elif value <= 100:
                y_range = [-101.0, 101.0]
            elif value <= 150:
                y_range = [-151.0, 151.0]
            else:
                y_range = None
        else:
            y_range = None

        # 4. results/step4_weightThresh30_typhoonV2/timeSeries_obs에 저장한다.
        if time_idx in obs.index:
            ws = obs.filter(like="ws").loc[time_idx]
            wh = obs.filter(like="wh").loc[time_idx]
            ap = obs.filter(like="ap").loc[time_idx]

            for item_name, item in zip(["파고풍속", "기압"], [[wh, ws], ap]):
                save_path_obs = (
                    f"{cfg.save_dir}/timeSeries_obs/{cfg.station}_{flag}_"
                    + f"_{item_name}_{dataSet}_{time_idx}.jpg"
                )

                if isinstance(item, list):
                    wh, ws = item

                if item_name == "파고풍속":
                    data1 = wh * 100
                    data2 = ws
                    y_label1_name = f"파고 (cm)"
                    y_label2_name = f"풍속 (m/s)"
                    legend_name1 = "파고"
                    legend_name2 = "풍속"
                    is_twin_x = True

                elif item_name == "기압":
                    data1 = ap
                    data2 = None
                    y_label1_name = f"{item_name} (hPa)"
                    y_label2_name = None
                    legend_name1 = "기압"
                    legend_name2 = None
                    is_twin_x = False

                draw_time_series_data_as_twinX_and_save(
                    data1,
                    data2,
                    x=x,
                    is_twin_x=is_twin_x,
                    suptitle=f"{cfg.station}_{time_idx}\n{flag_kor} {item_name}",
                    suptitle_size=15,
                    y_label_name1=y_label1_name,
                    y_label_name2=y_label2_name,
                    draw_legend=True,
                    legend_name1=legend_name1,
                    legend_name2=legend_name2,
                    legend_bbox_to_anchor=(0.5, 1.2),
                    legend_ncols=2,
                    legend_loc="center",
                    legend_fontsize=12,
                    x_ticks=x_ticks,
                    x_label_name="예측시간",
                    # y_label_name=y_label_name,
                    xticklabels=xticklabels,
                    dpi=100,
                    dot_size=30,
                    zorder_plot=0,
                    zorder_scatter=10,
                    scatter_color1="k" if is_twin_x else "b",
                    scatter_color2="gray",
                    scatter_marker1="x",
                    scatter_marker2="o",
                    save_path=save_path_obs,
                    # y_range=Y_RANGE[target],
                    # legend_loc = "upper center"
                    # fontsize = 12
                )

        save_path = (
            f"{cfg.save_dir}/timeSeriesPlot/{flag}/timeSeries_{flag}"
            + f"_{cfg.station}-{cfg.site}_{target}"
            + f"_pred[{cfg.infer_hour}]_{dataSet}_{time_idx}.jpg"
        )

        draw_time_series_data_and_save(
            gt_in_cm,
            infer_in_cm,
            data_other1=data_other1,
            label_other_name1=label_other_name1,
            data_other2=data_other2,
            label_other_name2=label_other_name2,
            data_other3=mohid_in_cm,
            label_other_name3=label_other_name3,
            x=x,
            y_range=y_range,
            suptitle=f"{cfg.station}_{time_idx}\n{flag_kor} {target_kor}",
            suptitle_size=15,
            label_name1=f"{target}_AI",
            label_name2=f"{target}_obs",
            legend_bbox_to_anchor=(0.5, 1.15),
            legend_ncols=legend_ncols,
            legend_loc="center",
            legend_fontsize=12,
            x_ticks=x_ticks,
            x_label_name="예측시간",
            y_label_name=f"{target_kor}(cm)",
            xticklabels=xticklabels,
            dpi=100,
            dot_size=30,
            zorder_plot=0,
            zorder_scatter=10,
            plot_marker="--^",
            groundTruth_color="r",
            line_color="black",
            scatter_color1="b",
            scatter_color2="green",
            scatter_color3="peru",
            scatter_marker1="d",
            scatter_marker2="x",
            scatter_marker3="o",
            scatter_marker4="*",
            save_path=save_path,
            # y_range=Y_RANGE[target],
            # legend_loc = "upper center"
            # fontsize = 12
        )

        before_time = time_idx


def get_whole_time_scores(
    cfg: OmegaConf,
    df_record: pd.DataFrame,
    residual_gt_whole: pd.DataFrame,
    residual_infer_whole: pd.DataFrame,
    TWH_gt_whole: pd.DataFrame,
    y_mohid_future: pd.DataFrame,
):
    ASTRO_whole = TWH_gt_whole.copy() - residual_gt_whole.values
    twh_infer_whole = residual_infer_whole.copy() + ASTRO_whole.values

    for is_with_mohid in [True, False]:
        suffix = "_withMOHID" if is_with_mohid else ""

        for target in ["residual", "TWH"]:
            if target == "residual":
                gt = residual_gt_whole
                infer = residual_infer_whole
            else:
                gt = TWH_gt_whole
                infer = twh_infer_whole
                astro = ASTRO_whole

            if is_with_mohid:
                itsct_mohid = y_mohid_future.index.intersection(residual_gt_whole.index)

                mohid = y_mohid_future.loc[itsct_mohid]
                if target == "residual":
                    mohid -= ASTRO_whole.loc[itsct_mohid].values
                gt = gt.loc[itsct_mohid]
                infer = infer.loc[itsct_mohid]
                astro = ASTRO_whole.loc[itsct_mohid]
            else:
                mohid = None

            mask_gt_infer = gt.isna().any(axis=1) | infer.isna().any(axis=1)
            score_ai_gt_whole = calculate_metrics_regression(
                obs=gt[~mask_gt_infer] * 100,
                infer=infer[~mask_gt_infer] * 100,
            )
            # 전체기간 모델 residual, 정답 residual
            df_record.loc[len(df_record)] = [
                f"{cfg.station}-whole-{target}_AI{suffix}",
                score_ai_gt_whole["rmse"],
                score_ai_gt_whole["corr"],
            ]

            if target == "TWH":
                mask_TWH_astro = gt.isna().any(axis=1) | astro.isna().any(axis=1)
                score_TWH_astro_whole = calculate_metrics_regression(
                    obs=gt[~mask_TWH_astro] * 100,
                    infer=astro[~mask_TWH_astro] * 100,
                )
                # 예측조위
                df_record.loc[len(df_record)] = [
                    f"{cfg.station}-whole_예측조위{suffix}",
                    score_TWH_astro_whole["rmse"],
                    score_TWH_astro_whole["corr"],
                ]

            if is_with_mohid:
                mask_gt_mohid = gt.isna().any(axis=1) | mohid.isna().any(axis=1)
                score_gt_mohid_whole = calculate_metrics_regression(
                    obs=gt[~mask_gt_mohid] * 100,
                    infer=mohid[~mask_gt_mohid] * 100,
                )

                # 전체기간 모델 residual, 정답 residual
                df_record.loc[len(df_record)] = [
                    f"{cfg.station}-whole-{target}_mohid{suffix}",
                    score_gt_mohid_whole["rmse"],
                    score_gt_mohid_whole["corr"],
                ]

    return df_record


def read_KMA_TWH_outputs() -> pd.DataFrame:
    df = pd.read_csv("data/기상청_해일고데이터.csv", index_col="PRE_TIME")
    df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)

    bool1 = df.OBS_POST_NAME_ENG == "INCHEON"
    bool2 = df.OBS_POST_NAME_ENG == "GUNSAN"
    bool3 = df.OBS_POST_NAME_ENG == "TONGYEONG"

    df1 = df[bool1].filter(like="TOTAL")
    df2 = df[bool2].filter(like="TOTAL")
    df3 = df[bool3].filter(like="TOTAL")

    new_idx = pd.date_range(start=df.index.min(), end=df.index.max(), freq="60T")
    df_KMA_TWH = pd.DataFrame(index=new_idx)

    df_KMA_TWH["TWH_KMA_Incheon"] = df1["TOTAL"]
    df_KMA_TWH["TWH_KMA_Janghang"] = df2["TOTAL"]
    df_KMA_TWH["TWH_KMA_Tongyeong"] = df3["TOTAL"]

    return df_KMA_TWH


def plot_max_residual_bargraph_each_typhoon(
    cfg: OmegaConf,
    residual_gt_whole,
    residual_infer_whole,
    TYPHOON,
    TYPHOON_NAMES,
):
    infos = {}
    for i, (t1, t2) in enumerate(TYPHOON):
        indices = pd.date_range(t1, t2, freq="60T")

        itsct = residual_gt_whole.index.intersection(indices)

        if len(itsct) == 0:
            continue

        residuals_gt_tmp_in_cm = (
            residual_gt_whole.filter(like="residual_gt").loc[itsct] * 100
        )
        residuals_infer_tmp_in_cm = (
            residual_infer_whole.filter(like="residual_infer").loc[itsct] * 100
        )

        year = t1.split("-")[0]
        name = f"{TYPHOON_NAMES[i]}({year})"

        # val_gt = residuals_gt_tmp_in_cm.iloc[:25, 0].max()
        # val_infer = residuals_infer_tmp_in_cm.iloc[:25, 0].max()
        val_infer = residuals_infer_tmp_in_cm.max(axis=0).mean()
        val_gt = residuals_gt_tmp_in_cm.max(axis=0).mean()

        val_gt_ver2 = residuals_gt_tmp_in_cm.iloc[:, [0, 5, 11, 23]].max(
            axis=0, skipna=True
        )

        val_infer_ver2 = residuals_infer_tmp_in_cm.iloc[:, [0, 5, 11, 23]].max(
            axis=0, skipna=True
        )

        val_gt_ver2_1h = val_gt_ver2.iloc[0]
        val_infer_ver2_1h = val_infer_ver2.iloc[0]
        val_gt_ver2_6h = val_gt_ver2.iloc[1]
        val_infer_ver2_6h = val_infer_ver2.iloc[1]
        val_gt_ver2_12h = val_gt_ver2.iloc[2]
        val_infer_ver2_12h = val_infer_ver2.iloc[2]
        val_gt_ver2_24h = val_gt_ver2.iloc[3]
        val_infer_ver2_24h = val_infer_ver2.iloc[3]

        infos.update(
            {
                name: [
                    val_gt,
                    val_infer,
                    val_gt_ver2_1h,
                    val_infer_ver2_1h,
                    val_gt_ver2_6h,
                    val_infer_ver2_6h,
                    val_gt_ver2_12h,
                    val_infer_ver2_12h,
                    val_gt_ver2_24h,
                    val_infer_ver2_24h,
                ]
            }
        )

    x = np.arange(len(infos))
    x_ticks = x
    xticklabels = list(infos.keys())
    values_gt = [val1 for val1, _, _, _, _, _, _, _, _, _ in infos.values()]
    values_infer = [val2 for _, val2, _, _, _, _, _, _, _, _ in infos.values()]

    values_gt_ver2_1h = [val3 for _, _, val3, _, _, _, _, _, _, _ in infos.values()]
    values_infer_ver2_1h = [val4 for _, _, _, val4, _, _, _, _, _, _ in infos.values()]
    values_gt_ver2_6h = [val5 for _, _, _, _, val5, _, _, _, _, _ in infos.values()]
    values_infer_ver2_6h = [val6 for _, _, _, _, _, val6, _, _, _, _ in infos.values()]
    values_gt_ver2_12h = [val7 for _, _, _, _, _, _, val7, _, _, _ in infos.values()]
    values_infer_ver2_12h = [val8 for _, _, _, _, _, _, _, val8, _, _ in infos.values()]
    values_gt_ver2_24h = [val9 for _, _, _, _, _, _, _, _, val9, _ in infos.values()]
    values_infer_ver2_24h = [
        val10 for _, _, _, _, _, _, _, _, _, val10 in infos.values()
    ]

    # sort ascending years
    sort_idx = np.argsort([int(item[-5:-1]) for item in list(infos.keys())])
    xticklabels = [xticklabels[idx] for idx in sort_idx]
    values_gt = [values_gt[idx] for idx in sort_idx]
    values_infer = [values_infer[idx] for idx in sort_idx]

    values_gt_ver2_1h = [values_gt_ver2_1h[idx] for idx in sort_idx]
    values_infer_ver2_1h = [values_infer_ver2_1h[idx] for idx in sort_idx]
    values_gt_ver2_6h = [values_gt_ver2_6h[idx] for idx in sort_idx]
    values_infer_ver2_6h = [values_infer_ver2_6h[idx] for idx in sort_idx]
    values_gt_ver2_12h = [values_gt_ver2_12h[idx] for idx in sort_idx]
    values_infer_ver2_12h = [values_infer_ver2_12h[idx] for idx in sort_idx]
    values_gt_ver2_24h = [values_gt_ver2_24h[idx] for idx in sort_idx]
    values_infer_ver2_24h = [values_infer_ver2_24h[idx] for idx in sort_idx]

    if cfg.station == "Incheon":
        suptitle = f"인천 태풍"
    elif cfg.station == "Janghang":
        suptitle = f"장항 태풍"
    elif cfg.station == "Tongyeong":
        suptitle = f"통영 태풍"

    # version1 : 기존 태풍기간 1일 중에서 모델은 1시간 예측 값을 선택한거를
    # 이제 24시간별 max의 평균값으로 정하기

    # version2 : 1, 6, 12, 24시간 예측값을 한번에 표기하기.
    # obs, model_infer bar-graph 곂칠 수 있게 하면 좋을듯. 4bar-graph가 되겠군

    df = pd.DataFrame(
        index=xticklabels,
        columns=[
            "values_gt",
            "values_infer",
            "values_gt_ver2_1h",
            "values_infer_ver2_1h",
            "values_gt_ver2_6h",
            "values_infer_ver2_6h",
            "values_gt_ver2_12h",
            "values_infer_ver2_12h",
            "values_gt_ver2_24h",
            "values_infer_ver2_24h",
        ],
    )
    df.values_gt = values_gt
    df.values_infer = values_infer
    df.values_gt_ver2_1h = values_gt_ver2_1h
    df.values_infer_ver2_1h = values_infer_ver2_1h
    df.values_gt_ver2_6h = values_gt_ver2_6h
    df.values_infer_ver2_6h = values_infer_ver2_6h
    df.values_gt_ver2_12h = values_gt_ver2_12h
    df.values_infer_ver2_12h = values_infer_ver2_12h
    df.values_gt_ver2_24h = values_gt_ver2_24h
    df.values_infer_ver2_24h = values_infer_ver2_24h

    df.to_csv(
        f"{cfg.save_dir}/typhoon_maxResidual/{cfg.station}.csv", encoding="euc-kr"
    )

    save_path = (
        f"{cfg.save_dir}/typhoon_maxResidual/typhoon_maxResidual_{cfg.station}.jpg"
    )

    plot_2barGraph(
        x,
        values_gt,
        values_infer,
        data_label2="AI모델 최대잔차",
        data_label1="예측조위 최대잔차",
        figsize=(12, 8),
        fontweight="bold",  # FIXME fontweight가 전혀 안먹음. string이던 integer든
        x_ticks=x_ticks,
        xticklabels=xticklabels,
        xtick_fontsize=20,
        xtick_rotation=90,
        ytick_fontsize=20,
        color_data1="silver",
        color_data2="lightcoral",
        bar_width=0.2,
        annotate_fontsize=20,
        y_label="예측조위 최대잔차 (cm)",
        ylabel_size=20,
        legend_bbox_to_anchor=(0.5, 1.07),
        legend_ncols=2,
        legend_mode=None,
        legend_loc="center",
        legend_fontsize=20,
        suptitle=suptitle,
        suptitle_size=25,
        save_path=save_path,
    )


def step4_plot_score_per_prediciton_3or4barGraph(
    cfg: OmegaConf,
    target: str,
    y_mohid_future,
    TWH_gt_whole,
    residual_gt_whole,
    residual_infer_whole,
    timeSeries_kma_whole,
    TYPHOON,
    METEO,
    TOHT,
    RIVER_HIGH,
    ORDINARY,
    TYPHOON_NAMES,
):
    # final 그림
    for event_name, event_name_kor, event in zip(
        # ["TYPHOON", "METEO", "TOHT", "RIVER_HIGH", "ORDINARY"],
        # ["태풍", "기상해일", "백중사리", "강수위", "평상시"],
        ["TYPHOON"],
        ["태풍"],
        [TYPHOON],
        # [TYPHOON, METEO, TOHT, RIVER_HIGH, ORDINARY],
    ):
        # 개별 사례 합쳐서 그리기=========================================
        if event_name == "TYPHOON":
            typhoon_indices = get_typhoon_indices_reading_file()
            itsct_record = residual_gt_whole.index.intersection(typhoon_indices)
            itsct_mohid = itsct_record.intersection(y_mohid_future.index)
            itsct_record_kma = itsct_record.intersection(timeSeries_kma_whole.index)
        elif event_name == "METEO":
            meteo_indices = get_meteoTsunami_indices()
            itsct_record = residual_gt_whole.index.intersection(meteo_indices)
        elif event_name == "TOHT":
            TOHT_indices = get_TOHT_indices()
            itsct_record = residual_gt_whole.index.intersection(TOHT_indices)
        elif event_name == "RIVER_HIGH":
            riverHeight_indices = get_riverHeight_indices()
            itsct_record = residual_gt_whole.index.intersection(riverHeight_indices)
        elif event_name == "ORDINARY":
            pass

        df_record = get_whole_time_scores(
            cfg,
            pd.DataFrame(columns=["name", "rmse", "corr"]),
            residual_gt_whole.loc[itsct_record],
            residual_infer_whole.loc[itsct_record],
            TWH_gt_whole.loc[itsct_record],
            y_mohid_future,
        )

        if event_name == "TYPHOON" and len(itsct_record_kma) > 0:
            # 테풍이면 KMA 예측까지 추가해서 4개 비교하는 자료 추가
            ASTRO_whole = TWH_gt_whole.copy() - residual_gt_whole.values

            # residual말고 TWH기준으로만 작성함
            twh_gt = TWH_gt_whole.loc[itsct_record_kma]
            astro = ASTRO_whole.loc[itsct_record_kma]
            twh_infer = residual_infer_whole.loc[itsct_record_kma] + astro.values
            mohid = y_mohid_future.loc[itsct_record_kma]
            kma = timeSeries_kma_whole.loc[itsct_record_kma]

            masks = (
                twh_gt.isna().any(axis=1)
                | astro.isna().any(axis=1)
                | mohid.isna().any(axis=1)
                | kma.isna().any(axis=1)
            )

            score_gt_infer = calculate_metrics_regression(
                obs=twh_gt[~masks] * 100,
                infer=twh_infer[~masks] * 100,
            )
            score_gt_astro = calculate_metrics_regression(
                obs=twh_gt[~masks] * 100,
                infer=astro[~masks] * 100,
            )
            score_gt_mohid = calculate_metrics_regression(
                obs=twh_gt[~masks] * 100,
                infer=mohid[~masks] * 100,
            )
            score_gt_kma = calculate_metrics_regression(
                obs=twh_gt[~masks] * 100,
                infer=kma[~masks] * 100,
            )

            df_record.loc[len(df_record)] = [
                f"{cfg.station}-whole-{target}_AI_KMA",
                score_gt_infer["rmse"],
                score_gt_infer["corr"],
            ]
            df_record.loc[len(df_record)] = [
                f"{cfg.station}-whole-{target}_예측조위_KMA",
                score_gt_astro["rmse"],
                score_gt_astro["corr"],
            ]
            df_record.loc[len(df_record)] = [
                f"{cfg.station}-whole-{target}_MOHID_KMA",
                score_gt_mohid["rmse"],
                score_gt_mohid["corr"],
            ]
            df_record.loc[len(df_record)] = [
                f"{cfg.station}-whole-{target}_KMA_KMA",
                score_gt_kma["rmse"],
                score_gt_kma["corr"],
            ]

        df_record.to_csv(
            f"{cfg.save_dir}/whole_{event_name}_score_record_{cfg.station}.csv",
            encoding="euc-kr",
        )

        # 개별 사례 따로 그리기=========================================
        if event_name == "RIVER_HIGH" and cfg.station != "Janghang":
            continue

        itsct_mohid_ai = y_mohid_future.index.intersection(residual_gt_whole.index)
        itsct_mohid_ai_kma = itsct_mohid_ai.intersection(timeSeries_kma_whole.index)

        itsct_final = itsct_mohid_ai if event != TYPHOON else itsct_mohid_ai_kma

        if len(itsct_mohid_ai_kma) == 0:
            print("No data for step4_plot_score_per_prediciton_4barGraph !!!")
            return

        # 여기서 변수 자체를 바꾸지만, 함수외부 호출자의 TWH_gt_whole은 바뀌지 않음.
        TWH_gt_whole_select = TWH_gt_whole.loc[itsct_final]
        residual_gt_whole_select = residual_gt_whole.loc[itsct_final]
        residual_infer_whole_select = residual_infer_whole.loc[itsct_final]
        y_mohid_future_select = y_mohid_future.loc[itsct_final]

        if event == TYPHOON:
            timeSeries_kma_whole_select = timeSeries_kma_whole.loc[itsct_final]

        timeSeries_tideAstro_whole = TWH_gt_whole_select.copy()
        timeSeries_tideAstro_whole[:] = (
            TWH_gt_whole_select.values - residual_gt_whole_select.values
        )

        if target == "residual":
            timeSeries_gt_whole = residual_gt_whole_select.copy()
            timeSeries_infer_whole = residual_infer_whole_select.copy()
            y_mohid_future_select[:] = (
                y_mohid_future_select.values - timeSeries_tideAstro_whole.values
            )
            if event == TYPHOON:
                timeSeries_kma_whole_select[:] = (
                    timeSeries_kma_whole_select.values
                    - timeSeries_tideAstro_whole.values
                )
        else:
            timeSeries_gt_whole = TWH_gt_whole_select.copy()

            timeSeries_infer_whole = residual_infer_whole_select.copy()
            timeSeries_infer_whole[:] = (
                timeSeries_infer_whole.values + timeSeries_tideAstro_whole.values
            )

        infos = {}
        # event 모두 통째로 보는게 아니라, 개개 사건별로 보는것이므로,
        # 다시 시기를 일일이 불러와서 계산하는것임.
        for i, (t1, t2) in enumerate(event):
            year = t1.split("-")[0]

            if event == TYPHOON:
                name = f"{TYPHOON_NAMES[i]}({year})"
            elif event == METEO:
                name = f"기상해일({year})"
            elif event == TOHT:
                name = f"백중사리({year})"
            elif event == RIVER_HIGH:
                name = f"강수위({year})"
            elif event == ORDINARY:
                name = f"평상시({year})"

            indices = pd.date_range(t1, t2, freq="60T")

            itsct = y_mohid_future_select.index.intersection(indices)

            if len(itsct) == 0:
                continue

            gt = timeSeries_gt_whole.loc[itsct]
            infer = timeSeries_infer_whole.loc[itsct]
            mohid = y_mohid_future_select.loc[itsct]
            astro = timeSeries_tideAstro_whole.loc[itsct]

            if event == TYPHOON:
                pass  # FIXME: removit
                # kma = timeSeries_kma_whole_select.loc[itsct]

            mask = (
                gt.isna().any(axis=1)
                | infer.isna().any(axis=1)
                | mohid.isna().any(axis=1)
                | astro.isna().any(axis=1)
            )
            if event == TYPHOON:
                pass  # FIXME: removit
                # mask = mask | kma.isna().any(axis=1)

            if len(gt) == sum(mask):  # all data includes nan
                continue

            score_gt_ai = calculate_metrics_regression(
                obs=gt[~mask], infer=infer[~mask]
            )
            score_gt_mohid = calculate_metrics_regression(
                obs=TWH_gt_whole.loc[itsct][~mask], infer=mohid[~mask]
            )
            score_gt_astro = calculate_metrics_regression(
                obs=TWH_gt_whole.loc[itsct][~mask],
                infer=astro[~mask],
            )

            if event == TYPHOON:
                pass  # FIXME: removit
                # score_gt_kma = calculate_metrics_regression(
                #     obs=gt[~mask],
                #     infer=kma[~mask],
                # )

            infos.update(
                {
                    name: [
                        score_gt_ai["rmse"],
                        score_gt_mohid["rmse"],
                        score_gt_astro["rmse"],
                    ]
                }
            )
            if event == TYPHOON:
                pass  # FIXME: removit
                # infos[name].append(score_gt_kma["rmse"])
            else:
                infos[name].append("dummy")

        df_record.loc[len(df_record)] = [
            f"{cfg.station}-whole-{target}_KMA_KMA",
            score_gt_kma["rmse"],
            score_gt_kma["corr"],
        ]

        df_record.to_csv(
            f"{cfg.save_dir}/whole_{event_name}_score_record_eachEvent_{cfg.station}.csv",
            encoding="euc-kr",
        )

        df_record_eachEvent = pd.DataFrame(
            columns=["AI", "MOHID", "예측조위", "기상청해일고"]
        )
        for k, v in infos.items():
            df_record_eachEvent.loc[k] = v

        df_record_eachEvent.to_csv(
            f"{cfg.save_dir}/csv_eachEvent/whole_{event_name}_{cfg.station}.csv",
            encoding="euc-kr",
        )

        x = np.arange(len(infos))
        x_ticks = x
        xticklabels = list(infos.keys())
        rmses_ai = [val1 for val1, _, _, _ in infos.values()]
        rmses_mohid = [val2 for _, val2, _, _ in infos.values()]
        rmses_astro = [val3 for _, _, val3, _ in infos.values()]
        if event == TYPHOON:
            rmses_kma = [val4 for _, _, _, val4 in infos.values()]

        # sort ascending years
        sort_idx = np.argsort([int(item[-5:-1]) for item in list(infos.keys())])
        xticklabels = [xticklabels[idx] for idx in sort_idx]
        rmses_ai = [rmses_ai[idx] for idx in sort_idx]
        rmses_mohid = [rmses_mohid[idx] for idx in sort_idx]
        rmses_astro = [rmses_astro[idx] for idx in sort_idx]
        if event == TYPHOON:
            rmses_kma = [rmses_kma[idx] for idx in sort_idx]

        save_path = (
            f"{cfg.save_dir}/"
            + f"final_4barPlot{event_name}_{cfg.station}_{target}.jpg"
        )

        # 예외처리: 통영에 CHANTHU경우는 비어있어도 살리기
        if cfg.station == "Tongyeong" and event == TYPHOON:
            rmses_ai.append(0)
            rmses_mohid.append(0)
            rmses_astro.append(0)
            rmses_kma.append(0)
            x = np.arange(len(infos) + 1)
            x_ticks = x
            xticklabels = xticklabels + ["CHANTHU(2021)"]
            do_not_label_index = [1]
        elif cfg.station == "Tongyeong" and event == TOHT:
            rmses_ai.insert(1, 0)
            rmses_mohid.insert(1, 0)
            rmses_astro.insert(1, 0)
            x = np.arange(len(infos) + 1)
            x_ticks = x
            xticklabels.insert(1, "백중사리(2021)")
            do_not_label_index = [1]
        else:
            do_not_label_index = []

        # yrange
        if event == TYPHOON:
            yrange = (0, 140)
        elif event == TOHT:
            yrange = (0, 140)
        elif event == METEO:
            yrange = (0, 125)
        elif event == ORDINARY:
            yrange = (0, 105)
        else:
            yrange = None

        plot_score_per_prediciton_4barGraph(
            x,
            np.array(rmses_ai) * 100,
            np.array(rmses_mohid) * 100,
            np.array(rmses_astro) * 100,
            np.array(rmses_kma) * 100 if event == TYPHOON else None,
            data1_label="AI",
            data2_label="MOHID",
            data3_label="예측조위",
            data4_label="기상청해일고" if event == TYPHOON else None,
            figsize=(12, 8),
            fontweight="bold",  # FIXME fontweight가 전혀 안먹음. string이던 integer든
            x_ticks=x_ticks,
            xticklabels=xticklabels,
            xtick_fontsize=25,
            xtick_rotation=0,
            ytick_fontsize=28,
            color1="navajowhite",
            color2="silver",
            color3="lavender",
            color4="lightcoral",
            bar_width=0.2,
            annotate_fontsize=28,
            yrange=yrange,
            ylabel="RMSE (cm)",
            ylabel_size=28,
            legend_bbox_to_anchor=(0.5, -0.2),
            legend_ncols=4,
            legend_mode=None,
            legend_loc="center",
            legend_fontsize=23,
            suptitle=f"{cfg.station} {event_name_kor}",
            suptitle_size=28,
            save_path=save_path,
            do_not_label_index=do_not_label_index,
        )
        # print(infos)


def replace_yhat_with_NM(cfg: OmegaConf, X: pd.DataFrame, when_NM_replace_AIpred: dict):
    # X에는 하나의 feature에 대한 lag, future infer정보가 들어간다.

    col_name = X.filter(like="lag01").columns[0].split("_")[0]
    feat = col_name.split("-")[0]
    site_idx = int(col_name[-1]) - 1
    nm_model = "CWW3" if feat == "wh" else "WRF"

    flist = os.listdir(f"data/수치모델/processed/")
    files = [f for f in flist if f"{nm_model}_{cfg.station}" in f and feat in f]
    site = files[site_idx].split("_")[2]

    # 수치모델 읽어오기
    df_nm = pd.read_csv(
        f"data/수치모델/processed/{nm_model}_{cfg.station}_{site}_{feat}.csv",
        index_col="Unnamed: 0",
    )
    df_nm.index = pd.to_datetime(df_nm.index)

    if feat == "wh":
        new_idx = pd.date_range(df_nm.index[0], df_nm.index[-1], freq="60T")
        nm_tmp_interp = pd.DataFrame(index=new_idx, columns=df_nm.columns)
        nm_tmp_interp.loc[df_nm.index] = df_nm.values
        nm_tmp_interp = nm_tmp_interp.astype(float)
        nm_tmp_interp.interpolate("linear", axis=0, inplace=True, limit=3)
        df_nm = nm_tmp_interp.copy()

    idx_original = df_nm.index
    # X = X.loc[intersection]

    # nm_tmp로 미리 future df만들고,
    # 미래 자료는 낮은 index부터 높은 index가 시간순서에 맞음
    df_nm_dummy = pd.concat(
        [
            df_nm.shift(periods=-pred, freq="60T").add_suffix(f"_future{pred:02d}")
            for pred in cfg.infer_hour_decoded
        ],
        axis=1,  # column이 늘어남
    )

    df_nm_dummy.loc[idx_original[-1]] = np.nan

    not_exis_idx = df_nm.index.difference(df_nm_dummy.index)
    nm_future = df_nm_dummy.loc[idx_original.difference(not_exis_idx)]
    for idx in not_exis_idx:
        nm_future.loc[idx] = np.nan
    nm_future.sort_index(inplace=True)

    assert (
        nm_future.index != df_nm.index
    ).sum() == 0, "index processing has some bug !!!"

    # X랑 nm_future의 조합할 차례
    # numerical model, X의 intersection
    itsct = nm_future.index.intersection(X.index)
    nm_future2 = nm_future.loc[itsct]

    # when_NM_replace_AIpred에 해당하는 숫자의 future부터
    when = when_NM_replace_AIpred[f"{cfg.station}-{site}-{feat}"]

    # 값을 덮어쓴다
    for i in range(when, 25):
        # nan인 시간은 덮어씌우지 않는다
        mask = ~nm_future2.loc[itsct, nm_future2.columns[i - 1]].isna()
        X.loc[itsct[mask], f"{feat}-buoyKMA{site_idx + 1}_future{i:02d}_infer"] = (
            nm_future2.loc[itsct[mask], nm_future2.columns[i - 1]].values
        )
    return X


# def step4_plot_score_per_prediciton_3barGraph(
#     cfg: OmegaConf,
#     target: str,
#     y_mohid_future,
#     TWH_gt_whole,
#     residual_gt_whole,
#     residual_infer_whole,
#     TYPHOON,
#     METEO,
#     TOHT,
#     RIVER_HIGH,
#     ORDINARY,
#     TYPHOON_NAMES,
# ):
#     # 천문조를 더할거냐 말거냐를 처리해줘야함 !
#     # MOHID는 이미 천문조 더할걸 가정한 값이므로,
#     # residual 분석단계라면 천문조 빼줘야함.
#     itsct_mohid_ai = y_mohid_future.index.intersection(residual_gt_whole.index)
#     TWH_gt_whole = TWH_gt_whole.loc[itsct_mohid_ai]
#     residual_gt_whole = residual_gt_whole.loc[itsct_mohid_ai]
#     residual_infer_whole = residual_infer_whole.loc[itsct_mohid_ai]
#     y_mohid_future = y_mohid_future.loc[itsct_mohid_ai]

#     timeSeries_tideAstro_whole = TWH_gt_whole.copy()
#     timeSeries_tideAstro_whole[:] = TWH_gt_whole.values - residual_gt_whole.values

#     if target == "residual":
#         timeSeries_gt_whole = residual_gt_whole.copy()
#         timeSeries_infer_whole = residual_infer_whole.copy()
#         y_mohid_future[:] = y_mohid_future.values - timeSeries_tideAstro_whole.values
#     else:
#         timeSeries_gt_whole = TWH_gt_whole.copy()

#         timeSeries_infer_whole = residual_infer_whole.copy()
#         timeSeries_infer_whole[:] = (
#             timeSeries_infer_whole.values + timeSeries_tideAstro_whole.values
#         )

#     # final 그림
#     for event_name, event_name_kor, event in zip(
#         ["TYPHOON", "METEO", "TOHT", "RIVER_HIGH", "ORDINARY"],
#         ["태풍", "기상해일", "백중사리", "강수위", "평상시"],
#         [TYPHOON, METEO, TOHT, RIVER_HIGH, ORDINARY],
#     ):
#         if event_name == "RIVER_HIGH" and cfg.station != "Janghang":
#             continue

#         infos = {}
#         # event 모두 통째로 보는게 아니라, 개개 사건별로 보는것이므로,
#         # 다시 시기를 일일이 불러와서 계산하는것임.
#         for i, (t1, t2) in enumerate(event):
#             year = t1.split("-")[0]

#             if event == TYPHOON:
#                 name = f"{TYPHOON_NAMES[i]}({year})"
#             elif event == METEO:
#                 name = f"기상해일({year})"
#             elif event == TOHT:
#                 name = f"백중사리({year})"
#             elif event == RIVER_HIGH:
#                 name = f"강수위({year})"
#             elif event == ORDINARY:
#                 name = f"평상시({year})"

#             indices = pd.date_range(t1, t2, freq="60T")

#             itsct = y_mohid_future.index.intersection(indices)

#             if len(itsct) == 0:
#                 continue

#             gt = timeSeries_gt_whole.loc[itsct]
#             infer = timeSeries_infer_whole.loc[itsct]
#             mohid = y_mohid_future.loc[itsct]
#             astro = timeSeries_tideAstro_whole.loc[itsct]

#             mask = (
#                 gt.isna().any(axis=1)
#                 | infer.isna().any(axis=1)
#                 | mohid.isna().any(axis=1)
#                 | astro.isna().any(axis=1)
#             )

#             if len(gt) == sum(mask):  # all data includes nan
#                 continue

#             score_gt_ai = calculate_metrics_regression(
#                 obs=gt[~mask], infer=infer[~mask]
#             )
#             score_gt_mohid = calculate_metrics_regression(
#                 obs=gt[~mask], infer=mohid[~mask]
#             )
#             score_gt_astro = calculate_metrics_regression(
#                 obs=TWH_gt_whole.loc[itsct][~mask],
#                 infer=astro[~mask],
#             )

#             infos.update(
#                 {
#                     name: [
#                         score_gt_ai["rmse"],
#                         score_gt_mohid["rmse"],
#                         score_gt_astro["rmse"],
#                     ]
#                 }
#             )

#         x = np.arange(len(infos))
#         x_ticks = x
#         xticklabels = list(infos.keys())
#         rmses_ai = [val1 for val1, _, _ in infos.values()]
#         rmses_mohid = [val2 for _, val2, _ in infos.values()]
#         rmses_astro = [val3 for _, _, val3 in infos.values()]

#         # sort ascending years
#         sort_idx = np.argsort([int(item[-5:-1]) for item in list(infos.keys())])
#         xticklabels = [xticklabels[idx] for idx in sort_idx]
#         rmses_ai = [rmses_ai[idx] for idx in sort_idx]
#         rmses_mohid = [rmses_mohid[idx] for idx in sort_idx]
#         rmses_astro = [rmses_astro[idx] for idx in sort_idx]

#         save_path = (
#             f"{cfg.save_dir}/"
#             + f"final_3barPlot{event_name}_{cfg.station}_{target}.jpg"
#         )

#         plot_score_per_prediciton_3barGraph(
#             x,
#             np.array(rmses_ai) * 100,
#             np.array(rmses_mohid) * 100,
#             np.array(rmses_astro) * 100,
#             figsize=(12, 7),
#             data1_label="AI",
#             data2_label="MOHID",
#             data3_label="ASTRO",
#             x_ticks=x_ticks,
#             xticklabels=xticklabels,
#             xtick_fontsize=15,
#             xtick_rotation=90,
#             ytick_fontsize=15,
#             color1="navajowhite",
#             color2="silver",
#             color3="lavender",
#             bar_width=0.2,
#             annotate_fontsize=12,
#             ylabel="RMSE (cm)",
#             ylabel_size=20,
#             legend_bbox_to_anchor=(0.5, 1.07),
#             legend_ncols=3,
#             legend_mode=None,
#             legend_loc="center",
#             legend_fontsize=15,
#             suptitle=f"{cfg.station} {event_name_kor}",
#             suptitle_size=20,
#             save_path=save_path,
#         )
#         # print(infos)
