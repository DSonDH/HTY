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
    when_NM_replace_AIpred,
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
    draw_time_series_data_and_save,
    plot_score_per_prediciton_time_1barGraph,
    plot_score_per_prediciton_3barGraph,
    acf_plot,
)
from Step4_reproduce_via_predictionModelOutput import (
    reproduce_using_prediction_readingLog,
)
from utils_step4 import (
    read_KMA_TWH_outputs,
    get_whole_time_scores,
    draw_time_indices_obs_pred_and_others_presentationVer,
    draw_time_indices_obs_pred_and_others_reportVersion,
    step4_plot_score_per_prediciton_3or4barGraph,
    replace_yhat_with_NM,
    plot_max_residual_bargraph_each_typhoon,
)

if __name__ == "__main__":
    is_plot_max_residual_bargraph_of_each_typhoon = False  # FIXME:
    is_plot_score_per_prediciton_4barGraph = False  # FIXME:
    step4_draw_24h_prediction_instances = True  # FIXME:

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
    cfg_base.exp_name_step4 = base_exp_name

    if not os.path.exists(cfg_base.save_dir):
        os.makedirs(cfg_base.save_dir)

    df_record = pd.DataFrame(columns=["name", "rmse", "corr"])
    # =================
    for dataSet in [
        # "trainSet",  # FIXME:
        "testSet",  # FIXME:
    ]:
        if dataSet == "trainSet":
            cfg_base.analyze_trainSet = True
        else:
            cfg_base.analyze_trainSet = False

        df_KMA_TWH_original = read_KMA_TWH_outputs()

        for station in cfg_base.stations:
            df_record_recored = False
            # for station in ["Janghang"]:
            cfg_base.station = station

            # KMA 24h future information extract
            df_KMA_TWH = df_KMA_TWH_original.filter(like=cfg_base.station) / 100.0

            # future 정보 추가
            timeSeries_kma_whole = pd.concat(
                [
                    df_KMA_TWH.shift(periods=-pred, freq="60T").add_suffix(
                        f"_future{pred:02d}"
                    )  # 미래의 정보를 현재로
                    for pred in range(1, 25)
                ],
                axis=1,  # column이 늘어남
            )
            itsct_KMA = df_KMA_TWH.index.intersection(timeSeries_kma_whole.index)
            timeSeries_kma_whole = timeSeries_kma_whole.loc[itsct_KMA]
            timeSeries_kma_whole.loc[df_KMA_TWH.index[-1], :] = np.nan
            assert sum(timeSeries_kma_whole.index != df_KMA_TWH.index) == 0

            cfg = cfg_base.copy()
            # 어차피 예측시간 1개니깐 하드코딩함
            cfg.pred_hour = cfg.pred_hours[0]
            cfg.pred_hour_decoded = cfg.pred_hours_decoded[0]

            if not os.path.exists(
                f"{cfg.meta_save_path}/df_TWHbyPredAIModel_{cfg.station}_{dataSet}.csv"
            ):
                reproduce_using_prediction_readingLog(cfg, roc)

            # continue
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
                "residual",  # FIXME:
                # "TWH",  # FIXME:
            ]:
                print(f"\n\n{'=' * 60}")
                print(f"!! {cfg.exp_name} !!")
                print(f"dataset : {dataSet}")
                print(f"station : {cfg.station}")
                print(f"target : {target}")
                print(f"{'=' * 60}")
                # draw1 : 24시간 별 예측 성능 막대그래프
                rmse_list = []
                corr_list = []
                rmse_astro_list = []
                corr_astro_list = []
                for time_idx in range(24):
                    if target == "residual":
                        gt_tmp = residual_gt.filter(like=f"{time_idx + 1 :02d}")
                        infer_tmp = residual_infer.filter(like=f"{time_idx + 1 :02d}")
                        astro_tmp = (
                            TWH_gt.filter(like=f"{time_idx + 1 :02d}") - gt_tmp.values
                        )
                    else:
                        gt_residual = residual_gt.filter(like=f"{time_idx + 1 :02d}")
                        gt_tmp = TWH_gt.filter(like=f"{time_idx + 1 :02d}")

                        infer_tmp = residual_infer.filter(like=f"{time_idx + 1 :02d}")
                        infer_tmp += gt_tmp.values - gt_residual.values

                    # remove nan
                    mask_gt_infer = gt_tmp.isna().any(axis=1) | infer_tmp.isna().any(
                        axis=1
                    )

                    # get scores
                    scores = calculate_metrics_regression(
                        obs=gt_tmp.loc[~mask_gt_infer].squeeze() * 100,  # meter to cm
                        infer=infer_tmp.loc[~mask_gt_infer].squeeze()
                        * 100,  # meter to cm
                    )
                    scores_astro = calculate_metrics_regression(
                        obs=TWH_gt.filter(like=f"{time_idx + 1 :02d}")
                        .loc[~mask_gt_infer]
                        .squeeze()
                        * 100,  # meter to cm
                        infer=astro_tmp.loc[~mask_gt_infer].squeeze()
                        * 100,  # meter to cm
                    )

                    rmse_list.append(scores["rmse"])
                    corr_list.append(scores["corr"])
                    rmse_astro_list.append(scores_astro["rmse"])
                    corr_astro_list.append(scores_astro["corr"])

                # continue

                # 항별 학습or검증기간 성능 추출
                df_record.loc[len(df_record)] = [
                    f"{cfg.station}-{dataSet}-{target}",
                    np.mean(rmse_list),
                    np.mean(corr_list),
                ]
                df_record.loc[len(df_record)] = [
                    f"{cfg.station}-{dataSet}-{target}_astro",
                    np.mean(rmse_astro_list),
                    np.mean(corr_astro_list),
                ]

                x = np.arange(24)
                x_ticks = x[::4]
                x_ticks = np.append(x_ticks, 23)
                xticklabels = [f"{i + 1}h" for i in x_ticks]
                save_path = (
                    f"{cfg.save_dir}/metrics_timeSeries_{cfg.station}-allSite"
                    + f"_{target}_pred[range(1_24_1)]_{dataSet}.jpg"
                )

                if target == "residual":
                    if station == "Incheon":
                        y_range1 = [0, 18]
                    elif station == "Janghang":
                        y_range1 = [0, 25]
                    elif station == "Tongyeong":
                        y_range1 = [0, 7]

                    plot_score_per_prediciton_time_1barGraph(
                        x,
                        rmse_list,
                        corr_list,
                        data1_label="AImodel",
                        figsize=(10, 7),
                        subplot_share_X=True,
                        legend_bbox_to_anchor=(0.5, 1.07),
                        legend_ncols=2,
                        legend_loc="center",
                        legend_mode=None,
                        legend_fontsize=12,
                        x_ticks=x_ticks,
                        xticklabels=xticklabels,
                        y_range1=y_range1,
                        y_range2=[0.0, 1.05],
                        color_data1="gray",
                        y_label1="RMSE (cm)",
                        y_label2="Corr.",
                        ylabel_size=15,
                        suptitle=f"{cfg.station} 해일고 예측",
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
                timeSeries_mohid.rename(columns={cfg.station: "mohid"}, inplace=True)
                y_mohid_future = pd.concat(
                    [
                        timeSeries_mohid.shift(periods=-pred, freq="60T").add_suffix(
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

                # # draw autocorrelation plot
                # if cfg.station == "Janghang":

                #     obs = joblib.load(
                #         f"/home/sdh/HTY/data/processed/{cfg.station}_lag6_predict_TyphoonV2.pkl"
                #     )["y"]
                #     obs_select = obs.filter(like="riverHeight2")

                #     acf_plot(
                #         # df_whole.filter(like="residual_gt").iloc[:, 0].dropna(),
                #         obs_select.iloc[:, 0].dropna(),
                #         save_path=(
                #             f"results/step4_weightThresh30_typhoonV2/autocorrelation/"
                #             + f"autocorrelation_{cfg.station}_riverHeight02.jpg"
                #         ),
                #     )

                if (
                    is_plot_max_residual_bargraph_of_each_typhoon
                    and target == "residual"
                ):
                    plot_max_residual_bargraph_each_typhoon(
                        cfg,
                        residual_gt_whole,
                        residual_infer_whole,
                        TYPHOON,
                        TYPHOON_NAMES,
                    )

                if is_plot_score_per_prediciton_4barGraph and target == "residual":
                    # 이건 residual (해일고) 랑 비교하는게 맞음. TWH는 성능 다 똑같아보이거든.
                    step4_plot_score_per_prediciton_3or4barGraph(
                        cfg,
                        target,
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
                    )

                # draw 24h prediction instances
                # ===========================================================
                if step4_draw_24h_prediction_instances:
                    timeSeries_tideAstro = TWH_gt.copy()
                    timeSeries_tideAstro[:] = TWH_gt.values - residual_gt.values
                    timeSeries_tideAstro.rename(
                        columns={
                            item: item.replace("TWH", "tideAstro")
                            for item in TWH_gt.columns
                        },
                        inplace=True
                    )

                    if target == "residual":
                        timeSeries_gt = residual_gt.copy()
                        timeSeries_infer = residual_infer.copy()
                    else:
                        timeSeries_gt = TWH_gt.copy()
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

                        # 동시간대 관측자료 같이 그리기 ...
                        obs = joblib.load(
                            f"/home/sdh/HTY/data/processed/{cfg.station}_lag6_predict_TyphoonV2.pkl"
                        )["y"]

                        # 보고서용 그림 그리기.
                        # TODO:FIXME: 이건 residual이나 twh일때나 모두 그려야 하므로 인자 바꿔서 넣기
                        draw_time_indices_obs_pred_and_others_reportVersion(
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
                            # y_mohid_future=y_mohid_future,
                            tide_astronomical=timeSeries_tideAstro,
                            # timeSeries_kma=timeSeries_kma_whole,
                            obs=obs,
                        )

                        # draw_time_indices_obs_pred_and_others_presentationVer(
                        #     cfg,
                        #     event_name,
                        #     timeSeries_gt.loc[itsct_event],
                        #     timeSeries_infer.loc[itsct_event],
                        #     target,
                        #     dataSet,
                        #     time_idx,
                        #     x,
                        #     x_ticks,
                        #     xticklabels,
                        #     # y_mohid_future=y_mohid_future,
                        #     tide_astronomical=timeSeries_tideAstro,
                        #     # timeSeries_kma=timeSeries_kma_whole,
                        #     obs=obs_select,
                        # )

            # 항 별로 전체 기간 (tr + val + te) 성능 추출
            # train, test 각각 구할거 없음
            if dataSet == "trainSet" and not df_record_recored:
                df_record = get_whole_time_scores(
                    cfg,
                    df_record,
                    residual_gt_whole,
                    residual_infer_whole,
                    TWH_gt_whole,
                    y_mohid_future,
                )
                df_record_recored = True

    df_record.to_csv(f"{cfg.save_dir}/whole_score_record.csv", encoding="euc-kr")
