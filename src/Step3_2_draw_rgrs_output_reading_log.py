from typing import Union

import os
import joblib
import pandas as pd
import numpy as np
import argparse

from pathlib import Path
from omegaconf import DictConfig, OmegaConf

from utils import convert_pred_hours, is_df_column_sorted_in_timeOrder
from utils_metrics import calculate_metrics_regression

from Step1_preprocessing_utils import (
    get_meteoTsunami_indices,
    get_riverHeight_indices,
    get_x_from_AImodel_pred_output,
    replace_Xy_with_numerical_model,
)

from Step2_kfold_cross_validation import get_class_weight
from Step2_pre_train_ml import load_and_filter_y

from utils_visualize_HTY import (
    draw_time_series_twoData_and_save,
    plot_3bar_graph_and_save,
    plot_hist2d_and_save,
    plot_score_per_prediciton_time_2barGraph,
    plot_score_per_prediciton_time_1barGraph,
)
from Step3_3_get_train_results import get_train_result
from Step3_utils import get_best_model_results


def select_targets_and_draw_various_plots(
    cfg: OmegaConf,
    best_csv: pd.DataFrame,
    is_typhoon: list,
    weight: pd.Series,
    X_input: pd.DataFrame,
    y_input: pd.DataFrame,
    tide_pred: pd.DataFrame = None,
    gt_TWH: pd.DataFrame = None,
) -> None:
    # FIXME 여기서도, 2개 지점 중 한 지점만 대상인데, time index로 잡아버려서 나중에
    # 유의미하지 않은 지점의 같은 시점도 잡혀버리지는 않나 ?
    # is_typhoon는 딱히 지점별로 중복이랄 것 없이 태풍 정보 가져옴.
    typhoon_indices = is_typhoon[is_typhoon > 0].index
    meteo_indices = get_meteoTsunami_indices()
    riverHeight_indices = get_riverHeight_indices()
    idx_weighted_time = X_input[weight > 1].index

    intersection_typhoon = best_csv.index.intersection(typhoon_indices)
    intersection_noTyphoon = best_csv.drop(intersection_typhoon).index
    intersection_meteo = best_csv.index.intersection(meteo_indices)
    intersection_riverHeight = best_csv.index.intersection(riverHeight_indices)

    # 현재시간이 파고 3? 5?이상인 것들 혹은 residual이 높은 것들
    intersection_typhoon_weightTarget = intersection_typhoon.intersection(
        idx_weighted_time
    )
    intersection_noTyphoon_weightTarget = best_csv.drop(
        intersection_typhoon_weightTarget
    ).index
    intersection_meteo_weightTarget = intersection_meteo.intersection(idx_weighted_time)
    intersection_weightTarget = best_csv.index.intersection(idx_weighted_time)

    # FIXME 그리고자 하는 것 최종 선택 !
    # best_csv_typhoon_to_plot = best_csv.loc[intersection_typhoon_weightTarget, :]
    best_csv_typhoon_to_plot = best_csv.loc[intersection_typhoon, :]
    best_csv_meteo_to_plot = best_csv.loc[intersection_meteo, :]
    best_csv_weightTarget_to_plot = best_csv.loc[intersection_weightTarget, :]
    best_csv_riverHeight_to_plot = best_csv.loc[intersection_riverHeight, :]

    best_csvs = [
        best_csv_typhoon_to_plot,
        best_csv_meteo_to_plot,
        best_csv_weightTarget_to_plot,
        best_csv_riverHeight_to_plot,
    ]

    if tide_pred is not None:
        tide_pred_typhoon_to_plot = tide_pred.loc[intersection_typhoon, :]
        tide_pred_meteo_to_plot = tide_pred.loc[intersection_meteo, :]
        tide_pred_weightTarget_to_plot = tide_pred.loc[intersection_weightTarget, :]
        tide_pred_riverHeight_to_plot = tide_pred.loc[intersection_riverHeight, :]
    else:
        tide_pred_typhoon_to_plot = None
        tide_pred_meteo_to_plot = None
        tide_pred_weightTarget_to_plot = None
        tide_pred_riverHeight_to_plot = None

    tide_preds = [
        tide_pred_typhoon_to_plot,
        tide_pred_meteo_to_plot,
        tide_pred_weightTarget_to_plot,
        tide_pred_riverHeight_to_plot,
    ]

    if gt_TWH is not None:
        gt_TWH_typhoon_to_plot = gt_TWH.loc[intersection_typhoon, :]
        gt_TWH_meteo_to_plot = gt_TWH.loc[intersection_meteo, :]
        gt_TWH_weightTarget_to_plot = gt_TWH.loc[intersection_weightTarget, :]
        gt_TWH_riverHeight_to_plot = gt_TWH.loc[intersection_riverHeight, :]
    else:
        gt_TWH_typhoon_to_plot = None
        gt_TWH_meteo_to_plot = None
        gt_TWH_weightTarget_to_plot = None
        gt_TWH_riverHeight_to_plot = None
    gt_TWHs = [
        gt_TWH_typhoon_to_plot,
        gt_TWH_meteo_to_plot,
        gt_TWH_weightTarget_to_plot,
        gt_TWH_riverHeight_to_plot,
    ]

    df_residual = pd.read_csv(
        "data/수치모델/processed/processed_tide_from_MOHID_allStations.csv",
        index_col="Unnamed: 0",
    )
    df_residual.index = pd.to_datetime(df_residual.index)

    # 예측시간 별 성능지표 시계열
    if cfg.draw_performance_eachTime_bargraph:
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

        dataset = "trainSet" if cfg_base.analyze_trainSet else "testSet"

        if cfg.pred_feature in ["ws", "ap", "wh"]:
            X_nm, y_nm, nm_data_lag, nm_data_future = replace_Xy_with_numerical_model(
                cfg, X_input.copy(), y_input.copy()
            )

            intersection_nm = X_nm.index.intersection(best_csv.index)
            df_one_feature = best_csv.loc[intersection_nm].filter(
                like=f"{cfg.pred_feature}"
            )

            # 비교할 3가지 정보 추출
            obs = df_one_feature.filter(like="obs")
            pred_ai = df_one_feature.filter(like="infer")
            pred_nm = y_nm.loc[intersection_nm] + obs.values

            # nan제거
            bool1 = obs.isna().any(axis=1) if obs.ndim > 1 else obs.isna()
            bool2 = pred_ai.isna().any(axis=1) if pred_ai.ndim > 1 else pred_ai.isna()
            bool3 = pred_nm.isna().any(axis=1) if pred_nm.ndim > 1 else pred_nm.isna()
            drop_mask = bool1 | bool2 | bool3

            obs = obs.iloc[np.flatnonzero(~drop_mask)]
            pred_ai = pred_ai.iloc[np.flatnonzero(~drop_mask)]
            pred_nm = pred_nm.iloc[np.flatnonzero(~drop_mask)]

            # 24시간별로 성능 기록해서 그리기
            corr_list_ai = []
            rmse_list_ai = []
            corr_list_nm = []
            rmse_list_nm = []
            for i in range(len(cfg.pred_hour_decoded)):
                obs_one_time = obs.filter(like=f"{i + 1:02d}")
                pred_ai_one_time = pred_ai.filter(like=f"{i + 1:02d}")
                pred_nm_one_time = pred_nm.filter(like=f"{i + 1:02d}")

                score_ai = calculate_metrics_regression(
                    obs=obs_one_time, infer=pred_ai_one_time
                )
                score_nm = calculate_metrics_regression(
                    obs=obs_one_time, infer=pred_nm_one_time
                )

                corr_list_ai.append(score_ai["corr"])
                rmse_list_ai.append(score_ai["rmse"])
                corr_list_nm.append(score_nm["corr"])
                rmse_list_nm.append(score_nm["rmse"])

            x = np.arange(len(pred_ai.columns))
            x_ticks = x[::4]
            x_ticks = np.append(x_ticks, 23)
            xticklabels = [f"{i + 1}h" for i in x_ticks]

            save_path = (
                f"{cfg.save_dir}/metrics_timeSeries_{cfg.station}-{cfg.site}_"
                + f"{cfg.pred_feature}_{model_version}_pred[{cfg.pred_hour}]_{dataset}.jpg"
            )

            plot_score_per_prediciton_time_2barGraph(
                x,
                rmse_list_ai,
                corr_list_ai,
                rmse_list_nm,
                corr_list_nm,
                data1_label="metric_AI",
                data2_label="metric_NM",
                x_ticks=x_ticks,
                xticklabels=xticklabels,
                y_range=Y_RANGE[cfg.pred_feature],
                color_data1="gray",
                color_data2="palegreen",
                ylabel_size=15,
                suptitle=f"{cfg.station}-{cfg.site} {feature_name_fullname[cfg.pred_feature]}",
                suptitle_size=20,
                save_path=save_path,
            )

        # residual은 수치모델자료가 없으므로 따로 그림
        elif cfg.pred_feature in ["residual"]:
            # FIXME? 얘는 위에 수치모델 자료 쓴 기간보다 더 김. 수치모델 자료 기간이 짧으니까

            # 비교할 3가지 정보 추출
            df_one_feature = best_csv.filter(like=f"{cfg.pred_feature}")
            obs = df_one_feature.filter(like="obs")
            pred_ai = df_one_feature.filter(like="infer")

            # nan제거
            bool1 = obs.isna().any(axis=1) if obs.ndim > 1 else obs.isna()
            bool2 = pred_ai.isna().any(axis=1) if pred_ai.ndim > 1 else pred_ai.isna()
            drop_mask = bool1 | bool2

            obs = obs.iloc[np.flatnonzero(~drop_mask)]
            pred_ai = pred_ai.iloc[np.flatnonzero(~drop_mask)]

            # 24시간별로 성능 기록해서 그리기
            corr_list_ai = []
            rmse_list_ai = []
            for i in range(len(cfg.pred_hour_decoded)):
                obs_one_time = obs.filter(like=f"{i:02d}")
                pred_ai_one_time = pred_ai.filter(like=f"{i:02d}")

                score_ai = calculate_metrics_regression(
                    obs=obs_one_time, infer=pred_ai_one_time
                )

                corr_list_ai.append(score_ai["r2"])
                rmse_list_ai.append(score_ai["rmse"])

            x = np.arange(len(pred_ai.columns))
            x_ticks = x[::4]
            x_ticks = np.append(x_ticks, 23)
            xticklabels = [f"{i + 1}h" for i in x_ticks]
            save_path = (
                f"{cfg.save_dir}/metrics_timeSeries_{cfg.station}-{cfg.site}_"
                + f"{cfg.pred_feature}_{model_version}_pred[{cfg.pred_hour}]_{dataset}.jpg"
            )

            plot_score_per_prediciton_time_1barGraph(
                x,
                rmse_list_ai,
                corr_list_ai,
                data1_label="metric_AI",
                x_ticks=x_ticks,
                xticklabels=xticklabels,
                y_range=Y_RANGE[cfg.pred_feature],
                color_data1="gray",
                ylabel_size=15,
                suptitle=f"{cfg.station}-{cfg.site} {feature_name_fullname[cfg.pred_feature]}",
                suptitle_size=20,
                save_path=save_path,
            )

    if cfg.draw_performance_bargraph:
        # typhoon era
        typhoon_obs = best_csv_typhoon_to_plot.filter(like="obs")
        typhoon_pred = best_csv_typhoon_to_plot.filter(like="infer")

        itsct1 = typhoon_pred.index.intersection(df_residual.index)
        gt_TWH_typhoon = gt_TWH_typhoon_to_plot.loc[itsct1]
        residual_typhoon = tide_pred_typhoon_to_plot.loc[itsct1]
        TWHmodel_typhoon = (
            typhoon_pred.loc[itsct1].values
            + tide_pred_typhoon_to_plot.loc[itsct1].values
        )
        TWH_MOHID_typhoon = df_residual.loc[itsct1, cfg.station]

        # meteo era
        meteo_obs = best_csv_meteo_to_plot.filter(like="obs")
        meteo_pred = best_csv_meteo_to_plot.filter(like="infer")

        itsct2 = meteo_pred.index.intersection(df_residual.index)
        gt_TWH_meteo = gt_TWH_meteo_to_plot.loc[itsct2]
        residual_meteo = tide_pred_meteo_to_plot.loc[itsct2]
        TWHmodel_meteo = (
            meteo_pred.loc[itsct2].values + tide_pred_meteo_to_plot.loc[itsct2].values
        )
        TWH_MOHID_meteo = df_residual.loc[itsct2, cfg.station]

        # all era
        data_obs = best_csv.filter(like="obs")
        data_pred = best_csv.filter(like="infer")

        itsct3 = best_csv.index.intersection(df_residual.index)
        gt_TWH_all = gt_TWH.loc[itsct3]
        residual_all = tide_pred.loc[itsct3]
        TWHmodel_all = data_pred.loc[itsct3].values + tide_pred.loc[itsct3].values
        TWH_MOHID_all = df_residual.loc[itsct3, cfg.station]

        def get_rmse(obs=any, infer=any):
            return np.sqrt(np.mean((obs - infer) ** 2))

        values1 = (
            np.round(
                [
                    get_rmse(
                        gt_TWH_typhoon.values.squeeze(),
                        residual_typhoon.values.squeeze(),
                    ),
                    get_rmse(
                        gt_TWH_meteo.values.squeeze(), residual_meteo.values.squeeze()
                    ),
                    get_rmse(
                        gt_TWH_all.values.squeeze(), residual_all.values.squeeze()
                    ),
                ],
                4,
            )
            * 100
        )
        values2 = (
            np.round(
                [
                    get_rmse(
                        gt_TWH_typhoon.values.squeeze(), TWHmodel_typhoon.squeeze()
                    ),
                    get_rmse(gt_TWH_meteo.values.squeeze(), TWHmodel_meteo.squeeze()),
                    get_rmse(gt_TWH_all.values.squeeze(), TWHmodel_all.squeeze()),
                ],
                4,
            )
            * 100
        )
        values3 = (
            np.round(
                [
                    get_rmse(
                        gt_TWH_typhoon.values.squeeze(),
                        TWH_MOHID_typhoon.values.squeeze(),
                    ),
                    get_rmse(
                        gt_TWH_meteo.values.squeeze(), TWH_MOHID_meteo.values.squeeze()
                    ),
                    get_rmse(
                        gt_TWH_all.values.squeeze(), TWH_MOHID_all.values.squeeze()
                    ),
                ],
                4,
            )
            * 100
        )

        bar_graph_path = f"results/{cfg.exp_name}/metric_bargraph"
        if not os.path.exists(bar_graph_path):
            os.makedirs(bar_graph_path)

        dataset = "trainSet" if cfg_base.analyze_trainSet else "testSet"
        save_path = f"{bar_graph_path}/{cfg.station}_bargraph_{dataset}.jpg"
        plot_3bar_graph_and_save(
            x_labels=["typhoon", "meteo", "all"],
            data1=values1,
            data2=values2,
            data3=values3,
            data1_label="residual",
            data2_label="Ours",
            data3_label="MOHID",
            ylabel="RMSE(cm)",
            title=f"{cfg.station}",
            bar_width=0.15,
            save_path=save_path,
            dpi=100,
            legend_loc="upper left",
        )

    if cfg.draw_hist2d:
        data_obs = best_csv.filter(like="obs")
        data_pred = best_csv.filter(like="infer")

        itsct = best_csv.index.intersection(gt_TWH.index)
        data_TWH_obs = gt_TWH.loc[itsct]
        data_TWH_pred = (
            best_csv.loc[itsct].filter(like="infer") + tide_pred.loc[itsct].values
        )

        itsct2 = data_TWH_obs.index.intersection(df_residual.index)
        # data_TWH_NM = data_NM.loc[itsct2]
        data_TWH_obs = data_TWH_obs.loc[itsct2]
        data_TWH_pred = data_TWH_pred.loc[itsct2]

        hist2d_path = f"results/{cfg.exp_name}/hist2d"
        if not os.path.exists(hist2d_path):
            os.makedirs(hist2d_path)

        dataset = "trainSet" if cfg_base.analyze_trainSet else "testSet"
        save_path = f"{hist2d_path}/{cfg.station}_histo2d_{dataset}.jpg"

        value_range = {"Incheon": [-1, 10], "Janghang": [-1, 8.2], "Tongyeong": [-1, 4]}

        plot_hist2d_and_save(
            data_TWH_obs.squeeze(),
            data_TWH_pred.squeeze(),
            figsize=[7, 7],
            font_size=15,
            font_weight="bold",
            suptitle=f"{cfg.station}",
            x_range=value_range[cfg.station],
            y_range=value_range[cfg.station],
            xlabel="observation",
            ylabel="prediction",
            cbar_max=150,
            cbar_fraction=0.047,
            save_path=save_path,
        )

    if cfg.analyze_trainSet:
        dir_path = (
            # f"results/{cfg.exp_name}/Timeseries_TWH_"
            f"results/{cfg.exp_name}/Timeseries_{cfg.pred_feature}_"
            + f"{cfg.station}_{cfg.site}_trainset"
        )
    else:
        dir_path = (
            # f"results/{cfg.exp_name}/Timeseries_TWH_"
            f"results/{cfg.exp_name}/Timeseries_{cfg.pred_feature}_"
            + f"{cfg.station}_{cfg.site}_testset"
        )

    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    if cfg.is_timeseries_forecast:
        # cfg.draw_target_keywords 가 2개 세팅되어있으면 list들에서 앞에 2개만 꺼내쓰네
        for best_csv_tmp, tidePred_tmp, gt_TWH_tmp, keyword in zip(
            best_csvs, tide_preds, gt_TWHs, cfg.draw_target_keywords
        ):
            assert len(X_input.columns) > 0, "strange X_input"

            # n_items = len(set([item.split("_")[0] for item in X_input.columns]))
            # num_main_subplot = 2 if "reproduce" in cfg.exp_name else 1
            # nrows = n_items + num_main_subplot
            # if not cfg.draw_input:
            #     nrows = nrows - n_items
            # FIG_SIZE = (10, nrows * 3)
            Y_RANGE = {
                "ap": [970, 1025],
                "wh": [0, 6],
                "ws": [0, 15],
                "wp": [0, 10],
                "riverHeight": [0, 5],
                "residual": [-1.5, 1.5],
            }

            time_indices = best_csv_tmp.index
            feature_name = best_csv_tmp.columns[0].split("_")[-1]

            if cfg.pred_feature != "residual":
                site_idx = cfg.sites.index(cfg.site) + 1
                input_ts = X_input.filter(like=cfg.pred_feature).filter(
                    like=f"{cfg.y_keyword}{site_idx}"
                )
            else:
                input_ts = X_input.filter(like=cfg.pred_feature)
            obs_ts = best_csv_tmp.filter(like="obs")
            infer_ts = best_csv_tmp.filter(like="infer")
            dummy_ts = input_ts.copy()
            dummy_ts[:] = np.nan

            data_obs = pd.concat([input_ts, obs_ts], axis=1)
            data_infer = pd.concat([dummy_ts, infer_ts], axis=1)

            x = np.arange(len(data_infer.columns))
            x_ticks = x[::3]
            xticklabels = [f"+{i-6}h" if i >= 6 else f"-{6-i}h" for i in x][::3]

            for i, time_idx in enumerate(time_indices):
                # 인접한 시간 너무 많이 뽑아봤자 안보니깐 추출 간격 줄임.
                if not i % (len(cfg.pred_hours_decoded[0]) // 4) == 0:
                    continue
                save_path = f"{dir_path}/{keyword}_{time_idx}.jpg"
                draw_time_series_twoData_and_save(
                    data_obs.loc[time_idx],
                    data_infer.loc[time_idx],
                    x=x,
                    title=f"{cfg.station}_{cfg.site}_{cfg.pred_feature}_{time_idx}",
                    label_infer_name=f"{cfg.pred_feature}_AI",
                    label_gt_name=f"{cfg.pred_feature}_obs",
                    save_path=save_path,
                    x_ticks=x_ticks,
                    xticklabels=xticklabels,
                    dpi=100,
                    dot_size=10,
                    # y_range=Y_RANGE[cfg.pred_feature],
                    # legend_loc = "upper center"
                    # fontsize = 12
                )
    # else: # FIXME from : to 까지 모든자료가 있지 않은 상황에서 에러남. 기존에 어떻게 했는지 모르것넹
    #     # draw timeSeries from point forecasting
    #     for best_csv_tmp, tidePred_tmp, gt_TWH_tmp, keyword in zip(
    #         best_csvs, tide_preds, gt_TWHs, cfg.draw_target_keywords
    #     ):
    #         # typhoon, meteo, weightTarget, riverheight시기 별로 각각 그림
    #         # 예측 결과 시간 instance 따라서 잘라서 그리면 됨.

    #         to = None
    #         for time in best_csv_tmp.index:
    #             if to is not None and time <= to:
    #                 continue
    #             to = time + pd.Timedelta("49H")

    #             save_path = f"{dir_path}/{keyword}_{time}.jpg"
    #             data_obs = best_csv_tmp.filter(like="obs").loc[time:to]
    #             data_pred = best_csv_tmp.filter(like="infer").loc[time:to]
    #             data_tidePred = tidePred_tmp.loc[time:to]

    #             # filtering
    #             itsct = data_obs.index.intersection(df_residual.index)
    #             if len(itsct) == 0:
    #                 continue
    #             else:
    #                 data_obs = data_obs.loc[itsct]
    #                 data_pred = data_pred.loc[itsct]
    #                 data_NM = df_residual.loc[itsct]
    #                 data_tidePred = data_tidePred.loc[itsct]

    #             # Numerical model자료는 full time으로 있지만 obs,pred는 결측 존재
    #             data_NM = data_NM.filter(like=cfg.station).loc[data_pred.index]
    #             data_NM[:] = data_NM.values - (data_tidePred.values + data_obs.values)

    #             # if draw TWH not residual
    #             # data_obs[:] = data_obs.values + data_tidePred.values
    #             # data_pred[:] = data_pred.values + data_tidePred.values

    #             if len(data_NM) != len(data_obs):
    #                 raise ValueError("numerical data has less data than obs!")

    #             x_index = np.arange(len(data_obs))

    #             if len(data_obs) > 40:
    #                 x_ticks = x_index[::10]
    #             else:
    #                 x_ticks = x_index[::6]

    #             xticklabels = data_obs.iloc[x_ticks].index

    #             # 여러 시간대가 합쳐져서 timedelta로 불러오면 덜 잡히는 instance가 있음
    #             # 이들에 대해서 따로 처리해줘야 함.

    #             best_csv_tmp.index = pd.to_datetime(best_csv_tmp.index)

    #             rmse_obs_pred = np.sqrt(
    #                 np.mean(
    #                     (data_pred.values.squeeze() - data_obs.values.squeeze()) ** 2
    #                 )
    #             )
    #             rmse_obs_NM = np.sqrt(
    #                 np.mean((data_NM.values.squeeze() - data_obs.values.squeeze()) ** 2)
    #             )

    #             draw_time_series_twoData_and_save(
    #                 data_obs,
    #                 data_pred,
    #                 data_other=data_NM,
    #                 title=f"RMSE(ours): {rmse_obs_pred: .2f}m,  RMSE(MOHID): {rmse_obs_NM: .2f}m",
    #                 x=x_index,
    #                 y_label_name="tide (m)",
    #                 # y_range=[-1.6, 1.6],
    #                 label_infer_name=f"tide_obs",
    #                 label_obs_name=f"tide_reproduced",
    #                 label_other_name="MOHID",
    #                 x_ticks=x_ticks,
    #                 xticklabels=xticklabels,
    #                 dpi=100,
    #                 dot_size=40,
    #                 line_color="k",
    #                 line_alpha=1.0,
    #                 line_width=4,
    #                 zorder_plot=0,
    #                 zorder_scatter=1,
    #                 scatter_marker="o",
    #                 legend_loc="upper right",
    #                 save_path=save_path,
    #             )

    # # obs, pred scatter plot
    # plot_and_save_scatterPlot(
    #     cfg.station,
    #     cfg.pred_feature,
    #     cfg.model_version,
    #     best_csv.loc[intersection_typhoon, :],
    #     best_csv.loc[intersection_noTyphoon, :],
    #     cfg,
    #     save_suffix=f"{suffix}",
    # )

    # plot_score_per_prediciton_time_scatter(
    #     cfg,
    #     cfg.station,
    #     cfg.pred_feature,
    #     cfg.model_version,
    #     best_csv,
    #     save_suffix=f"{suffix}",
    # )


def visualize_using_log(
    cfg: Union[DictConfig, OmegaConf],
    roc: str,
    df_record: pd.DataFrame,
) -> None:
    """
    ??? 아래 if __name__ == "__main__":에 쓴 변수들이
    global variable처럼 이 함수 내에도 활용이 되네 ...
    """
    meta = {}

    site_idx = cfg.sites.index(cfg.site) + 1

    # best model 추려서 결과 확인
    target_prefix = (
        f"./outputs/log_{cfg.exp_name}/{cfg.station}/{cfg.site}/{cfg.pred_hour}/"
        + f"{cfg.pred_feature}/{cfg.model_version}/"
    )
    target_suffix = f"_{roc}"
    (
        best_model_name,
        best_trial,
        best_value,
        best_metrics,
        study_path_to_date,
    ) = get_best_model_results(
        cfg, target_prefix=target_prefix, target_suffix=target_suffix
    )
    cfg.model_name = best_model_name

    # assert best_value > 0, "f1 score is strange T_T"
    if best_model_name is None:
        print("best model name is strange !!!")
        return

    if best_metrics is None:
        print("best model metrics is strange !!!")
        return

    # X 불러오기
    if "reproduce" in cfg.exp_name and cfg.reproduce.train_with == "step1Te":
        # FIXME 일단 lgb만 돌리고 있어서 lgb로 하드코딩함.
        # TWH 모델 입력자료 가시화를 위한 데이터 부르기
        # 특징별 예측 모델의 결과로 학습하는 경우면, 모델 output record를 다시 읽는것
        X_input = get_x_from_AImodel_pred_output(cfg)

    else:
        # 관측자료를 입력으로 하는경우: 전처리 결과 읽음
        X_input = joblib.load(cfg.processed_obs_path)["x"]
        y_input = load_and_filter_y(cfg)

        names = []
        for c1, c2 in X_input.columns:
            if c2 == "":
                names.append(f"{c1}")
            else:
                names.append(f"{c1}_{c2}")
        X_input = X_input.set_axis(names, axis=1)

    # total wave height 정답값 (ground truth TWH) 같이 그려야하니 저장한 자료 불러오기
    # train 분석모드이건, test 분석모드이건, best_csv의 index에 해당하는 아이를 불러오면 됨.
    gt_TWH = None
    tide_pred = None
    if "reproduce" in cfg.exp_name:
        # reproduction task에서의 y 불러오기
        gt_TWH = joblib.load(cfg.processed_obs_path)["y_TWH"].reset_index()

        if gt_TWH.columns[0] == "index":
            gt_TWH = gt_TWH.set_index("index")
        elif gt_TWH.columns[0] == "Time":
            gt_TWH = gt_TWH.set_index("Time")
        else:
            gt_TWH = gt_TWH.set_index("datetime")

        # # unique()안하면 중복 index가 여러번 호출되서 2 * 2배 됨
        # gt_TWH = gt_TWH.loc[pd.to_datetime(best_csv.index.unique())]

        # laod prediction target : y_residual
        y_residual = joblib.load(cfg.processed_obs_path)["y_residual"].reset_index()

        if y_residual.columns[0] == "index":
            y_residual = y_residual.set_index("index")
        elif y_residual.columns[0] == "Time":
            y_residual = y_residual.set_index("Time")
        else:
            y_residual = y_residual.set_index("datetime")

        # # unique()안하면 중복 index가 여러번 호출되서 2 * 2배 됨
        # y_residual = y_residual.loc[pd.to_datetime(best_csv.index.unique())]

        assert (
            sum(gt_TWH.index.unique() != y_residual.index.unique()) == 0
        ), "같은 전처리 함수 결관데 인덱스가 다르다고 ?!"

        # 예측조위 인덱스 조정
        tide_pred = pd.DataFrame(
            index=y_residual.index,
            data=(gt_TWH.values - y_residual.values),
            columns=["tidePred_future00"],
        )

        if cfg.is_timeseries_forecast:
            tide_pred = tide_pred[
                tide_pred.columns.drop(list(tide_pred.filter(regex="00")))
            ]
            gt_TWH = gt_TWH[gt_TWH.columns.drop(list(gt_TWH.filter(regex="00")))]
    else:
        # prediction task에서의 y 불러오기
        _y = joblib.load(cfg.processed_obs_path)["y"]
        _y = _y[_y.columns.drop(list(_y.filter(regex="00")))]

        if cfg.pred_feature != "residual":
            if cfg.pred_feature == "riverHeight":
                y = _y.filter(like=f"{cfg.pred_feature}{site_idx}")
            else:
                y = _y.filter(like=cfg.pred_feature).filter(
                    like=f"{cfg.y_keyword}{site_idx}"
                )
        else:
            y = _y.filter(like=cfg.pred_feature)

        if cfg.is_timeseries_forecast:
            if not is_df_column_sorted_in_timeOrder(cfg, y, is_future=True):
                y = y.iloc[:, ::-1]

    meta["is_typhoon"] = X_input.is_typhoon
    meta["datetime"] = X_input["datetime"]
    if cfg.merging_each_site_fashion == "row":
        meta["site"] = X_input["site"]

    # remove meta from X
    X_input = X_input.drop(columns=list(meta.keys()))

    # add additional meta
    if "reproduce" in cfg.exp_name:
        meta[f"weight_by_{cfg.pred_feature}"] = get_class_weight(cfg, y_residual)
    else:
        meta[f"weight_by_{cfg.pred_feature}"] = get_class_weight(cfg, y)

    if cfg.merging_each_site_fashion == "column":
        meta["site"] = cfg.site

    if cfg.each_input_feature:
        # target과 동일한 feature만 입력으로 사용
        X_input = X_input.filter(like=cfg.pred_feature)

    assert len(X_input.columns) > 0, "no features remained !"

    # model prediction result 불러오기
    if cfg.analyze_trainSet:
        # check train results of best model (refit if needed)
        best_csv = get_train_result(cfg, study_path_to_date)
        # raise ValueError("Number of features of the model must "
        # ValueError: Number of features of the model must match the input.
        # Model n_features_ is 98 and input n_features is 79
    else:
        # check test results of best model
        best_csv_str = f"{study_path_to_date}/obs_pred_allCV_best_{cfg.site}.csv"
        best_csv = pd.read_csv(best_csv_str)

        if best_csv.columns[0] == "Unnamed: 0":
            best_csv = best_csv.set_index("Unnamed: 0")
        elif best_csv.columns[0] == "Time":
            best_csv = best_csv.set_index("Time")
        else:
            best_csv = best_csv.set_index("datetime")
    best_csv.index = pd.to_datetime(best_csv.index)

    # filter metrics with metrics specified on configure file
    metrics = cfg.metrics[roc]
    recalc_metrics = calculate_metrics_regression(
        obs=best_csv.filter(like="obs"), infer=best_csv.filter(like="infer")
    )

    dataset = "trainSet" if cfg_base.analyze_trainSet else "testSet"

    recalc_selected_metrics = [recalc_metrics[item] for item in metrics]

    df_record.loc[len(df_record), :] = (
        [f"{cfg.station}-{cfg.site}-{cfg.pred_feature}", cfg.pred_hour, dataset]
        + recalc_selected_metrics
        + [best_model_name]
    )

    # ["times", "dataSet", "mae", "mse", "rmse", "corr", "r2", "model"]

    # show result
    print(
        f"\n----{dataset} {model_version} {cfg.station}-{cfg.site}-"
        + f"{cfg.pred_feature} ----\n{df_record.iloc[len(df_record) - 1]}"
    )

    # plot many things
    select_targets_and_draw_various_plots(
        cfg,
        best_csv,
        meta["is_typhoon"],
        meta[f"weight_by_{cfg.pred_feature}"],
        X_input,
        y_input,
        tide_pred=tide_pred,
        gt_TWH=gt_TWH,
    )

    return df_record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="HTY result visualization code")
    parser.add_argument(
        "--config_name",
        type=str,
        default=f"config.yaml",
        # default=f"config_TWH.yaml",
        help="config for an experiment",
    )
    args = parser.parse_args()

    cfg_base = OmegaConf.load(f"./conf/{args.config_name}")

    if "reproduce" in cfg_base.exp_name:
        pred_hours = [0]
        cfg_base.pred_features = ["residual"]
        cfg_base.is_timeseries_forecast = False
        cfg_base.do_diff_input = False
        cfg_base.y_keyword = "residual"
        cfg_base.data_obs_suffix += "_reproduce"

    elif "predict" in cfg_base.exp_name:
        pred_hours = ["range(1_24_1)"]
        cfg_base.pred_features = ["ap", "wh", "ws", "residual"]
        cfg_base.is_timeseries_forecast = True
        if "obsNMresidual" in cfg_base.exp_name:
            cfg_base.do_diff_input = False
        else:
            cfg_base.do_diff_input = True
        cfg_base.y_keyword = "buoyKMA"
        cfg_base.data_obs_suffix += "_predict"

    else:
        raise ValueError()

    cfg_base.pred_hours_decoded = convert_pred_hours(pred_hours)

    # meta_types 이름 수정 (Omegaconfig 문법으로 안되는 부분이 있더라 ...)
    if cfg_base.is_regressor:
        roc = "rgrs"
    else:
        roc = "clsf"
    cfg_base.roc = roc

    if "reproduce" in cfg_base.exp_name and cfg_base.reproduce.train_with == "step1Te":
        cfg_base.data_obs_suffix = cfg_base.reproduce.data_obs_suffix
        cfg_base.cv_periods = cfg_base.reproduce.cv_periods_TWH

    df_record = pd.DataFrame(
        columns=cfg_base.metrics[roc] + ["model"],
    )

    cfg_base.best_criteria = cfg_base.best_criteria[roc]

    save_dir = cfg_base.save_dir
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # =================
    df_record = pd.DataFrame(
        columns=[
            "station-site-feature",
            "times",
            "dataSet",
            "mae",
            "mse",
            "rmse",
            "corr",
            "r2",
            "model",
        ]
    )

    # FIXME: hard coding
    for dataSet in [
        "trainSet",
        "testSet",
    ]:
        if dataSet == "trainSet":
            cfg_base.analyze_trainSet = True
        else:
            cfg_base.analyze_trainSet = False

        for feature in cfg_base.pred_features:
            cfg_base.pred_feature = feature

            for station in cfg_base.stations:
                cfg_base.station = station

                if (
                    "reproduce" in cfg_base.exp_name
                    or cfg_base.pred_feature == "residual"
                ):
                    sites = ["allSite"]
                else:
                    csvs = os.listdir(f"{cfg_base.data_path}/{cfg_base.station}/해양기상부이")
                    sites = [item.split("_")[-1][:-4] for item in csvs]
                cfg_base.sites = sites

                for site in sites:
                    cfg_base.site = site

                    for model_version in cfg_base.model_versions:
                        cfg = cfg_base.copy()
                        cfg.processed_obs_path = (
                            f"{cfg.processed_obs_path}/"
                            + f"{station}_{cfg.data_obs_suffix}.pkl"
                        )

                        for pred_hour_idx, pred_hour in enumerate(pred_hours):
                            cfg.pred_hour = pred_hour
                            cfg.pred_hour_decoded = cfg.pred_hours_decoded[
                                pred_hour_idx
                            ]
                            cfg.model_version = model_version

                            df_record = visualize_using_log(cfg, roc, df_record)

            if "predict" in cfg.exp_name and station == "Janghang":
                cfg.pred_feature = "riverHeight"

                csvs = os.listdir(f"{cfg.data_path}/{cfg.station}/홍수통제소")
                sites = [item.split("_")[-1][:-4] for item in csvs]
                cfg.sites = sites

                for site in sites:
                    cfg.site = site

                    df_record = visualize_using_log(cfg, roc, df_record)

    print(df_record)
    df_record.to_csv(f"results/summary_{cfg.exp_name}.csv", encoding="euc-kr")
