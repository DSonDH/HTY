import os
import joblib
import pandas as pd
import numpy as np

from typing import Union
from omegaconf import DictConfig, OmegaConf
from sklearn import linear_model
from utils_preprocess import replace_Xy_with_numerical_model
from utils import is_df_column_sorted_in_timeOrder, get_best_model_results
from utils_load_data import (
    load_and_filter_y,
    get_meteoTsunami_indices,
    get_riverHeight_indices,
    get_TOHT_indices,
    get_typhoon_indices_reading_file,
)
from utils_visualize import (
    plot_2barGraph,
    plot_hist2d_and_save,
    plot_3bar_graph_and_save,
    draw_time_series_data_and_save,
    draw_time_series_input_and_save,
    plot_score_per_prediciton_time_2barGraph,
    plot_score_per_prediciton_time_1barGraph,
    plot_score_per_prediciton_4barGraph,
    draw_time_series_data_as_twinX_and_save,
    plot_model_out_with_obs_paper_version,
    plot_model_out_with_obs_paper_version_janghang_riverHeight,
)
from utils_metrics import calculate_metrics_regression
from utils_train import get_class_weight, get_train_result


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


def check_y_by_drawing(cfg: OmegaConf, y: pd.DataFrame, y_nonan: pd.DataFrame):
    if not os.path.exists(f"results/input_residual_visualization_{cfg.station}"):
        os.makedirs(f"results/input_residual_visualization_{cfg.station}")

    for col in y_nonan.filter(like=cfg.infer_feature).columns:
        y_tmp = y_nonan[col]

        indices = y_tmp.index[:: 24 * 30].to_list()
        indices.append(y_tmp.index[-1])
        for i, time in enumerate(indices[:-1]):
            save_path = (
                f"results/input_residual_visualization_{cfg.station}/{col}_{time}.jpg"
            )
            data = y.loc[time : indices[i + 1], col]
            x_index = np.arange(len(data))
            x_ticks = x_index[:: 24 * 11]
            xticklabels = data.iloc[x_ticks].index

            draw_time_series_input_and_save(
                cfg,
                data,
                x=x_index,
                label_name=col,
                save_path=save_path,
                x_ticks=x_ticks,
                xticklabels=xticklabels,
                dpi=100,
                dot_size=10,
            )


def check_obs_by_drawying(cfg: OmegaConf, X: pd.DataFrame):
    if not os.path.exists(f"results/input_visualization_{cfg.station}"):
        os.makedirs(f"results/input_visualization_{cfg.station}")

    for col in X.filter(like="lag00").columns:
        X_tmp = X[col]

        indices = X_tmp.index[:: 24 * 60].to_list()
        indices.append(X_tmp.index[-1])
        for i, time in enumerate(indices[:-1]):
            save_path = f"results/input_visualization_{cfg.station}/{col}_{time}.jpg"
            data = X.loc[time : indices[i + 1], col]
            x_index = np.arange(len(data))
            x_ticks = x_index[:: 24 * 11]
            xticklabels = data.iloc[x_ticks].index

            # if cfg.station == "Tongyeong" and "ws" in col:
            #     data = X.loc[time : indices[i + 1], "ws-buoyKHOA_lag00"]
            #     data2 = X.loc[time : indices[i + 1], "ws-buoyKMA1_lag00"]
            #     data3 = X.loc[time : indices[i + 1], "ws-buoyKMA2_lag00"]

            #     draw_ourlier_check_time_series_input_and_save(
            #         cfg,
            #         data,
            #         data2,
            #         data3,
            #         x=np.arange(len(data)),
            #         label_name="ws-buoyKHOA_lag00",
            #         save_path=f"results/input_visualization_{cfg.station}/outlier_check_{col}_{time}.jpg",
            #         x_ticks=x_ticks,
            #         xticklabels=xticklabels,
            #         dpi=100,
            #         dot_size=10,
            #     )

            # draw_time_series_input_and_save(
            #     cfg,
            #     data,
            #     x=x_index,
            #     label_name=col,
            #     save_path=save_path,
            #     x_ticks=x_ticks,
            #     xticklabels=xticklabels,
            #     dpi=100,
            #     dot_size=10,
            # )


def select_targets_and_draw_various_plots(
    cfg: OmegaConf,
    best_csv: pd.DataFrame,
    meta: dict,
    X_input: pd.DataFrame,
    y_input: pd.DataFrame,
    tidePred: pd.DataFrame = None,
    gt_TWH: pd.DataFrame = None,
) -> None:
    # 예측시간 별 성능지표 시계열
    if cfg.draw_performance_eachTime_bargraph:
        Y_RANGE = {
            "ap": [-0.1, 5.1],
            "wh": [-0.1, 1.1],
            "ws": [-0.1, 3.1],
            "wp": [-0.1, 2.1],
            "residual": [-0.1, 0.5],
            "riverHeight": [-0.1, 0.5],
        }

        feature_name_fullname = {
            "ap": "atmospheric pressure",
            "wh": "wave height",
            "ws": "wind speed",
            "wp": "wave period",
            "residual": "residual",
            "riverHeight": "river height",
        }

        dataset = "trainSet" if cfg.analyze_trainSet else "testSet"

        if cfg.infer_feature in ["ws", "ap", "wh"]:
            X_nm, y_nm, nm_data_lag, nm_data_future = replace_Xy_with_numerical_model(
                cfg, X_input.copy(), y_input.copy()
            )

            intersection_nm = X_nm.index.intersection(best_csv.index)
            df_one_feature = best_csv.loc[intersection_nm].filter(
                like=f"{cfg.infer_feature}"
            )

            # 비교할 3가지 정보 추출
            obs = df_one_feature.filter(like="obs")
            infer_ai = df_one_feature.filter(like="infer")
            infer_nm = y_nm.loc[intersection_nm] + obs.values

            # # m to cm
            # if cfg.infer_feature == "wh":  # riverHeight는 아래 다른 if블록에서 처리됨
            #     obs *= 100
            #     infer_ai *= 100
            #     infer_nm *= 100

            # nan제거
            bool1 = obs.isna().any(axis=1) if obs.ndim > 1 else obs.isna()
            bool2 = (
                infer_ai.isna().any(axis=1) if infer_ai.ndim > 1 else infer_ai.isna()
            )
            bool3 = (
                infer_nm.isna().any(axis=1) if infer_nm.ndim > 1 else infer_nm.isna()
            )
            drop_mask = bool1 | bool2 | bool3

            obs = obs.iloc[np.flatnonzero(~drop_mask)]
            infer_ai = infer_ai.iloc[np.flatnonzero(~drop_mask)]
            infer_nm = infer_nm.iloc[np.flatnonzero(~drop_mask)]

            # 24시간별로 성능 기록해서 그리기
            corr_list_ai = []
            rmse_list_ai = []
            corr_list_nm = []
            rmse_list_nm = []

            if "reproduce" in cfg.exp_name:
                print(
                    "for i in range(len(cfg.infer_hour_decoded)): [0]으로 도는거 맞음? {i + 1:02d}인덱스가 이상함. 그냥 i만 있어야할듯?"
                )
            for i in range(len(cfg.infer_hour_decoded)):
                obs_one_time = obs.filter(like=f"{i + 1:02d}")
                infer_ai_one_time = infer_ai.filter(like=f"{i + 1:02d}")
                infer_nm_one_time = infer_nm.filter(like=f"{i + 1:02d}")

                score_ai = calculate_metrics_regression(
                    obs=obs_one_time, infer=infer_ai_one_time
                )
                score_nm = calculate_metrics_regression(
                    obs=obs_one_time, infer=infer_nm_one_time
                )

                corr_list_ai.append(score_ai["corr"])
                rmse_list_ai.append(score_ai["rmse"])
                corr_list_nm.append(score_nm["corr"])
                rmse_list_nm.append(score_nm["rmse"])

            x = np.arange(len(infer_ai.columns))
            x_ticks = x[::4]
            x_ticks = np.append(x_ticks, 23)
            xticklabels = [f"{i + 1}h" for i in x_ticks]

            save_path = (
                f"{cfg.save_dir}/metrics_timeSeries_{cfg.station}-{cfg.site}_"
                + f"{cfg.infer_feature}_pred[{cfg.infer_hour}]_{dataset}.jpg"
            )
            plot_score_per_prediciton_time_2barGraph(
                x,
                rmse_list_ai,
                corr_list_ai,
                rmse_list_nm,
                corr_list_nm,
                data1_label="metric_AIModel",
                data2_label="metric_NumericalModel",
                y_label1="RMSE",
                y_label2="Corr.",
                figsize=(10, 7),
                subplot_share_X=True,
                legend_bbox_to_anchor=(0.5, 1.07),
                legend_ncols=2,
                legend_loc="center",
                legend_mode=None,
                legend_fontsize=12,
                x_ticks=x_ticks,
                xticklabels=xticklabels,
                y_range1=Y_RANGE[cfg.infer_feature],
                y_range2=[0.0, 1.05],
                color_data1="navajowhite",
                color_data2="gray",
                ylabel_size=15,
                suptitle=f"{cfg.station}-{cfg.site} {feature_name_fullname[cfg.infer_feature]}",
                suptitle_size=20,
                save_path=save_path,
            )

        # residual은 수치모델자료가 없으므로 따로 그림
        elif cfg.infer_feature in ["residual", "riverHeight"]:
            # FIXME? 얘는 위에 수치모델 자료 쓴 기간보다 더 김. 수치모델 자료 기간이 짧으니까

            # 비교할 3가지 정보 추출
            df_one_feature = best_csv.filter(like=f"{cfg.infer_feature}")
            obs = df_one_feature.filter(like="obs")
            infer_ai = df_one_feature.filter(like="infer")

            # # m to cm
            # if cfg.infer_feature == "riverHeight":
            #     obs *= 100
            #     infer_ai *= 100

            # nan제거
            bool1 = obs.isna().any(axis=1) if obs.ndim > 1 else obs.isna()
            bool2 = (
                infer_ai.isna().any(axis=1) if infer_ai.ndim > 1 else infer_ai.isna()
            )
            drop_mask = bool1 | bool2

            obs = obs.iloc[np.flatnonzero(~drop_mask)]
            infer_ai = infer_ai.iloc[np.flatnonzero(~drop_mask)]

            # 24시간별로 성능 기록해서 그리기
            corr_list_ai = []
            rmse_list_ai = []

            if "reproduce" in cfg.exp_name:
                print(
                    "for i in range(len(cfg.infer_hour_decoded)): [0]으로 도는거 맞음? {i + 1:02d}인덱스가 이상함. 그냥 i만 있어야할듯?"
                )
            for i in range(len(cfg.infer_hour_decoded)):
                if "predict" in cfg.exp_name:
                    obs_one_time = obs.filter(like=f"{i + 1:02d}")
                    infer_ai_one_time = infer_ai.filter(like=f"{i + 1:02d}")
                else:
                    obs_one_time = obs.filter(like=f"{i:02d}")
                    infer_ai_one_time = infer_ai.filter(like=f"{i:02d}")

                score_ai = calculate_metrics_regression(
                    obs=obs_one_time, infer=infer_ai_one_time
                )

                corr_list_ai.append(score_ai["r2"])
                rmse_list_ai.append(score_ai["rmse"])

            x = np.arange(len(infer_ai.columns))
            x_ticks = x[::4]
            x_ticks = np.append(x_ticks, 23)
            xticklabels = [f"{i + 1}h" for i in x_ticks]
            save_path = (
                f"{cfg.save_dir}/metrics_timeSeries_{cfg.station}-{cfg.site}_"
                + f"{cfg.infer_feature}_pred[{cfg.infer_hour}]_{dataset}.jpg"
            )

            plot_score_per_prediciton_time_1barGraph(
                x,
                rmse_list_ai,
                corr_list_ai,
                data1_label="metric_AI",
                figsize=(10, 7),
                subplot_share_X=True,
                legend_bbox_to_anchor=(0.5, 1.07),
                legend_ncols=2,
                legend_loc="center",
                legend_mode=None,
                legend_fontsize=12,
                x_ticks=x_ticks,
                xticklabels=xticklabels,
                y_range1=[0.0, 30],
                color_data1="gray",
                ylabel_size=15,
                suptitle=f"{cfg.station}-{cfg.site} {feature_name_fullname[cfg.infer_feature]}",
                suptitle_size=20,
                save_path=save_path,
            )

    # is_typhoon는 딱히 지점별로 중복이랄 것 없이 태풍 정보 가져옴.
    is_typhoon = meta["typhoonAP-00"] > 0
    # meta["is_typhoon"],
    # meta[f"weight_by_{cfg.infer_feature}"],

    typhoon_indices = is_typhoon[is_typhoon > 0].index
    meteo_indices = get_meteoTsunami_indices()
    riverHeight_indices = get_riverHeight_indices()
    TOHT_indices = get_TOHT_indices()

    intersection_typhoon = best_csv.index.intersection(typhoon_indices)
    intersection_meteo = best_csv.index.intersection(meteo_indices)
    intersection_riverHeight = best_csv.index.intersection(riverHeight_indices)
    intersection_TOHT = best_csv.index.intersection(TOHT_indices)

    # FIXME 그리고자 하는 것 최종 선택 !
    best_csv_typhoon_to_plot = best_csv.loc[intersection_typhoon, :]
    best_csv_meteo_to_plot = best_csv.loc[intersection_meteo, :]
    best_csv_riverHeight_to_plot = best_csv.loc[intersection_riverHeight, :]
    best_csv_TOHT_to_plot = best_csv.loc[intersection_TOHT, :]

    best_csvs = [
        best_csv_typhoon_to_plot,
        best_csv_meteo_to_plot,
        best_csv_riverHeight_to_plot,
        best_csv_TOHT_to_plot,
    ]

    if tidePred is not None:
        tidePred_typhoon_to_plot = tidePred.loc[intersection_typhoon, :]
        tidePred_meteo_to_plot = tidePred.loc[intersection_meteo, :]
        tidePred_riverHeight_to_plot = tidePred.loc[intersection_riverHeight, :]
        tidePred_TOHT_to_plot = tidePred.loc[intersection_TOHT, :]
    else:
        tidePred_typhoon_to_plot = None
        tidePred_meteo_to_plot = None
        tidePred_riverHeight_to_plot = None
        tidePred_TOHT_to_plot = None

    tidePreds = [
        tidePred_typhoon_to_plot,
        tidePred_meteo_to_plot,
        tidePred_riverHeight_to_plot,
        tidePred_TOHT_to_plot,
    ]

    if gt_TWH is not None:
        gt_TWH_typhoon_to_plot = gt_TWH.loc[intersection_typhoon, :]
        gt_TWH_meteo_to_plot = gt_TWH.loc[intersection_meteo, :]
        gt_TWH_riverHeight_to_plot = gt_TWH.loc[intersection_riverHeight, :]
        gt_TWH_TOHT_to_plot = gt_TWH.loc[intersection_TOHT, :]
    else:
        gt_TWH_typhoon_to_plot = None
        gt_TWH_meteo_to_plot = None
        gt_TWH_riverHeight_to_plot = None
        gt_TWH_TOHT_to_plot = None

    gt_TWHs = [
        gt_TWH_typhoon_to_plot,
        gt_TWH_meteo_to_plot,
        gt_TWH_riverHeight_to_plot,
        gt_TWH_TOHT_to_plot,
    ]

    df_residual = pd.read_csv(
        "data/수치모델/processed/processed_tide_from_MOHID_allStations.csv",
        index_col="Unnamed: 0",
    )
    df_residual.index = pd.to_datetime(df_residual.index)

    if cfg.analyze_trainSet:
        dir_path = (
            # f"results/{cfg.exp_name}/Timeseries_TWH_"
            f"results/{cfg.exp_name}/Timeseries_{cfg.infer_feature}_"
            + f"{cfg.station}_{cfg.site}_trainset"
        )
    else:
        dir_path = (
            # f"results/{cfg.exp_name}/Timeseries_TWH_"
            f"results/{cfg.exp_name}/Timeseries_{cfg.infer_feature}_"
            + f"{cfg.station}_{cfg.site}_testset"
        )

    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    if cfg.is_timeseries_forecast:
        # cfg.draw_target_keywords 가 2개 세팅되어있으면 list들에서 앞에 2개만 꺼내쓰네

        flag_kor_dict = {
            "TOHT": "백중사리",
            "typhoon": "태풍기간",
            "meteo": "기상해일",
            "riverHeight": "강수량",
        }
        y_label_kor_dict = {
            "ap": "기압",
            "ws": "풍속",
            "wh": "파고",
            "residual": "조위잔차",
            "riverHeight": "강수위",
        }
        y_label_dict = {
            "ap": "AP(hPa)",
            "ws": "WS(m/s)",
            "wh": "WH(cm)",
            "residual": "Residual(cm)",
            "riverHeight": "riverHeight(cm)",
        }

        # code sample for multi-processing
        # partial_wrapper = partial(SARIMAX_multiprocess,
        #                         X_test=X_test,
        #                         y_test=y_test,
        #                         pred_len=pred_len
        #                         )
        # process_map(partial_wrapper,
        #             range(len(X_test)),
        #             max_workers=n_worker,
        #             chunksize=1
        #             )

        for best_csv_tmp, tidePred_tmp, gt_TWH_tmp, keyword in zip(
            best_csvs, tidePreds, gt_TWHs, cfg.draw_target_keywords
        ):
            if keyword == "riverHeight" and cfg.station != "Janghang":
                continue

            assert len(X_input.columns) > 0, "strange X_input"

            time_indices = best_csv_tmp.index

            if cfg.infer_feature != "residual":
                site_idx = cfg.sites.index(cfg.site) + 1
                input_ts = X_input.filter(like=cfg.infer_feature).filter(
                    like=f"{cfg.y_keyword}{site_idx}"
                )
            else:
                input_ts = X_input.filter(like=cfg.infer_feature)

            obs_ts = best_csv_tmp.filter(like="obs")
            infer_ts = best_csv_tmp.filter(like="infer")
            dummy_ts = input_ts.copy()
            dummy_ts[:] = np.nan

            data_obs = pd.concat([input_ts, obs_ts], axis=1)
            data_infer = pd.concat([dummy_ts, infer_ts], axis=1)

            # if cfg.infer_feature in ["residual", "wh", "riverHeight"]:
            #     data_obs *= 100
            #     data_infer *= 100

            x = np.arange(len(data_infer.columns))
            x_ticks = x[::3]
            xticklabels = [f"+{i-6}h" if i >= 6 else f"-{6-i}h" for i in x][::3]

            flag_kor = flag_kor_dict[keyword]

            before_time = None
            for i, time_idx in enumerate(time_indices):
                if before_time is not None and time_idx - before_time < pd.Timedelta(
                    "4H"
                ):
                    continue

                save_path = f"{dir_path}/{keyword}_{time_idx}.jpg"
                suptitle = (
                    f"{cfg.station}({cfg.site}) "
                    + f"{y_label_kor_dict[cfg.infer_feature]}\n{time_idx}_{flag_kor}"
                )

                draw_time_series_data_and_save(
                    data_obs.loc[time_idx],
                    data_infer.loc[time_idx],
                    x=x,
                    y_label_name=y_label_dict[cfg.infer_feature],
                    label_name2=f"AImodel result",
                    label_name1=f"observation",
                    figsize=(10, 4),
                    legend_bbox_to_anchor=(0.5, 1.1),
                    legend_ncols=2,
                    legend_loc="center",
                    legend_mode=None,
                    legend_fontsize=13,
                    save_path=save_path,
                    x_ticks=x_ticks,
                    xticklabels=xticklabels,
                    suptitle=suptitle,
                    suptitle_size=15,
                    dpi=100,
                    dot_size=10,
                    # y_range=Y_RANGE[cfg.infer_feature],
                    # legend_loc = "upper center"
                    # fontsize = 12
                )
                before_time = time_idx

    if cfg.draw_performance_bargraph:
        # typhoon era
        typhoon_obs = best_csv_typhoon_to_plot.filter(like="obs")
        typhoon_pred = best_csv_typhoon_to_plot.filter(like="infer")

        itsct1 = typhoon_pred.index.intersection(df_residual.index)
        gt_TWH_typhoon = gt_TWH_typhoon_to_plot.loc[itsct1]
        residual_typhoon = tidePred_typhoon_to_plot.loc[itsct1]
        TWHmodel_typhoon = (
            typhoon_pred.loc[itsct1].values
            + tidePred_typhoon_to_plot.loc[itsct1].values
        )
        TWH_MOHID_typhoon = df_residual.loc[itsct1, cfg.station]

        # meteo era
        meteo_obs = best_csv_meteo_to_plot.filter(like="obs")
        meteo_pred = best_csv_meteo_to_plot.filter(like="infer")

        itsct2 = meteo_pred.index.intersection(df_residual.index)
        gt_TWH_meteo = gt_TWH_meteo_to_plot.loc[itsct2]
        residual_meteo = tidePred_meteo_to_plot.loc[itsct2]
        TWHmodel_meteo = (
            meteo_pred.loc[itsct2].values + tidePred_meteo_to_plot.loc[itsct2].values
        )
        TWH_MOHID_meteo = df_residual.loc[itsct2, cfg.station]

        # all era
        data_obs = best_csv.filter(like="obs")
        data_pred = best_csv.filter(like="infer")

        itsct3 = best_csv.index.intersection(df_residual.index)
        gt_TWH_all = gt_TWH.loc[itsct3]
        residual_all = tidePred.loc[itsct3]
        TWHmodel_all = data_pred.loc[itsct3].values + tidePred.loc[itsct3].values
        TWH_MOHID_all = df_residual.loc[itsct3, cfg.station]

        def get_rmse(obs=any, infer=any):
            return np.sqrt(np.mean((obs - infer) ** 2))

        values1 = np.round(
            [
                get_rmse(
                    gt_TWH_typhoon.values.squeeze(),
                    residual_typhoon.values.squeeze(),
                ),
                get_rmse(
                    gt_TWH_meteo.values.squeeze(), residual_meteo.values.squeeze()
                ),
                get_rmse(gt_TWH_all.values.squeeze(), residual_all.values.squeeze()),
            ],
            4,
        )
        values2 = np.round(
            [
                get_rmse(gt_TWH_typhoon.values.squeeze(), TWHmodel_typhoon.squeeze()),
                get_rmse(gt_TWH_meteo.values.squeeze(), TWHmodel_meteo.squeeze()),
                get_rmse(gt_TWH_all.values.squeeze(), TWHmodel_all.squeeze()),
            ],
            4,
        )
        values3 = np.round(
            [
                get_rmse(
                    gt_TWH_typhoon.values.squeeze(),
                    TWH_MOHID_typhoon.values.squeeze(),
                ),
                get_rmse(
                    gt_TWH_meteo.values.squeeze(), TWH_MOHID_meteo.values.squeeze()
                ),
                get_rmse(gt_TWH_all.values.squeeze(), TWH_MOHID_all.values.squeeze()),
            ],
            4,
        )

        bar_graph_path = f"results/{cfg.exp_name}/metric_bargraph"
        if not os.path.exists(bar_graph_path):
            os.makedirs(bar_graph_path)

        dataset = "trainSet" if cfg.analyze_trainSet else "testSet"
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
            best_csv.loc[itsct].filter(like="infer") + tidePred.loc[itsct].values
        )

        itsct2 = data_TWH_obs.index.intersection(df_residual.index)
        # data_TWH_NM = data_NM.loc[itsct2]
        data_TWH_obs = data_TWH_obs.loc[itsct2]
        data_TWH_pred = data_TWH_pred.loc[itsct2]

        hist2d_path = f"results/{cfg.exp_name}/hist2d"
        if not os.path.exists(hist2d_path):
            os.makedirs(hist2d_path)

        dataset = "trainSet" if cfg.analyze_trainSet else "testSet"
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
        f"./outputs/log_{cfg.exp_name}/{cfg.station}/{cfg.site}/{cfg.infer_hour}/"
        + f"{cfg.infer_feature}/"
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

    # #TODO 민기씨 모델 전달용
    # import shutil
    # if "reproduce" in cfg.exp_name:
    #     shutil.copy(
    #         f"{study_path_to_date}/model_{cfg.site}.h5",
    #         f"data/processed/step2_meta/models/reproduce_{cfg.station}_{cfg.site}_{cfg.infer_feature}.h5"
    #         )
    # else:
    #     shutil.copy(
    #         f"{study_path_to_date}/model_{cfg.site}.h5",
    #         f"data/processed/step2_meta/models/predict_{cfg.station}_{cfg.site}_{cfg.infer_feature}.h5"
    #         )
    # return

    # assert best_value > 0, "f1 score is strange T_T"
    if best_model_name is None:
        print("best model name is strange !!!")
        return

    if best_metrics is None:
        print("best model metrics is strange !!!")
        return

    # X 불러오기
    X_input = joblib.load(cfg.processed_obs_Xy_path)["x"]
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
    tidePred = None
    if "reproduce" in cfg.exp_name:
        # reproduction task에서의 y 불러오기
        gt_TWH = joblib.load(cfg.processed_obs_Xy_path)["y_TWH"].reset_index()

        if gt_TWH.columns[0] == "index":
            gt_TWH = gt_TWH.set_index("index")
        elif gt_TWH.columns[0] == "Time":
            gt_TWH = gt_TWH.set_index("Time")
        else:
            gt_TWH = gt_TWH.set_index("datetime")

        # # unique()안하면 중복 index가 여러번 호출되서 2 * 2배 됨
        # gt_TWH = gt_TWH.loc[pd.to_datetime(best_csv.index.unique())]

        # laod prediction target : y_residual
        y_residual = joblib.load(cfg.processed_obs_Xy_path)["y_residual"].reset_index()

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
        tidePred = pd.DataFrame(
            index=y_residual.index,
            data=(gt_TWH.values - y_residual.values),
            columns=["tidePred_future00"],
        )

        if cfg.is_timeseries_forecast:
            tidePred = tidePred[
                tidePred.columns.drop(list(tidePred.filter(regex="00")))
            ]
            gt_TWH = gt_TWH[gt_TWH.columns.drop(list(gt_TWH.filter(regex="00")))]
    else:
        # prediction task에서의 y 불러오기
        _y = joblib.load(cfg.processed_obs_Xy_path)["y"]
        _y = _y[_y.columns.drop(list(_y.filter(regex="00")))]

        if cfg.infer_feature != "residual":
            if cfg.infer_feature == "riverHeight":
                y = _y.filter(like=f"{cfg.infer_feature}{site_idx}")
            else:
                y = _y.filter(like=cfg.infer_feature).filter(
                    like=f"{cfg.y_keyword}{site_idx}"
                )
        else:
            y = _y.filter(like=cfg.infer_feature)

        if cfg.is_timeseries_forecast:
            if not is_df_column_sorted_in_timeOrder(cfg, y, is_future=True):
                y = y.iloc[:, ::-1]

    for item in cfg.meta_types:
        # if not "reproduce" in cfg.exp_name:
        #     meta[item] = X_tmp[item]
        # else:
        if "typhoon" in item:
            for item_tmp in X_input.filter(like=item).columns:
                meta[item_tmp] = X_input[item_tmp]
        else:
            meta[item] = X_input[item]

    # remove meta from X
    X_input = X_input.drop(columns=list(meta.keys()))

    # add additional meta
    if "reproduce" in cfg.exp_name:
        meta[f"weight_by_{cfg.infer_feature}"] = get_class_weight(cfg, y_residual)
    else:
        meta[f"weight_by_{cfg.infer_feature}"] = get_class_weight(cfg, y)
    meta["site"] = cfg.site

    if cfg.each_input_feature:
        # target과 동일한 feature만 입력으로 사용
        X_input = X_input.filter(like=cfg.infer_feature)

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
        best_csv_str = f"{study_path_to_date}/obs_infer_allCV_best_{cfg.site}.csv"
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

    dataset = "trainSet" if cfg.analyze_trainSet else "testSet"

    recalc_selected_metrics = [recalc_metrics[item] for item in metrics]

    df_record.loc[len(df_record), :] = (
        [f"{cfg.station}-{cfg.site}-{cfg.infer_feature}", cfg.infer_hour, dataset]
        + recalc_selected_metrics
        + [best_model_name]
    )

    # FIXME: model output residual이 아니라 총수위로 계산하기!!
    # TODO: 왜?
    metrics_tidePred = calculate_metrics_regression(
        obs=gt_TWH.loc[best_csv.index], infer=tidePred.loc[best_csv.index]
    )

    print(f"Metric of tide pred is {metrics_tidePred['rmse']: .4f}")

    # ["times", "dataSet", "mae", "mse", "rmse", "corr", "r2", "model"]

    # show result
    print(
        f"\n----{dataset} {cfg.station}-{cfg.site}-"
        + f"{cfg.infer_feature} ----\n{df_record.iloc[len(df_record) - 1]}"
    )

    # plot many things
    bargraph_path = (
        f"{cfg.save_dir}/metrics_timeSeries_{cfg.station}-{cfg.site}_"
        + f"{cfg.infer_feature}_pred[{cfg.infer_hour}]_{dataset}.jpg"
    )

    if os.path.exists(bargraph_path):
        return df_record

    if cfg.do_select_targets_and_draw_various_plots:
        select_targets_and_draw_various_plots(
            cfg,
            best_csv,
            meta,
            X_input,
            y_input,
            tidePred=tidePred,
            gt_TWH=gt_TWH,
        )

    return df_record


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

        # 4. results/step4_weightThresh30/timeSeries_obs에 저장한다.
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
                kma = timeSeries_kma_whole_select.loc[itsct]

            mask = (
                gt.isna().any(axis=1)
                | infer.isna().any(axis=1)
                | mohid.isna().any(axis=1)
                | astro.isna().any(axis=1)
            )
            if event == TYPHOON:
                mask = mask | kma.isna().any(axis=1)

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
                score_gt_kma = calculate_metrics_regression(
                    obs=gt[~mask],
                    infer=kma[~mask],
                )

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
                infos[name].append(score_gt_kma["rmse"])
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
