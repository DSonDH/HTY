import os
import joblib
import pandas as pd
import numpy as np

from typing import Union
from omegaconf import DictConfig
from omegaconf import OmegaConf
from sklearn import linear_model
from utils_analysis import (
    get_best_model_results,
    get_class_weight,
    get_meteoTsunami_indices,
    get_riverHeight_indices,
    get_TOHT_indices,
    calculate_metrics_regression,
    replace_Xy_with_numerical_model,
    plot_score_per_prediciton_time_2barGraph,
    plot_score_per_prediciton_time_1barGraph,
    plot_3bar_graph_and_save,
    plot_hist2d_and_save,
    draw_time_series_data_and_save,
)
from utils import is_df_column_sorted_in_timeOrder
from utils_load_data import load_and_filter_y
from utils_infer import get_train_result
from utils_visualize import draw_time_series_input_and_save


def record_feature_importance(
    cfg: OmegaConf, X_obs: pd.DataFrame, model: object, typhoon_cols: list
):
    """
    with X_obs and a given model, get feature importance and save it as csv file
    """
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
    _sum = 0
    items = []
    cols = list(X_obs.filter(like="01").columns)
    cols.extend(typhoon_cols)
    for col_name in cols:
        if "lag" in col_name.split("_")[-1]:
            col = col_name.split("_")[0]
        elif "lag" in col_name.split("_")[0]:
            col = col_name.split("_")[2]
        else:
            col = col_name

        indices = [i for i, name in enumerate(df_fi.feature_name) if col in name]
        dict_sum.update({col: df_fi.iloc[indices].importance.sum()})
        items.extend(df_fi.iloc[indices].feature_name.values)
        _sum += df_fi.iloc[indices].importance.sum()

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

    for col in y_nonan.filter(like=cfg.pred_feature).columns:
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
    tide_pred: pd.DataFrame = None,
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

            # m to cm
            if cfg.pred_feature == "wh":  # riverHeight는 아래 다른 if블록에서 처리됨
                obs *= 100
                pred_ai *= 100
                pred_nm *= 100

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

            if "reproduce" in cfg.exp_name:
                print(
                    "for i in range(len(cfg.infer_hour_decoded)): [0]으로 도는거 맞음? {i + 1:02d}인덱스가 이상함. 그냥 i만 있어야할듯?"
                )
            for i in range(len(cfg.infer_hour_decoded)):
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
                + f"{cfg.pred_feature}_pred[{cfg.infer_hour}]_{dataset}.jpg"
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
                y_range1=Y_RANGE[cfg.pred_feature],
                y_range2=[0.0, 1.05],
                color_data1="navajowhite",
                color_data2="gray",
                ylabel_size=15,
                suptitle=f"{cfg.station}-{cfg.site} {feature_name_fullname[cfg.pred_feature]}",
                suptitle_size=20,
                save_path=save_path,
            )

        # residual은 수치모델자료가 없으므로 따로 그림
        elif cfg.pred_feature in ["residual", "riverHeight"]:
            # FIXME? 얘는 위에 수치모델 자료 쓴 기간보다 더 김. 수치모델 자료 기간이 짧으니까

            # 비교할 3가지 정보 추출
            df_one_feature = best_csv.filter(like=f"{cfg.pred_feature}")
            obs = df_one_feature.filter(like="obs")
            pred_ai = df_one_feature.filter(like="infer")

            # m to cm
            if cfg.pred_feature == "riverHeight":
                obs *= 100
                pred_ai *= 100

            # nan제거
            bool1 = obs.isna().any(axis=1) if obs.ndim > 1 else obs.isna()
            bool2 = pred_ai.isna().any(axis=1) if pred_ai.ndim > 1 else pred_ai.isna()
            drop_mask = bool1 | bool2

            obs = obs.iloc[np.flatnonzero(~drop_mask)]
            pred_ai = pred_ai.iloc[np.flatnonzero(~drop_mask)]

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
                    pred_ai_one_time = pred_ai.filter(like=f"{i + 1:02d}")
                else:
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
                + f"{cfg.pred_feature}_pred[{cfg.infer_hour}]_{dataset}.jpg"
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
                suptitle=f"{cfg.station}-{cfg.site} {feature_name_fullname[cfg.pred_feature]}",
                suptitle_size=20,
                save_path=save_path,
            )

    # is_typhoon는 딱히 지점별로 중복이랄 것 없이 태풍 정보 가져옴.
    is_typhoon = meta["typhoonAP-00"] > 0
    weight = get_class_weight(cfg, y_input)
    # meta["is_typhoon"],
    # meta[f"weight_by_{cfg.pred_feature}"],

    typhoon_indices = is_typhoon[is_typhoon > 0].index
    meteo_indices = get_meteoTsunami_indices()
    riverHeight_indices = get_riverHeight_indices()
    idx_weighted_time = X_input[weight > 1].index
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

    if tide_pred is not None:
        tide_pred_typhoon_to_plot = tide_pred.loc[intersection_typhoon, :]
        tide_pred_meteo_to_plot = tide_pred.loc[intersection_meteo, :]
        tide_pred_riverHeight_to_plot = tide_pred.loc[intersection_riverHeight, :]
        tide_pred_TOHT_to_plot = tide_pred.loc[intersection_TOHT, :]
    else:
        tide_pred_typhoon_to_plot = None
        tide_pred_meteo_to_plot = None
        tide_pred_riverHeight_to_plot = None
        tide_pred_TOHT_to_plot = None

    tide_preds = [
        tide_pred_typhoon_to_plot,
        tide_pred_meteo_to_plot,
        tide_pred_riverHeight_to_plot,
        tide_pred_TOHT_to_plot,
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
            best_csvs, tide_preds, gt_TWHs, cfg.draw_target_keywords
        ):
            if keyword == "riverHeight" and cfg.station != "Janghang":
                continue

            assert len(X_input.columns) > 0, "strange X_input"

            time_indices = best_csv_tmp.index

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

            if cfg.pred_feature in ["residual", "wh", "riverHeight"]:
                data_obs *= 100
                data_infer *= 100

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
                    + f"{y_label_kor_dict[cfg.pred_feature]}\n{time_idx}_{flag_kor}"
                )

                draw_time_series_data_and_save(
                    data_obs.loc[time_idx],
                    data_infer.loc[time_idx],
                    x=x,
                    y_label_name=y_label_dict[cfg.pred_feature],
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
                    # y_range=Y_RANGE[cfg.pred_feature],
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
            best_csv.loc[itsct].filter(like="infer") + tide_pred.loc[itsct].values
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
        + f"{cfg.pred_feature}/"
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
    #         f"data/processed/step2_meta/models/reproduce_{cfg.station}_{cfg.site}_{cfg.pred_feature}.h5"
    #         )
    # else:
    #     shutil.copy(
    #         f"{study_path_to_date}/model_{cfg.site}.h5",
    #         f"data/processed/step2_meta/models/predict_{cfg.station}_{cfg.site}_{cfg.pred_feature}.h5"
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
    tide_pred = None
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
        _y = joblib.load(cfg.processed_obs_Xy_path)["y"]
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
        meta[f"weight_by_{cfg.pred_feature}"] = get_class_weight(cfg, y_residual)
    else:
        meta[f"weight_by_{cfg.pred_feature}"] = get_class_weight(cfg, y)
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

    dataset = "trainSet" if cfg.analyze_trainSet else "testSet"

    recalc_selected_metrics = [recalc_metrics[item] for item in metrics]

    df_record.loc[len(df_record), :] = (
        [f"{cfg.station}-{cfg.site}-{cfg.pred_feature}", cfg.infer_hour, dataset]
        + recalc_selected_metrics
        + [best_model_name]
    )

    # FIXME: model output residual이 아니라 총수위로 계산하기!!
    metrics_tidePred = calculate_metrics_regression(
        obs=gt_TWH.loc[best_csv.index], infer=tide_pred.loc[best_csv.index]
    )

    print(f"Metric of tide pred is {metrics_tidePred['rmse']: .4f}")

    # ["times", "dataSet", "mae", "mse", "rmse", "corr", "r2", "model"]

    # show result
    print(
        f"\n----{dataset} {cfg.station}-{cfg.site}-"
        + f"{cfg.pred_feature} ----\n{df_record.iloc[len(df_record) - 1]}"
    )

    # plot many things
    bargraph_path = (
        f"{cfg.save_dir}/metrics_timeSeries_{cfg.station}-{cfg.site}_"
        + f"{cfg.pred_feature}_pred[{cfg.infer_hour}]_{dataset}.jpg"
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
            tide_pred=tide_pred,
            gt_TWH=gt_TWH,
        )

    return df_record
