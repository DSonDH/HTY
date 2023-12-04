import os

import pandas as pd
import numpy as np

from omegaconf import OmegaConf
from utils_metrics import calculate_metrics_regression
from utils_visualize_HTY import (
    plot_2barGraph,
    plot_score_per_prediciton_3barGraph,
    plot_score_per_prediciton_4barGraph,
    plot_score_per_prediciton_time_2barGraph,
    draw_time_series_data_and_save,
    draw_time_series_data_as_twinX_and_save,
)
from Step1_preprocessing_utils import (
    get_Xlag_Xfuture,
    get_typhoon_indices_reading_file,
    get_meteoTsunami_indices,
    get_riverHeight_indices,
    get_TOHT_indices,
    get_x_from_AImodel_pred_output,
    replace_Xy_with_numerical_model,
)


def draw_time_indices_obs_pred_and_others_reportVersion(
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

    # FIXME: 3일 씩 묶어서 그리기
    # 엄밀히 24시간 뒤에 자료가 없으면 이를 날려야하나 ?
    # 별 생각없이 내려온 지시이므로, 내 맘대로 구현해서 그리면 될듯.
    # 적당히 3일 간격 내에 있는 자료들 추리고,
    # 처음 인덱스에서 24시간 뒤에 자료가 있으면 쓰고, 없으면 근처의 자료를 (앞, 뒤 모두 고려해야함)
    # 이를 하나의 시계열로 합쳐서 그린다
    # 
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

        save_path = (
            f"{cfg.save_dir}/timeSeriesPlot/{flag}/timeSeries_{flag}"
            + f"_{cfg.station}-{cfg.site}_{target}"
            + f"_pred[{cfg.pred_hour}]_{dataSet}_{time_idx}.jpg"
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
            + f"_pred[{cfg.pred_hour}]_{dataSet}_{time_idx}.jpg"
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

        val_gt = residuals_gt_tmp_in_cm.iloc[0].max()
        val_infer = residuals_infer_tmp_in_cm.iloc[:24, 0].max()
        infos.update({name: [val_gt, val_infer]})

    x = np.arange(len(infos))
    x_ticks = x
    xticklabels = list(infos.keys())
    values_gt = [val1 for val1, _ in infos.values()]
    values_infer = [val2 for _, val2 in infos.values()]

    # sort ascending years
    sort_idx = np.argsort([int(item[-5:-1]) for item in list(infos.keys())])
    xticklabels = [xticklabels[idx] for idx in sort_idx]
    values_gt = [values_gt[idx] for idx in sort_idx]
    values_infer = [values_infer[idx] for idx in sort_idx]

    df = pd.DataFrame(
        index=infos.keys(), data=infos.values(), columns=["예측조위잔차", "AI모델잔차"]
    )
    df.to_csv(
        f"{cfg.save_dir}/typhoon_maxResidual_{cfg.station}.csv", encoding="euc-kr"
    )

    save_path = f"{cfg.save_dir}/typhoon_maxResidual_{cfg.station}.jpg"
    if cfg.station == "Incheon":
        suptitle = f"인천 태풍"
    elif cfg.station == "Janghang":
        suptitle = f"장항 태풍"
    elif cfg.station == "Tongyeong":
        suptitle = f"통영 태풍"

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
        ["TYPHOON", "METEO", "TOHT", "RIVER_HIGH", "ORDINARY"],
        ["태풍", "기상해일", "백중사리", "강수위", "평상시"],
        [TYPHOON, METEO, TOHT, RIVER_HIGH, ORDINARY],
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
                obs=gt[~mask], infer=mohid[~mask]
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

        df_record_eachEvent = pd.DataFrame(columns=["AI", "MOHID", "예측조위", "기상청해일고"])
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
            for pred in cfg.pred_hour_decoded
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
        X.loc[
            itsct[mask], f"{feat}-buoyKMA{site_idx + 1}_future{i:02d}_infer"
        ] = nm_future2.loc[itsct[mask], nm_future2.columns[i - 1]].values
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
