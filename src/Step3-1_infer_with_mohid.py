import os
import sys

sys.path.append("/home/kjh/share/HTY")
import torch
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import sklearn

from pathlib import Path
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf
from utils_train import get_evaluation_results_with_y, load_model
from model.load_model import get_estimator
from data.recorded_dates import get_target_times_dict


def compute_rmse_ignore_nan(gt_row, pred_row):
    """
    gt_row, pred_row: pd.Series
    - 동일 시간(time)의 예측 시계열에 대한 row-level RMSE 계산
    - NaN 값은 무시
    """
    mask = ~gt_row.isna() & ~pred_row.isna()  # 둘 다 NaN이 아닌 위치만
    if mask.sum() == 0:
        return np.nan  # 비교할 값이 없으면 NaN 리턴
    return np.sqrt(((gt_row[mask] - pred_row[mask]) ** 2).mean())


def load_and_convert_to_horizon_format(csv_path: str, site: str, horizon: int = 72):
    """
    CSV로부터 tide_obs, tide_ai, tide_astro 시계열을 불러와 72시간 horizon 형식으로 변환
    """
    df_all = pd.read_csv(csv_path, index_col=0)
    df_all.index = pd.to_datetime(df_all.index)

    # 중복 인덱스 제거
    duplicated = df_all.index[df_all.index.duplicated()]
    if len(duplicated) > 0:
        print(f"[경고] 중복 인덱스 존재: {duplicated.unique().tolist()}")
        df_all = df_all[~df_all.index.duplicated(keep="first")]

    # 컬럼 존재 여부 확인
    required_columns = ["tide_obs", "tide_AI", "tide_astro"]
    for col in required_columns:
        if col not in df_all.columns:
            raise ValueError(f"{col} 컬럼이 {csv_path} 에 없습니다.")

    # 시계열 분리
    series_obs = df_all["tide_obs"]
    series_ai = df_all["tide_AI"]
    series_astro = df_all["tide_astro"]

    # 슬라이딩 윈도우 변환
    df_TWH_gt_te = make_zeta_horizon_table(series_obs, horizon)
    df_TWH_infer_te = make_zeta_horizon_table(series_ai, horizon)
    df_astro_te = make_zeta_horizon_table(series_astro, horizon)

    # 시계열 NaN 제거
    # df_TWH_gt_te = df_TWH_gt_te.dropna()
    # df_TWH_infer_te = df_TWH_infer_te.dropna()
    # df_astro_te = df_astro_te.dropna()

    # 공통 인덱스 정렬
    common_index = df_TWH_gt_te.index.intersection(df_TWH_infer_te.index).intersection(
        df_astro_te.index
    )

    df_TWH_gt_te = df_TWH_gt_te.loc[common_index]
    df_TWH_infer_te = df_TWH_infer_te.loc[common_index]
    df_astro_te = df_astro_te.loc[common_index]

    return df_TWH_gt_te, df_TWH_infer_te, df_astro_te


def make_zeta_horizon_table(
    df_zeta_series: pd.Series, horizon: int = 72
) -> pd.DataFrame:
    """
    MOHID ZETA 단일 시계열을 horizon 시간 예측 형식으로 변환.
    - 위치 기반 슬라이딩 윈도우 방식 (iloc)
    - 단, 시간 인덱스는 datetime 형식으로 유지됨
    - 시간 간격이 일정하다는 전제가 필요함
    """
    result = []
    time_index = []

    # df_zeta_series = df_zeta_series.iloc[:10]
    # df_zeta_series.iloc[3] = np.nan
    # df_zeta_series.iloc[4] = np.nan
    # df_zeta_series.iloc[8] = np.nan
    # df_zeta_series = df_zeta_series.dropna()
    # horizon = 3

    # 검증: 각 window의 첫 번째 값이 원본 시계열의 i+1번째 값과 일치하는지 확인
    for i in range(len(df_zeta_series) - horizon + 1):
        # 검증 코드 시작
        window_start_idx = i + 1
        window_end_idx = i + 1 + horizon
        window = df_zeta_series.iloc[window_start_idx:window_end_idx].values
        # 원본 값과 window의 첫 값 비교
        if len(window) > 0:
            original_value = df_zeta_series.iloc[window_start_idx]
            window_first_value = window[0]
            if not np.isclose(original_value, window_first_value, equal_nan=True):
                print(
                    f"[검증오류] i={i}, 원본값={original_value}, window[0]={window_first_value}"
                )
        # 검증 코드 끝

        # 위치 기반 슬라이싱
        result.append(window)
        time_index.append(df_zeta_series.index[i])  # 예측 시작 시각
        # 위치 기반 슬라이싱
        window = df_zeta_series.iloc[i + 1 : i + 1 + horizon].values
        result.append(window)
        time_index.append(df_zeta_series.index[i])  # 예측 시작 시각

    df_horizon = pd.DataFrame(result, index=time_index)
    df_horizon = df_horizon.astype(float)  # 명시적으로 float 변환 (에러 방지)
    # 추가 중복 제거 (혹시 모를 경우를 대비)
    df_horizon = df_horizon[~df_horizon.index.duplicated(keep="first")]

    return df_horizon


import pandas as pd
import numpy as np
import os


def calculate_and_save_categorywise_rmse_summary(
    df_TWH_gt: pd.DataFrame,
    df_TWH_ai: pd.DataFrame,
    df_astro: pd.DataFrame,
    target_dict: dict,
    exp_name: str,
    site: str,
    mohid_csv_path: str,
    save_dir_root: str = None,
) -> dict:
    """
    Typhoon / Meteo / TOHT / Normal 별로 AI, MOHID, Astro의 평균 RMSE를 계산하고 csv로 저장.
    지역별 비교를 위해 summary dict도 리턴함.
    """

    # 1. MOHID 로드
    df_mohid_all = pd.read_csv(mohid_csv_path, index_col=0)
    duplicated_indices = df_mohid_all.index[df_mohid_all.index.duplicated()]
    if len(duplicated_indices) > 0:
        print(f"[경고] 중복 인덱스 발견: {duplicated_indices.unique().tolist()}")
        df_mohid_all = df_mohid_all[~df_mohid_all.index.duplicated(keep="first")]

    df_mohid_all.index = pd.to_datetime(df_mohid_all.index) - pd.Timedelta(hours=1)
    df_mohid_all = df_mohid_all.apply(pd.to_numeric, errors="coerce")

    if site not in df_mohid_all.columns:
        raise ValueError(f"{site} column not found in MOHID CSV.")

    df_zeta_series = df_mohid_all[site].dropna()
    df_mohid_zeta = make_zeta_horizon_table(df_zeta_series, horizon=72)

    common_index = df_TWH_gt.index.intersection(df_mohid_zeta.index)
    if len(common_index) == 0:
        print(f"WARNING: No common time indices found for {site}. Skipping...")
        return

    print(f"Processing {len(common_index)} common time points...")

    df_mohid_zeta = df_mohid_zeta.loc[common_index]
    df_mohid_zeta.columns = df_TWH_gt.columns
    df_TWH_gt = df_TWH_gt.loc[common_index]
    df_TWH_ai = df_TWH_ai.loc[common_index]
    df_astro = df_astro.loc[common_index]

    # 2. 카테고리별 RMSE 계산
    category_results = []
    region_summary_dict = {}

    all_categories = ["TYPHOON", "METEO", "TOHT", "Normal"]
    for category in all_categories:
        if category == "Normal":
            special_times = (
                set(target_dict["TYPHOON"])
                | set(target_dict["METEO"])
                | set(target_dict["TOHT"])
            )
            times = [t for t in common_index if t not in special_times]
        else:
            times = [t for t in common_index if t in target_dict.get(category, [])]

        if not times:
            continue

        ai_rmse_list, mohid_rmse_list, astro_rmse_list = [], [], []

        for time in times:
            gt = df_TWH_gt.loc[time]
            ai_pred = df_TWH_ai.loc[time]
            mohid_pred = df_mohid_zeta.loc[time]
            astro_pred = df_astro.loc[time]

            # 2022년도(nan값없는 데이터)
            # ai_rmse = np.sqrt(((gt - ai_pred) ** 2).mean())
            # mohid_rmse = np.sqrt(((gt - mohid_pred) ** 2).mean())
            # astro_rmse = np.sqrt(((gt - astro_pred) ** 2).mean())

            # 2025년도(nan값있는 데이터)
            ai_rmse = np.sqrt(np.nanmean((gt - ai_pred) ** 2))
            mohid_rmse = np.sqrt(np.nanmean((gt - mohid_pred) ** 2))
            astro_rmse = np.sqrt(np.nanmean((gt - astro_pred) ** 2))

            ai_rmse_list.append(ai_rmse)
            mohid_rmse_list.append(mohid_rmse)
            astro_rmse_list.append(astro_rmse)

        summary = {
            "Category": category,
            "Count": len(times),
            "AI_RMSE": np.mean(ai_rmse_list),
            "MOHID_RMSE": np.mean(mohid_rmse_list),
            "Astro_RMSE": np.mean(astro_rmse_list),
        }
        category_results.append(summary)
        region_summary_dict[category] = summary

    df_summary = pd.DataFrame(category_results)
    save_dir = (
        save_dir_root
        or f"results/AllYearPlot/{exp_name}/{site}/MOHID_compare_mohid_8H_qc_2025"
    )
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, f"{site}_categorywise_RMSE_summary_all.csv")
    df_summary.to_csv(save_path, index=False)
    print(f"[✓] RMSE summary saved at: {save_path}")


def visualize_compare_mohid_ai_astro_with_csv(
    df_TWH_gt: pd.DataFrame,
    df_TWH_ai: pd.DataFrame,
    df_astro: pd.DataFrame,
    exp_name: str,
    site: str,
    str_trValTe: str,
    target_dict: dict,
    mohid_csv_path: str,
    save_path: str = None,
) -> None:
    import pandas as pd
    import matplotlib.pyplot as plt
    import numpy as np
    import os

    print(f"Visualizing MOHID vs AI vs Astro for {site} {str_trValTe}...")

    # 1. MOHID ZETA CSV 불러오기
    df_mohid_all = pd.read_csv(mohid_csv_path, index_col=0)
    # 중복 인덱스 확인 및 출력
    duplicated_indices = df_mohid_all.index[df_mohid_all.index.duplicated()]
    if len(duplicated_indices) > 0:
        print(f"[경고] 중복 인덱스 발견: {duplicated_indices.unique().tolist()}")
        # 중복 인덱스 중 하나만 남기고 삭제
        df_mohid_all = df_mohid_all[~df_mohid_all.index.duplicated(keep="first")]

    # 시간 간격이 1시간으로 동일한지 검사(08/04 기존 9시간 차이를 8시간 후로 테스트하기위해 index -1시간을 함.
    df_mohid_all.index = pd.to_datetime(df_mohid_all.index) - pd.Timedelta(hours=1)
    # time_diffs = df_mohid_all.index.to_series().diff().dropna()
    # set(time_diffs)

    df_mohid_all.index = pd.to_datetime(df_mohid_all.index)
    # 열을 숫자로 변환
    df_mohid_all = df_mohid_all.apply(pd.to_numeric, errors="coerce")
    # 2. site에 해당하는 컬럼만 추출
    if site not in df_mohid_all.columns:
        raise ValueError(f"{site} column not found in MOHID CSV.")

    df_zeta_series = df_mohid_all[site].dropna()  # NaN 제거

    # 3. AI와 동일한 rolling window 형식으로 변환
    df_mohid_zeta = make_zeta_horizon_table(df_zeta_series, horizon=72)
    common_index = df_TWH_gt.index.intersection(df_mohid_zeta.index)
    if len(common_index) == 0:
        print(f"WARNING: No common time indices found for {site}. Skipping...")
        return

    print(f"Processing {len(common_index)} common time points...")

    # 4. AI/GT와 인덱스, 컬럼 맞추기
    df_mohid_zeta = df_mohid_zeta.loc[common_index]
    df_mohid_zeta.columns = df_TWH_gt.columns  # 컬럼명 맞추기

    df_TWH_gt_filtered = df_TWH_gt.loc[common_index]
    df_TWH_ai_filtered = df_TWH_ai.loc[common_index]
    df_astro_filtered = df_astro.loc[common_index]

    for i, time in enumerate(common_index):
        # if not (time.hour == 0 and time.minute == 0 and time.second == 0):
        # try:
        if time in target_dict["TYPHOON"]:
            category = "TYPHOON"
        elif time in target_dict["METEO"]:
            category = "METEO"
        elif time in target_dict["TOHT"]:
            category = "TOHT"
        else:
            category = "Normal"

        # 각 모델의 RMSE 계산 (실측 조위 GT와 직접 비교)
        # 2022년 모히드 비교
        # ai_prediction = df_TWH_ai_filtered.loc[time]
        # ai_rmse = np.abs(df_TWH_gt_filtered.loc[time] - ai_prediction)
        # MOHID 단독 비교
        # mohid_prediction = df_mohid_zeta.loc[time]
        # mohid_rmse = np.abs(df_TWH_gt_filtered.loc[time] - mohid_prediction)
        # Astro 모델:
        # astro_prediction = df_astro_filtered.loc[time]
        # astro_rmse = np.abs(df_TWH_gt_filtered.loc[time] - astro_prediction)

        # 2025년 모히드 비교
        gt_row = df_TWH_gt_filtered.loc[time]
        ai_row = df_TWH_ai_filtered.loc[time]
        mohid_row = df_mohid_zeta.loc[time]
        astro_row = df_astro_filtered.loc[time]
        # 각 시점별 오차 (element-wise absolute error)
        ai_rmse = np.abs(gt_row - ai_row)
        mohid_rmse = np.abs(gt_row - mohid_row)
        astro_rmse = np.abs(gt_row - astro_row)
        # ai_rmse = compute_rmse_ignore_nan(gt_row, ai_row)
        # mohid_rmse = compute_rmse_ignore_nan(gt_row, mohid_row)
        # astro_rmse = compute_rmse_ignore_nan(gt_row, astro_row)

        # # ============매 자정마다 조위 시계열 그래프 시각화============
        # fig2, axs2 = plt.subplots(nrows=1, figsize=(9, 3))
        # axs2.plot(df_TWH_gt_filtered.loc[time].values, label="GT (실측조위)", c="k")
        # axs2.plot(df_TWH_ai_filtered.loc[time].values, label="AI 예측", c="g")
        # axs2.plot(df_mohid_zeta.loc[time].values, label="mohid 예측", c="b")
        # axs2.plot(
        #     df_astro_filtered.loc[time].values,
        #     label="Astro 예측",
        #     c="r",
        #     linestyle="--",
        # )
        # axs2.set_ylabel("조위 (cm)", fontdict={"fontsize": 15})
        # axs2.set_title(f"{site} {time} - 조위 시계열", fontdict={"fontsize": 15})
        # axs2.legend(loc="upper left")
        # axs2.grid(which="major", linestyle="-", linewidth="1.", color="gray")
        # axs2.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
        # axs2.minorticks_on()
        # plt.tight_layout()

        # # 파일명에서 특수문자 제거
        # safe_time_str = str(time).replace(":", "-").replace(" ", "_")

        # # 파일 저장
        # if save_path is not None:
        #     plt.savefig(f"{save_path}/{safe_time_str}_{str_trValTe}_TIDEplot.jpg")
        # else:
        #     save_dir = f"results/AllYearPlot/test_1시간전/{site}/MOHID_compare"
        #     os.makedirs(save_dir, exist_ok=True)
        #     plt.savefig(f"{save_dir}/{safe_time_str}_{str_trValTe}_TIDEplot.jpg")

        # plt.close()

        # # ============특정기간마다 rmse 시계열 그래프 시각화============

        x = np.arange(len(gt_row))
        x_ticks = np.arange(0, len(x), 8)
        if (len(x) - 1) not in x_ticks:
            x_ticks = np.append(x_ticks, len(x) - 1)
        x_tick_labels = np.arange(1, len(x) + 1)[x_ticks]

        fig, axs = plt.subplots(nrows=1, figsize=(9, 3))

        # 평균 RMSE 계산(2022년 기준)
        # mean_ai_rmse = np.mean(ai_rmse)
        # mean_mohid_rmse = np.mean(mohid_rmse)
        # mean_astro_rmse = np.mean(astro_rmse)
        # axs.plot(x, ai_rmse, label="AI", c="b")
        # axs.plot(x, mohid_rmse, label="MOHID", c="g")
        # axs.plot(x, astro_rmse, label="Astro", c="r", linestyle="--")

        # 평균 RMSE 계산(2025년 기준, NAN값 처리때문에)
        mean_ai_rmse = np.nanmean(ai_rmse)
        mean_mohid_rmse = np.nanmean(mohid_rmse)
        mean_astro_rmse = np.nanmean(astro_rmse)

        # 개선율 계산 (Astro 기준)
        ai_improvement = ((mean_astro_rmse - mean_ai_rmse) / mean_astro_rmse) * 100
        mohid_improvement = (
            (mean_astro_rmse - mean_mohid_rmse) / mean_astro_rmse
        ) * 100
        improve_text = (
            f"AI 개선율: {ai_improvement:+.1f}%\n"
            f"MOHID 개선율: {mohid_improvement:+.1f}%"
        )
        axs.text(
            0.85,  # x축 바깥쪽
            1.25,  # y축 거의 위
            improve_text,  # 개선율 문자열
            transform=axs.transAxes,  # 축 기준 상대 좌표
            fontsize=11,
            verticalalignment="top",
            bbox=dict(
                boxstyle="round",
                facecolor="white",
                edgecolor="gray",
                alpha=0.8,
            ),
        )
        axs.plot(x, ai_rmse.values, label="AI", c="b")
        axs.plot(x, mohid_rmse.values, label="MOHID", c="g")
        axs.plot(x, astro_rmse.values, label="Astro", c="r", linestyle="--")

        # xlabel에 site, time, 평균 RMSE 표출
        axs.set_title(
            f"{site} {time}\n"
            f"AI RMSE: {mean_ai_rmse:.2f} | "
            f"MOHID RMSE: {mean_mohid_rmse:.2f} | "
            f"Astro RMSE: {mean_astro_rmse:.2f}",
            fontdict={"fontsize": 12},
        )

        axs.set_ylabel("RMSE (cm)", fontdict={"fontsize": 15})
        axs.set_xlabel("Time", fontdict={"fontsize": 15})
        axs.set_xticks(x_ticks)
        axs.set_xticklabels(x_tick_labels, fontsize=15)
        axs.legend(loc="upper left")
        axs.grid(which="major", linestyle="-", linewidth="1.", color="gray")
        axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
        axs.minorticks_on()

        plt.tight_layout()
        safe_time_str = str(time).replace(":", "-").replace(" ", "_")
        if save_path is not None:
            plt.savefig(f"{save_path}/{safe_time_str}_{str_trValTe}_RMSEplot.jpg")
        else:
            save_dir = f"results/AllYearPlot/{exp_name}/{site}/MOHID_compare_mohid_8H_qc/{category}"
            # save_dir = f"results/AllYearPlot/{exp_name}/{site}/MOHID_compare_mohid_8H_qc_2025/{category}"
            os.makedirs(save_dir, exist_ok=True)  # 디렉토리가 없으면 생성
            plt.savefig(f"{save_dir}/{safe_time_str}_{str_trValTe}_RMSEplot_1.jpg")
            # plt.savefig(f"{save_dir}/{safe_time_str}_{str_trValTe}_RMSEplot.jpg")
            print("저장완료")

        plt.close()


def select_and_inverseTransform_onlyResidual(cfg, infer, gt, dataset):
    """!!!! 지금은 마지막 인덱스만 선택하고 처리하도록 함
    나중에는 원하는 인덱스 / 여러인덱스가 적용되도록 함수바꿔야할지도? 아니면
    엄밀히는 kfold_cv함수에서 scalerIdx, selectIdx를 따로 정하듯이 코드 짜야할듯"""

    residual_idx = [
        idx
        for idx, name in enumerate(dataset.scaler.feature_names_in_)
        if name == "residual"
    ][0]

    # many-to-one이지만 마지막 차원이 살아있음
    infer = infer.squeeze()

    # inverse transform
    # gt_dummy = torch.zeros((len(gt), cfg.pred_len, cfg.fixed_params.enc_in))
    gt_dummy = torch.zeros(
        (len(gt), len(cfg.infer_hour_decoded), dataloader_te.dataset.df.shape[1])
    )  # TODO:FIXME:  B x T x C(148000, 72, 26) => 전체 시계열?, 예측기간, feature
    gt_dummy[..., residual_idx] = infer
    infer_rescaled = dataset.inverse_transform(gt_dummy)[..., residual_idx]

    # selec feature of interest
    y_te_dummy = torch.zeros(
        (len(gt), len(cfg.infer_hour_decoded), dataloader_te.dataset.df.shape[1])
    )  # B x T x C
    y_te_dummy[..., residual_idx] = gt
    gt_rescaled = dataset.inverse_transform(y_te_dummy)[..., residual_idx]

    return infer_rescaled, gt_rescaled


def visualize(
    df_infer: pd.DataFrame,
    df_gt: pd.DataFrame,
    input_x: np.ndarray,
    target_feature_idx: int,
    exp_name: str,
    site: str,
    trValTe: str,
    target_dict: dict,
    save_path: str = None,
) -> None:
    print(f"Visualizing {site} {trValTe}...")

    for i, time in enumerate(df_infer.index):
        if time in target_dict["TYPHOON"]:
            category = "TYPHOON"
        elif time in target_dict["METEO"]:
            category = "METEO"
        elif time in target_dict["TOHT"]:
            category = "TOHT"
        else:
            category = "Normal"

        residual_x = input_x[i, :, target_feature_idx]
        infer = df_infer.loc[time]
        gt = df_gt.loc[time]

        residual_x_pad = np.append(residual_x, [np.nan] * 48)
        infer_pad = np.append([np.nan] * 49, infer)
        gt_pad = np.append([np.nan] * 49, gt)
        x = np.arange(len(residual_x_pad))
        x_ticks = np.arange(0, len(x), 8)
        x_tick_labels = np.arange(-48, 49, 1)[x_ticks]

        fig, axs = plt.subplots(nrows=1, figsize=(9, 3))  # , sharex=True

        axs.plot(x, residual_x_pad, label=f"input residual", c="k")
        axs.plot(x, infer_pad, label=f"AImodel", c="b")
        axs.plot(x, gt_pad, label=f"ground truth", c="r")

        axs.set_ylabel("Residual", fontdict={"fontsize": 15})

        axs.set_title(f"{site} {time}", fontdict={"fontsize": 15})

        axs.set_xticks(x_ticks)
        axs.set_xticklabels(x_tick_labels, fontsize=15)
        axs.legend(loc="upper left")
        axs.grid(which="major", linestyle="-", linewidth="1.", color="gray")
        axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
        axs.minorticks_on()

        plt.tight_layout()
        if save_path is not None:
            plt.savefig(f"{save_path}/{time}_{trValTe}.jpg")
        else:
            plt.savefig(f"results/AllYearPlot/{exp_name}/{site}/{time}_{trValTe}.jpg")
        plt.close()


def visualize_RMSE(
    df_TWH_gt: pd.DataFrame,
    df_TWH_infer: pd.DataFrame,
    df_astro: pd.DataFrame,
    exp_name: str,
    site: str,
    str_trValTe: str,
    target_dict: dict,
    save_path: str = None,
) -> None:
    print(f"Visualizing {site} {str_trValTe}...")

    for i, time in enumerate(df_TWH_infer.index):
        if time in target_dict["TYPHOON"]:
            category = "TYPHOON"
        elif time in target_dict["METEO"]:
            category = "METEO"
        elif time in target_dict["TOHT"]:
            category = "TOHT"
        else:
            category = "Normal"

        infer_rmse = (df_TWH_gt.loc[time] - df_TWH_infer.loc[time]).apply(
            lambda x: x**2
        ) ** 0.5
        astro_rmse = (df_TWH_gt.loc[time] - df_astro.loc[time]).apply(
            lambda x: x**2
        ) ** 0.5

        # #기존
        # x = np.arange(len(infer_rmse))
        # x_ticks = np.arange(0, len(x), 8)
        # x_ticks = np.append(x_ticks, 47)
        # x_tick_labels = np.arange(1, 49, 1)[x_ticks]  # FIXME 시간 하드코딩

        # 수정
        x = np.arange(len(infer_rmse))
        x_ticks = np.arange(0, len(x), 8)
        if (len(x) - 1) not in x_ticks:
            x_ticks = np.append(x_ticks, len(x) - 1)
        x_tick_labels = np.arange(1, len(x) + 1)[x_ticks]
        fig, axs = plt.subplots(nrows=1, figsize=(9, 3))  # , sharex=True

        axs.plot(x, infer_rmse, label=f"AImodel", c="b")
        axs.plot(x, astro_rmse, label=f"Astro.", c="r")

        axs.set_ylabel("RMSE(cm)", fontdict={"fontsize": 15})

        axs.set_title(f"{site} {time}", fontdict={"fontsize": 15})

        axs.set_xticks(x_ticks)
        axs.set_xticklabels(x_tick_labels, fontsize=15)
        axs.legend(loc="upper left")
        axs.grid(which="major", linestyle="-", linewidth="1.", color="gray")
        axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
        axs.minorticks_on()

        plt.tight_layout()
        if save_path is not None:
            plt.savefig(f"{save_path}/{time}_{str_trValTe}_RMSEplot.jpg")
        else:
            # 저장시 정확한 파일명으로 저장이 안되므로, 수정
            safe_time_str = str(time).replace(":", "-").replace(" ", "_")
            plt.savefig(
                f"results/AllYearPlot/{exp_name}/{site}/{safe_time_str}_{str_trValTe}_RMSEplot.jpg"
            )
        plt.close()


def visualize_with_input(
    df_infer: pd.DataFrame,
    df_gt: pd.DataFrame,
    input_x: np.ndarray,
    target_feature_idx: int,
    exp_name: str,
    site: str,
    trValTe: str,
    target_dict: dict,
    input_list: list = None,
    lnput_list_name: list = None,
) -> None:
    print(f"Visualizing with input {site} {trValTe}...")

    for i, time in enumerate(df_infer.index):
        if time in target_dict["TYPHOON"]:
            category = "TYPHOON"
        elif time in target_dict["METEO"]:
            category = "METEO"
        elif time in target_dict["TOHT"]:
            category = "TOHT"
        else:
            continue  # FIXME:
            # category = "Normal"

        covariates = input_x[i, :, input_list]
        residual_x = input_x[i, :, target_feature_idx]
        infer = df_infer.loc[time]
        gt = df_gt.loc[time]

        residual_x_pad = np.append(residual_x, [np.nan] * 48)
        infer_pad = np.append([np.nan] * 49, infer)
        gt_pad = np.append([np.nan] * 49, gt)
        x = np.arange(len(residual_x_pad))
        x_ticks = np.arange(0, len(x), 8)
        x_tick_labels = np.arange(-48, 49, 1)[x_ticks]

        fig, axs = plt.subplots(
            nrows=1 + len(input_list), figsize=(9, 3 * (1 + len(input_list)))
        )  # , sharex=True

        axs[0].plot(x, residual_x_pad, label=f"input residual", c="k")
        axs[0].plot(x, infer_pad, label=f"AImodel", c="b")
        axs[0].plot(x, gt_pad, label=f"ground truth", c="r")

        axs[0].set_ylabel("Residual", fontdict={"fontsize": 15})
        axs[0].set_title(f"{site} {time}", fontdict={"fontsize": 15})
        axs[0].set_xticks(x_ticks)
        axs[0].set_xticklabels(x_tick_labels, fontsize=15)
        axs[0].legend(loc="upper left")
        axs[0].grid(which="major", linestyle="-", linewidth="1.", color="gray")
        axs[0].grid(which="minor", linestyle=":", linewidth="0.1", color="black")
        axs[0].minorticks_on()

        for j, covariate in enumerate(covariates):
            covariate_pad = np.append(covariate, [np.nan] * 48)
            axs[j + 1].plot(x, covariate_pad, label=f"{lnput_list_name[j]}", c="g")
            axs[j + 1].set_ylabel(f"{lnput_list_name[j]}", fontdict={"fontsize": 15})
            axs[j + 1].set_xticks(x_ticks)
            axs[j + 1].set_xticklabels(x_tick_labels, fontsize=15)
            axs[j + 1].legend(loc="upper left")
            axs[j + 1].grid(which="major", linestyle="-", linewidth="1.", color="gray")
            axs[j + 1].grid(
                which="minor", linestyle=":", linewidth="0.1", color="black"
            )
            axs[j + 1].minorticks_on()

        plt.tight_layout()

        if not os.path.exists(f"results/AllYearPlot/{exp_name}/withInput/{site}"):
            os.makedirs(
                f"results/AllYearPlot/{exp_name}/withInput/{site}",
                exist_ok=True,
            )
        plt.savefig(
            f"results/AllYearPlot/{exp_name}/withInput/{site}/{time}_{trValTe}.jpg"
        )
        plt.close()


def get_model_dimensions_from_checkpoint(checkpoint_path):
    """체크포인트에서 모델 차원 자동 감지"""
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if "model" in checkpoint:
            weight_key = "model.head.abstract_nvars_layer.weight"
            if weight_key in checkpoint["model"]:
                saved_nvars = checkpoint["model"][weight_key].shape[1]
                return saved_nvars
    except Exception as e:
        print(f"Could not detect dimensions from checkpoint: {e}")
    return None


if __name__ == "__main__":

    # "Incheon", "Janghang", "Tongyeong" #FIXME:
    stations = [
        "Incheon",
        "Sokcho",
        "Seogwipo",
        "Yeosu",
    ]  # , "Sokcho", "Seogwipo", "yeosu"

    # FIXME: experiment log name
    # exp_name = "predict_end2end_patchTST_2023updated_48h_no3hInterp_MM"
    exp_name = "predict_end2end_PatchTST_72h"
    mohid_csv_path = "outputs/수치모델/output_csv/zeta_timeseries_with_MSL_2022.csv"
    # mohid_csv_path = "outputs/수치모델/output_csv/zeta_timeseries_with_MSL_2025.csv"
    data_path = "/home/kjh/share/HTY/data/processed"
    # Analyze test results for each site
    for station in stations:
        if not os.path.exists(f"./data/Step3/{exp_name}_Step3Meta_{station}.pkl"):
            # FIXME: 24시간인지 48시간인지 하드코딩함
            _log_path = f"outputs/log_{exp_name}/{station}/allSite/range(1_72_1)/residual/PatchTST_rgrs/multirun/"

            files = [
                config_file
                for config_file in Path(_log_path).glob(
                    "**/obs_infer_allCV_best_allSite.csv"
                )
            ]
            assert len(files) == 1, f"Multiple or no files found"

            log_path = files[0].parent

            # load configs
            cfg = OmegaConf.load(f"{log_path}/used_params.yaml")

            # TODO 모델관련 튜닝 파라미터 업데이트할게 없으니깐 비워둠.
            hparams = {}
            hparams.update(cfg.default_params)
            hparams.update(cfg.fixed_params)
            hparams.update(
                {"device": torch.device("cuda" if torch.cuda.is_available() else "cpu")}
            )
            # TODO FIXME hardcoding (training step에서도 이렇게 바꿨으니.. 일괄 바꿔야할듯)

            checkpoint_path = f"{log_path}/best_model_allSite.pt"

            # 체크포인트에서 차원 자동 감지
            detected_dims = get_model_dimensions_from_checkpoint(checkpoint_path)

            if detected_dims:
                print(f"[{station}] Detected model dimensions: {detected_dims}")
                hparams["enc_in"] = detected_dims
                hparams["dec_in"] = detected_dims
            else:
                print(f"[{station}] Using default dimensions: 19")
                hparams["enc_in"] = 19  ##나중에 수정
                hparams["dec_in"] = 19

            # load model
            model = get_estimator(cfg, hparams)
            model, lr, epoch = load_model(model, f"{log_path}/best_model_allSite.pt")
            model = model.to(hparams["device"])

            # load dataset and dataloader
            _data = joblib.load(f"{log_path}/data_providers_cv1.h5")
            dataset_tr = _data["dataset_tr"]
            dataset_val = _data["dataset_val"]
            dataset_te = _data["dataset_te"]
            dataloader_tr = _data["dataloader_tr"]
            dataloader_val = _data["dataloader_val"]
            dataloader_te = _data["dataloader_te"]

            # testset results
            df_obsInfer_testSet = pd.read_csv(files[0], index_col="Unnamed: 0")
            df_obsInfer_testSet.index = pd.to_datetime(df_obsInfer_testSet.index)
            df_infer_te = df_obsInfer_testSet.filter(like="infer")
            df_gt_te = df_obsInfer_testSet.filter(like="obs")

            # get trainset results
            # random suffling 되선 안됨!
            # trian / val에 설정되있을 수 있는 조작을 다시 풀어야함
            dataset_tr.flag = "test"
            dataset_val.flag = "test"
            dataloader_tr.dataset.flag = "test"
            dataloader_val.dataset.flag = "test"

            _dataloader_tr = DataLoader(
                dataset_tr,
                sampler=None,
                batch_size=cfg.batch_size,
                shuffle=False,
                drop_last=True,
                persistent_workers=True,
                pin_memory=True,
                num_workers=cfg.num_workers,
            )
            os.makedirs("./data/Step3", exist_ok=True)

            if not os.path.exists(
                f"./data/Step3/{exp_name}_Step3Meta_{station}_trainSetEvalResults.pkl"
            ):
                infer_tr, y_tr, accessories_tr, indices_tr = (
                    get_evaluation_results_with_y(
                        cfg, model, _dataloader_tr, flag="test"
                    )
                )
                joblib.dump(
                    {
                        "infer": infer_tr,
                        "y": y_tr,
                        "accessories": accessories_tr,
                        "indices": indices_tr,
                    },
                    f"./data/Step3/{exp_name}_Step3Meta_{station}_trainSetEvalResults.pkl",
                )
            else:
                meta = joblib.load(
                    f"./data/Step3/{exp_name}_Step3Meta_{station}_trainSetEvalResults.pkl"
                )
                infer_tr = meta["infer"]
                y_tr = meta["y"]
                accessories_tr = meta["accessories"]
                indices_tr = meta["indices"]

            # get validationset results
            if not os.path.exists(
                f"./data/Step3/{exp_name}_Step3Meta_{station}_valSetEvalResults.pkl"
            ):
                infer_val, y_val, accessories_val, indices_val = (
                    get_evaluation_results_with_y(
                        cfg, model, dataloader_val, flag="test"
                    )
                )
                joblib.dump(
                    {
                        "infer": infer_val,
                        "y": y_val,
                        "accessories": accessories_val,
                        "indices": indices_val,
                    },
                    f"./data/Step3/{exp_name}_Step3Meta_{station}_valSetEvalResults.pkl",
                )
            else:
                meta = joblib.load(
                    f"./data/Step3/{exp_name}_Step3Meta_{station}_valSetEvalResults.pkl"
                )
                infer_val = meta["infer"]
                y_val = meta["y"]
                accessories_val = meta["accessories"]
                indices_val = meta["indices"]

            # y hat 후처리
            infer_tr, gt_tr = select_and_inverseTransform_onlyResidual(
                cfg, infer_tr, y_tr, dataset_tr
            )
            infer_val, gt_val = select_and_inverseTransform_onlyResidual(
                cfg, infer_val, y_val, dataset_val
            )

            # input X 원본 복원
            def revert_inputX(dataset, indices):
                assert isinstance(
                    dataset.scaler, sklearn.preprocessing._data.StandardScaler
                ), "Only StandardScaler is supported"

                input_x = dataset.x[indices]
                for i in range(input_x.shape[-1]):
                    idx = [
                        idx
                        for idx, name in enumerate(dataset.scaler.feature_names_in_)
                        if name == dataset.cols_3d[i]
                    ][0]

                    # FIXME standard scaler라는 가정
                    input_x[..., i] = (
                        input_x[..., i] * np.sqrt(dataset.scaler.var_[idx])
                        + dataset.scaler.mean_[idx]
                    )
                return input_x

            input_x_tr = revert_inputX(dataset_tr, indices_tr)
            input_x_val = revert_inputX(dataset_val, indices_val)
            input_x_te = revert_inputX(dataset_te, np.arange(len(df_obsInfer_testSet)))

            # 인덱스 선택 및 dataframe화
            time_indices_tr = dataset_tr.time_indices_final[indices_tr]
            df_infer_tr = pd.DataFrame(infer_tr, index=time_indices_tr)
            df_gt_tr = pd.DataFrame(
                gt_tr.reshape(-1, gt_tr.shape[-1]), index=time_indices_tr
            )

            time_indices_val = dataset_val.time_indices_final[indices_val]
            df_infer_val = pd.DataFrame(infer_val, index=time_indices_val)
            df_gt_val = pd.DataFrame(
                gt_val.reshape(-1, gt_val.shape[-1]), index=time_indices_val
            )

            # save tr, val, te meta as pkl
            joblib.dump(
                {
                    "df_infer_tr": df_infer_tr,
                    "df_gt_tr": df_gt_tr,
                    "df_infer_val": df_infer_val,
                    "df_gt_val": df_gt_val,
                    "df_infer_te": df_infer_te,
                    "df_gt_te": df_gt_te,
                    "input_x_tr": input_x_tr,
                    "input_x_val": input_x_val,
                    "input_x_te": input_x_te,
                    "dataset_tr": dataset_tr,
                    "dataset_val": dataset_val,
                    "dataset_te": dataset_te,
                },
                f"./data/Step3/{exp_name}_Step3Meta_{station}.pkl",
            )
        else:
            # load tr, val, te meta as pkl
            meta = joblib.load(f"./data/Step3/{exp_name}_Step3Meta_{station}.pkl")
            df_infer_tr = meta["df_infer_tr"]
            df_gt_tr = meta["df_gt_tr"]
            df_infer_val = meta["df_infer_val"]
            df_gt_val = meta["df_gt_val"]
            df_infer_te = meta["df_infer_te"]
            df_gt_te = meta["df_gt_te"]
            input_x_tr = meta["input_x_tr"]
            input_x_val = meta["input_x_val"]
            input_x_te = meta["input_x_te"]
            dataset_tr = meta["dataset_tr"]
            dataset_val = meta["dataset_val"]
            dataset_te = meta["dataset_te"]

        # df_astro 복원
        df_TWH_tr = dataset_tr.TWH_future.loc[df_infer_tr.index]
        df_TWH_val = dataset_val.TWH_future.loc[df_infer_val.index]
        df_TWH_te = dataset_te.TWH_future.loc[df_infer_te.index]

        astro_tr = df_TWH_tr.values - df_gt_tr.values
        df_astro_tr = pd.DataFrame(
            astro_tr, index=df_infer_tr.index, columns=df_gt_tr.columns
        )

        astro_val = df_TWH_val.values - df_gt_val.values
        df_astro_val = pd.DataFrame(
            astro_val, index=df_infer_val.index, columns=df_gt_val.columns
        )

        astro_te = df_TWH_te.values - df_gt_te.values
        df_astro_te = pd.DataFrame(
            astro_te, index=df_infer_te.index, columns=df_gt_te.columns
        )

        df_TWH_gt_tr = df_gt_tr + df_astro_tr
        df_TWH_gt_val = df_gt_val + df_astro_val
        df_TWH_gt_te = df_gt_te + df_astro_te
        df_TWH_infer_tr = df_infer_tr + df_astro_tr
        df_TWH_infer_val = df_infer_val + df_astro_val
        df_TWH_infer_te = df_infer_te.values + df_astro_te.values
        df_TWH_infer_te = pd.DataFrame(
            df_TWH_infer_te, index=df_infer_te.index, columns=df_TWH_infer_tr.columns
        )
        df_TWH_gt_te.columns = df_TWH_infer_te.columns
        df_astro_te.columns = df_TWH_infer_te.columns

        # 시각화 시작
        print(f"Visualizing {station}...")
        if not os.path.exists(f"results/AllYearPlot/{exp_name}/{station}"):
            for category in ["Normal", "METEO", "TYPHOON", "TOHT"]:
                os.makedirs(
                    f"results/AllYearPlot/{exp_name}/{station}",
                    exist_ok=True,
                )

        target_dict = get_target_times_dict(None, station_or_None=station)
        typhoon_2022 = [time for time in target_dict["TYPHOON"] if time.year == 2022]
        meteo_2022 = [time for time in target_dict["METEO"] if time.year == 2022]
        toht_2022 = [time for time in target_dict["TOHT"] if time.year == 2022]
        print("2022년 typhoon_traget:", len(typhoon_2022))
        print("2022년 meteo_traget:", len(meteo_2022))
        print("2022년 toht_traget:", len(toht_2022))
        # start_time = pd.Timestamp("2022-09-05 09:00:00")
        # end_time = pd.Timestamp("2022-09-06 09:00:00")
        # mask = (df_TWH_gt_te.index >= start_time) & (df_TWH_gt_te.index <= end_time)
        # selected_indices = df_TWH_gt_te.index[mask]
        # print(f"[{station}] 2022-09-05 09:00 ~ 2022-09-06 09:00 인덱스 개수: {len(selected_indices)}")
        # print(selected_indices,len(selected_indices))

        # # ------------실증자료(2025년)를 활용한 mohid와 비교 ------------------
        # csv_path = f"{data_path}/{station}.csv"

        # df_TWH_gt_te, df_TWH_infer_te, df_astro_te = load_and_convert_to_horizon_format(
        #     csv_path=csv_path, site=station, horizon=72
        # )

        visualize_compare_mohid_ai_astro_with_csv(
            df_TWH_gt=df_TWH_gt_te,
            df_TWH_ai=df_TWH_infer_te,
            df_astro=df_astro_te,
            exp_name=exp_name,
            site=station,
            str_trValTe="te",
            target_dict=target_dict,
            mohid_csv_path=mohid_csv_path,
        )

        # calculate_and_save_categorywise_rmse_summary(
        #     df_TWH_gt=df_TWH_gt_te,
        #     df_TWH_ai=df_TWH_infer_te,
        #     df_astro=df_astro_te,
        #     target_dict=target_dict,
        #     exp_name=exp_name,
        #     site=station,
        #     mohid_csv_path=mohid_csv_path,
        # )

        # visualize_RMSE(
        #     df_TWH_gt_tr,
        #     df_TWH_infer_tr,
        #     df_astro_tr,
        #     exp_name,
        #     station,
        #     "tr",
        #     target_dict,
        # )

        # visualize_RMSE(
        #     df_TWH_gt_val,
        #     df_TWH_infer_val,
        #     df_astro_val,
        #     exp_name,
        #     station,
        #     "val",
        #     target_dict,
        # )

        # visualize_RMSE(
        #     df_TWH_gt_te,
        #     df_TWH_infer_te,
        #     df_astro_te,
        #     exp_name,
        #     station,
        #     "te",
        #     target_dict,
        # )

        # idx_ap = [i for i, name in enumerate(dataset_te.cols_3d) if "ap" in name][0]
        # idx_wh = [i for i, name in enumerate(dataset_te.cols_3d) if "wh" in name][0]
        # idx_ws = [i for i, name in enumerate(dataset_te.cols_3d) if "ws" in name][0]
        # residual_idx = [
        #     i for i, name in enumerate(dataset_te.cols_3d) if "residual" in name
        # ][0]

        # visualize_with_input(
        #     df_infer_te,
        #     df_gt_te,
        #     input_x_te,
        #     residual_idx,
        #     exp_name,
        #     station,
        #     "te",
        #     target_dict,
        #     input_list=[idx_ap, idx_wh, idx_ws],
        #     lnput_list_name=["ap", "wh", "ws"],
        # )

        # visualize(
        #     df_infer_tr,
        #     df_gt_tr,
        #     input_x_tr,
        #     residual_idx,
        #     exp_name,
        #     station,
        #     "tr",
        #     target_dict,
        # )
        # visualize(
        #     df_infer_val,
        #     df_gt_val,
        #     input_x_val,
        #     residual_idx,
        #     exp_name,
        #     station,
        #     "val",
        #     target_dict,
        # )
        # visualize(
        #     df_infer_te,
        #     df_gt_te,
        #     input_x_te,
        #     residual_idx,
        #     exp_name,
        #     station,
        #     "te",
        #     target_dict,
        # )

        # 입력자료 residual도 가시화할수있으면 한다.
        # target time이면 suffix와 타이틀에 명시한다.
        # 그러고는 항별로 병렬로 이미지 뽑는다

# typhoon_2022 = [t for t in target_dict["TYPHOON"] if t.year == 2022]
# print(
#     f"{station}: {len(typhoon_2022)}개 - {typhoon_2022[:2] if typhoon_2022 else '없음'}"
# )

# # df_TWH_infer와 비교
# try:
#

#     matches = [t for t in typhoon_2022 if t in df_mohid_zeta.index]
#     coverage = len(matches) / len(typhoon_2022) * 100 if len(typhoon_2022) > 0 else 0

#     print(
#         f"         df_TWH_infer_te 매칭: {len(matches)}/{len(typhoon_2022)} ({coverage:.1f}%)"
#     )

# except Exception as e:
#     print(f"         ❌ 확인 불가: {e}")

# print()
