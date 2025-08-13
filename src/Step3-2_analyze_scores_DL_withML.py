import os
import sys

sys.path.append("/home/sdh/HTY")
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from data.recorded_dates import get_target_times_dict
from sklearn.metrics import r2_score


def visualize_RMSE_with_ML(
    df_TWH_gt: pd.DataFrame,
    df_TWH_infer: pd.DataFrame,
    df_TWH_infer_ML: pd.DataFrame,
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
        infer_rmse_ml = (df_TWH_gt.loc[time][:24] - df_TWH_infer_ML.loc[time]).apply(
            lambda x: x**2
        ) ** 0.5
        infer_rmse_ml = np.append(infer_rmse_ml.values, np.array([np.nan] * 24))

        x = np.arange(len(infer_rmse))
        x_ticks = np.arange(0, len(x), 8)
        x_ticks = np.append(x_ticks, 47)
        x_tick_labels = np.arange(1, 49, 1)[x_ticks]  # FIXME 시간 하드코딩

        fig, axs = plt.subplots(nrows=1, figsize=(9, 3))  # , sharex=True

        axs.plot(x, infer_rmse, label=f"AImodel", c="b")
        axs.plot(x, astro_rmse, label=f"Astro.", c="r")
        axs.plot(x, infer_rmse_ml, label=f"ML", c="g")

        axs.set_ylabel("RMSE(cm)", fontdict={"fontsize": 15})

        axs.set_title(f"{site} {category} {time}", fontdict={"fontsize": 15})

        axs.set_xticks(x_ticks)
        axs.set_xticklabels(x_tick_labels, fontsize=15)
        axs.legend(loc="upper left")
        axs.grid(which="major", linestyle="-", linewidth="1.", color="gray")
        axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
        axs.minorticks_on()

        plt.tight_layout()
        if save_path is not None:
            plt.savefig(
                f"{save_path}/{time}_{str_trValTe}_{category}_RMSEplot_withML.jpg"
            )
        else:
            plt.savefig(
                f"results/AllYearPlot/{exp_name}/{site}/{category}/{time}_{str_trValTe}_{category}_RMSEplot_withML.jpg"
            )
        plt.close()


def calculate_correlation(obs: np.ndarray, infer: np.ndarray) -> float:
    """calculate Pearson Correlation Coefficient"""

    def calc_an_intance(obs: np.ndarray, infer: np.ndarray) -> float:
        """this actual correlation calculating function takes 1d data and returns a scalar
        아래 assert문 :
            서로 다른 특성에 대해서 한번에 corr 계산하는게 말이 안된다는 뜻임.
            단순 err의 덧셈/평균은 수학적으로 개별 평균의 평균 == 전체 평균 이므로
            간단히 계산하는데, corr 수식상으로는 그렇지 않으므로 따로 떼서 계산함.
            여기서는 공통 특성을 가지는 모든 instance들을 모아서 corr 계산하는 의미.
        """
        assert (
            obs.ndim == 1
        ), "observation shape should be 1d array for correlation calculation"
        assert (
            infer.ndim == 1
        ), "inference shape should be 1d array for correlation calculation"

        std_infer = infer.std()
        std_obs = obs.std()

        # prevent zero division and allocate dummy score
        if (std_obs == 0) or (std_infer * std_obs == 0):
            return np.float64(1)

        mean_infer = infer.mean()
        mean_obs = obs.mean()
        corr = ((infer - mean_infer) * (obs - mean_obs)).mean() / (std_infer * std_obs)

        return corr

    # 각 time point, output(feauture)별로는 값이 다른게 정상임.
    # 값이 다른게 정상인 아이들로 correlation 계산해서 선형에 가깝게 나왔냐 아니냐를 보는게 말이 안됨.
    # 따라서 각각의 time-step, output별로 각각 모든 instance들을 모아서 corr계산후
    # 이들을 모두 더함.
    if obs.ndim == 1:
        return calc_an_intance(obs, infer)

    elif obs.ndim == 2:
        corrs = np.zeros(obs.shape[1])
        for i in range(obs.shape[1]):
            corrs[i] = calc_an_intance(obs[:, i], infer[:, i])
        return corrs.mean()

    elif obs.ndim == 3:
        corrs = np.zeros(obs.shape[1] * obs.shape[2])

        count = 0
        for i in range(obs.shape[1]):
            for j in range(obs.shape[2]):
                corrs[count] = calc_an_intance(obs[:, i, j], infer[:, i, j])
                count += 1
        return corrs.mean()
    else:
        raise ValueError


def calculate_TWH_improvement_percentage(
    tideResidual: np.ndarray, infer: np.ndarray
) -> float:
    rmse1 = np.sqrt(np.mean((tideResidual) ** 2))
    rmse2 = np.sqrt(np.mean((tideResidual - infer) ** 2))
    if rmse1 == 0.0:  # prevent zero division
        return 0.0
    return (rmse1 - rmse2) / rmse1 * 100


def calculate_metrics_regression(
    gt: np.ndarray = None,
    infer: np.ndarray = None,
    is_selfsupervised: bool = False,
    calc_for_each24h: bool = False,
    rgrs_decimal_limit: int = 3,
    infer2: np.ndarray = None,
) -> dict:
    """true, infer로 성능 계산
    https://sequence-data.tistory.com/5
    # CAUTION !!
    NaN 처리하지 않음. sklearn함수에서 에러 뱉을 수 있음.!
    Args:
        true : np.ndarray (N x M)
        infer : np.ndarray (N x M)

    Return:
        A dictionary containing; mae, mse, rmse, corr

    test case 1d TS forecasting
        obs = np.array([1., 1., 1., 1.])
        infer = np.array([1.1, 1.1, 1.1, 1.1])

    test case 1d TS forecasting2
        obs = np.array([0, 0, 1., 2.1, 2.1])
        infer = np.array([1, 1, 0.5, 2.1, 2.1])

    test case 2d TS forecasting
        obs = np.array([[0, 0, 1, 1], [0, 0, 2.1, 2.1]])
        infer = np.array([[0, 0, 1, 1], [1, 1, 1.1, 1.1]])

    test case 2d multi-output regression
        obs = np.array([[0, 1, 2, 3], [0, 0, 0., 0.]])
        infer = np.array([[0, 1., 2, 3], [1, 1, 1.1, 1.1]])

    test case 3d multi-output TSforecasting
        obs = np.array([[[0, 1, 2, 3], [0, 0, 0., 0.]], [[0, 1, 2, 3], [0, 0, 0., 0.]]])
        infer = np.array([[[0, 1., 2, 3], [1, 1, 1.1, 1.1]], [[0, 1, 2, 3], [1., 1., 1., 1.]]])
    """
    assert (
        len(gt) > 0 and len(infer) > 0
    ), "Error of metric_all(): true or infer length is zero"

    assert len(gt) == len(infer), "obs, infer length do not same !"

    if type(gt) != np.ndarray:
        gt = np.array(gt).squeeze()
    if type(infer) != np.ndarray:
        infer = np.array(infer).squeeze()

    if infer.ndim > 1:
        infer = infer.squeeze()
    if gt.ndim > 1:
        gt = gt.squeeze()

    if calc_for_each24h:
        assert (
            gt.shape[1] % 24 == 0 and infer.shape[1] % 24 == 0
        ), "24h로 나누어 떨어지지 않음"

    # TODO 아래 key값들을 cfg에 metrics에 넣어서 merge_all_cv에서도 처리되도록 해야함
    result_dict = dict(
        mae=np.mean(np.abs(infer - gt)),
        mse=np.mean((infer - gt) ** 2),
        # 주의 : 1차원 인데 squeeze안되서 ** 2 하면 element-wise가 아니라,
        # N x 1 * 1 X N = N x N 으로 결과 나와버림 !!
        rmse=np.sqrt(np.mean((infer - gt) ** 2)),
        # rmse는 개별로 루트 씌우는게 아님.
        # 주의 : 1차원 인데 squeeze안되서 ** 2 하면 element-wise가 아니라,
        # N x 1 * 1 X N = N x N 으로 결과 나와버림 !!
    )
    if not is_selfsupervised:
        result_dict[f"rmse_astro"] = np.sqrt(np.mean((gt) ** 2))
        result_dict["TWH_improvement_percentage"] = (
            calculate_TWH_improvement_percentage(tideResidual=gt, infer=infer)
        )
        result_dict["corr"] = calculate_correlation(gt, infer)
        result_dict["r2"] = r2_score(y_true=gt, y_pred=infer)

    if calc_for_each24h and gt.shape[1] > 24:  # 24h 단위로 계산
        for i in range(gt.shape[1] // 24):
            _gt = gt[:, i * 24 : (i + 1) * 24]
            _infer = infer[:, i * 24 : (i + 1) * 24]
            hour = (i + 1) * 24

            result_dict[f"mae_{hour}h"] = np.mean(np.abs(_infer - _gt))
            result_dict[f"mse_{hour}h"] = np.mean((_infer - _gt) ** 2)
            result_dict[f"rmse_{hour}h"] = np.sqrt(np.mean((_infer - _gt) ** 2))
            result_dict[f"corr_{hour}h"] = calculate_correlation(_gt, _infer)
            result_dict[f"rmse_astro_{hour}h"] = np.sqrt(np.mean((_gt) ** 2))
            result_dict[f"TWH_improvement_percentage_{hour}h"] = (
                calculate_TWH_improvement_percentage(tideResidual=_gt, infer=_infer)
            )
            result_dict[f"r2_{hour}h"] = r2_score(y_true=_gt, y_pred=_infer)

    # if infer2 is not None:
    #     assert False, "write your elegant code here!"
    #     # TODO: 시계열 3종류 (gt, model_infer, model2_infer로 relative error계산하는 옵션 추가하기)
    for k, v in result_dict.items():
        result_dict[k] = np.round(v, rgrs_decimal_limit)

    return result_dict


if __name__ == "__main__":

    # Define the three sites
    stations = [
        "Janghang",
        # "Tongyeong",
        # "Incheon",
    ]  # FIXME:
    exp_name = "predict_end2end_patchTST_noWeight_vanillaMSE_newTyphoon_MM"  # FIXME:
    is_test_year_only = False  # FIXME:

    # Analyze test results for each site
    for station in stations:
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

        df_infer_tr.columns = df_infer_te.columns
        df_infer_val.columns = df_infer_te.columns

        df_gt_tr.columns = df_gt_te.columns
        df_gt_val.columns = df_gt_te.columns

        df_infer_whole = pd.concat([df_infer_tr, df_infer_val, df_infer_te])
        df_gt_whole = pd.concat([df_gt_tr, df_gt_val, df_gt_te])
        df_obsInfer = pd.concat([df_gt_whole, df_infer_whole], axis=1)

        """
            _data = joblib.load(f"{log_path}/data_providers_cv1.h5")
            dataset_tr = _data["dataset_tr"]
            dataset_val = _data["dataset_val"]
            dataset_te = _data["dataset_te"]
            dataloader_tr = _data["dataloader_tr"]
            dataloader_val = _data["dataloader_val"]
            dataloader_te = _data["dataloader_te"]

            df_testInput = dataset_te.df.loc[dataset_te.time_indices_final]
        """
        df_allScores = pd.DataFrame()
        df_allScores_ml = pd.DataFrame()

        path_ml = "data/processed/step4_meta/step4_weightThresh30_typhoonV2"
        df_ml_te = pd.read_csv(
            f"{path_ml}/df_TWHbyPredAIModel_{station}_testSet.csv", index_col=0
        )
        df_ml_tr = pd.read_csv(
            f"{path_ml}/df_TWHbyPredAIModel_{station}_trainSet.csv", index_col=0
        )
        df_ml_te.index = pd.to_datetime(df_ml_te.index)
        df_ml_tr.index = pd.to_datetime(df_ml_tr.index)

        df_ml_whole = pd.concat([df_ml_tr, df_ml_te])
        df_ml_whole = df_ml_whole.dropna()
        df_ml_whole *= 100  # to cm

        itsct = df_ml_whole.index.intersection(df_obsInfer.index)
        df_ml_whole = df_ml_whole.loc[itsct]

        df_ml_infer = df_ml_whole.filter(like="infer")
        df_ml_gt = df_gt_whole[df_gt_whole.columns[:24]].loc[df_ml_infer.index]
        df_ml_gt.columns = df_ml_whole.filter(like="residual_gt").columns
        df_ml_obsInfer = pd.concat([df_ml_gt, df_ml_infer], axis=1)

        # get dl results
        metrics = calculate_metrics_regression(
            gt=df_obsInfer.filter(like="obs").values,
            infer=df_obsInfer.filter(like="infer").values,
            calc_for_each24h=True,  # FIXME hardcoding
        )

        df_allScores["allPeriod"] = metrics

        # get ml results
        metrics_ml = calculate_metrics_regression(
            gt=df_ml_gt.values,
            infer=df_ml_infer.values,
            calc_for_each24h=True,  # FIXME hardcoding
        )
        df_allScores_ml["allPeriod"] = metrics_ml

        # load target times
        times = get_target_times_dict(..., station_or_None=station)

        for target_name, target_times in times.items():
            target_times = pd.to_datetime(target_times)
            times_select = df_obsInfer.index.intersection(target_times)
            times_select_ml = df_ml_obsInfer.index.intersection(target_times)

            # DL
            df_obsInfer_tmp = df_obsInfer.loc[times_select]
            if len(df_obsInfer_tmp) == 0:
                print(f"{target_name}: No data")
                continue
            gt = df_obsInfer_tmp.filter(like="obs")
            infer = df_obsInfer_tmp.filter(like="infer")

            metrics = calculate_metrics_regression(
                gt=gt.values,
                infer=infer.values,
                calc_for_each24h=True,  # FIXME hardcoding
            )
            df_allScores[target_name] = metrics

            # ML
            df_obsInfer_tmp_ml = df_ml_obsInfer.loc[times_select_ml]
            if len(df_obsInfer_tmp_ml) == 0:
                print(f"{target_name}: No data")
                continue
            gt_ml = df_obsInfer_tmp_ml.filter(like="residual_gt")
            infer_ml = df_obsInfer_tmp_ml.filter(like="infer")

            # calculate metrics
            metrics_ml = calculate_metrics_regression(
                gt=gt_ml.values,
                infer=infer_ml.values,
                calc_for_each24h=True,  # FIXME hardcoding
            )
            df_allScores_ml[target_name] = metrics_ml

        # df_allScores = df_allScores.T
        print("\n\n", station)
        print(df_allScores)
        print("\n\n", station)
        print(df_allScores_ml)

        # ============================================================
        # visualize the results with RMSE plots with ML results

        # itsct btw DL and ML
        itsct = df_ml_obsInfer.index.intersection(df_gt_te.index)

        df_gt_te = df_gt_te.loc[itsct]
        df_infer_te = df_infer_te.loc[itsct]
        infer_ml = df_ml_obsInfer.loc[itsct].filter(like="infer")
        gt_ml = df_ml_gt.loc[itsct]

        df_TWH_te = dataset_te.TWH_future.loc[df_infer_te.index]
        astro_te = df_TWH_te.values - df_gt_te.values
        df_astro_te = pd.DataFrame(
            astro_te, index=df_infer_te.index, columns=df_gt_te.columns
        )

        df_TWH_gt_te = df_gt_te + df_astro_te
        df_TWH_infer_te = df_infer_te.values + df_astro_te.values

        df_infer_ml = df_ml_infer.loc[itsct]
        df_gt_ml = df_ml_gt.loc[itsct]

        df_TWH_infer_te = pd.DataFrame(
            df_TWH_infer_te,
            index=df_infer_te.index,
            columns=df_TWH_gt_te.columns.str.replace("obs", "infer"),
        )

        # 일부러 이름 맞췄음 visualiza_RMSE_with_ML에서 이름으로 찾아서 연산해서 ...
        df_TWH_gt_te.columns = df_TWH_infer_te.columns
        df_astro_te.columns = df_TWH_infer_te.columns

        # ML
        df_TWH_infer_te_ml = pd.DataFrame(
            df_infer_ml.values + df_astro_te.values[:, :24],
            index=df_infer_ml.index,
            columns=df_TWH_infer_te.columns[:24],
        )
        # df_TWH_gt_te_ml = pd.DataFrame(
        #     df_gt_ml.values + df_astro_te.values[:, :24],
        #     index=df_gt_ml.index,
        #     columns=df_gt_ml.columns,
        # )

        # 시각화 시작
        print(f"Visualizing {station}...")
        if not os.path.exists(f"results/AllYearPlot/{exp_name}/{station}"):
            for category in ["Normal", "METEO", "TYPHOON", "TOHT"]:
                os.makedirs(
                    f"results/AllYearPlot/{exp_name}/{station}/{category}",
                    exist_ok=True,
                )

        target_dict = get_target_times_dict(None, station_or_None=station)



        visualize_RMSE_with_ML(
            df_TWH_gt_te,
            df_TWH_infer_te,
            df_TWH_infer_te_ml,
            df_astro_te,
            exp_name,
            station,
            "te",
            target_dict,
        )
