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

        axs.set_title(f"{site} {category} {time}", fontdict={"fontsize": 15})

        axs.set_xticks(x_ticks)
        axs.set_xticklabels(x_tick_labels, fontsize=15)
        axs.legend(loc="upper left")
        axs.grid(which="major", linestyle="-", linewidth="1.", color="gray")
        axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
        axs.minorticks_on()

        plt.tight_layout()
        if save_path is not None:
            plt.savefig(f"{save_path}/{time}_{trValTe}_{category}.jpg")
        else:
            plt.savefig(
                f"results/AllYearPlot/{exp_name}/{site}/{category}/{time}_{trValTe}_{category}.jpg"
            )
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

        axs.set_title(f"{site} {category} {time}", fontdict={"fontsize": 15})

        axs.set_xticks(x_ticks)
        axs.set_xticklabels(x_tick_labels, fontsize=15)
        axs.legend(loc="upper left")
        axs.grid(which="major", linestyle="-", linewidth="1.", color="gray")
        axs.grid(which="minor", linestyle=":", linewidth="0.1", color="black")
        axs.minorticks_on()

        plt.tight_layout()
        if save_path is not None:
            plt.savefig(f"{save_path}/{time}_{str_trValTe}_{category}_RMSEplot.jpg")
        else:
            # 저장시 정확한 파일명으로 저장이 안되므로, 수정
            safe_time_str = str(time).replace(":", "-").replace(" ", "_")
            plt.savefig(
                f"results/AllYearPlot/{exp_name}/{site}/{category}/{safe_time_str}_{str_trValTe}_{category}_RMSEplot.jpg"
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
        axs[0].set_title(f"{site} {category} {time}", fontdict={"fontsize": 15})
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

        if not os.path.exists(
            f"results/AllYearPlot/{exp_name}/withInput/{site}/{category}"
        ):
            os.makedirs(
                f"results/AllYearPlot/{exp_name}/withInput/{site}/{category}",
                exist_ok=True,
            )
        plt.savefig(
            f"results/AllYearPlot/{exp_name}/withInput/{site}/{category}/{time}_{trValTe}_{category}.jpg"
        )
        plt.close()


if __name__ == "__main__":

    # "Incheon", "Janghang", "Tongyeong" #FIXME:
    stations = ["Incheon", "Sokcho", "Seogwipo", "yeosu"]

    # FIXME: experiment log name
    # exp_name = "predict_end2end_patchTST_2023updated_48h_no3hInterp_MM"
    exp_name = "predict_end2end_PatchTST_72h"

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
            hparams["enc_in"] = (
                25  # 수정함 기존 : cfg.enc_in, 수정 : cfg.fixed_params.enc_in
            )

            hparams["dec_in"] = (
                25  # # 수정함 기존 : cfg.dec_in, 수정 : cfg.fixed_params.dec_in
            )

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
                    f"results/AllYearPlot/{exp_name}/{station}/{category}",
                    exist_ok=True,
                )

        target_dict = get_target_times_dict(None, station_or_None=station)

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

        visualize_RMSE(
            df_TWH_gt_te,
            df_TWH_infer_te,
            df_astro_te,
            exp_name,
            station,
            "te",
            target_dict,
        )

        idx_ap = [i for i, name in enumerate(dataset_te.cols_3d) if "ap" in name][0]
        idx_wh = [i for i, name in enumerate(dataset_te.cols_3d) if "wh" in name][0]
        idx_ws = [i for i, name in enumerate(dataset_te.cols_3d) if "ws" in name][0]
        residual_idx = [
            i for i, name in enumerate(dataset_te.cols_3d) if "residual" in name
        ][0]

        visualize_with_input(
            df_infer_te,
            df_gt_te,
            input_x_te,
            residual_idx,
            exp_name,
            station,
            "te",
            target_dict,
            input_list=[idx_ap, idx_wh, idx_ws],
            lnput_list_name=["ap", "wh", "ws"],
        )

        visualize(
            df_infer_tr,
            df_gt_tr,
            input_x_tr,
            residual_idx,
            exp_name,
            station,
            "tr",
            target_dict,
        )
        visualize(
            df_infer_val,
            df_gt_val,
            input_x_val,
            residual_idx,
            exp_name,
            station,
            "val",
            target_dict,
        )
        visualize(
            df_infer_te,
            df_gt_te,
            input_x_te,
            residual_idx,
            exp_name,
            station,
            "te",
            target_dict,
        )

        # 입력자료 residual도 가시화할수있으면 한다.
        # target time이면 suffix와 타이틀에 명시한다.
        # 그러고는 항별로 병렬로 이미지 뽑는다

# typhoon_2022 = [t for t in target_dict["TYPHOON"] if t.year == 2022]
# print(
#     f"{station}: {len(typhoon_2022)}개 - {typhoon_2022[:2] if typhoon_2022 else '없음'}"
# )

# # df_TWH_infer와 비교
# try:
#     meta_path = f"./data/Step3/{exp_name}_Step3Meta_{station}.pkl"
#     meta_data = joblib.load(meta_path)
#     df_TWH_infer = meta_data["df_TWH_infer_te"]  # 테스트 데이터만 확인

#     matches = [t for t in typhoon_2022 if t in df_TWH_infer.index]
#     coverage = len(matches) / len(typhoon_2022) * 100 if len(typhoon_2022) > 0 else 0

#     print(
#         f"         df_TWH_infer_te 매칭: {len(matches)}/{len(typhoon_2022)} ({coverage:.1f}%)"
#     )

# except Exception as e:
#     print(f"         ❌ 확인 불가: {e}")

# print()
