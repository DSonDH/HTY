import os
import sys

sys.path.append("/home/sdh/HTY")
import torch
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf
from utils_train import get_evaluation_results_with_y, load_model
from model.load_model import get_estimator
from data.recorded_dates import get_target_times_dict


def select_and_inverseTransform(cfg, infer, gt, dataset):
    # many-to-one이지만 마지막 차원이 살아있음
    infer = infer[..., -1]

    # inverse transform
    gt_dummy = torch.zeros((len(gt), cfg.pred_len, cfg.fixed_params.enc_in))
    # FIXME dataloader_te.dataset.df.shape[1] 를 써야할수도 있음
    # cfg.fixed_params.enc_in은 output이 input에 모두 포함된다고 가정하고 쓴거거든...

    gt_dummy[..., -1] = infer
    infer_rescaled = dataset.inverse_transform(gt_dummy)[..., -1]

    # selec feature of interest
    y_te_dummy = torch.zeros((len(gt), cfg.pred_len, cfg.fixed_params.enc_in))
    # FIXME dataloader_te.dataset.df.shape[1] 를 써야할수도 있음
    y_te_dummy[..., -1] = gt
    gt_rescaled = dataset.inverse_transform(y_te_dummy)[..., -1]

    return infer_rescaled, gt_rescaled


def visualize(
    df_infer: pd.DataFrame,
    df_gt: pd.DataFrame,
    input_x_tr: np.ndarray,
    exp_name: str,
    site: str,
    trValTe: str,
    target_dict: dict,
) -> None:
    for i, time in enumerate(df_infer.index):
        if time in target_dict["TYPHOON"]:
            suffix = "TYPHOON"
        elif time in target_dict["METEO"]:
            suffix = "METEO"
        elif time in target_dict["TOHT"]:
            suffix = "TOHT"
        else:
            suffix = ""

        residual_x = input_x_tr[i, :, -1]
        infer = df_infer.loc[time]
        gt = df_gt.loc[time]

        residual_x_pad = np.append(residual_x, [np.nan] * 24)
        infer_pad = np.append([np.nan] * 49, infer)
        gt_pad = np.append([np.nan] * 49, gt)
        x = np.arange(len(residual_x_pad))
        x_ticks = np.arange(0, len(x), 8)
        x_tick_labels = np.arange(-48, 25, 1)[x_ticks]

        fig, axs = plt.subplots(nrows=1, figsize=(5, 3))  # , sharex=True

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
        plt.savefig(
            f"results/AllYearPlot/{exp_name}/{site}/{time}_{trValTe}_{suffix}.jpg"
        )
        plt.close()


if __name__ == "__main__":

    # Define the three sites
    sites = [
        "Incheon",
        "Janghang",
        "Tongyeong",
    ]  # "Incheon", "Janghang", "Tongyeong" #FIXME:
    exp_name = "log_predict_end2end_patchTST_aug0.5_PEsincos_weightedLoss2"

    # Analyze test results for each site
    for site in sites:
        if not os.path.exists(f"./data/Step3/{exp_name}_Step3Meta_{site}.pkl"):
            _log_path = f"outputs/{exp_name}/{site}/allSite/range(1_24_1)/residual/patchtst_rgrs/multirun/"

            files = [
                config_file
                for config_file in Path(_log_path).glob(
                    "**/obs_infer_allCV_best_allSite.csv"
                )
            ]
            assert len(files) == 1, f"Multiple or no files found"

            log_path = files[0].parent

            # load configs
            cfg = OmegaConf.load(f"{log_path}/config_params.yaml")

            # TODO 모델관련 튜닝 파라미터 업데이트할게 없으니깐 비워둠.
            hparams = {}
            hparams.update(cfg.default_params)
            hparams.update(cfg.fixed_params)
            hparams.update(
                {"device": torch.device("cuda" if torch.cuda.is_available() else "cpu")}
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

            infer_tr, y_tr, accessories_te, indices_tr = get_evaluation_results_with_y(
                cfg, model, _dataloader_tr, flag="test"
            )
            infer_val, y_val, accessories_te, indices_val = (
                get_evaluation_results_with_y(cfg, model, dataloader_tr, flag="test")
            )

            # get validationset results
            infer_val, y_val, accessories_te, indices_val = (
                get_evaluation_results_with_y(cfg, model, dataloader_val, flag="test")
            )

            # 후처리
            infer_tr, gt_tr = select_and_inverseTransform(
                cfg, infer_tr, y_tr, dataset_tr
            )
            infer_val, gt_val = select_and_inverseTransform(
                cfg, infer_val, y_val, dataset_val
            )

            # 입력자료 원본 복원
            input_x_tr = dataset_tr.x[indices_tr]
            for i in range(input_x_tr.shape[1]):
                input_x_tr[:, i, :] = dataset_tr.scaler.inverse_transform(
                    input_x_tr[:, i, :]
                )

            input_x_val = dataset_val.x[indices_val]
            for i in range(input_x_val.shape[1]):
                input_x_val[:, i, :] = dataset_val.scaler.inverse_transform(
                    input_x_val[:, i, :]
                )

            input_x_te = dataset_te.x[: len(df_obsInfer_testSet)]
            for i in range(input_x_te.shape[1]):
                input_x_te[:, i, :] = dataset_te.scaler.inverse_transform(
                    input_x_te[:, i, :]
                )

            # 인덱스 선택 및 dataframe화
            time_indices_tr = dataset_tr.time_indices_final[indices_tr]
            # df_X_tr = pd.DataFrame(input_x_tr.reshape(-1, input_x_tr.shape[-1]), index=time_indices_tr)
            df_infer_tr = pd.DataFrame(infer_tr, index=time_indices_tr)
            df_gt_tr = pd.DataFrame(
                gt_tr.reshape(-1, gt_tr.shape[-1]), index=time_indices_tr
            )

            time_indices_val = dataset_val.time_indices_final[indices_val]
            # df_X_val = pd.DataFrame(input_x_val.reshape(-1, input_x_val.shape[-1]), index=time_indices_val)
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
                f"./data/Step3/{exp_name}_Step3Meta_{site}.pkl",
            )
        else:
            # load tr, val, te meta as pkl
            meta = joblib.load(f"./data/Step3/{exp_name}_Step3Meta_{site}.pkl")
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

        # 시각화 시작
        if not os.path.exists(f"results/AllYearPlot/{exp_name}/{site}"):
            os.makedirs(f"results/AllYearPlot/{exp_name}/{site}")

        target_dict = get_target_times_dict(None, station_or_None=site)

        visualize(df_infer_tr, df_gt_tr, input_x_tr, exp_name, site, "tr", target_dict)
        visualize(
            df_infer_val, df_gt_val, input_x_val, exp_name, site, "val", target_dict
        )
        visualize(df_infer_te, df_gt_te, input_x_te, exp_name, site, "te", target_dict)

        # 입력자료 residual도 가시화할수있으면 한다.
        # target time이면 suffix와 타이틀에 명시한다.
        # 그러고는 항별로 병렬로 이미지 뽑는다
