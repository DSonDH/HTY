import os
import sys

sys.path.append("/home/sdh/HTY")
import torch
import pandas as pd
import joblib
import numpy as np
import matplotlib.pyplot as plt
import sklearn

from copy import deepcopy
from pathlib import Path
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf
from utils_train import get_evaluation_results_with_y, load_model
from model.load_model import get_estimator
from data.recorded_dates import get_target_times_dict
from utils_metrics import calculate_metrics_regression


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
    )  # B x T x C
    gt_dummy[..., residual_idx] = infer
    infer_rescaled = dataset.inverse_transform(gt_dummy)[..., residual_idx]

    # selec feature of interest
    y_te_dummy = torch.zeros(
        (len(gt), len(cfg.infer_hour_decoded), dataloader_te.dataset.df.shape[1])
    )  # B x T x C
    y_te_dummy[..., residual_idx] = gt
    gt_rescaled = dataset.inverse_transform(y_te_dummy)[..., residual_idx]

    return infer_rescaled, gt_rescaled


if __name__ == "__main__":
    exp_name = "predict_end2end_patchTST_2023updated_48h_no3hInterp_MM"  # FIXME:
    stations = [
        "Incheon",
        "Janghang",
        "Tongyeong",
    ]

    df_summary = pd.DataFrame(index=stations)
    for station in stations:
        print(f"\n\nStation: {station}")
        _log_path = f"outputs/log_{exp_name}/{station}/allSite/range(1_48_1)/residual/patchtst_rgrs/multirun/"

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
        hparams["enc_in"] = cfg.enc_in
        hparams["dec_in"] = cfg.dec_in

        # load model
        model = get_estimator(cfg, hparams)
        model, lr, epoch = load_model(model, f"{log_path}/best_model_allSite.pt")
        model = model.to(hparams["device"])

        # load dataset and dataloader
        _data = joblib.load(f"{log_path}/data_providers_cv1.h5")
        dataset_te = _data["dataset_te"]
        dataloader_te = _data["dataloader_te"]

        for missing_ratio in [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]:
            print(f"Missing ratio: {missing_ratio}")
            dataset_te_missing = deepcopy(dataset_te)
            mask = np.random.choice(
                [0, 1],
                size=(dataset_te_missing.x.shape),
                p=[missing_ratio, 1 - missing_ratio],
            )
            dataset_te_missing.x = dataset_te_missing.x * mask
            # dataset_te_missing.x = dataset_te_missing.x.astype(np.float32)
            dataset_te_missing.x = torch.tensor(dataset_te_missing.x.astype(np.float32))

            _dataloader_te = DataLoader(
                dataset_te_missing,
                sampler=None,
                batch_size=cfg.batch_size,
                shuffle=False,
                drop_last=True,
                persistent_workers=True,
                pin_memory=True,
                num_workers=cfg.num_workers,
            )

            infer_te, y_te, accessories_te, indices_te = get_evaluation_results_with_y(
                cfg, model, _dataloader_te, flag="test"
            )

            # y hat 후처리
            infer_te, gt_te = select_and_inverseTransform_onlyResidual(
                cfg, infer_te, y_te, dataset_te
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

            input_x_te = revert_inputX(dataset_te, indices_te)

            # 인덱스 선택 및 dataframe화
            time_indices_te = dataset_te.time_indices_final[indices_te]
            df_infer_te = pd.DataFrame(infer_te, index=time_indices_te)
            df_gt_te = pd.DataFrame(
                gt_te.reshape(-1, gt_te.shape[-1]), index=time_indices_te
            )

            metrics = calculate_metrics_regression(
                gt=df_gt_te.values,
                infer=df_infer_te.values,
                calc_for_each24h=True,  # FIXME hardcoding
            )
            df_summary.loc[station, f"missingRatio{missing_ratio}"] = metrics[
                "rmse_24h"
            ]
            print(
                f"{station} missingRatio {missing_ratio * 100}%: RMSE {metrics['rmse_24h']:.2f}"
            )
    print(df_summary)
    df_summary.to_csv(f"results/DL_MM_missingRatio_test.csv")

