import os
import sys
import shap

sys.path.append("/home/sdh/HTY")
import torch
import pandas as pd
import joblib
import numpy as np
import time
import matplotlib.pyplot as plt

from pathlib import Path
from omegaconf import DictConfig, OmegaConf
from utils_train import load_model
from model.load_model import get_estimator
from data.recorded_dates import get_target_times_dict


def model_predict(input_data):
    # Ensure the model is in evaluation mode
    model.eval()

    # Perform a forward pass
    with torch.no_grad():
        predictions = model(input_data).numpy()

    return predictions


def select_and_inverseTransform_onlyResidual(cfg, infer, dataset):

    residual_idx = [
        idx
        for idx, name in enumerate(dataset.scaler.feature_names_in_)
        if name == "residual"
    ][0]

    # many-to-one이지만 마지막 차원이 살아있음

    # inverse transform
    # gt_dummy = torch.zeros((len(gt), cfg.pred_len, cfg.fixed_params.enc_in))
    gt_dummy = np.zeros(
        (1, len(cfg.infer_time_decoded), dataloader_te.dataset.df.shape[1])
    )  # B x T x C
    gt_dummy[..., residual_idx] = infer
    infer_rescaled = dataset.inverse_transform(gt_dummy)[..., residual_idx]

    return infer_rescaled


if __name__ == "__main__":
    """
    # https://shap.readthedocs.io/en/latest/generated/shap.DeepExplainer.html

    # 배경데이터는 실제 모델이 학습한 데이터 샘플을 쓴다는군. 몇개를 넣는게 좋은가?
    # The variance of the expectation estimates scale by roughly 1/sqrt(N)
    # for N background data samples. So 100 samples will give a good estimate,
    # and 1000 samples a very good estimate of the expected values.

    # FIXME: model output이 flatten, dense를 적용한한 결과같음 그러니까 patch block들만 뽑은듯?
    # 모델 끝까지 적용하도록 코드수정하기!!!

    # lagging시간별로 중요도가 있는데 이를 그냥 평균내는게 의미가 있나?
    # 일단 작년에도 그냥 평균냈으니 합쳐버리자.

    # 소요시간이 길다 !!
    # 29.6초 gpu 사용해서 100샘플을 init으로 주고 1개 샘플씩 봤음
    # 238.1초 cpu 사용해서 100샘플을 init으로 주고 1개 샘플씩 봤음 (10배!!!)
    # 13개 지점 shap value 추출에 52분 걸림 : 최적화 우얘하면 좋을까 ...
    # background sample을 100개에서 10개로 줄여야하나 ...

    # PatchTST_MM버전을 돌리기위해 소스코드 여기저기 고침.
    # TODO:FIXME: home/sdh/miniconda3/envs/hty/lib/python3.9/site-packages/shap/explainers/_deep/deep_pytorch.py
    # TODO:FIXME: PyTorchDeep 클래스와 맨 아래 op_handler 여기저기 뜯어고침
    # 그냥 저 파일 통째로 복붙하는게 정신건강에 좋을듯?
    """
    # TODO:FIXME: MM모델에서 결측 대체하면, 그효과를 missing의 영향으로 봐야하나, 채워준 feature들에 분배해야하나?

    is_debug = True

    # Define the three sites
    sites = [
        "Incheon",
        "Janghang",
        "Tongyeong",
    ]
    exp_name = "log_predict_end2end_patchTST_2023updated_48h_no3hInterp_MM"  # FIXME:
    # os.environ["CUDA_VISIBLE_DEVICES"] = '3'
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Analyze test results for each site
    for site in sites:

        _log_path = f"outputs/{exp_name}/{site}/allSite/range(1_48_1)/residual/patchtst_rgrs/multirun/"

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
        hparams.update({"device": device})
        hparams["enc_in"] = cfg.enc_in
        hparams["dec_in"] = cfg.dec_in

        # load_original data
        df_whole = joblib.load(f"data/processed/{site}_pred_end2end_2024.pkl")["data"]

        # load model
        model = get_estimator(cfg, hparams)
        model, lr, epoch = load_model(model, f"{log_path}/best_model_allSite.pt")
        model = model.to(hparams["device"])

        # load dataset and dataloader
        _data = joblib.load(f"{log_path}/data_providers_cv1.h5")
        dataset_te = _data["dataset_te"]
        dataloader_te = _data["dataloader_te"]

        # testset results
        df_obsInfer_testSet = pd.read_csv(files[0], index_col="Unnamed: 0")
        df_obsInfer_testSet.index = pd.to_datetime(df_obsInfer_testSet.index)
        df_infer_te = df_obsInfer_testSet.filter(like="infer")
        df_gt_te = df_obsInfer_testSet.filter(like="obs")

        # Create a DeepExplainer object
        input_x_te = dataset_te.x[: len(df_obsInfer_testSet)]
        input_x_te = torch.from_numpy(input_x_te).to(device).float()

        target_dict = get_target_times_dict(None, station_or_None=cfg.station)

        # MM버전 호환되게 accessory 만들기
        num_background = 100
        list_batch_x_BG = []
        list_accessories = []
        for iter_idx, (
            batch_x,
            batch_y,
            accessories_BG,
            indices_minibatch,
        ) in enumerate(dataloader_te):
            if iter_idx >= num_background:
                break
            list_batch_x_BG.append(batch_x)
            list_accessories.append(accessories_BG["pairs"])

        list_batch_x_BG = torch.cat(list_batch_x_BG, dim=0).to(device).float()
        list_accessories = torch.cat(list_accessories, dim=0).to(device)
        accessories_BG = {"pairs": list_accessories}
        explainer = shap.DeepExplainer(
            model, [list_batch_x_BG, accessories_BG]
        )  # 배경데이터

        # get shap values
        for idx, (
            batch_x,
            batch_y,
            accessories,
            indices_minibatch,
        ) in enumerate(dataloader_te):
            if idx < num_background:
                continue

            tic = time.time()

            idx_t = df_gt_te.index[idx]
            if idx_t in target_dict["TYPHOON"]:
                suffix = "_TYPHOON"
            elif idx_t in target_dict["METEO"]:
                suffix = "_METEO"
            elif idx_t in target_dict["TOHT"]:
                suffix = "_TOHT"
            else:
                suffix = ""  # normal

            # normal인 경우는 매월 1일 0시에만 확인하도록
            if suffix == "" and not (idx_t.day == 1 and idx_t.hour == 0):
                continue

            target_time = dataset_te.time_indices_final[idx]

            if is_debug or not os.path.exists(
                f"results/cumulative_shap/csvs/{site}_{target_time}{suffix}_shap_df.csv"
            ):
                # # 비오는날 장항에서 rain, river가 높게 shap value 나오는지 확인하고싶음
                # col_rain = [i for i, item in enumerate(dataset_te.cols_3d) if "rain" in item]
                # if (input_x_te[idx, :, col_rain] > 10).any():
                #     flag = "rain"
                # else:
                #     continue  # FIXME removeit
                #     flag = ""

                # infer는 미리 전체 계산하면 좋으나, 메모리 부족으로 batch size 나누고
                # 합치고 해야되서 좀 귀찮아서 여기서 일일히 함.
                assert (
                    batch_x.isnan().sum() == 0
                ), "There are NaN values in the input data."
                infer = (
                    model(batch_x.to(device), accessories)
                    .cpu()
                    .detach()
                    .numpy()
                    .squeeze()
                )
                assert (
                    np.isnan(infer).sum() == 0
                ), "There are NaN values in the output data."

                infer = select_and_inverseTransform_onlyResidual(cfg, infer, dataset_te)
                infer = infer.squeeze()

                astro = df_whole.loc[
                    target_time
                    + pd.Timedelta(hours=1) : target_time
                    + pd.Timedelta(hours=cfg.pred_len)
                ]["predTide"]

                # TODO:FIXME: astro음수값을 양수로 바꿔서 실제값이랑 안맞을수도 있음
                # 그러나, astro가 낮은 기간은 관심밖의 영역이라 큰 문제는 아닐지도
                astro = np.abs(astro)

                # FIXME: 시간 오래걸리는 작업
                # TODO:FIXME: index로 바로뽑지말고 test dataloader로 불러와서 해야할듯.
                # dataloader에서 처리해주는 기능도 있고... accessory도 계속 바꿔야하니깐.
                shap_values = explainer.shap_values(
                    # 여기는 dict말고 내용물 끄집어내야함.
                    [batch_x.to(device), accessories["pairs"].squeeze().to(device)],
                    check_additivity=False,
                )  # Num_input_x, lagging, num_feature, pred_hours
                # 1 (B), 49(input_len), 15(C), 48(output_len)

                assert (
                    np.isnan(shap_values).sum() == 0
                ), "There are NaN values in the SHAP values."

                if cfg.fill_missing_modal:
                    shap_values = shap_values[0]

                _feature_unique = ["typhoon"]
                for name in dataset_te.df.columns:
                    if "typhoon" in name:
                        continue
                    elif "residual" in name:
                        _feature_unique.append("residual")
                    else:
                        _feature_unique.append(name.split("-")[-1])
                feature_unique = list(set(_feature_unique))

                shap_df = pd.DataFrame(
                    columns=[f"{i}h" for i in range(1, cfg.pred_len + 1)]
                )
                for feat in feature_unique:
                    cols = [
                        i for i, col in enumerate(dataset_te.cols_3d) if feat in col
                    ]
                    if len(cols) == 0:
                        continue
                    impact_feat_avg = shap_values[..., cols, :].mean(axis=(1, 2))

                    shap_df.loc[feat, :] = np.abs(impact_feat_avg.squeeze())

                # # TODO:FIXME: solarRadiation, wp 효과 가리기 ...
                # for feat in feature_unique:
                #     if feat == "solarRadiation" or feat == "wp":
                #         shap_df.loc["residual", :] += shap_df.loc[feat, :]
                #         shap_df.drop(feat, inplace=True)

                assert (shap_df >= 0).all().all(), "negetive shape value encountered!"

                # drawing에서 residual은 천문조성분으로 빠질 예정이므로, residual 삭제
                shap_df.drop(index="residual", inplace=True)

                # 시간별 모든특징 중요도 백분위화!!
                for col in shap_df.columns:
                    shap_df[col] = shap_df[col] / shap_df[col].sum()

                # 시계열 가시화
                # 성분별 시계열 가시화 준비: inference와 예측천문조, 시간별 shap있으면 됨.
                # %를 실제 cm값으로 변환하는 어거지 작업
                # residual이 천문조 역할을 함.
                df_drawing = shap_df.copy(deep=True)
                row_astro = pd.Series([np.nan] * len(df_drawing.columns))
                for i in range(cfg.pred_len):
                    # waterLevel_pred = infer[i] + astro.iloc[i]
                    # df_drawing.iloc[:, i] *= waterLevel_pred
                    # 이렇게 했다가 부장님이 징징대서 바꿈 (241205)
                    if infer[i] < 0:
                        val = np.abs(infer[i])
                        df_drawing.iloc[:, i] *= val
                        row_astro.iloc[i] = astro.iloc[i] - val
                    else:
                        df_drawing.iloc[:, i] *= infer[i]
                        row_astro.iloc[i] = astro.iloc[i]

                df_drawing = df_drawing.T
                df_drawing["astro"] = row_astro.values
                df_drawing = df_drawing.T

                # df_drawing = df_drawing.abs()
                # df_drawing.rename(index={"residual": "astro"}, inplace=True)
                # shap_df.rename(index={"residual": "astro"}, inplace=True)

                # Save the dataframes to CSV files
                df_drawing.to_csv(
                    f"results/cumulative_shap/csvs/{site}_{target_time}{suffix}_df_drawing.csv"
                )
                shap_df.to_csv(
                    f"results/cumulative_shap/csvs/{site}_{target_time}{suffix}_shap_df.csv"
                )
            else:
                df_drawing = pd.read_csv(
                    f"results/cumulative_shap/csvs/{site}_{target_time}{suffix}_df_drawing.csv",
                    index_col="Unnamed: 0",
                )
                if "wp" in df_drawing.index:
                    df_drawing.loc["astro"] += df_drawing.loc["wp"]
                    df_drawing.drop("wp", inplace=True)

                assert (
                    "wp" not in df_drawing.index
                    and "solarRadiation" not in df_drawing.index
                )

            df_drawing = df_drawing.reindex(
                ["astro"] + [col for col in df_drawing.index if col != "astro"]
            )
            df_drawing.T.plot(
                figsize=(8, 4),
                fontsize=10,
                kind="area",
                stacked=True,
                # colormap="tab20",
                alpha=0.8,
            )
            plt.title(f"Feature importance {site} {target_time}")
            plt.xlabel("Prediction Horizon (hours)")
            plt.ylabel("SHAP Value")
            plt.legend(loc="upper left", bbox_to_anchor=(1, 1))
            plt.tight_layout()
            plt.savefig(f"results/cumulative_shap/{site}_{target_time}{suffix}.jpg")
            plt.close()

            toc = time.time()
            print(f"Time taken: {toc - tic:.2f} s")
