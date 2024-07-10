import sys
import shap

sys.path.append("/home/sdh/HTY")
import torch
import pandas as pd
import joblib

from pathlib import Path
from torch.utils.data import DataLoader
from omegaconf import DictConfig, OmegaConf
from utils_train import get_evaluation_results_with_y, load_model
from model.load_model import get_estimator
from Step3_infer import select_and_inverseTransform


def model_predict(input_data):
    # Ensure the model is in evaluation mode
    model.eval()

    # Perform a forward pass
    with torch.no_grad():
        predictions = model(input_data).numpy()

    return predictions


# Define the three sites
sites = ["Tongyeong"]  # "Incheon", "Janghang", "Tongyeong" #FIXME:
exp_name = "log_predict_end2end_patchTST_aug0.5_PEsincos_weightedLoss2"

# Analyze test results for each site
for site in sites:

    _log_path = f"outputs/{exp_name}/{site}/allSite/range(1_24_1)/residual/patchtst_rgrs/multirun/"

    files = [
        config_file
        for config_file in Path(_log_path).glob("**/obs_infer_allCV_best_allSite.csv")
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

    # Load your trained model weights
    # model.load_state_dict(torch.load('model_weights.pth'))
    # model.eval()

    # Get one batch from the dataloader
    sb_x, sb_y, accecory, idx = next(iter(dataloader_te))
    sb_x = sb_x.to(hparams["device"])

    FIXME: explainer 초기화할때 넣는 입력값이랑
    SHAP값 뽑을 때 넣는 입력값이랑 뭐가 다른지 알아야함

    딥러닝의 경우에 3차원, 4차원 ... 이렇게 입력값 들어가고 나오는데
    이를 어떻게 쓴다는건지?
    !!! 시간축에 따라서 일일히 잘라야하나 ... ???
    explainer = shap.KernelExplainer(model, sb_x)

    # test dataset:
    X_new = input_tensor2

    # Get SHAP values
    shap_values = explainer.shap_values(X_new)

    # Plot the SHAP values
    shap.summary_plot(shap_values, X_new)

    """
    infer_tr, y_tr, accessories_te, indices_tr = get_evaluation_results_with_y(
        cfg, model, _dataloader_tr, flag="test"
    )

    # get validationset results
    infer_val, y_val, accessories_te, indices_val = get_evaluation_results_with_y(
        cfg, model, dataloader_val, flag="test"
    )

    # 후처리
    infer_tr, gt_tr = select_and_inverseTransform(cfg, infer_tr, y_tr, dataset_tr)
    infer_val, gt_val = select_and_inverseTransform(cfg, infer_val, y_val, dataset_val)

    # 입력자료 원본 복원
    input_x_tr = dataset_tr.x[indices_tr]
    for i in range(input_x_tr.shape[1]):
        input_x_tr[:, i, :] = dataset_tr.scaler.inverse_transform(input_x_tr[:, i, :])

    input_x_val = dataset_val.x[indices_val]
    for i in range(input_x_val.shape[1]):
        input_x_val[:, i, :] = dataset_val.scaler.inverse_transform(
            input_x_val[:, i, :]
        )

    input_x_te = dataset_te.x[: len(df_obsInfer_testSet)]

    # 인덱스 선택 및 dataframe화
    time_indices_tr = dataset_tr.time_indices_final[indices_tr]
    # df_X_tr = pd.DataFrame(input_x_tr.reshape(-1, input_x_tr.shape[-1]), index=time_indices_tr)
    df_infer_tr = pd.DataFrame(infer_tr, index=time_indices_tr)
    df_gt_tr = pd.DataFrame(gt_tr.reshape(-1, gt_tr.shape[-1]), index=time_indices_tr)

    time_indices_val = dataset_val.time_indices_final[indices_val]
    # df_X_val = pd.DataFrame(input_x_val.reshape(-1, input_x_val.shape[-1]), index=time_indices_val)
    df_infer_val = pd.DataFrame(infer_val, index=time_indices_val)
    df_gt_val = pd.DataFrame(
        gt_val.reshape(-1, gt_val.shape[-1]), index=time_indices_val
    )
    """
