from typing import Union, List
import os
import numpy as np
import pandas as pd
import joblib
import optuna
import torch
import torch.nn as nn
import torch.optim as optim

from omegaconf import OmegaConf
from lightgbm import log_evaluation
from utils import (
    DotDict,
    edit_params_to_optuna_style,
    apply_Scaler_timeSeries,
    apply_inverse_transform_each_feature,
)
from utils_preprocess import preprocess_obs_data, Custom_kfold_CV
from model.load_model import (
    get_estimator,
    load_iterative_ML,
    load_chain_ML,
    load_multioutput_ML,
)
from utils_metrics import (
    calculate_metrics_regression,
    record_one_cv_score,
    merge_all_cv_score,
    is_improved_score,
)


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


def get_train_result(cfg: OmegaConf, study_path_to_date: str):
    X_obs, y_obs, cv, meta = preprocess_obs_data(cfg)
    df_debug = pd.DataFrame()

    if cfg.scaler_save_path is None:
        cfg.scaler_save_path = f"{study_path_to_date}"

    if cfg.refit:
        """FIXME 재학습을 위한 코드. split이 랜덤하므로, 이걸로 성능이 살짝 달라질 수 있음.
        이 외에 성능이 달라질 요인이 있나 ... ?
        """
        cfg_model = OmegaConf.load(f"./conf/model/{cfg.model_name}.yaml")
        cfg = OmegaConf.merge(cfg, cfg_model)

        best_params_str = f"{study_path_to_date}/best_params.yaml"
        best_params = OmegaConf.load(best_params_str)

        cfg.is_singlerun = True
        cfg.default_params = best_params

        # do training - test pipeline
        _, scores_refit, obs_pred_allCV, _ = pipeline_ML_kfoldCV(
            cfg, 0, X_obs, y_obs, meta, cv, df_debug
        )
        print(f"refit result: {scores_refit}")

    else:
        model_load = joblib.load(f"{study_path_to_date}/model_{cfg.site}.h5")

        # check feature importance
        # each feature 로 계산하는거라 ... 어느 시간이 중요한지정도만 알 수 있음.
        # for model_tmp in model_load.estimators_:
        #     print(model_tmp.n_features_in_)
        #     print(model_tmp.feature_importances_)
        #     print()

        # do training -test(via trainset) pipeline

        """
        Traceback (most recent call last):
        File "/home/sdh/HTY/src/Step3_2_draw_rgrs_output_reading_log.py", line 367, in <module>
            visualize_timeSeries_using_log(cfg, roc, df_record)
        File "/home/sdh/HTY/src/Step3_2_draw_rgrs_output_reading_log.py", line 246, in visualize_timeSeries_using_log
            best_csv = get_train_result(cfg, best_metric_yaml)
        File "/home/sdh/HTY/src/Step3_3_get_train_results.py", line 59, in get_train_result
            _, _, obs_pred_allCV, _ = evaluate_kfoldCV_ML(
        File "/home/sdh/HTY/src/Step2_kfold_cross_validation.py", line 411, in evaluate_kfoldCV_ML
            df_debug, scores_cv_list, obs_pred_allCV = record_one_cv_score(
        File "/home/sdh/HTY/src/utils_metrics.py", line 353, in record_one_cv_score
            ] = test_outputs[:, i]
        IndexError: index 24 is out of bounds for axis 1 with size 24
        """
        _, _, obs_pred_allCV, _ = pipeline_ML_kfoldCV(
            cfg,
            0,
            X_obs,
            y_obs,
            meta,
            cv,
            df_debug,
            trained_model=model_load,
        )

    return obs_pred_allCV


def save_model(epoch: int, lr: float, model: object, save_path: str) -> None:
    torch.save({"epoch": epoch, "lr": lr, "model": model.state_dict()}, save_path)
    print("saved model in ", save_path)


def load_model(model, file_name):
    if not os.path.exists(file_name):
        print(f"{file_name} do not exist!!! We cannot load that model\n\n")
        return

    with open(file_name, "rb") as f:
        checkpoint = torch.load(f, map_location=lambda storage, loc: storage)
        print("This model was trained for {} epochs".format(checkpoint["epoch"]))
        model.load_state_dict(checkpoint["model"])
        epoch = checkpoint["epoch"]
        lr = checkpoint["lr"]
        print("loaded the model...", file_name, "now lr:", lr, "now epoch:", epoch)
    return model, lr, epoch


class EarlyStopping:
    def __init__(
        self,
        patience: int = 7,
        delta: float = 0.0,
        checkLoss: bool = True,
        verbose: bool = True,
    ):
        self.patience = patience
        self.delta = delta
        self.checkLoss = checkLoss  # is it loss to watch? acc or loss
        self.verbose = verbose
        self.counter = 0
        self.early_stop = False
        self.best_score = np.inf if checkLoss else 0.0

    def __call__(self, score: float) -> None:
        """inspect early stopping criteria then behave"""

        if self.checkLoss:
            is_improved = (score - self.best_score) < -self.delta
        else:
            is_improved = (score - self.best_score) > self.delta

        if is_improved:  # good epoch
            if self.verbose:
                print(
                    f"Validation improved!! "
                    f"({self.best_score:.6f} --> {score:.6f})."
                )
            self.best_score = score
            self.counter = 0

        else:  # bad epoch
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter} out of {self.patience}")

            if self.counter >= self.patience:
                self.early_stop = True


def select_optimizer(optimizer_name: str, model: callable, lr: float):
    """set deep learing optimizer"""
    if optimizer_name == "AdamW":
        model_optim = optim.AdamW(model.parameters(), lr=lr)
    elif optimizer_name == "SGD":
        model_optim = optim.SGD(model.parameters(), lr=lr)
    else:
        raise ValueError

    return model_optim


def select_loss(loss_fn_name: str, class_weight: list):
    """set deep learning loss functions"""
    class_weight = torch.Tensor(class_weight).cuda()

    if loss_fn_name == "cross_entropy":
        criterion = nn.CrossEntropyLoss(weight=class_weight)

    elif loss_fn_name == "nll_loss":
        criterion = nn.NLLLoss(weight=class_weight)

    elif loss_fn_name == "mae":
        criterion = nn.L1Loss()  # TODO weight=class_weight ... ?

    elif loss_fn_name == "mse":
        criterion = nn.MSELoss()  # TODO weight=class_weight ... ?

    elif loss_fn_name == "custum_loss":
        loss = None
        # TODO write your own loss code
        # TODO weight=class_weight ... ?
        assert loss is not None, "Write your own loss function somewhere"

    else:
        raise ValueError

    return criterion


def feedforward_one_batch(
    model_name: str,
    model: callable,
    modality_to_use: str,
    batch_x_obs: torch.tensor,
    batch_x_img: torch.tensor,
    batch_y: torch.tensor,
    accessories: dict,
) -> List[torch.tensor]:
    """get result of each batch and inverse scale

    model 입력자료로 x만 들어가는지 / x, y 둘 다 들어가는지
    model 입력자료로 obs, img 하나씩 들어가는지 / 둘 다 들어가는지 조합이 다양함

    코드 확인 포인트: scaler 적용 순서가 맞는지, X, y, pred shape이 맞는지
    """

    batch_x_obs = batch_x_obs.cuda()
    batch_x_img = batch_x_img.cuda()

    if modality_to_use == "both":
        # multimodal
        pred = model(batch_x_obs, batch_x_img, accessories)
        return pred

    # data type 에 따른 처리
    if modality_to_use == "obs":
        batch_x = batch_x_obs

    elif modality_to_use == "img":
        batch_x = batch_x_img

    # 모델 별 처리
    # if model_name == 'MLPvanilla':
    #     batch_x = batch_x.reshape((-1, batch_x.shape[1] * batch_x.shape[2]))
    if model_name == "xbnet":
        pred = model(batch_x, batch_y)
    else:
        pred = model(batch_x)

    return pred  # pred.detach().cpu().numpy()


def get_evaluation_results(
    model_name: str,
    model: callable,
    modality_to_use: str,
    data_loader: callable,
    on_debug: bool = False,
    debug_N_trial: int = 5,
) -> torch.tensor:

    # number of total instances
    if on_debug:
        output_num_instances = debug_N_trial * data_loader.batch_size
    else:
        output_num_instances = len(data_loader.dataset)

    output_cat = None

    model.eval()
    with torch.no_grad():
        idx = 0
        for batch_x_obs, batch_x_img, batch_y, accessories in data_loader:
            if on_debug and idx == debug_N_trial:
                break

            pred = feedforward_one_batch(
                model_name,
                model,
                modality_to_use,
                batch_x_obs,
                batch_x_img,
                batch_y,
                accessories,
            )
            # iteration 마다 detach, cpu하는게 병목임.
            # pre-allocation으로 한번에 가져오자
            # (output크기가 크면 메모리 부족해서 다른 방안 마련해야 함)
            if output_cat is None:
                output_cat_size = [
                    output_num_instances,
                    *list(pred.size()[1:]),
                ]
                output_cat = torch.empty(
                    *output_cat_size, dtype=pred.dtype, device=pred.device
                )
            # pred_results.extend(pred.detach().cpu().numpy())
            # cpu로 변환하는게 병목임. 이를 수정하면 1/10로 시간 단축 가능!
            output_cat[idx * pred.shape[0] : (idx + 1) * pred.shape[0], :] = pred
            idx += 1

    assert output_cat is not None, "no output extracted !"
    return output_cat


def custom_learning_rate(
    optimizer: object, epoch: int, lrAdjOpt: int, model_params: DotDict
) -> None:
    if lrAdjOpt == 1:
        lr_adjust = {epoch: model_params.lr * (0.95 ** (epoch // 1))}

    elif lrAdjOpt == 2:  # 수동 lr 조정방법
        lr_adjust = {
            0: 0.0001,
            5: 0.0005,
            10: 0.001,
            20: 0.0001,
            30: 0.00005,
            40: 0.00001,
            70: 0.000001,
        }

    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr  # 참조형이라 실제 optimizer안에 값이 바뀜.
        # print("Updating learning rate to {}".format(lr))
    else:
        for param_group in optimizer.param_groups:
            lr = param_group["lr"]


def _main_for_optuna(trial: optuna.trial._trial.Trial, cfg: OmegaConf) -> float:
    """tuning pipeline specificatoin"""

    if cfg.on_debug:  # trial number는 0아니라 1부터 시작함.
        print("\n\n###### running on debug mode ! ###### \n\n")

    if cfg.is_singlerun:
        trial_number = trial
    else:
        trial_number = trial.number

    if not os.path.exists(f"{cfg.log_path}/{trial_number}"):
        os.makedirs(f"{cfg.log_path}/{trial_number}")

    # load preprocessed(step1) data
    print(f"[trial #{trial_number}] \nstep1 data loading start")

    X_obs, y_obs, cv, meta = preprocess_obs_data(cfg)

    assert (
        X_obs is not None and y_obs is not None and cv is not None
    ), "data preparation has some errors !"

    unique_items = set([item.split("_")[0] for item in y_obs.columns])
    real_num_class = len(unique_items)

    assert cfg.num_class == real_num_class, (
        "num_class in config.yaml does not match with actual num_classes. \n"
        "fix config.yaml or recheck label data !"
    )

    suffix = f"_{cfg.site}"

    # result save 저장 위치 설정
    if cfg.is_singlerun:
        metrics_save_path = f"{cfg.log_path}/metrics{suffix}.yaml"
    else:  # multirun mode
        metrics_save_path = f"{cfg.log_path}/{trial_number}/metrics{suffix}.yaml"
        params_save_dir = f"{cfg.log_path}/{trial_number}/params{suffix}.yaml"
        cfg.params_save_dir = f"{cfg.log_path}/{trial_number}"

    # run 3fold training, evaluation code
    df_debug = pd.DataFrame()
    print("custom cv start")
    if cfg.model_name in cfg.dl_or_ml["ml"]:
        df_debug, scores_dict, obs_infer_allCV, best_model = pipeline_ML_kfoldCV(
            cfg, trial, X_obs, y_obs, meta, cv, df_debug
        )
    elif cfg.model_name in cfg.dl_or_ml["dl"]:
        df_debug, scores_dict, obs_infer_allCV = evaluate_DL_kfoldCV(
            cfg, trial, X_obs, y_obs, meta, cv, df_debug
        )
    else:
        assert False, (
            "model is unrecognized type."
            "'ml' or 'dl' should be specified in main config file"
        )

    print(f"=========== all port/inferH/cv log of {cfg.infer_feature} =========== ")
    print(f"{df_debug}")

    # save results (metrics and updated params)
    if not cfg.is_singlerun:
        OmegaConf.save(trial.params, params_save_dir)
    OmegaConf.save(OmegaConf.create(scores_dict), metrics_save_path)

    # trial 0이거나,
    # trial중 best보다 scores_dict[cfg.best_criteria] 가 더 높으면
    # 기존꺼 삭제하고 내꺼 저장하고
    if cfg.save_obs_infer:
        if trial_number == 0:
            obs_infer_allCV.to_csv(f"{cfg.log_path}/obs_infer_allCV_best{suffix}.csv")

        elif is_improved_score(
            direction=cfg.direction,
            before=trial.study.best_value,
            after=scores_dict[cfg.best_criteria],
        ):
            os.remove(f"{cfg.log_path}/obs_infer_allCV_best{suffix}.csv")
            obs_infer_allCV.to_csv(f"{cfg.log_path}/obs_infer_allCV_best{suffix}.csv")

    if cfg.save_model:
        if trial_number == 0:
            joblib.dump(best_model, f"{cfg.log_path}/model{suffix}.h5")
        elif is_improved_score(
            direction=cfg.direction,
            before=trial.study.best_value,
            after=scores_dict[cfg.best_criteria],
        ):
            joblib.dump(best_model, f"{cfg.log_path}/model{suffix}.h5")

    return scores_dict[cfg.best_criteria]


def get_class_weight(cfg: OmegaConf, y_obs: pd.DataFrame) -> np.ndarray:
    # give less weight in y==0 samples
    class_weight = np.ones_like(y_obs.iloc[:, 0])

    if cfg.give_weight_by is None:
        return class_weight

    if len(y_obs.columns) > 0:
        target_value = y_obs.values.max(axis=1)  # instance별로 계산
    else:
        target_value = y_obs.values

    if cfg.infer_feature == "residual":
        target_value = np.abs(target_value)

    if "obsNMresidual" in cfg.exp_name and cfg.infer_feature in ["ap", "ws", "wh"]:
        threshold = cfg.give_weight_by.thresh_NMresidual_dict[cfg.infer_feature]
    else:
        threshold = cfg.give_weight_by.thresh_dict[cfg.infer_feature]

    if cfg.give_weight_by.weight_style == "function":
        if cfg.infer_feature == "ap":
            dummy = target_value - threshold
            value = np.abs(dummy.clip(-1, 0))
        else:
            value = target_value - threshold

        class_weight = (
            (value).clip(0) + 1 / cfg.give_weight_by.weight
        ) * cfg.give_weight_by.weight
        class_weight = class_weight.clip(1, cfg.give_weight_by.weight).squeeze()

    elif cfg.give_weight_by.weight_style == "constant":
        if cfg.infer_feature == "ap":
            mask = target_value < threshold
        else:
            mask = target_value > threshold
        class_weight[mask] = cfg.give_weight_by.weight
    elif cfg.give_weight_by.weight_style == "noWeight":
        ...
    else:
        raise ValueError("weight option is given wrong !")

    # is_weighted = class_weight > 1

    return class_weight


def evaluate_DL_kfoldCV(
    cfg: OmegaConf,
    trial: optuna.trial._trial.Trial,
    X_obs: Union[pd.DataFrame, None],
    y_obs: Union[pd.Series, None],
    meta: dict,
    cv: Custom_kfold_CV,
    df_debug: pd.DataFrame,
) -> tuple:
    """
    외부에서 불러온 X_obs, y_obs, cv를 이용해 kfold cross validation을 수행하고,
    성능을 평가하여 kfold cv를 수행하는 함수
    ML모델은 2차원 입력자료를 받는 것으로 가정함
    DL모델은 2차원 또는 3차원인데, HTY에서는 3차원을 가정함
    """
    assert X_obs.ndim == 3, "DL input of HTY project is 3d (B x T x C)!"
    assert y_obs.ndim == 2, "DL output of HTY project is 2d (B x T)!"

    # FIXME: 3d deep learning input 만들려면
    # lagging order가 제대로 정리되었는지 확인하는 코드 필요
    # 3d reshape하는 멀티모달 함수 가져다 쓰기

    # multimodal dl 코드 가져다 쓰면 될듯?
    # timeseries forecasting수행 transformer 실험해보면 될듯!

    # residual 과거자료랑, 다른 시계열관측자료를 covariate으로 넣는 시계열예측 모델 벤치마킹하기

    return None, None, None


def pipeline_ML_kfoldCV(
    cfg: OmegaConf,
    trial: optuna.trial._trial.Trial,
    X_obs: pd.DataFrame,
    y_obs: pd.DataFrame,
    meta: dict,
    cv: Custom_kfold_CV,
    df_debug: pd.DataFrame,
    trained_model: object = None,
) -> tuple:
    """
    외부에서 불러온 X_obs, y_obs, cv를 이용해 kfold cross validation을 수행하고,
    성능을 평가하여 kfold cv를 수행하는 함수
    ML모델은 2차원 입력자료를 받는 것으로 가정함
    DL모델은 2차원 또는 3차원인데, HTY에서는 3차원을 가정함
    """
    if X_obs is not None:
        assert X_obs.dtypes.value_counts().size > 0, "No any feature is remained !"
        try:
            assert ~np.isnan(X_obs).any(), "nan wasn't removed in X_obs!"
            assert ~np.isnan(y_obs).any(), "nan wasn't removed in y_obs!"
        except:
            assert pd.isnull(X_obs).any().sum() == 0, "nan wasn't removed in X_obs!"
            assert pd.isnull(y_obs).any().sum() == 0, "nan wasn't removed in y_obs!"

    # filter X_obs
    column_select = []
    for col in X_obs.columns:
        for item in cfg.input_features:
            if item in col:
                column_select.append(col)
                break
    X_obs = X_obs[column_select]

    if trained_model is None:
        if cfg.is_singlerun:
            edited_params = cfg.default_params
        else:
            # new suggested hparams는 cv밖에서 만들어서 cv별 동일하게 적용
            edited_params = edit_params_to_optuna_style(trial, cfg.tuning_params.copy())

        edited_params.update(cfg.fixed_params)
        edited_params["num_outputs"] = cfg.num_outputs
        edited_params["is_regressor"] = cfg.is_regressor

    class_weight = get_class_weight(cfg, y_obs)

    fit_params = {}
    obs_infer_allCV = pd.DataFrame()
    scores_cv_list = []
    # iterate over split
    cv_idx = 0
    for train_idx, valid_idx, test_idx in cv.split(X_obs, y_obs):
        cv_idx += 1

        if cfg.is_regressor or ("xgb" in cfg.model_name):
            X_tr = X_obs.iloc[train_idx].values
            y_tr = y_obs.iloc[train_idx].values
            X_val = X_obs.iloc[valid_idx].values
            y_val = y_obs.iloc[valid_idx].values
            X_te = X_obs.iloc[test_idx].values
            y_te = y_obs.iloc[test_idx].values
        else:
            X_tr = X_obs.iloc[
                train_idx
            ]  # FIXME load_obs_data에서 cfg.input_features에 맞게 필터링 안한걸 받아야 함
            y_tr = y_obs.iloc[train_idx]
            X_val = X_obs.iloc[valid_idx]
            y_val = y_obs.iloc[valid_idx]
            X_te = X_obs.iloc[test_idx]
            y_te = y_obs.iloc[test_idx]

        # extra original test label with timestamp, label name informations
        y_te_dummy = y_obs.iloc[test_idx]
        y_tr_dummy = y_obs.iloc[train_idx]

        # distribution conversion
        # transform도 cv evaluation loop 안에서 진행해야 독립적으로 생성됨.
        assert X_tr.ndim == 2, "only 2d obs data is considered for ml"

        transformer_stack = []  # scaler, distribution transformer
        if cfg.scaler_type is not None:
            scaler_path = f"{cfg.scaler_save_path}/scaler_X_cv{cv_idx}.h5"
            is_scaler_exist = os.path.exists(scaler_path)

            if is_scaler_exist:
                fn_scale = joblib.load(scaler_path)

            columns_X = list(X_obs.columns)
            columns_y = list(y_obs.columns)
            (fn_scale, X_tr, y_tr) = apply_Scaler_timeSeries(
                cfg,
                X_tr,
                columns_X,
                y_tr,
                columns_y,
                given_scaler=fn_scale if is_scaler_exist else None,
            )
            (fn_scale, X_val, y_val) = apply_Scaler_timeSeries(
                cfg, X_val, columns_X, y_val, columns_y, given_scaler=fn_scale
            )
            (fn_scale, X_te, y_te) = apply_Scaler_timeSeries(
                cfg, X_te, columns_X, y_te, columns_y, given_scaler=fn_scale
            )
            transformer_stack.append(fn_scale)
            if not is_scaler_exist:
                joblib.dump(fn_scale, scaler_path)

        # 전 step과의 차이를 입력/출력값으로 설정
        if cfg.do_diff_input:
            assert "reproduce" not in cfg.exp_name, "Non sensical experiment setting!"
            idx = [
                i
                for i, item in enumerate(X_obs.filter(like="lag00").columns)
                if cfg.infer_feature in item
            ][0]

            base_tr = np.expand_dims(X_tr[:, idx], axis=1)
            base_val = np.expand_dims(X_val[:, idx], axis=1)
            base_te = np.expand_dims(X_te[:, idx], axis=1)

            # y_tr_pad = np.pad(y_tr, ((0, 0), (1, 0)), constant_values=0)  # 위, 아래, 좌, 우
            y_tr_pad = np.concatenate([base_tr, y_tr], axis=1)
            y_tr = np.diff(y_tr_pad, axis=1)

            y_val_pad = np.concatenate([base_val, y_val], axis=1)
            y_val = np.diff(y_val_pad, axis=1)

            """ TODO 나중에 프로젝트 구현할 때 필요한 정보
            time series forecasting : 
                X_tr, y_tr, X_val, y_val, X_te, y_te 모두 diff 계산.
            multi-output regression :
                lagging 변수만 diff 계산
            """
        else:
            y_tr = y_tr.squeeze()
            y_val = y_val.squeeze()

        # typhoon 정보 나중에 합침. 시계열 처리 편할려고 빼놨으니
        # 이 정보는 scaler적용이 안되야 하므로 scaler 작업 이후에 여기서 추가함.
        typhoon_cols = [item for item in meta.keys() if "typhoon" in item]
        for typhoon_col in typhoon_cols:
            X_tr = np.append(
                X_tr,
                np.expand_dims(meta[typhoon_col].iloc[train_idx].values, axis=1),
                axis=1,
            )
            X_val = np.append(
                X_val,
                np.expand_dims(meta[typhoon_col].iloc[valid_idx].values, axis=1),
                axis=1,
            )
            X_te = np.append(
                X_te,
                np.expand_dims(meta[typhoon_col].iloc[test_idx].values, axis=1),
                axis=1,
            )

            typhoon_info = pd.Series(
                index=X_obs.index,
                data=meta[typhoon_col].copy().values,
                name=typhoon_col,
            )  # returning-a-view-versus-a-copy warining없애려고 이짓 함...
            X_obs = pd.concat([X_obs, typhoon_info], axis=1)

        # fit 과정에 사용할 값들 적용
        fit_params["sample_weight"] = class_weight[train_idx]
        fit_params["eval_set"] = [(X_val, y_val)]
        if not cfg.watch_validation_log_ml:
            if cfg.model_name == "lgb":
                fit_params["callbacks"] = [log_evaluation(-1)]
            elif cfg.model_name == "xgb":
                fit_params[f"verbose"] = False

        # loop안에서 모델 빌드해야 model cv독립적으로 생성됨
        if cfg.analyze_trainSet or cfg.is_step4:
            # use trained model!
            model = trained_model
        else:
            # load model and try training from scratch!
            if cfg.head_mechanism == "iterative":
                model = load_iterative_ML(cfg.model_name, edited_params)

            elif cfg.head_mechanism == "chain":
                model = load_chain_ML(cfg.model_name, edited_params)

            elif (
                cfg.num_outputs > 1 or isinstance(cfg.infer_hour, str)
            ) and cfg.head_mechanism == "once":
                model = load_multioutput_ML(cfg.model_name, edited_params)

            else:
                model = get_estimator(cfg.model_name, edited_params)
                # model = load_pipe(cfg.model_name, edited_params)

            # multi-output은 단순히 output별로 모델 만들어 한번에 가지고 있다가 병렬처리하는 개념임
            try:
                # """ TODO 민기씨 자료전달 코드
                # X_trVal = np.concatenate([X_tr, X_val], axis=0)
                # y_trVal = y_obs.iloc[np.concatenate([train_idx, valid_idx])]

                # for tc in typhoon_cols:
                #     cols = X_obs.columns[:-1].append(pd.Index([tc]))

                # df_XtrVal = pd.DataFrame(index=y_trVal.index, columns=cols)
                # df_XtrVal[:] = X_trVal
                # mode = "predict" if "predict" in cfg.exp_name else "reproduce"
                # joblib.dump(
                #     {
                #         "x": df_XtrVal,
                #         "y": y_trVal,
                #     },
                #     f"data/processed/step2_meta/{mode}_{cfg.station}_{cfg.site}_XYTrainVal.pkl",
                # )

                # df_Xte = pd.DataFrame(index=y_te_dummy.index, columns=cols)
                # df_Xte[:] = X_te

                # joblib.dump(
                #     {
                #         "x": df_Xte,
                #         "y": y_te_dummy,
                #     },
                #     f"data/processed/step2_meta/{mode}_{cfg.station}_{cfg.site}_XYTest.pkl",
                # )
                # return df_debug, {cfg.best_criteria: 0}, obs_infer_allCV, model
                # """
                model.fit(X_tr, y_tr, **fit_params)
            except:
                # error message
                # File "/home/sdh/miniconda3/envs/hty/lib/python3.9/site-packages/lightgbm/basic.py", line 237, in _safe_call
                # raise LightGBMError(_LIB.LGBM_GetLastError().decode('utf-8'))
                # lightgbm.basic.LightGBMError: Check failed: (best_split_info.left_count) > (0) at /__w/1/s/lightgbm-python/src/treelearner/serial_tree_learner.cpp, line 845 .
                print("ML learning got error! skip this case")
                return df_debug, {cfg.best_criteria: np.inf}, obs_infer_allCV, model

        if cfg.check_feature_importance:
            record_feature_importance(cfg, X_obs, model, typhoon_cols)

        if cfg.analyze_trainSet:
            # training이라도 제대로 됬는지 확인하기위해
            infer_test = model.predict(np.concatenate([X_tr, X_val], axis=0))
            y_te = np.concatenate([y_tr, y_val], axis=0)
            y_te_dummy = y_obs.iloc[np.concatenate([train_idx, valid_idx])]
            # !! 이거 train, valid 합치면서 instance의 시간순서는 꼬이게 됨.
            # 그래서 나중에 시간 순서 조심해야함
            if cfg.do_diff_input:
                base_te = np.concatenate([base_tr, base_val], axis=0)
        else:
            infer_test = model.predict(X_te)

        # test result sanity check
        if cfg.is_timeseries_forecast:
            assert (
                infer_test.ndim == 3 if cfg.num_outputs > 1 else 2
            ), "Invalid test result shape!"
        else:
            assert (
                infer_test.ndim == 2 if cfg.num_outputs > 1 else 1
            ), "Invalid test result shape!"

        if cfg.do_diff_input:
            infer_test_dummy = infer_test
            infer_test_cumsum = np.cumsum(infer_test_dummy, axis=1)
            infer_test = infer_test_cumsum + base_te

        # inverse transform scaler 먼저, dist_transform 나중에 하도록 구현하기
        for _ in range(len(transformer_stack)):
            # y 가 single feature이고, X안에 있는 특징이라는 가정.
            # FIXME y_obs라는 dataFrame을 가지고 있어서 망정이지,
            # 원래는 y_te를 inverse_scaling해서 써야함.
            # 그리고, 현재 y_te는 스케일링된 상태임. 다시 돌려놔야함
            infer_test = apply_inverse_transform_each_feature(
                transformer_stack.pop(-1), infer_test, y_obs.columns
            )
        obs = y_te_dummy.values

        if "predict" in cfg.exp_name and (
            "obsNMresidual" in cfg.exp_name and cfg.infer_feature in ["ap", "ws", "wh"]
        ):
            if cfg.analyze_trainSet:
                nm_data_future = meta["nm_data_future"].iloc[
                    np.concatenate([train_idx, valid_idx])
                ]
            else:
                nm_data_future = meta["nm_data_future"].iloc[test_idx]

            assert (
                meta["nm_data_future"].iloc[train_idx].isna().any(axis=1).sum() == 0
            ), "nan ......"
            infer_test = infer_test + nm_data_future.values
            obs = obs + nm_data_future.values

        # calculate metrics !!
        scores = calculate_metrics_regression(obs=obs, infer=infer_test)
        df_debug, scores_cv_list, obs_infer_allCV = record_one_cv_score(
            cfg,
            f"{cfg.station}_{cfg.infer_hour}H_cv{cv_idx}",
            scores,
            df_debug,
            scores_cv_list,
            y_te_dummy,
            infer_test,
            obs_infer_allCV,
        )

        if scores["mae"] >= 5.0:
            print("performance not good !! do ML early stop !!")
            break

    # k fold evaluation done. merge cross validation results.
    scores_dict = merge_all_cv_score(list(scores.keys()), scores_cv_list, cfg)

    # 조금 지저분하긴한데, 이렇게 쓰는게 함수 재활용 측면에서 좋음
    if cfg.is_step4:
        return df_debug, scores_dict, obs_infer_allCV, model, X_obs
    else:
        return df_debug, scores_dict, obs_infer_allCV, model
