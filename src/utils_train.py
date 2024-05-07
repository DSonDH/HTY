from typing import Union, List
import os
import numpy as np
import pandas as pd
import joblib
import optuna
import torch
import torch.nn as nn
import torch.optim as optim
import shutil

from omegaconf import OmegaConf
from lightgbm import log_evaluation
from utils import (
    DotDict,
    logging_callback,
    edit_params_to_optuna_style,
    apply_Scaler_timeSeries,
    apply_inverse_transform_each_feature,
)
from utils_preprocess import prepare_XyCVmeta, Custom_kfold_CV
from model.load_model import (
    get_estimator,
    load_iterative_ML,
    load_chain_ML,
    load_multioutput_ML,
)
from utils_metrics import (
    calculate_metrics_regression,
    record_obs_infer_allCV,
    merge_scores_allCV,
    is_improved_score,
)


def manage_folders(
    cfg: OmegaConf,
    log_prefix: str,
    study_name: str,
) -> str:
    # log folder 관리
    if cfg.is_singlerun:
        os.makedirs(cfg.log_path)
        return "it's singlerun"

    # multirun: 시간 빼고 폴더 존재 확인함.
    if not os.path.exists(
        f"{log_prefix}/{cfg.infer_feature}/{cfg.model_name}_{cfg.roc}/{cfg.run_mode}"
    ):
        os.makedirs(cfg.log_path)
        return "directory_generated"

    # if folder exist already
    if not cfg.on_debug:
        print(
            f"\n{log_prefix}/{cfg.infer_feature}/"
            + f"/{cfg.model_name}_{cfg.roc} multirun already done !"
        )
        return "skip_loop"

    # 디버깅중이면 코드 자주 반복해서 돌릴거니깐...
    os.makedirs(cfg.log_path)
    if os.path.exists(study_name):
        # 디버깅 모드에서 폴더만 지우고 db안지우면 다음 디버깅에 0아니라 1부터 trial 폴더 생김
        os.remove(study_name)
    return "directory_generated"


def run_and_save_result(
    cfg: OmegaConf,
    study_name: str,
) -> None:
    study = optuna.create_study(
        study_name=(
            f"{cfg.station}_{cfg.site}_{cfg.infer_hour}_{cfg.infer_feature}_"
            + f"{cfg.model_name}_{cfg.roc}_{cfg.run_mode}"
        ),
        direction=cfg.direction,
        storage=f"sqlite:///{study_name}",
        load_if_exists=True,
    )

    # save current running config.
    OmegaConf.save(cfg, f"{cfg.log_path}/config_params.yaml")

    if cfg.is_singlerun:
        main_for_optuna(0, cfg)
        return

    # suppress message printed after each trial finished.
    optuna.logging.set_verbosity(optuna.logging.WARN)

    study.optimize(
        lambda trial: main_for_optuna(trial, cfg),
        n_trials=cfg.n_trials,
        n_jobs=1,
        gc_after_trial=True,
        timeout=cfg.timeout,
        callbacks=[logging_callback],
    )
    # optuna 는 objective function을 넘겨줘야하는데,
    # 사용자가 추가로 arg넘겨주려면 (나는 cfg 넘겨주고픔)
    # 공식문서에 따르면, 이상한 짓을 해야함.
    # 클래스로 만들던, lambda를 쓰던 해야함. 난 람다함수 씀.

    # save best params and best metrics

    # 실제 실험 당시 configure 저장
    OmegaConf.save(cfg, f"{cfg.log_path}/used_params.yaml")
    OmegaConf.save(
        study.best_params,
        f"{cfg.log_path}/best_params_{cfg.site}.yaml",
    )
    shutil.copy(
        f"{cfg.log_path}/{study.best_trial.number}/metrics_{cfg.site}.yaml",
        f"{cfg.log_path}/best_metrics_{cfg.site}.yaml",
    )
    if cfg.model_name in cfg.model_ai_type["DL"] and os.path.exists(
        f"{cfg.log_path}/{study.best_trial.number}/best_model_{cfg.site}.pt"
    ):
        shutil.copy(
            f"{cfg.log_path}/{study.best_trial.number}/best_model_{cfg.site}.pt",
            f"{cfg.log_path}/best_model_{cfg.site}.pt",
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
    X_obs, y_obs, cv, meta = prepare_XyCVmeta(cfg)
    df_debug = pd.DataFrame()

    if cfg.log_path is None:
        cfg.log_path = f"{study_path_to_date}"

    if cfg.refit:
        cfg_model = OmegaConf.load(f"./conf/model/{cfg.model_name}.yaml")
        cfg = OmegaConf.merge(cfg, cfg_model)

        best_params_str = f"{study_path_to_date}/best_params.yaml"
        best_params = OmegaConf.load(best_params_str)

        cfg.is_singlerun = True
        cfg.default_params = best_params

        # do training - test pipeline
        _, scores_refit, obs_infer_allCV, _ = pipeline_ML_kfoldCV(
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
            _, _, obs_infer_allCV, _ = evaluate_kfoldCV_ML(
        File "/home/sdh/HTY/src/Step2_kfold_cross_validation.py", line 411, in evaluate_kfoldCV_ML
            df_debug, scores_cv_list, obs_infer_allCV = record_one_cv_score(
        File "/home/sdh/HTY/src/utils_metrics.py", line 353, in record_one_cv_score
            ] = test_outputs[:, i]
        IndexError: index 24 is out of bounds for axis 1 with size 24
        """
        _, _, obs_infer_allCV, _ = pipeline_ML_kfoldCV(
            cfg,
            0,
            X_obs,
            y_obs,
            meta,
            cv,
            df_debug,
            trained_model=model_load,
        )

    return obs_infer_allCV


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
    model: callable,
    batch_x: torch.tensor,
) -> List[torch.tensor]:
    """get result of each batch

    model 입력자료로 x만 들어가는지 / x, y 둘 다 들어가는지
    model 입력자료로 obs, img 하나씩 들어가는지 / 둘 다 들어가는지 조합이 다양함

    코드 확인 포인트: scaler 적용 순서가 맞는지, X, y, pred shape이 맞는지
    """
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


def main_for_optuna(trial: optuna.trial._trial.Trial, cfg: OmegaConf) -> float:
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

    X_obs, y_obs, cv, meta = prepare_XyCVmeta(cfg)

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

    # run kfold training, evaluation code
    print("custom cv start")
    if cfg.is_deeplearning:
        df_debug, scores_dict, obs_infer_allCV = pipeline_DL_kfoldCV(
            cfg, trial, X_obs, y_obs, meta, cv, pd.DataFrame()
        )
    else:
        df_debug, scores_dict, obs_infer_allCV, best_model = pipeline_ML_kfoldCV(
            cfg, trial, X_obs, y_obs, meta, cv, pd.DataFrame()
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


def pipeline_DL_kfoldCV(
    cfg: OmegaConf,
    trial: optuna.trial._trial.Trial,
    X_obs_2d: Union[pd.DataFrame, None],
    y_obs: Union[pd.Series, None],
    X_img: Union[pd.DataFrame, None],
    y_img: Union[pd.DataFrame, None],
    meta: dict,
    cv: Custom_kfold_CV,
    df_debug: pd.DataFrame,
) -> tuple:
    """
    # TODO: FIXME:
    assert X_obs.ndim == 3, "DL input of HTY project is 3d (B x T x C)!"
    assert y_obs.ndim == 2, "DL output of HTY project is 2d (B x T)!"

    # FIXME: 3d deep learning input 만들려면
    # lagging order가 제대로 정리되었는지 확인하는 코드 필요
    # 3d reshape하는 멀티모달 함수 가져다 쓰기

    # multimodal dl 코드 가져다 쓰면 될듯?
    # timeseries forecasting수행 transformer 실험해보면 될듯!

    # residual 과거자료랑, 다른 시계열관측자료를 covariate으로 넣는 시계열예측 모델 벤치마킹하기
    """
    import time

    if X_obs_2d is not None:
        assert X_obs_2d.dtypes.value_counts().size > 0, "No any feature is remained !"

    # 3D시계열로 만들기 혹은 obs, img 합쳐서 가져오거나 개별로 가져오는 작업
    print("dl additional data processing start")

    # 240402 2차원으로만 돌려고 해도 이 함수를 돌아야 하는거면 좀 어색한듯
    # 2차원으로 DNN계열로 돌리는것! 그러나 지금까지는 이렇게 돌려본 적 없음
    # 즉, 재사용성에 관한 수요가 없으므로 일단은 지금 이대로 두기로 함.

    X_ndarray_or_dict, y_df, meta = process_obs_into3D_and_merge_with_img(
        cfg, X_obs_2d, y_obs, X_img, y_img, meta
    )

    # get otions for dataloader
    # FIXME cfg에서 따로 떼낸 이득이 있는건가 ... 괜히 귀찮아짐
    options_dataloader = DotDict({})
    options_dataloader = cfg
    options_dataloader.batch_size = cfg.batch_size
    options_dataloader.is_regressor = cfg.is_regressor
    options_dataloader.input_modality = cfg.input_modality
    options_dataloader.preprocess_modality = cfg.preprocess_modality
    if options_dataloader in ["img", "both"]:
        for item in cfg.options_dataloader_img:
            if "mean" in item or "std" in item:
                options_dataloader.update(
                    {f"{item}": tuple(cfg.options_dataloader_img[f"{item}"])}
                )
            else:
                options_dataloader.update(
                    {f"{item}": cfg.options_dataloader_img[f"{item}"]}
                )

    if cfg.is_singlerun:
        edited_params = cfg.default_params
    else:
        # new suggested hparams는 cv밖에서 만들어서 cv별 동일하게 적용
        edited_params = edit_params_to_optuna_style(trial, cfg.tuning_params.copy())
    edited_params.update(cfg.fixed_params)

    # 데이터 추리고 나서 class weight 계산. 원본 자료의 클래스 비율 고려한게 아님.
    class_weight_regulator = edited_params.pop("class_weight_regulator")
    class_weights, class_weights_each_sample = get_class_weights(
        cfg, X_ndarray_or_dict, y_df, class_weight_regulator
    )
    print(
        f"weight_regulator: {class_weight_regulator}, current class weight: {class_weights}"
    )

    if isinstance(X_ndarray_or_dict, dict):
        input_num_feat = X_ndarray_or_dict["X_obs"].shape[-1]
    else:
        input_num_feat = X_ndarray_or_dict.shape[-1]

    # 모델 별 tuning parameter 정해주는 함수. 직접 코드 수정해줘야 함.
    hparams = get_model_hparams(edited_params, cfg, input_num_feat)

    """⭐ kfold cv evaluation start"""
    # iterate through cv k-split: test기간이 1년으로 잡히면 for loop 한번만 돈다.
    cv_idx = 0
    scores_cv_list = []
    obs_pred_allCV = pd.DataFrame()
    for train_idx, valid_idx, test_idx in cv.split_using_Xy(
        X_ndarray_or_dict["X_img"], y_df
    ):
        cv_idx += 1
        (
            train_loader,
            valid_loader,
            test_loader,
            transformer_stack,
        ) = get_dataLoader_and_obs_scaler(
            options=options_dataloader,
            X=X_ndarray_or_dict,
            y=y_df,
            num_workers=cfg.num_workers,
            train_idx_or_None=train_idx,
            valid_idx_or_None=valid_idx,
            test_idx=test_idx,
            class_weights_each_tr_sample_or_None=class_weights_each_sample,
            transformer_before_or_None=None,
        )

        if transformer_stack is not None:
            joblib.dump(
                transformer_stack,
                f"{cfg.scaler_save_path}/transformer_obs_cv{cv_idx}.h5",
            )

        model = get_estimator(cfg, hparams)
        model = model.cuda()

        earlyStopChecker_by_loss = EarlyStopping(
            patience=cfg.early_stop_rounds, verbose=cfg.earlyStopVerbose
        )

        # if cfg.resume:
        #     fname = f'{modelSaveDir}/{cfg.data}{cfg.pred_len}.pt'
        #     self.model, lr, epoch_start = load_model(self.model, fname)
        #     cfg.lr = lr

        model_optim = select_DL_optimizer(cfg.optimizer, model, hparams.lr)
        loss_fn = select_DL_loss(cfg.loss_fn, class_weights)

        # automatic mixed precision training
        if cfg.use_amp:
            amp_scaler = torch.cuda.amp.GradScaler()

        if isinstance(y_df, pd.DataFrame):
            y_train = y_df.iloc[train_idx]
            y_val = y_df.iloc[valid_idx]
            y_te = y_df.iloc[test_idx]
        else:
            y_train = y_df[train_idx]
            y_val = y_df[valid_idx]
            y_te = y_df[test_idx]

        # for item in [y_train, y_val, y_te]:
        #     print((item.filter(like="00") == 0).sum())
        #     print((item.filter(like="00") == 1).sum())
        #     print((item.filter(like="00") == 2).sum())

        if cfg.on_debug:
            y_train = y_train.iloc[: cfg.debug_N_iter * cfg.batch_size]
            y_val = y_val.iloc[: cfg.debug_N_iter * cfg.batch_size]
            y_te = y_te.iloc[: cfg.debug_N_iter * cfg.batch_size]

        if y_te.ndim > 1:
            assert sum(np.isnan(y_te).any()) == 0, "nan wasn't removed !"
        else:
            assert ~np.isnan(y_te).any(), "nan wasn't removed !"

        time_now = time.time()
        record = {
            "loss_tr": [],
            "loss_val": [],
            "metric_tr": [],
            "metric_val": [],
        }
        for epoch in range(cfg.train_epochs):
            if cfg.on_debug and epoch >= cfg.debug_N_epoch:
                break

            train_losses = []
            model.train()
            epoch_time = time.time()

            print(f"********** start training an epoch of cv {cv_idx} **********")
            for iter_idx, (batch_x_obs, batch_x_img, batch_y, accessories) in enumerate(
                train_loader
            ):
                if cfg.on_debug and iter_idx > cfg.debug_N_iter:
                    break

                infer_train = feedforward_one_batch(
                    cfg,
                    model,
                    batch_x_obs,
                    batch_x_img,
                    batch_y,
                    accessories,
                )

                if cfg.is_regressor:
                    # regression은 성능평가 하기 전에 원래 feature space로
                    # inverse_transform 해야함
                    infer_train, batch_y = apply_inverseTransformer_dl(
                        transformer_stack, infer_train, batch_y
                    )
                else:
                    # torch loss는 infer true순서임. gt infer순서아님.
                    # flatten(end_dim=1) : NxTSxnum_class -> N*TSxnum_class로 reshape
                    y_tr = batch_y.type(torch.LongTensor).to(hparams.device)

                if len(cfg.pred_hour_decoded) > 1:
                    # CrossEntropyLoss: infer는 one-hot vector,
                    # gt는 정수 scalar여야 돌아감
                    loss = loss_fn(
                        infer_train.flatten(end_dim=1),
                        y_tr.view(-1),
                    )
                else:
                    loss = loss_fn(infer_train, y_tr)

                # loss.isnan()이면 retrun trash results and skip tuning trial
                if loss.isnan():
                    print("This model returns nan :( What a waste !\n\n")
                    trashScore_dict = {
                        f"{cfg.best_criteria}": 9999.0 if cfg.is_regressor else 0.0,
                        "this_score_is_dummy_trash": -9999.0,
                    }
                    return df_debug, trashScore_dict, obs_pred_allCV

                # pred: one-hot probabilities, obs: label scalar or onehot
                train_losses.append(loss.item())
                # FIXME Train 성능은 iteration 돌 때 마다의 성능을 평균낸 성능임.
                # 이는 학습속도 저하를 유발할 수 있으므로 loss만 관찰하기로 일단 하드코딩 함.

                if (
                    cfg.print_per_iter is not None
                    and (iter_idx + 1) % cfg.print_per_iter == 0
                ):
                    speed = (time.time() - time_now) / cfg.print_per_iter
                    print(
                        f"iters: {iter_idx + 1}, epoch: {epoch + 1} | loss: "
                        f"{loss.item():.7f} | speed: {speed:.4f}s/iter"
                    )
                    time_now = time.time()

                if cfg.use_amp:  # automatic mixed precision training
                    amp_scaler.scale(loss).backward()
                    amp_scaler.step(model_optim)
                    amp_scaler.update()
                else:
                    loss.backward()
                    model_optim.step()
                model_optim.zero_grad()

            # when finished one epoch
            train_loss = np.average(train_losses)

            # do validation
            print("... validating")
            infer_val = get_evaluation_results(
                cfg,
                model,
                valid_loader,
            )

            if infer_val.isnan().any():
                """모델이 nan 뱉자마자 cv1~3 종료, tuning trial 종료
                1. 모델이 nan 반환하는 현상을 7가지 정도 방법들로 없앨 수 있음.
                    따라서 모델 혹은 데이터를 디버깅하는게 우선임.
                2. 그럼에도 안되면... 추후 다시 모델이 정상화 될 가능성 없고,
                    성능평가도 무의미하므로 조기 반환! 이 trial 무시.
                batch normalization 쓰면 debug모드에서 training 조금만 돌리고 break
                해서 validation set이랑 training set이랑 data mean/str분포가 달라서
                validation normalization이 덜되는듯 했음. 근데 trainnig 과정동안
                batch norm이 실제로 학습하는 파라미터 찍어보니깐 일정하게 커지거나
                작아지거나 하지는 않네 ? 그냥 최근 어떤 데이터를 봤는지에 따라 다른듯.
                그와중에 training 오래할수록 validaion output이 안정적으로 나온다는
                말은 데이터셋이 많을수록 분포가 일반화가 잘되는 ..건가
                """
                print("This model returns nan :( What a waste !\n\n")

                trashScore_dict = {
                    f"{cfg.best_criteria}": 9999.0 if cfg.is_regressor else 0.0,
                    "this_score_is_dummy_trash": -9999.0,
                }

                return df_debug, trashScore_dict, obs_pred_allCV

            if cfg.is_regressor:
                infer_val, y_val = apply_inverseTransformer_dl(
                    transformer_stack, infer_val, y_val
                )
            # classifier이면 결과 라벨 dtype / scaling 건들거 없음

            # calc validation loss
            if len(cfg.pred_hour_decoded) > 1:
                val_loss = loss_fn(
                    infer_val.flatten(end_dim=1),
                    torch.tensor(y_val.values)
                    .flatten()
                    .type(torch.LongTensor)
                    .to(hparams.device),
                )
            else:
                val_loss = loss_fn(
                    infer_val.view(-1),
                    torch.tensor(y_val).to(hparams.device).view(-1),
                )

            print(f"Epoch: {epoch + 1} time: {time.time() - epoch_time:.1f}sec")
            print(
                f"Epoch: {epoch + 1}, Whole iteration: {len(train_loader)} | "
                f"Train Loss: {train_loss:.7f} valid Loss: {val_loss:.7f} | "
            )

            # 기존 earlyStop : loss 기준
            earlyStopChecker_by_loss(val_loss)
            if earlyStopChecker_by_loss.counter == 0:  # improved !
                best_model = model
                save_pytorch_model(
                    epoch,
                    model_optim.param_groups[0]["lr"],
                    model,
                    f"{cfg.params_save_dir}/best_model.pt",
                )
            elif earlyStopChecker_by_loss.early_stop:
                print("\n\n!!! Early stopping \n\n")
                break

            custom_learning_rate(model_optim, epoch + 1, cfg.lrAdjOpt, hparams)
            # edited_params.lr는 안바뀜. 현재 학습도는 optimizer의 값만 바뀜.

            """ 신규 추가 earlyStop : f1-score 기준
            early stop round 1회 epoch은 돌도록 보장 하되,
            그 이후 f1-macro 성능 엉망이면 얄짤없이
            cv1, cv2, cv3 모두 종료하고 다음 tiral로 넘어감 (return함)
            """
            infer_val = infer_val.detach().cpu().numpy()
            metrics_val = get_metrics_and_print(
                cfg,
                y_val,  # batchSize x len_pred
                np.argmax(infer_val, axis=-1),  # batchSize x len_pred
                cv_idx=cv_idx,
                mode="Valid",
                transformer_stack=transformer_stack if cfg.is_regressor else None,
            )

            # record loss, metrics of validation. (train metrics는 연산량 감소를 위해 생략함)
            record["loss_tr"] += [train_loss]
            record["loss_val"] += [float(val_loss.detach().cpu().numpy())]
            record["metric_val"] += [metrics_val[cfg.best_criteria]]

            # early stop
            if (
                cfg.valid_score_early_break_N_epoch > 4
                and is_early_stoppable_by_metrics(cfg, metrics_val)
            ):
                print("validation performance not good ! do DL early stop !")
                return df_debug, metrics_val, obs_pred_allCV

        if cfg.save_tr_val_curve:
            draw_tr_val_curve(cfg, record)

        # get 3fold cv test_score
        # TODO: 최종 score계산을 성능의 평균이 아니라,
        # 3cv concat한 instance들로 한번에 계산하는걸로 로직 바꿈 (231101). 근데 24년에는 다시 1년도 평가로 바꾸니깐 이 로직을 바꿀 필요는 없을듯함
        print(f"\n--------start evaluation of cv {cv_idx}--------")
        model = best_model  # best모델로 평가해야지, 마지막 모델로 하면 엉터리 결과임 !!
        infer_test = get_evaluation_results(
            cfg,
            model,
            test_loader,
        )
        # 음수가 없고, 클래스별 합이 100%가 되는지 assert 추가할까?
        infer_test = infer_test.detach().cpu().numpy()

        if cfg.is_regressor:
            infer_test, y_te = apply_inverseTransformer_dl(
                transformer_stack, infer_test, y_te
            )
        else:
            infer_test = np.argmax(infer_test, axis=-1)

        metrics_test = get_metrics_and_print(
            cfg,
            y_te,
            infer_test,
            cv_idx=cv_idx,
            mode="Test",
            transformer_stack=transformer_stack if cfg.is_regressor else None,
        )

        df_debug, scores_cv_list, obs_pred_allCV = record_one_cv_score(
            cfg,
            f"{cfg.station_code}_{cfg.pred_hour}H_cv{cv_idx}",
            metrics_test,
            df_debug,
            scores_cv_list,
            y_te,
            infer_test,
            obs_pred_allCV,
        )

        # 한 cv 끝나면 early stop ml처럼 early stop check
        if is_early_stoppable_by_metrics(cfg, metrics_test):
            print("test performance not good !! do DL early stop !!")
            return df_debug, metrics_test, obs_pred_allCV

    # 3 fold evaluation done. merge cross validation results.
    """ df_debug과 scores_dict의 차이점
        debug는 cv별 모든 confusion matrix 성분도 다 볼 수 있어야 진정한 디버깅임.
            따라서, configure로 별도 제어하지 않고  무조건 모든 성능, 
            confusion matrix 성분 가짐. 그리고 dataframe으로 저장됨.
        scores_dict는 지금은 df_debug와 같지만,
        나중에 보고싶은 metric만 yaml로 저장하기 위한 변수임. 
        즉 나중에 다시 train refitting 돌리지 않고 yaml에서 성능 뽑아 확인 함. 
        config에서 제어받아야 할 것임.
    """
    scores_dict = merge_all_cv_score(
        list(metrics_test.keys()),
        scores_cv_list,
        cfg,
    )
    # CV들만 평균내고 시간에 따른 리스트를 스칼라로 뭉개면 안됨.

    torch.cuda.empty_cache()
    return df_debug, scores_dict, obs_pred_allCV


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
    Kfold cross validation을 수행하는 함수
    * Supervised learning으로, train set, validation set, test set 모두
    * X와 y가 있다는 가정하에 구현한 코드임

    외부에서 불러온 X_obs, y_obs, cv를 이용해 kfold cross validation을 수행하고,
    성능을 평가하여 kfold cv를 수행하는 함수
    ML모델은 2차원 입력자료를 받는 것으로 가정함
    DL모델은 2차원 또는 3차원인데, HTY에서는 3차원을 가정함
    """
    assert (
        X_obs is not None and y_obs is not None and cv is not None
    ), "data X, y and cv object should not be None!"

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
    for train_idx, valid_idx, test_idx in cv.split_using_Xy(X_obs, y_obs):
        cv_idx += 1

        if cfg.is_regressor or ("xgb" in cfg.model_name):
            X_tr = X_obs.iloc[train_idx].values
            y_tr = y_obs.iloc[train_idx].values
            X_val = X_obs.iloc[valid_idx].values
            y_val = y_obs.iloc[valid_idx].values
            X_te = X_obs.iloc[test_idx].values
            y_te = y_obs.iloc[test_idx].values
        else:
            X_tr = X_obs.iloc[train_idx]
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
            scaler_path = f"{cfg.log_path}/scaler_X_cv{cv_idx}.h5"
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
        # calculate metrics of one CV
        # 학습과정에서는 GT가 있는 학습이라는 가정하에 돌아감!
        scores = calculate_metrics_regression(obs=obs, infer=infer_test)
        scores_cv_list.append(scores)

        # update df_debug of one CV
        for_debug_record = {"name": f"{cfg.station}_{cfg.infer_hour}H_cv{cv_idx}"}
        for_debug_record.update(scores)
        df_debug = pd.concat(
            [df_debug, pd.DataFrame([for_debug_record])], ignore_index=True
        )

        obs_infer_allCV = record_obs_infer_allCV(
            cfg, y_te_dummy, infer_test, obs_infer_allCV, cv_idx
        )

        # kfold를 더 이상 돌지 않음. 1fold 돌기로 되어있으면 달라지는건 없음.
        if scores["mae"] >= 100.0:
            print("performance not good !! do ML early stop !!")
            break

    # k fold evaluation done. merge cross validation results.
    scores_allCV_dict = merge_scores_allCV(list(scores.keys()), scores_cv_list, cfg)

    # 조금 지저분하긴한데, 이렇게 쓰는게 함수 재활용 측면에서 좋음
    return df_debug, scores_allCV_dict, obs_infer_allCV, model
