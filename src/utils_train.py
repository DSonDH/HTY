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

from torch.optim import lr_scheduler
from omegaconf import OmegaConf
from lightgbm import log_evaluation
from utils import (
    DotDict,
    logging_callback,
    edit_params_to_optuna_style,
)
from utils_preprocess import (
    Custom_kfold_CV,
    data_provider,
    preprocess_pipeline_HTY_columnWise_and_save,
)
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
from utils_visualize import draw_tr_val_curve, draw_timeseries_plots


def pipeline_DL_kfoldCV(
    cfg: OmegaConf,
    trial: optuna.trial._trial.Trial,
    data_df: pd.DataFrame,
    # df_debug: pd.DataFrame,
) -> tuple:
    """
    assert X_obs.ndim == 3, "DL input of HTY project is 3d (B x T x C)!"
    assert y_obs.ndim == 2, "DL output of HTY project is 2d (B x T)!"

    # 3d deep learning input 만들려면
    # lagging order가 제대로 정리되었는지 확인하는 코드 필요
    # 3d reshape하는 멀티모달 함수 가져다 쓰기
    """
    import time

    if data_df is not None:
        assert data_df.dtypes.value_counts().size > 0, "No any feature is remained !"
    print("dl additional data processing start")

    # deep learning model loading preparation
    hparams = {}
    if cfg.is_singlerun:
        hparams = cfg.default_params
    else:
        # new suggested hparams는 cv밖에서 만들어서 cv별 동일하게 적용
        hparams = edit_params_to_optuna_style(trial, cfg.tuning_params.copy())
    hparams.update(cfg.fixed_params)
    hparams["device"] = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    """⭐ kfold cv evaluation start"""
    # iterate through cv k-split: test기간이 1년으로 잡히면 for loop 한번만 돈다.
    cv_idx = 0
    scores_cv_list = []
    obs_infer_allCV = pd.DataFrame()
    cv = Custom_kfold_CV(cfg)

    for train_idx, valid_idx, test_idx in cv.split_kfold(indices=data_df.index):
        cv_idx += 1
        cfg.cv_idx = cv_idx

        dataset_tr, dataloader_tr = data_provider(cfg, data_df, train_idx, "train")
        dataset_val, dataloader_val = data_provider(
            cfg, data_df, valid_idx, "val", scaler_from_tr=dataset_tr.scaler
        )
        dataset_te, dataloader_te = data_provider(
            cfg, data_df, test_idx, "test", scaler_from_tr=dataset_tr.scaler
        )

        data_providers = {
            "dataset_tr": dataset_tr,
            "dataset_val": dataset_val,
            "dataset_te": dataset_te,
            "dataloader_tr": dataloader_tr,
            "dataloader_val": dataloader_val,
            "dataloader_te": dataloader_te,
        }
        joblib.dump(
            data_providers,
            f"{cfg.log_path}/data_providers_cv{cv_idx}.h5",
        )

        # for ds in [dataset_tr, dataset_val, dataset_te]:
        #     print(ds.__len__())

        obs_infer_allCV.index = dataloader_te.dataset.time_indices_final[
            : len(dataloader_te) * cfg.batch_size
        ]

        # get class weight by specified informations
        class_weights = dataset_tr.get_class_weight()

        # load model
        model = get_estimator(cfg, hparams)
        model = model.cuda()

        earlyStopChecker_by_loss = EarlyStopping(
            patience=cfg.early_stop_rounds, checkLoss=True, verbose=cfg.earlyStopVerbose
        )

        # if cfg.resume:
        #     fname = f'{modelSaveDir}/{cfg.data}{cfg.pred_len}.pt'
        #     self.model, lr, epoch_start = load_model(self.model, fname)
        #     cfg.lr = lr

        model_optim = select_DL_optimizer(cfg.optimizer, model, hparams["lr"])
        loss_fn = select_DL_loss(cfg.loss_fn, class_weights)

        # automatic mixed precision training
        if cfg.use_amp:
            amp_scaler = torch.cuda.amp.GradScaler()

        if cfg.model_name == "patchtst":
            assert (
                cfg.pct_start is not None
            ), "pct_start should be specified; default 0.3"
            scheduler = lr_scheduler.OneCycleLR(
                optimizer=model_optim,
                steps_per_epoch=len(dataloader_tr),
                pct_start=cfg.pct_start,
                epochs=cfg.train_epochs,
                max_lr=hparams["lr"],
            )

        time_now = time.time()
        record = {
            "loss_tr": [],
            "loss_val": [],
            "metric_tr": [],
            "metric_val": [],
        }
        cols_3d = dataloader_tr.dataset.cols_3d
        col_select_idx = cols_3d.index(cfg.infer_feature)

        for epoch in range(cfg.train_epochs):
            if cfg.on_debug and epoch >= cfg.debug_N_epoch:
                break

            train_losses = []
            model.train()
            epoch_time = time.time()
            print(f"********** start training an epoch of cv {cv_idx} **********")
            for iter_idx, (batch_x, batch_y, accessories) in enumerate(dataloader_tr):
                if cfg.on_debug and iter_idx > cfg.debug_N_iter:
                    break

                # patchtst: output feature가 18개로 입력자료랑 똑같이 나옴!
                # 이 중에서 내가 원하는 feature만 feedforward_one_batch에서 추출!
                infer_train = feedforward_one_batch(model, batch_x)

                # selec feature of interest
                if infer_train.ndim == 3 and infer_train.shape[2] > 1:  # many-to-many
                    infer_train = infer_train[..., col_select_idx]
                else:
                    infer_train = infer_train[..., -1]

                # training과정에서는 ML과 마찬가지로
                # inverseTransformer를 적용하지 않은채 loss 계산함: 그러면 모델 학습이 이상하게 되려나 ?
                if len(cfg.infer_hour_decoded) > 1:
                    loss = loss_fn(
                        infer_train.flatten(end_dim=1),
                        batch_y.view(-1).cuda(),
                    )
                else:
                    loss = loss_fn(infer_train, batch_y.cuda())

                # loss.isnan()이면 return trash results and skip tuning trial
                if loss.isnan():
                    print("This model returns nan :( What a waste !\n\n")
                    trashScore_dict = {
                        f"{cfg.best_criteria}": 9999.0 if cfg.is_regressor else 0.0,
                        "this_score_is_dummy_trash": -9999.0,
                    }
                    return trashScore_dict, obs_infer_allCV, model

                train_losses.append(loss.item())

                if (  # print train status periodically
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

                # if cfg.model_name == "patchtst":
                #     # 다른 모델과 달리, learining rate가 iteration마다 바뀜
                #     model_optim.param_groups[0]["lr"] = scheduler.get_last_lr()[0]
                #     scheduler.step()
                model_optim.zero_grad()

            # when finished one epoch
            train_loss = np.average(train_losses)

            # do validation
            print("... validating")
            infer_val, y_val = get_evaluation_results_with_y(
                cfg, model, dataloader_val, flag="val"
            )

            if infer_val.isnan().any():
                """모델이 nan 뱉자마자 cv1~3 종료, tuning trial 종료
                1. 모델이 nan 반환하는 현상을 7가지 정도 방법들로 없앨 수 있음.
                    따라서 모델 혹은 데이터를 디버깅하는게 우선임.
                2. 그럼에도 안되면... 추후 다시 모델이 정상화 될 가능성 없고,
                    성능평가도 무의미하므로 조기 반환! 이 trial 무시.
                """
                print("This model returns nan :( What a waste !\n\n")
                trashScore_dict = {
                    f"{cfg.best_criteria}": 9999.0 if cfg.is_regressor else 0.0,
                    "this_score_is_dummy_trash": -9999.0,
                }
                return trashScore_dict, obs_infer_allCV, model

            # selec feature of interest

            # calc validation loss
            if infer_val.ndim == 3 and infer_val.shape[2] > 1:  # many-to-many
                infer_val = infer_val[..., col_select_idx]
            else:
                infer_val = infer_val[..., -1]

            if len(cfg.infer_hour_decoded) > 1:
                val_loss = loss_fn(
                    infer_val.flatten(end_dim=1),
                    y_val.view(-1).cuda(),
                )
            else:
                val_loss = loss_fn(infer_val, batch_y.cuda())

            print(f"Epoch: {epoch + 1} time: {time.time() - epoch_time:.1f}sec")
            print(
                f"Epoch: {epoch + 1}, Whole iteration: {len(dataloader_tr)} | "
                f"Train Loss: {train_loss:.7f} valid Loss: {val_loss:.7f} | "
            )

            # 기존 earlyStop : loss 기준
            earlyStopChecker_by_loss(val_loss)
            if earlyStopChecker_by_loss.counter == 0:  # improved !
                best_model = model
                save_model(
                    epoch,
                    hparams["lr"],
                    model,
                    f"{cfg.params_save_dir}/best_model.pt",
                )
            elif earlyStopChecker_by_loss.early_stop:
                print("\n\n!!! Early stopping \n\n")
                break

            # if cfg.model_name != "patchtst":
            custom_learning_rate(model_optim, epoch + 1, cfg.lrAdjOpt, hparams)
            # edited_params.lr는 안바뀜. 현재 학습도는 optimizer의 값만 바뀜.

            """ 신규 추가 earlyStop : metric 기준
            early stop round 1회는 돌도록 보장 하되, 그 이후 성능 엉망이면 
            얄짤없이 모든 cv split 모두 종료하고 다음 tiral로 넘어감 (return함)
            """
            # selec feature of interest
            y_val_dummy = torch.zeros(
                (len(y_val), hparams["pred_len"], hparams["enc_in"])
            )
            y_val_dummy[..., col_select_idx] = y_val
            y_val = dataset_val.inverse_transform(y_val_dummy)[..., col_select_idx]

            if infer_val.ndim == 3 and infer_val.shape[2] > 1:
                infer_val = dataset_tr.inverse_transform(infer_val)[..., col_select_idx]
            else:
                infer_val_dummy = torch.zeros(
                    (len(y_val), hparams["pred_len"], hparams["enc_in"])
                )
                infer_val_dummy[..., col_select_idx] = infer_val
                infer_val = dataset_tr.inverse_transform(infer_val_dummy)[
                    ..., col_select_idx
                ]

            metrics_val = calculate_metrics_regression(y_val, infer_val)

            # record loss, metrics of validation. (train metrics는 연산량 감소를 위해 생략함)
            record["loss_tr"] += [train_loss]
            record["loss_val"] += [float(val_loss.detach().cpu().numpy())]
            record["metric_val"] += [metrics_val[cfg.best_criteria]]

            # early stop
            if (
                cfg.valid_score_early_break_N_epoch <= epoch
                and is_early_stoppable_by_metrics(cfg, metrics_val)
            ):  # 한 cv의 validation이 안좋더라도 전체가 안좋을거라는
                # 빠른(극단적인) 판단으로 시간낭비 줄이고자 함
                print("validation performance not good ! do DL early stop !")
                trashScore_dict = {
                    f"{cfg.best_criteria}": 9999.0 if cfg.is_regressor else 0.0,
                    "this_score_is_dummy_trash": -9999.0,
                }
                return trashScore_dict, obs_infer_allCV, model

        if cfg.save_tr_val_curve:
            draw_tr_val_curve(cfg, record)

        # get 3fold cv test_score
        print(f"\n--------start evaluation of cv {cv_idx}--------")
        model = best_model  # best모델로 평가해야지, 마지막 모델로 하면 엉터리 결과임 !!
        infer_te, y_te = get_evaluation_results_with_y(
            cfg, model, dataloader_te, flag="test"
        )

        if infer_te.ndim == 3 and infer_te.shape[2] > 1:  # many-to-many
            infer_te = infer_te[..., col_select_idx]
        else:
            infer_te = infer_te[..., -1]

        if infer_te.ndim == 3 and infer_te.shape[2] > 1:
            infer_te = dataset_tr.inverse_transform(infer_te)[..., col_select_idx]
        else:
            infer_te_dummy = torch.zeros(
                (len(y_te), hparams["pred_len"], hparams["enc_in"])
            )
            infer_te_dummy[..., col_select_idx] = infer_te
            infer_te = dataset_tr.inverse_transform(infer_te_dummy)[..., col_select_idx]

        # selec feature of interest
        y_te_dummy = torch.zeros((len(y_te), hparams["pred_len"], hparams["enc_in"]))
        y_te_dummy[..., col_select_idx] = y_te
        y_te = dataset_tr.inverse_transform(y_te_dummy)[..., col_select_idx]

        metrics_test = calculate_metrics_regression(y_te, infer_te)
        y_te = pd.DataFrame(
            y_te,
            columns=[f"{cfg.infer_feature}_future{i}" for i in cfg.infer_hour_decoded],
        )

        # merge each CV metrics and outputs
        scores_cv_list.append(metrics_test)

        assert len(obs_infer_allCV) == len(infer_te), "test set length mismatch!"

        obs_infer_allCV = record_obs_infer_allCV(
            cfg, y_te, infer_te, obs_infer_allCV, cv_idx
        )

        # 한 cv 끝나면 early stop ml처럼 early stop check
        if is_early_stoppable_by_metrics(cfg, metrics_test):
            print("test performance not good !! do DL early stop !!")
            scores_dict = merge_scores_allCV(
                cfg, list(metrics_test.keys()), scores_cv_list
            )
            return scores_dict, obs_infer_allCV, best_model

    # 3 fold evaluation done. merge cross validation results.
    # CV들만 평균내고 시간에 따른 리스트를 스칼라로 뭉개면 안됨.
    scores_dict = merge_scores_allCV(cfg, list(metrics_test.keys()), scores_cv_list)
    print(scores_dict, "\n")

    torch.cuda.empty_cache()

    return scores_dict, obs_infer_allCV, best_model


def feedforward_one_batch(model: callable, batch_x: torch.tensor) -> List[torch.tensor]:
    """get result of each batch
    체크할 것 : model 입력자료로 x만 들어가는지 / x, y 둘 다 들어가는지
    """
    batch_x = batch_x.cuda()
    infer = model(batch_x)

    return infer  # pred.detach().cpu().numpy()


def get_evaluation_results_with_y(
    cfg: OmegaConf, model: callable, dataLoader: callable, flag: str = None
) -> torch.tensor:
    assert flag == "val" or flag == "test", "flag should be val or test !"

    # number of total instances
    if cfg.on_debug:
        output_num_instances = cfg.debug_N_trial * dataLoader.batch_size
    else:
        if flag == "val":
            output_num_instances = len(dataLoader) * dataLoader.batch_size
        else:
            if dataLoader.drop_last:
                output_num_instances = len(dataLoader) * dataLoader.batch_size
            else:
                output_num_instances = len(dataLoader.dataset)

    output_concat = None
    y_concat = None
    model.eval()
    with torch.no_grad():
        idx = 0
        for batch_x_obs, batch_y, accessories in dataLoader:
            if cfg.on_debug and idx == cfg.debug_N_trial:
                break

            pred = feedforward_one_batch(model, batch_x_obs)
            # iteration 마다 detach, cpu하는게 병목임.
            # pre-allocation으로 한번에 가져오자
            # (output크기가 크면 메모리 부족해서 다른 방안 마련해야 함)
            if output_concat is None:
                output_cat_size = [
                    output_num_instances,
                    *list(pred.size()[1:]),
                ]  # B x T x C
                output_concat = torch.empty(  # B x T x 1
                    output_cat_size, dtype=pred.dtype, device=pred.device
                )

                # FIXME output feature가 하나라는 가정
                y_concat = torch.empty(  # B x T x 1
                    output_cat_size[:-1], dtype=pred.dtype, device=pred.device
                )
            # pred_results.extend(pred.detach().cpu().numpy())
            # cpu로 변환하는게 병목임. 이를 수정하면 1/10로 시간 단축 가능!
            output_concat[idx * pred.shape[0] : (idx + 1) * pred.shape[0], :] = pred
            y_concat[idx * pred.shape[0] : (idx + 1) * pred.shape[0], :] = torch.Tensor(
                batch_y
            )
            idx += 1

    assert output_concat is not None, "no output extracted !"
    assert y_concat is not None, "no y extracted !"

    return output_concat, y_concat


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
    if cfg.is_deeplearning and os.path.exists(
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


# def get_train_result(cfg: OmegaConf, study_path_to_date: str):
#     X_obs, y_obs, cv, meta = prepare_X_y_meta(cfg)
#     df_debug = pd.DataFrame()

#     if cfg.log_path is None:
#         cfg.log_path = f"{study_path_to_date}"

#     if cfg.refit:
#         cfg_model = OmegaConf.load(f"./conf/model/{cfg.model_name}.yaml")
#         cfg = OmegaConf.merge(cfg, cfg_model)

#         best_params_str = f"{study_path_to_date}/best_params.yaml"
#         best_params = OmegaConf.load(best_params_str)

#         cfg.is_singlerun = True
#         cfg.default_params = best_params

#         # do training - test pipeline
#         _, scores_refit, obs_infer_allCV, _ = pipeline_ML_kfoldCV(
#             cfg, 0, X_obs, cv, df_debug
#         )
#         print(f"refit result: {scores_refit}")

#     else:
#         model_load = joblib.load(f"{study_path_to_date}/model_{cfg.site}.h5")
#         _, _, obs_infer_allCV, _ = pipeline_ML_kfoldCV(
#             cfg,
#             0,
#             X_obs,
#             y_obs,
#             meta,
#             cv,
#             df_debug,
#             trained_model=model_load,
#         )

#     return obs_infer_allCV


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


def is_early_stoppable_by_metrics(cfg: OmegaConf, scores: dict):
    """Early-stop judgement. Used in both ml and dl code."""

    # one clsf / rgrs
    # simple rgrs, time-seires multi-output 인 경우
    #    output names 가 없으면 best metric 모든 아이템들의 평균을 기준으로 판단함.
    if cfg.is_regressor:
        return scores[f"{cfg.best_criteria}"] >= cfg.regression_earlystop_score

    return scores[f"{cfg.best_criteria}"] <= (1 / cfg.num_class)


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
        """inspect early stopping criteria"""

        if self.checkLoss:
            is_improved = (score - self.best_score) < -self.delta
        else:
            # FIXME: regression인 경우, score가 낮을수록 좋고
            # TODO: classification인 경우, score가 높을수록 좋음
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
    elif optimizer_name == "Adam":
        model_optim = optim.Adam(model.parameters(), lr=lr)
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


def custom_learning_rate(
    optimizer: object,
    epoch: int,
    lrAdjOpt: int,
    model_params: dict,
    scheduler: object = None,
) -> None:
    if lrAdjOpt == 1:
        lr_adjust = {epoch: model_params["lr"] * (0.95 ** (epoch // 1))}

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
    elif lrAdjOpt == "patchtst":
        lr_adjust = {epoch: scheduler.get_last_lr()[0]}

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

    if not os.path.exists(cfg.processed_obs_Xy_path):
        print("Merged dataset do not exist. Preprocess first!")
        preprocess_pipeline_HTY_columnWise_and_save(cfg)

    df_merged = joblib.load(cfg.processed_obs_Xy_path)["data"]


    # meteo tsunami 정량적 추출코드
    # KMA1이랑 KMA2도 검사해서 하나라도 기준 만족하면 meteo인걸로 판단하자.
    if not os.path.exists(f"/home/sdh/HTY/data/processed/meteo_{cfg.station}.csv"):

        def get_ap_argmax_argmin(df: pd.DataFrame):
            try:
                ap_argmax = np.nanargmax(df.values)
            except ValueError:
                return None, None  # 전부 다 NaN이면 ValueError 발생하여 예외처리

            if ap_argmax == -1:
                return None, None

            ap_tmp = df.iloc[ap_argmax:]
            # ap최소가 ap최대보다 나중에 나오는 경우 찾으려고 함
            ap_min_idx = ap_tmp.index[np.nanargmin(ap_tmp.values)]
            ap_argmin = df.index.get_loc(ap_min_idx)

            ap_diff = df.iloc[ap_argmax] - df.iloc[ap_argmin]

            if ap_diff < 15:
                return None, None
            return ap_argmax, ap_argmin

        def check_and_append_meteo(df_tmp: pd.DataFrame, site_idx: int):
            # 기압 고려
            # 그래프의 아래볼록, 위로볼록 및 최댓값/최솟값이 극대/극소의 왼/오른쪽이냐에 따라
            # argmin 단순하게 쓰면 안되는 경우가 생김
            ap_argmax, ap_argmin = get_ap_argmax_argmin(df_tmp[f"ap-buoyKMA{site_idx}"])

            if ap_argmax is None:
                return False

            # 파고 고려
            # 기압 떨어지고 파고가 올라가는건 늦어도 3시간 이내에는 발생한다고 현우씨가 조언해줌!
            # merged로 처리한 이유는 24window 밖에서 파고가 높아져도 3시간 이내기만하면 기압점프로 인정하겠다는 의미
            wh_tmp = df_merged[f"wh-buoyKMA{site_idx}"].loc[
                df_tmp.index[ap_argmax] : df_tmp.index[ap_argmin] + pd.Timedelta("3h")
            ]
            wh_argmin = np.nanargmin(wh_tmp.values)
            wh_tmp2 = wh_tmp.iloc[wh_argmin:]
            # wh최대가 wh최소보다 나중에 나오는 경우 찾으려고 함
            wh_diff = np.nanmax(wh_tmp2.values) - wh_tmp.iloc[wh_argmin]

            if wh_diff < 100:
                return False

            meteos.append(df_merged.index[i])
            return True

        meteos = []
        for i in range(len(df_merged) - 24):
            df_tmp = df_merged.iloc[i : i + 24]

            check = check_and_append_meteo(df_tmp, 1)

            if check == False:
                check_and_append_meteo(df_tmp, 2)

        df_meteos = pd.DataFrame(data=meteos, columns=["timestamp"])
        df_meteos.to_csv(
            f"/home/sdh/HTY/data/processed/meteo_{cfg.station}.csv", index=False
        )

    df_meteos = pd.read_csv(
        f"/home/sdh/HTY/data/processed/meteo_{cfg.station}.csv", index_col="timestamp"
    )

    # 연속된 시간 합치기
    start = None
    end = None
    new_pairs = []
    for time in df_meteos.index:
        if start is None:
            start = time
            continue

        if end is None:
            end = time
            continue

        if pd.to_datetime(end) + pd.Timedelta("1h") == pd.to_datetime(time):
            end = time
        else:
            new_pairs.append((start, end))
            start = time
            end = None

    # 태풍, 백중사리 기간 빼기
    from data.recorded_dates import get_typhoon_TOHT_times

    typhoon_ = get_typhoon_TOHT_times()
    typhoon_ymd = list(set([f"{e.year}-{e.month:02d}-{e.day:02d}" for e in typhoon_]))

    selected_pairs = []
    for item in new_pairs:
        area = pd.date_range(item[0], item[1], freq="H")
        for tmp in area:
            if f"{tmp.year}-{tmp.month:02d}-{tmp.day:02d}" in typhoon_ymd:
                break
        else:
            selected_pairs.append(item)

    print(selected_pairs)

    # 가시화 : ap, wh, residual
    x_values = np.arange(0, 24)
    import matplotlib.pyplot as plt

    if not os.path.exists("results/newMeteo"):
        os.makedirs("results/newMeteo")

    df_merged["residual"] = df_merged["TWH"] - df_merged["predTide"]
    for t in df_meteos.index:
        fig, axes = plt.subplots(3, 1, figsize=(3, 4))

        idx = df_merged.index.get_loc(t)
        y_values_1 = df_merged["ap-buoyKMA1"].values[idx : idx + 24]
        y_values_1_2 = df_merged["ap-buoyKMA2"].values[idx : idx + 24]

        y_values_2 = df_merged["wh-buoyKMA1"].values[idx : idx + 24]
        y_values_2_2 = df_merged["wh-buoyKMA2"].values[idx : idx + 24]

        y_values_3 = df_merged["residual"].values[idx : idx + 24]

        plt.suptitle(f"{cfg.station} {t}")
        # Plot the first subplot
        axes[0].plot(x_values, y_values_1)
        axes[0].plot(x_values, y_values_1_2)
        axes[0].set_title("Atmospheric Pressure")

        # Plot the second subplot
        axes[1].plot(x_values, y_values_2)
        axes[1].plot(x_values, y_values_2_2)
        axes[1].set_title("Wave Height")

        # Plot the third subplot
        axes[2].plot(x_values, y_values_3)
        axes[2].set_title("Residual")

        # Adjust the spacing between subplots
        plt.tight_layout()

        # plt.savefig(f"results/newMeteo/{cfg.station}_{t}.jpg")
        plt.savefig(f"results/newMeteo/{cfg.station}_{t}.jpg")

        plt.close()





    suffix = f"_{cfg.site}"
    # result save 저장 위치 설정
    if cfg.is_singlerun:
        metrics_save_path = f"{cfg.log_path}/metrics{suffix}.yaml"
    else:  # multirun mode
        metrics_save_path = f"{cfg.log_path}/{trial_number}/metrics{suffix}.yaml"
        params_save_dir = f"{cfg.log_path}/{trial_number}/params{suffix}.yaml"
        cfg.params_save_dir = f"{cfg.log_path}/{trial_number}"

    # ======== run kfold training, evaluation code ========
    print("custom cv start")
    if cfg.is_deeplearning:
        scores_dict, obs_infer_allCV, best_model = pipeline_DL_kfoldCV(
            cfg, trial, df_merged
        )
    else:
        scores_dict, obs_infer_allCV, best_model = pipeline_ML_kfoldCV(
            cfg, trial, df_merged
        )
    # =====================================================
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

    # save trVal curve png
    if cfg.is_deeplearning:
        if trial_number == 0:
            shutil.copy(
                f"{cfg.log_path}/{trial_number}/loss_metric_plot.jpg",
                f"{cfg.log_path}/loss_metric_plot_best.jpg",
            )
        elif is_improved_score(
            direction=cfg.direction,
            before=trial.study.best_value,
            after=scores_dict[cfg.best_criteria],
        ):
            os.remove(f"{cfg.log_path}/loss_metric_plot_best.jpg")
            shutil.copy(
                f"{cfg.log_path}/{trial_number}/loss_metric_plot.jpg",
                f"{cfg.log_path}/loss_metric_plot_best.jpg",
            )

    # do visualize some time series results
    if cfg.draw_timeseries_plots:
        draw_timeseries_plots(cfg, obs_infer_allCV)

    return scores_dict[cfg.best_criteria]


def select_DL_optimizer(optimizer_name: str, model: callable, lr: float):
    """set deep learning optimizer"""
    if optimizer_name == "AdamW":
        model_optim = optim.AdamW(model.parameters(), lr=lr)
    elif optimizer_name == "Adam":
        model_optim = optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name == "SGD":
        model_optim = optim.SGD(model.parameters(), lr=lr)
    else:
        raise ValueError

    return model_optim


def select_DL_loss(loss_fn_name: str, class_weight: list):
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
            (fn_scale, X_tr, y_tr) = apply_Scaler_timeSeries_2D(
                cfg,
                X_tr,
                columns_X,
                y_tr,
                columns_y,
                given_scaler=fn_scale if is_scaler_exist else None,
            )
            (fn_scale, X_val, y_val) = apply_Scaler_timeSeries_2D(
                cfg, X_val, columns_X, y_val, columns_y, given_scaler=fn_scale
            )
            (fn_scale, X_te, y_te) = apply_Scaler_timeSeries_2D(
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
            infer_te = model.predict(np.concatenate([X_tr, X_val], axis=0))
            y_te = np.concatenate([y_tr, y_val], axis=0)
            y_te_dummy = y_obs.iloc[np.concatenate([train_idx, valid_idx])]
            # !! 이거 train, valid 합치면서 instance의 시간순서는 꼬이게 됨.
            # 그래서 나중에 시간 순서 조심해야함
            if cfg.do_diff_input:
                base_te = np.concatenate([base_tr, base_val], axis=0)
        else:
            infer_te = model.predict(X_te)

        # test result sanity check
        if cfg.is_timeseries_forecast:
            assert (
                infer_te.ndim == 3 if cfg.num_outputs > 1 else 2
            ), "Invalid test result shape!"
        else:
            assert (
                infer_te.ndim == 2 if cfg.num_outputs > 1 else 1
            ), "Invalid test result shape!"

        if cfg.do_diff_input:
            infer_te_dummy = infer_te
            infer_te_cumsum = np.cumsum(infer_te_dummy, axis=1)
            infer_te = infer_te_cumsum + base_te

        # inverse transform scaler 먼저, dist_transform 나중에 하도록 구현하기
        for _ in range(len(transformer_stack)):
            # y 가 single feature이고, X안에 있는 특징이라는 가정.
            # FIXME y_obs라는 dataFrame을 가지고 있어서 망정이지,
            # 원래는 y_te를 inverse_scaling해서 써야함.
            # 그리고, 현재 y_te는 스케일링된 상태임. 다시 돌려놔야함
            infer_te = apply_inverse_transform_each_feature(
                transformer_stack.pop(-1), infer_te, y_obs.columns
            )

        obs = y_te_dummy.values
        # calculate metrics of one CV
        # 학습과정에서는 GT가 있는 학습이라는 가정하에 돌아감!
        scores = calculate_metrics_regression(gt=obs, infer=infer_te)
        scores_cv_list.append(scores)

        # update df_debug of one CV
        for_debug_record = {"name": f"{cfg.station}_{cfg.infer_hour}H_cv{cv_idx}"}
        for_debug_record.update(scores)
        df_debug = pd.concat(
            [df_debug, pd.DataFrame([for_debug_record])], ignore_index=True
        )

        obs_infer_allCV = record_obs_infer_allCV(
            cfg, y_te_dummy, infer_te, obs_infer_allCV, cv_idx
        )

        # kfold를 더 이상 돌지 않음. 1fold 돌기로 되어있으면 달라지는건 없음.
        if scores["mae"] >= 100.0:
            print("performance not good !! do ML early stop !!")
            break

    # k fold evaluation done. merge cross validation results.
    scores_allCV_dict = merge_scores_allCV(list(scores.keys()), scores_cv_list, cfg)

    # 조금 지저분하긴한데, 이렇게 쓰는게 함수 재활용 측면에서 좋음
    return df_debug, scores_allCV_dict, obs_infer_allCV, model
