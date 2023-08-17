from typing import Union
import time
import torch
import numpy as np
import pandas as pd
import joblib
import optuna

from omegaconf import OmegaConf
from Step1_preprocessing_sdh import get_dist_transformer, apply_dist_transformer
from Step2_pre_train_ml import Custom_kfold_CV
from Step2_pre_train_dl import (
    process_obs_img_3Dreshape_or_merge,
    getDataLoader_and_obs_scaler,
)
from sklearn.preprocessing import StandardScaler
from lightgbm import log_evaluation

# from torch.utils.tensorboard import SummaryWriter
from model.load_model import get_estimator, load_multioutput_ML
from utils import (
    DotDict,
    edit_params_to_optuna_style,
)
from utils_dl import (
    save_model,
    EarlyStopping,
    feedforward_one_batch,
    select_optimizer,
    select_loss,
    custom_learning_rate,
    get_evaluation_results,
)
from utils_metrics import (
    calculate_metrics_classification,
    calculate_metrics_regression,
    record_one_cv_score,
    merge_all_cv_score,
)


def evaluate_kfoldCV_DL(
    cfg: OmegaConf,
    trial: optuna.trial._trial.Trial,
    X_obs: Union[pd.DataFrame, None],
    y_obs: Union[pd.Series, None],
    X_img: Union[pd.DataFrame, None],
    y_img: Union[pd.DataFrame, None],
    cv: Custom_kfold_CV,
    df_debug: pd.DataFrame,
) -> tuple:
    """
    3fold evaluation 방식으로, 3개 지정된 year를 돌아가면서 평가함
    Returns:
        List of calculated scores [ACC, PAG_macro, POD_macro, f1_macro, etc.]
    """
    model_name = cfg.model_name

    if X_obs is not None:
        assert X_obs.dtypes.value_counts().size == 1, "No any feature is remained !"
        if not cfg.is_regressor:
            y_obs = y_obs.astype(int)

    # 3D시계열로 만들기 혹은 obs, img 합쳐서 가져오거나 개별로 가져오는 작업
    print("dl additional data processing start")
    X_ndarray_or_dict, y_series = process_obs_img_3Dreshape_or_merge(
        cfg.modality_to_use,  # ['img', 'obs', 'both']
        model_name in cfg.model_using_3d_obs,  # boolean type
        model_name in cfg.model_using_3d_img,  # boolean type
        cfg.labeling_by_cctv_or_vis,
        X_obs,
        y_obs,
        X_img,
        y_img,
    )

    print_per_iter = cfg.print_per_iter

    # otions for dataloader
    options_dataloader = DotDict({})
    options_dataloader.modality_to_use = cfg.modality_to_use
    options_dataloader.batch_size = cfg.batch_size
    if options_dataloader.modality_to_use in ["img", "both"]:
        options_dataloader.resize_len = cfg.resize_len
        options_dataloader.hflip_proba = cfg.hflip_proba
        options_dataloader.random_rotate_angle = cfg.random_rotate_angle
        options_dataloader.img_mean = tuple(cfg.img_mean)
        options_dataloader.img_std = tuple(cfg.img_std)
        # TODO : config에 적으면 이렇게 하드코딩 안하고
        # options_dataloader dictionary에 자동으로 update하도록 고치면 편할듯?
        # 이렇게 하려면 각각의 항목이 dictionary로 config에 저장되야하고,
        # 그 config 파일의 key를 불러오도록 코드 수정해야 함

    device = torch.device("cuda:0")

    # mean, std 를 실제 데이터에서 뽑고싶다면 ...
    # from utils import calculate_norm
    # means, stds = calculate_norm(X.filter(like="cctv").values.squeeze())

    if cfg.is_singlerun:
        edited_params = cfg.default_params
    else:
        # new suggested hparams는 cv밖에서 만들어서 cv별 동일하게 적용
        edited_params = edit_params_to_optuna_style(trial, cfg.tuning_params.copy())
    edited_params.update(cfg.fixed_params)

    # 데이터 추리고 나서 class weight 계산. 원본 자료의 클래스 비율 고려한게 아님.
    # !!! 반드시 tuning param update된 이후에 진행해야 함
    # !!! multi-class에 호환되도록 하기위해, power of n 공식을적용하려고 함.
    regulator = edited_params.pop("class_weight_regulator")
    weights = [len(y_series) / sum(y_series == i) for i in range(cfg.num_class)]
    class_weights = np.power(weights, regulator)

    # hyper-parameter setting for each model using config file
    hparams = DotDict(edited_params)
    hparams.modality_to_use = cfg.modality_to_use
    hparams.num_class = cfg.num_class

    # 모델 구조까지 튜닝되게 하거나, 특수하게 파라미터 추가가 필요한 경우
    if cfg.model_name in ["dnn", "xbnet"]:
        hparams.input_dim = X_ndarray_or_dict.shape[-1]
        hparams.num_nodes = [2**hparams.n_units] * hparams.n_layers

        if cfg.model_name == "xbnet":
            from xgboost import XGBClassifier

            # 여기서는 딥러닝 모델이랑 꼬일 염려 없으니 gpu쓰지만
            # 딥러닝 모델 내부에서는 cpu 쓰도록 구현함.
            # 근데 xgb에 의한 시간 병목 심해서 .. gpu 써야할지도 ... ?
            hparams.feature_importance = (
                XGBClassifier(
                    n_estimators=hparams.setting_xgb.n_estimators,
                    tree_method=hparams.setting_xgb.tree_method,
                ).fit(X_obs, y_obs)
                # FIXME X_obs[train_idx], y_obs[valid_idx]이렇게 해야할듯?
                .feature_importances_
            )

    elif cfg.model_name == "vision_backbone":
        ...

    elif cfg.model_name == "multimodal":
        hparams.time_series.model = hparams.time_series.model
        hparams.time_series.input_dim = X_ndarray_or_dict["X_obs"].shape[
            -1
        ]  # B x T x num_features
        # hparams.time_series.n_layers = hparams.time_series.n_layers
        hparams.time_series.hidden_dim = [
            2**hparams.time_series.n_units
        ] * hparams.time_series.n_layers
        # hparams.time_series.batch_first = True,

        # hparams.image.model = hparams.image.model
        # hparams.image.input_dim = 255
        # hparams.image.n_layers = cfg.n_layers
        # hparams.image.hidden_dim = [2**hparams.n_units] * hparams.n_layers

        # hparams.fusion.model = hparams.fusion.model
        # hparams.fusion.input_dim = ??  # 모델코드 내부에서 알아서 설정 됨
        # hparams.fusion.hidden_dim = [
        #     2**hparams.fusion.n_units
        # ] * hparams.fusion.n_layers

    elif cfg.model_name == "your_image_model":
        # image model파라미터 추가
        ...

    """ kfold cv evaluation start"""
    scores_cv_list = []
    obs_pred_allCV = []
    # iterate through cv 3split
    cv_idx = 0
    for train_idx, valid_idx, test_idx in cv.split(X_ndarray_or_dict, y_series):
        cv_idx += 1
        (
            train_loader,
            valid_loader,
            test_loader,
            obs_scaler_or_None,
        ) = getDataLoader_and_obs_scaler(
            options=options_dataloader,
            X=X_ndarray_or_dict,
            y=y_series,
            train_idx=train_idx,
            valid_idx=valid_idx,
            test_idx=test_idx,
            num_workers=cfg.num_workers,
            class_weight=class_weights,
        )

        if obs_scaler_or_None != None:
            joblib.dump(
                obs_scaler_or_None, f"{cfg.scaler_save_path}/scaler_obs_cv{cv_idx}.h5"
            )

        model = get_estimator(cfg.model_name, hparams)
        model = model.cuda()

        earlyStopChecker = EarlyStopping(
            patience=cfg.early_stop_rounds, verbose=cfg.earlyStopVerbose
        )

        # if cfg.resume:
        #     fname = f'{modelSaveDir}/{cfg.data}{cfg.pred_len}.pt'
        #     self.model, lr, epoch_start = load_model(self.model, fname)
        #     cfg.lr = lr

        model_optim = select_optimizer(cfg.optimizer, model, hparams.lr)
        loss_fn = select_loss(cfg.loss_fn, class_weights)

        # automatic mixed precision training
        if cfg.use_amp:
            amp_scaler = torch.cuda.amp.GradScaler()

        # start epoch based training !!
        # TODO tain, val loop는 일반적인 pytorch pipeline이므로
        # 다른 연구에도 쓰일 수 있으므로따로 떼서 함수화
        # 성능 기록하는 부분 (cv 내부, cv 외부)이 ML, DL 같으므로 통합하기

        y_train = y_series[train_idx]
        y_val = y_series[valid_idx]
        y_te = y_series[test_idx]

        if cfg.on_debug:
            y_train = y_train[: cfg.debug_N_trial * cfg.batch_size]
            y_val = y_val[: cfg.debug_N_trial * cfg.batch_size]
            y_te = y_te[: cfg.debug_N_trial * cfg.batch_size]

        assert ~np.isnan(y_te).any(), "nan wasn't removed !"

        time_now = time.time()
        for epoch in range(cfg.train_epochs):
            if cfg.on_debug and epoch > 0:
                break

            train_losses = []
            model.train()
            epoch_time = time.time()

            print(f"********** start training an epoch of cv {cv_idx} **********")
            for i, (batch_x_obs, batch_x_img, batch_y, accessories) in enumerate(
                train_loader
            ):
                # 여기서는 dataloader에서 여러가지 성분이 나오도록 너무 나에게만 맞추게
                # 세팅되서 재활용성은 떨어짐. 다르게 loop문 디자인하는 테크닉이 있을까 ?
                # 아니면 이 학습 블록 통째로 함수화 해서 각자 원하는대로 꾸미는게 나을까 ?
                if cfg.on_debug and i > 10:
                    break

                pred_train = feedforward_one_batch(
                    model_name,
                    model,
                    hparams.modality_to_use,
                    batch_x_obs,
                    batch_x_img,
                    batch_y,
                    accessories,
                )
                # FIXME: regression 이면 loss계산 전에 scaler로 inverse_transform
                # 해놔야함. rip pred에서는 어떻게 구현했었는지 다시 참고하기 !!

                # torch loss는 pred true순서임. true pred순서아님.
                loss = loss_fn(pred_train, batch_y.to(device))

                # loss.isnan()이면 retrun trash results and skip tuning trial
                if loss.isnan():
                    print("This model returns nan :( What a waste !\n\n")
                    trashScore_dict = {
                        f"{cfg.best_criteria}": 0.0,
                        "this_score_is_dummy_trash": "neglect_this_trial",
                    }
                    return df_debug, trashScore_dict, obs_pred_allCV

                # pred: one-hot probabilities, obs: label scalar or onehot
                train_losses.append(loss.item())

                if (i + 1) % print_per_iter == 0:
                    speed = (time.time() - time_now) / print_per_iter
                    print(
                        f"iters: {i + 1}, epoch: {epoch + 1} | loss: "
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

                if cfg.model_name == "XBNet":  # XBNet github참고한 코드 .. 맞는지 모름
                    for i, p in enumerate(model.parameters()):
                        if i < model.num_layers_boosted:
                            l0 = torch.unsqueeze(model.sequential.boosted_layers[i], 1)
                            lMin = torch.min(p.grad)
                            if lMin != 0:
                                l0 = l0 * 10 ** torch.log(torch.abs(lMin))
                                p.grad += l0

            # when finished one epoch
            train_loss = np.average(train_losses)

            # do validation
            print("... validating")
            pred_val = get_evaluation_results(
                model_name,
                model,
                hparams.modality_to_use,
                valid_loader,
                cfg.on_debug,
                cfg.debug_N_trial,
            )

            if pred_val.isnan().any():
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
                    f"{cfg.best_criteria}": 0.0,
                    "this_score_is_dummy_trash": "neglect_this_trial",
                }
                return df_debug, trashScore_dict, obs_pred_allCV

            val_loss = loss_fn(
                pred_val, torch.tensor(y_val).to(device)
            )  # input target order

            print(f"Epoch: {epoch + 1} time: {time.time() - epoch_time:.1f}sec")
            print(
                f"Epoch: {epoch + 1}, Whole iteration: {len(train_loader)} | "
                f"Train Loss: {train_loss:.7f} valid Loss: {val_loss:.7f} | "
            )

            # 기존 earlyStop : loss 기준
            earlyStopChecker(val_loss)
            if earlyStopChecker.counter == 0:  # improved !
                save_model(
                    epoch,
                    model_optim.param_groups[0]["lr"],
                    model,
                    f"{cfg.params_save_dir}/best_model.pt",
                )
            elif earlyStopChecker.early_stop:
                print("\n\n!!! Early stopping \n\n")
                break

            custom_learning_rate(model_optim, epoch + 1, cfg.lrAdjOpt, hparams)
            # edited_params.lr는 안바뀜. 현재 학습도는 optimizer의 값만 바뀜.

            """ 신규 추가 earlyStop : f1-score 기준
            early stop round 1회 epoch은 돌도록 보장 하되,
            그 이후 f1-macro 성능이 개판이면 얄짤없이
            cv1, cv2, cv3 모두 종료하고 다음 tiral로 넘어감 (return함)
            """
            pred_val = pred_val.detach().cpu().numpy()

            # FIXME: clsf 인지 rgrs인지 따라 자동으로 성능계산 함수 정하게 바꾸기
            val_metrics = calculate_metrics_classification(
                true=y_val.values, pred=pred_val, num_class=cfg.num_class
            )

            print(
                f"[val acc: {val_metrics['ACC']:.2f}% "
                f"valid F1-macro: {val_metrics['F1_macro']:.2f}%]\n"
            )

            if (
                epoch >= cfg.early_stop_rounds
                and val_metrics["F1_macro"] <= (1 / cfg.num_class) * 100
            ):
                print("performance not good !! do DL early stop !!")
                return df_debug, val_metrics, obs_pred_allCV

        # when finished all epoch, save model
        # save_model(epoch,
        #            model_optim.param_groups[0]['lr'],
        #            model,
        #            f'{model_save_dir}/{cfg.model_name}'
        #            f'_il{cfg.input_len}_pl{cfg.pred_len}_last.pt'
        #            )

        # get 3fold cv test_score
        print(f"\n--------start evaluation of cv {cv_idx}--------")

        pred_test = get_evaluation_results(
            model_name,
            model,
            hparams.modality_to_use,
            test_loader,
            cfg.on_debug,
            cfg.debug_N_trial,
        )
        pred_test = pred_test.detach().cpu().numpy()

        # FIXME: clsf 인지 rgrs인지 따라 자동으로 성능계산 함수 정하게 바꾸기
        score_all = calculate_metrics_classification(
            true=y_te.values, pred=pred_test, num_class=cfg.num_class
        )

        print(
            f"// cv{cv_idx} acc: {score_all['ACC']:.2f}% "
            f"cv{cv_idx} F1-macro: {score_all['F1_macro']:.2f}% //\n"
        )

        df_debug, scores_cv_list, obs_pred_allCV = record_one_cv_score(
            f"{cfg.station_code}_{cfg.pred_hour}H_cv{cv_idx}",
            score_all,
            df_debug,
            scores_cv_list,
            y_te,
            np.argmax(pred_test, axis=1),
            obs_pred_allCV,
        )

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
    all_metrics = list(score_all.keys())
    scores_dict = merge_all_cv_score(all_metrics, scores_cv_list, cfg)

    return df_debug, scores_dict, obs_pred_allCV


def evaluate_kfoldCV_ML(
    cfg: OmegaConf,
    trial: optuna.trial._trial.Trial,
    X_obs: pd.DataFrame,
    y_obs: pd.Series,
    X_img: pd.DataFrame,
    y_img: pd.DataFrame,
    cv: Custom_kfold_CV,
    df_debug: pd.DataFrame,
) -> tuple:
    """
    3fold evaluation 방식이므로, 최근 3개 연도를 돌아가면서 평가함
    Returns:
        List of floats: calculated scores [ACC, PAG_macro, POD_macro, f1_macro]
    TODO 이미지 특징 활용하는 ML모델 코드 추가:
        X_obs로 코딩한거를 수정해서 X로 일반화 하고,
        img와 obs처리하는 로직 따로 짜야함.
    """

    if X_obs is not None:
        assert X_obs.dtypes.value_counts().size == 1, "No any feature is remained !"

        if not cfg.is_regressor:
            y_obs = y_obs.astype(int)

    if cfg.is_singlerun:
        edited_params = cfg.default_params
    else:
        # new suggested hparams는 cv밖에서 만들어서 cv별 동일하게 적용
        edited_params = edit_params_to_optuna_style(trial, cfg.tuning_params.copy())
    edited_params.update(cfg.fixed_params)
    edited_params["num_outputs"] = cfg.num_outputs
    edited_params["is_regressor"] = cfg.is_regressor

    # give less weight in y==0 samples
    class_weight = np.ones_like(y_obs.iloc[:, 0])
    mask = y_obs != 0
    if cfg.num_class > 1:
        class_weight[~mask] = (sum(y_obs) + 1) / (
            (len(y_obs) - sum(y_obs)) * edited_params.pop("class_weight_regulator")
        )

    fit_params = {}
    obs_pred_allCV = pd.DataFrame()
    scores_cv_list = []

    # iterate over split
    cv_idx = 0
    for train_idx, valid_idx, test_idx in cv.split(X_obs, y_obs):
        cv_idx += 1

        y_te_dummy = y_obs.iloc[test_idx]
        if "xgb" in cfg.model_name or (cfg.is_regressor):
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

        # distribution conversion
        if cfg.is_regressor and cfg.do_distribution_convert:
            y_features = set(
                [item.split("_")[-1] for item in y_obs.filter(like="01").columns]
            )
            X_features = set(
                [item.split("_")[0] for item in X_obs.filter(like="00").columns]
            )

            assert len(y_features) == 1, "We assuming only one feature for y ..."
            assert y_features.issubset(
                X_features
            ), "y is not included in X. Is it right to apply distribution transformer?"

            if cfg.each_input_feature:
                # apply distribution convert each time point, X and y
                dist_transformer = get_dist_transformer(
                    np.expand_dims(X_tr[:, 0], axis=1), cfg.dist_transform_fn
                )

                X_tr, X_val, X_te = apply_dist_transformer(
                    dist_transformer, X_tr, X_val, X_te
                )
                y_tr, y_val, y_te = apply_dist_transformer(
                    dist_transformer, y_tr, y_val, y_te
                )

            else:
                # When multiple feature is included in not y. but X
                # 근데 y 특징이 X에 없는 특수한 경우라면 ... 이 경우는 일단 제외.

                # 특징별로 따로 떼서 적용함.
                for feat in list(X_features):
                    # cfg.features로 하면 안됨. 실제 X 안에 있는 특징값으로 해야함.
                    idxes = [i for i, item in enumerate(X_obs.columns) if feat in item]
                    dist_transformer_dummy = get_dist_transformer(
                        np.expand_dims(X_tr[:, idxes[0]], axis=1), cfg.dist_transform_fn
                    )

                    X_tr_, X_val_, X_te_ = apply_dist_transformer(
                        dist_transformer_dummy,
                        X_tr[:, idxes],
                        X_val[:, idxes],
                        X_te[:, idxes],
                    )
                    X_tr[:, idxes] = X_tr_
                    X_val[:, idxes] = X_val_
                    X_te[:, idxes] = X_te_

                    # y 가 single feature 이라는 가정.
                    if feat in y_obs.columns[0]:
                        y_tr, y_val, y_te = apply_dist_transformer(
                            dist_transformer_dummy, y_tr, y_val, y_te
                        )
                        dist_transformer = dist_transformer_dummy

        # scaler도 cv evaluation loop 안에서 진행해야 독립적으로 생성됨.
        scaler_X = StandardScaler()
        assert X_tr.ndim == 2, "only 2d obs data is considered for ml"

        X_tr = scaler_X.fit_transform(X_tr)
        X_val = scaler_X.transform(X_val)
        X_te = scaler_X.transform(X_te)

        if scaler_X != None:
            joblib.dump(scaler_X, f"{cfg.scaler_save_path}/scaler_X_cv{cv_idx}.h5")

        if cfg.is_regressor:
            scaler_y = StandardScaler()
            assert y_tr.ndim == 2, "only 2d obs data is considered for ml"

            y_tr = scaler_y.fit_transform(y_tr)
            y_val = scaler_y.transform(y_val)
            y_te = scaler_y.transform(y_te)

            if scaler_y != None:
                joblib.dump(scaler_y, f"{cfg.scaler_save_path}/scaler_y_cv{cv_idx}.h5")

        # When using sklearn pipeline
        # fit_params[f"{model.steps[-1][0]}__sample_weight"] = class_weight[
        #     train_idx
        # ]  # when class weight is applied
        # if cfg.model_name in ["lgb", "rf"]:
        #     fit_params[f"{model.steps[-1][0]}__eval_set"] = [
        #         (X_tr, y_tr),
        #         (X_val, y_val),
        #     ]
        #     fit_params[f"{model.steps[-1][0]}__callbacks"] = [log_evaluation(-1)]
        # else:
        #     fit_params[f"{model.steps[-1][0]}__eval_set"] = [(X_val, y_val)]
        # model.fit(X_tr, y_tr, **fit_params)

        fit_params["sample_weight"] = class_weight[train_idx]
        if cfg.is_regressor:
            fit_params["eval_set"] = [(X_val, y_val)]
        else:
            # classifier
            if cfg.model_name in ["lgb", "rf"]:
                fit_params["eval_set"] = [
                    (X_tr, y_tr),
                    (X_val, y_val),
                ]
            else:
                fit_params["eval_set"] = [(X_val, y_val)]

        if not cfg.watch_validation_log_ml:
            if cfg.model_name == "lgb":
                fit_params["callbacks"] = [log_evaluation(-1)]
            elif cfg.model_name == "xgb":
                fit_params[f"verbose"] = False

        # loop안에서 모델 빌드해야 model cv독립적으로 생성됨
        if cfg.num_outputs > 1:
            model = load_multioutput_ML(cfg.model_name, edited_params)
        else:
            model = get_estimator(cfg.model_name, edited_params)
            # model = load_pipe(cfg.model_name, edited_params)

        # pipeline 안쓰고 하는 방법
        # 헐 .. multi-output이 단순히 output별로 모델 만들고 그걸 한번에 가지고 있다가 병렬처리하는 개념이었음...
        try:
            model.fit(X_tr, y_tr, **fit_params)
        except:
            """
            File "/home/sdh/miniconda3/envs/hty/lib/python3.9/site-packages/lightgbm/basic.py", line 237, in _safe_call
            raise LightGBMError(_LIB.LGBM_GetLastError().decode('utf-8'))
            lightgbm.basic.LightGBMError: Check failed: (best_split_info.left_count) > (0) at /__w/1/s/lightgbm-python/src/treelearner/serial_tree_learner.cpp, line 845 .
            """
            print("ML learning got error! skip this case")
            if cfg.is_regressor:
                return df_debug, {cfg.best_criteria: np.inf}, obs_pred_allCV
            return df_debug, {cfg.best_criteria: 0}, obs_pred_allCV

        pred_test = model.predict(X_te)

        if cfg.num_outputs > 1:
            assert pred_test.ndim == 2
        else:
            assert pred_test.ndim == 1

        # get test score
        assert ~np.isnan(y_te).any(), "nan wasn't removed !"

        # TODO 이 밑에 코드는 dl과 같아서, 나중에 dl과 합치는 접점 중 하나임.

        if cfg.is_regressor:
            # y_te_scale = scaler_y.inverse_transform(y_te)
            pred_test = scaler_y.inverse_transform(pred_test)

            # scale 먼저 dist_transform 나중에.
            if cfg.do_distribution_convert:
                for i in range(pred_test.shape[1]):
                    pred_test[:, i] = dist_transformer.inverse_transform(
                        np.expand_dims(pred_test[:, i], axis=1)
                    ).squeeze()

            scores = calculate_metrics_regression(true=y_te_dummy, pred=pred_test)

        else:
            scores = calculate_metrics_classification(
                obs=y_te,
                pred=pred_test,
                num_class=cfg.num_class,
            )

        df_debug, scores_cv_list, obs_pred_allCV = record_one_cv_score(
            f"{cfg.station_code}_{cfg.pred_hour}H_cv{cv_idx}",
            scores,
            df_debug,
            scores_cv_list,
            y_te_dummy,
            pred_test,
            obs_pred_allCV,
        )

        if cfg.is_regressor and (scores["mae"] >= 0.99):
            ...
            # FIXME regression early stop 기준 ??

        elif not cfg.is_regressor and (scores["F1_macro"] <= (1 / cfg.num_class) * 100):
            # early stop when f1-macro <= (100 / num_class)%
            print("performance not good !! do ML early stop !!")
            return df_debug, scores, obs_pred_allCV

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
    scores_dict = merge_all_cv_score(list(scores.keys()), scores_cv_list, cfg)

    return df_debug, scores_dict, obs_pred_allCV
