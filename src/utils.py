from typing import List, Union, Tuple
from PIL import Image
from omegaconf import OmegaConf, DictConfig

import omegaconf
import optuna
import numpy as np
import pandas as pd
import torchvision.transforms as transforms
from tqdm.contrib.concurrent import process_map

from sklearn.preprocessing import (
    PowerTransformer,
    QuantileTransformer,
    StandardScaler,
    MinMaxScaler,
)

# miscellaneous util files


def convert_pred_hours(pred_hour_cfg: List[Union[str, int]]) -> Union[int, np.ndarray]:
    """range나 category로 여러 시간대 표기한 것 시간 정보 뽑아내기.
    그냥 숫자 표기했으면 그 숫자 반환

    test case 1
        pred_hour_cfg = ["category(1_2_4_8)", 1, 3, 6, "range(0_24_1)"]

    test case 2
        pred_hour_cfg = ["category(0_1_3_6)", "category(1_3_6)", 1, 3, 6, "range(1_24_1)"]
    """
    all_times = []
    for values in pred_hour_cfg:
        if isinstance(values, str):
            if "range" in values:
                values_edit = values[6:-1]
                from_ = int(values_edit.split("_")[0])
                to_ = int(values_edit.split("_")[1])
                interval_ = int(values_edit.split("_")[2])
                pred_hours = np.arange(from_, to_ + 1, interval_)

            elif "category" in values:
                values_edit = values[9:-1]
                splits = values_edit.split("_")
                items_ = [int(item) for item in splits]
                pred_hours = np.array(items_)
            else:
                raise ValueError
        else:
            pred_hours = values

        if isinstance(pred_hours, int):
            pred_hours = [pred_hours]

        if isinstance(pred_hours, np.ndarray):
            pred_hours = [int(item) for item in pred_hours]

        all_times.append(pred_hours)

    return all_times


class DotDict(dict):
    """dot.notation access to dictionary attributes
    it also work in nested dictionary"""

    def __getattr__(*args):
        val = dict.get(*args)
        return DotDict(val) if type(val) is dict else val

    __setattr__ = dict.__setitem__
    __delattr__ = dict.__delitem__


# class dotdict(dict):
#     """dot.notation access to dictionary attributes
#     it do not work in nested dictionary """
#     __getattr__ = dict.get
#     __setattr__ = dict.__setitem__
#     __delattr__ = dict.__delitem__


def edit_params_to_optuna_style(
    trial: optuna.trial._trial.Trial, tuning_params: DictConfig
) -> dict:
    """convert hyperparameter information written in model-config file to
    optuna fashion"""

    assert len(tuning_params) != 0, "model tuning parameters are missing !"

    _tuning_params = tuning_params.copy()
    new_param = {}
    for key in _tuning_params:
        _dict = tuning_params.pop(key)
        method_str = list(_dict.keys())[0]

        # trial object의 이름이 바뀌지 않는다 가정.
        trial_method = getattr(trial, method_str)

        selected_param = None
        args = list(_dict.values())[0]

        if method_str == "suggest_categorical":
            assert len(args) > 0, "You should give candidates in the config file !"
            assert isinstance(
                args, omegaconf.listconfig.ListConfig
            ), "suggest_categorical type should be a list!"

            _type = type(args[0])
            for item in args:
                assert isinstance(
                    item, _type
                ), "all items of suggest_categorical must have same dtype!"

            selected_param = trial_method(key, args)

        elif method_str == "suggest_float":
            assert (
                "low" in args and "high" in args
            ), "suggest_float argument nonsensical !"

            low = args["low"]
            high = args["high"]
            step = args["step"] if "step" in args else None
            log = args["log"] if "log" in args else False

            selected_param = trial_method(key, low, high, step=step, log=log)

        elif method_str == "suggest_int":
            assert (
                "low" in args and "high" in args
            ), "suggest_int argument nonsensical !"

            low = args["low"]
            high = args["high"]
            step = args["step"] if "step" in args else 1
            log = args["log"] if "log" in args else False

            selected_param = trial_method(key, low, high, step=step, log=log)

        elif method_str == "suggest_discrete_uniform":
            assert (
                "low" in args and "high" and "q" in args
            ), "suggest_discrete_uniform argument nonsensical !"

            low = args["low"]
            high = args["high"]
            q = args["q"]

            selected_param = trial_method(key, low, high, q)

        elif method_str == "suggest_loguniform":
            assert (
                "low" in args and "high" in args
            ), "suggest_loguniform argument nonsensical !"

            low = args["low"]
            high = args["high"]

            selected_param = trial_method(key, low, high)

        elif method_str == "suggest_uniform":
            assert (
                "low" in args and "high" in args
            ), "suggest_uniform argument nonsensical !"

            low = args["low"]
            high = args["high"]

            selected_param = trial_method(key, low, high)

        else:
            assert (
                False
            ), "Only parameter suggesting function must be in model-config file !"

        # item = {key: eval(f'trial.{method_str}("{key}", {string})')}
        # eval 함수 사용은 어딜가서든 욕먹으므로, getattr로 바꿈.
        assert selected_param is not None, "No parameter was selected !"

        new_param.update({key: selected_param})

    return new_param


def logging_callback(
    study: optuna.study.study.Study, frozen_trial: optuna.trial._trial.Trial
) -> None:
    previous_best_value = study.user_attrs.get("previous_best_value", None)
    if previous_best_value != study.best_value:
        study.set_user_attr("previous_best_value", study.best_value)
        print(
            "Trial {} finished with best value: {}. \n".format(
                frozen_trial.number,
                frozen_trial.value,
            )
        )


def get_mean_std(path):
    x = Image.open(path).convert("RGB")
    x = np.array(x)
    toTensor = transforms.ToTensor()  # 0 ~ 1 scale
    x2 = np.array(toTensor(x))  # revert to ndarray

    # dataset의 axis=1, 2에 대한 평균 산출
    # dataset의 axis=1, 2에 대한 평균 산출
    return np.mean(x2, axis=(1, 2)), np.std(x2, axis=(1, 2))


def calculate_img_dataset_mean_std(dataset: list) -> tuple:
    """모든 이미지 불러와서 mean, std 계산하고 평균치 반환"""

    means_stds = process_map(get_mean_std, dataset, max_workers=10, chunksize=1)

    mean_std = np.array(means_stds)
    # r, g, b 채널에 대한 각각의 평균 산출
    mean_r = mean_std[:, 0, 0].mean()
    mean_g = mean_std[:, 0, 1].mean()
    mean_b = mean_std[:, 0, 2].mean()

    # r, g, b 채널에 대한 각각의 표준편차 산출
    std_r = mean_std[:, 1, 0].mean()
    std_g = mean_std[:, 1, 1].mean()
    std_b = mean_std[:, 1, 2].mean()

    return (mean_r, mean_g, mean_b), (std_r, std_g, std_b)


def get_transformer(X_train, fn_name: str) -> object:
    """With sklearn preprocessing, convert distribution
    using scaler or distribution transformer
    """

    # distribution converter
    if fn_name == "box-cox":
        transformer = PowerTransformer(method="box-cox")
    elif fn_name == "yeo-johnson":
        transformer = PowerTransformer(method="yeo-johnson")
    elif fn_name == "quantile":
        transformer = QuantileTransformer(
            n_quantiles=1000, output_distribution="normal"
        )
    # scaler
    elif fn_name == "standard":
        transformer = StandardScaler()
    elif fn_name == "minmax":
        transformer = MinMaxScaler()
    else:
        raise NameError

    return transformer.fit(X_train)


def apply_fn_each_feature_inverse(
    fn: object,
    d_te: np.ndarray,
) -> tuple:
    """Apply inverse transform for each feature only for test y set"""
    assert d_te is not None, "invalid inverse target"

    for i in range(d_te.shape[1]):
        d_te[:, i] = fn.inverse_transform(np.expand_dims(d_te[:, i], axis=1)).squeeze()

    return d_te


def apply_fn_each_feature(
    fn: object,
    d_tr: np.ndarray,
    d_val: np.ndarray,
    d_te: np.ndarray,
) -> tuple:
    """Apply distribution transformer for each feature
    왜 design matrix 통째로 안하냐고?
        train, test time 기간이 달라서 각각 만드는 non-sensical한 상황을 피하고,
        나중에 시계열3d자료나 여러 feature 동시에 사용할 때에도 쓸 수 있게
        확장 가능성 열어놓을려고.
    """
    assert (
        (d_tr is not None) and (d_val is not None) and (d_te is not None)
    ), "invalid transform target"

    for i in range(d_tr.shape[1]):
        d_tr[:, i] = fn.transform(np.expand_dims(d_tr[:, i], axis=1)).squeeze()
        d_val[:, i] = fn.transform(np.expand_dims(d_val[:, i], axis=1)).squeeze()
        d_te[:, i] = fn.transform(np.expand_dims(d_te[:, i], axis=1)).squeeze()

    return d_tr, d_val, d_te


def apply_transformer(
    cfg: OmegaConf,
    mode: str,
    X_obs: pd.DataFrame,
    y_obs: pd.DataFrame,
    X_tr: np.ndarray,
    X_val: np.ndarray,
    X_te: np.ndarray,
    y_tr: np.ndarray,
    y_val: np.ndarray,
    y_te: np.ndarray,
) -> tuple:
    """Apply scaler or distribution-transformer
    scaler, dist-transformer 둘 다 transformer 또는 fn로 지칭함.
    Case:
        classifier : X 만 변형, y는 라벨이니까 안건드림
        regressor : X, y 둘 다 바꾸는데, y를 X의 transformer로 바꿈.
            time lagging이 있다면, lag00으로 모든 lag time point를 변형함.
                y도 lag00으로 일괄 처리함.
    """
    y_features = set([item.split("_")[-1] for item in y_obs.filter(like="01").columns])
    if "TWH" in cfg.exp_name:
        X_features = set([item.split("_")[-1] for item in X_obs.filter(like="01").columns])
    else:
        X_features = set([item.split("_")[0] for item in X_obs.filter(like="00").columns])

    assert len(y_features) == 1, "We assuming only one feature for y ..."
    assert y_features.issubset(X_features), (
        "y is not included in X. Is it right to apply distribution transformer?"
    )

    if mode == "distribution_convert":
        transformer_name = cfg.dist_transform_fn
    elif mode == "scaling":
        transformer_name = cfg.scaler

    """ X의 하나의 feature에 대해, 처음 시간을 기준 분포로 잡음.
        이 기준 분포를 모든 시간대, 같은 특징의 y에 대해 일괄적용함 """
    if cfg.each_input_feature:
        # apply distribution convert each time point, X and y
        transformer = get_transformer(
            np.expand_dims(X_tr[:, 0], axis=1), transformer_name
        )

        X_tr, X_val, X_te = apply_fn_each_feature(transformer, X_tr, X_val, X_te)
        if cfg.is_regressor:
            y_tr, y_val, y_te = apply_fn_each_feature(transformer, y_tr, y_val, y_te)
    else:
        # When multiple feature is included in not y. but X
        # 근데 y 특징이 X에 없는 특수한 경우라면 ... 이 경우는 일단 제외.

        # 특징별로 따로 떼서 적용함.
        for feat in list(X_features):
            # cfg.features로 하면 안됨. 실제 X 안에 있는 특징값으로 해야함.
            idxes = [i for i, item in enumerate(X_obs.columns) if feat in item]
            transformer_tmp = get_transformer(
                np.expand_dims(X_tr[:, idxes[0]], axis=1), transformer_name
            )

            X_tr_, X_val_, X_te_ = apply_fn_each_feature(
                transformer_tmp,
                X_tr[:, idxes],
                X_val[:, idxes],
                X_te[:, idxes],
            )
            X_tr[:, idxes] = X_tr_
            X_val[:, idxes] = X_val_
            X_te[:, idxes] = X_te_

            # y 가 single feature이고, X안에 있는 특징이라는 가정.
            if cfg.is_regressor and feat in y_obs.columns[0]:
                y_tr, y_val, y_te = apply_fn_each_feature(
                    transformer_tmp, y_tr, y_val, y_te
                )
                transformer = transformer_tmp

    # classifier면 y는 변형 안되고 그대로 반환.
    return transformer, X_tr, X_val, X_te, y_tr, y_val, y_te
