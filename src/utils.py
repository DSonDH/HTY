from typing import Union, Tuple
from PIL import Image
from omegaconf import OmegaConf, DictConfig

import omegaconf
import optuna
import numpy as np
import pandas as pd
import torchvision.transforms as transforms
from tqdm.contrib.concurrent import process_map

# miscellaneous util files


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

