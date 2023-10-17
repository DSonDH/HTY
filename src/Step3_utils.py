import numpy as np

from pathlib import Path
from omegaconf import DictConfig, OmegaConf


def get_best_model_results(
    cfg: OmegaConf, target_prefix: str = None, target_suffix: str = None
):
    """search all yaml speicified in target_path and return best results"""
    assert target_prefix is not None, "specify metrics.yaml path!"
    assert target_suffix is not None, "specify metrics.yaml path!"
    assert cfg.site is not None, "specify site in config!"

    best_value = np.inf if cfg.is_regressor else -np.inf
    best_model_name = None
    best_metrics = None

    for model in cfg.models:
        target = f"{target_prefix}/{model}{target_suffix}"
        all_metric_yamls = list((Path(target)).glob(f"**/metrics_{cfg.site}.yaml"))

        # TODO best model, best param 존재하면 그거 읽고 넘기기.

        value_all_trials = []
        for metric_file in all_metric_yamls:
            value = OmegaConf.load(metric_file)[cfg.best_criteria]
            value_all_trials.append(value)

        assert len(value_all_trials) > 0, "no output metrics found!"

        if cfg.is_regressor and np.min(value_all_trials) < best_value:
            best_model_name = model
            best_trial = np.argmin(value_all_trials)
            best_value = np.min(value_all_trials)
            best_metrics = OmegaConf.load(all_metric_yamls[best_trial])
            study_path_to_date = str(all_metric_yamls[best_trial].parent.parent)
        elif not cfg.is_regressor and np.max(value_all_trials) > best_value:
            best_model_name = model
            best_trial = np.argmax(value_all_trials)
            best_value = np.max(value_all_trials)
            best_metrics = OmegaConf.load(all_metric_yamls[best_trial])
            study_path_to_date = str(all_metric_yamls[best_trial].parent.parent)

    return best_model_name, best_trial, best_value, best_metrics, study_path_to_date
