import numpy as np
import pandas as pd
from typing import Union, Tuple
from omegaconf import OmegaConf
from sklearn.metrics import r2_score


def calculate_correlation(obs: np.ndarray, infer: np.ndarray) -> float:
    """calculate Pearson Correlation Coefficient"""

    def calc_an_intance(obs: np.ndarray, infer: np.ndarray) -> float:
        """this actual correlation calculating function takes 1d data and returns a scalar
        아래 assert문 :
            서로 다른 특성에 대해서 한번에 corr 계산하는게 말이 안된다는 뜻임.
            단순 err의 덧셈/평균은 수학적으로 개별 평균의 평균 == 전체 평균 이므로
            간단히 계산하는데, corr 수식상으로는 그렇지 않으므로 따로 떼서 계산함.
            여기서는 공통 특성을 가지는 모든 instance들을 모아서 corr 계산하는 의미.
        """
        assert (
            obs.ndim == 1
        ), "observation shape should be 1d array for correlation calculation"
        assert (
            infer.ndim == 1
        ), "inference shape should be 1d array for correlation calculation"

        std_infer = infer.std()
        std_obs = obs.std()

        # prevent zero division and allocate dummy score
        if (std_obs == 0) or (std_infer * std_obs == 0):
            return np.float64(1)

        mean_infer = infer.mean()
        mean_obs = obs.mean()
        corr = ((infer - mean_infer) * (obs - mean_obs)).mean() / (std_infer * std_obs)

        return corr

    # 각 time point, output(feauture)별로는 값이 다른게 정상임.
    # 값이 다른게 정상인 아이들로 correlation 계산해서 선형에 가깝게 나왔냐 아니냐를 보는게 말이 안됨.
    # 따라서 각각의 time-step, output별로 각각 모든 instance들을 모아서 corr계산후
    # 이들을 모두 더함.
    if obs.ndim == 1:
        return calc_an_intance(obs, infer)

    elif obs.ndim == 2:
        corrs = np.zeros(obs.shape[1])
        for i in range(obs.shape[1]):
            corrs[i] = calc_an_intance(obs[:, i], infer[:, i])
        return corrs.mean()

    elif obs.ndim == 3:
        corrs = np.zeros(obs.shape[1] * obs.shape[2])

        count = 0
        for i in range(obs.shape[1]):
            for j in range(obs.shape[2]):
                corrs[count] = calc_an_intance(obs[:, i, j], infer[:, i, j])
                count += 1
        return corrs.mean()
    else:
        raise ValueError


def calculate_TWH_improvement_percentage(
    tideResidual: np.ndarray, infer: np.ndarray
) -> float:
    rmse1 = np.sqrt(np.mean((tideResidual) ** 2))
    rmse2 = np.sqrt(np.mean((tideResidual - infer) ** 2))
    if rmse1 == 0.0:  # prevent zero division
        return 0.0
    return (rmse1 - rmse2) / rmse1 * 100


def calculate_metrics_regression(
    gt: np.ndarray = None,
    infer: np.ndarray = None,
    is_selfsupervised: bool = False,
    calc_for_each24h: bool = False,
    rgrs_decimal_limit: int = 3,
    infer2: np.ndarray = None,
) -> dict:
    """true, infer로 성능 계산
    https://sequence-data.tistory.com/5
    # CAUTION !!
    NaN 처리하지 않음. sklearn함수에서 에러 뱉을 수 있음.!
    Args:
        true : np.ndarray (N x M)
        infer : np.ndarray (N x M)

    Return:
        A dictionary containing; mae, mse, rmse, corr

    test case 1d TS forecasting
        obs = np.array([1., 1., 1., 1.])
        infer = np.array([1.1, 1.1, 1.1, 1.1])

    test case 1d TS forecasting2
        obs = np.array([0, 0, 1., 2.1, 2.1])
        infer = np.array([1, 1, 0.5, 2.1, 2.1])

    test case 2d TS forecasting
        obs = np.array([[0, 0, 1, 1], [0, 0, 2.1, 2.1]])
        infer = np.array([[0, 0, 1, 1], [1, 1, 1.1, 1.1]])

    test case 2d multi-output regression
        obs = np.array([[0, 1, 2, 3], [0, 0, 0., 0.]])
        infer = np.array([[0, 1., 2, 3], [1, 1, 1.1, 1.1]])

    test case 3d multi-output TSforecasting
        obs = np.array([[[0, 1, 2, 3], [0, 0, 0., 0.]], [[0, 1, 2, 3], [0, 0, 0., 0.]]])
        infer = np.array([[[0, 1., 2, 3], [1, 1, 1.1, 1.1]], [[0, 1, 2, 3], [1., 1., 1., 1.]]])
    """
    assert (
        len(gt) > 0 and len(infer) > 0
    ), "Error of metric_all(): true or infer length is zero"

    assert len(gt) == len(infer), "obs, infer length do not same !"

    if type(gt) != np.ndarray:
        gt = np.array(gt).squeeze()
    if type(infer) != np.ndarray:
        infer = np.array(infer).squeeze()

    if infer.ndim > 1:
        infer = infer.squeeze()
    if gt.ndim > 1:
        gt = gt.squeeze()

    if calc_for_each24h:
        assert (
            gt.shape[1] % 24 == 0 and infer.shape[1] % 24 == 0
        ), "24h로 나누어 떨어지지 않음"

    # TODO 아래 key값들을 cfg에 metrics에 넣어서 merge_all_cv에서도 처리되도록 해야함
    result_dict = dict(
        mae=np.mean(np.abs(infer - gt)),
        mse=np.mean((infer - gt) ** 2),
        # 주의 : 1차원 인데 squeeze안되서 ** 2 하면 element-wise가 아니라,
        # N x 1 * 1 X N = N x N 으로 결과 나와버림 !!
        rmse=np.sqrt(np.mean((infer - gt) ** 2)),
        # rmse는 개별로 루트 씌우는게 아님.
        # 주의 : 1차원 인데 squeeze안되서 ** 2 하면 element-wise가 아니라,
        # N x 1 * 1 X N = N x N 으로 결과 나와버림 !!
    )
    if not is_selfsupervised:
        result_dict["r2"] = r2_score(y_true=gt, y_pred=infer)
        result_dict["corr"] = calculate_correlation(gt, infer)
        result_dict["TWH_improvement_percentage"] = (
            calculate_TWH_improvement_percentage(tideResidual=gt, infer=infer)
        )

    if calc_for_each24h and gt.shape[1] > 24:  # 24h 단위로 계산
        for i in range(gt.shape[1] // 24):
            _gt = gt[:, i * 24 : (i + 1) * 24]
            _infer = infer[:, i * 24 : (i + 1) * 24]
            hour = (i + 1) * 24

            result_dict[f"mae_{hour}h"] = np.mean(np.abs(_infer - _gt))
            result_dict[f"mse_{hour}h"] = np.mean((_infer - _gt) ** 2)
            result_dict[f"rmse_{hour}h"] = np.sqrt(np.mean((_infer - _gt) ** 2))
            result_dict[f"r2_{hour}h"] = r2_score(y_true=_gt, y_pred=_infer)
            result_dict[f"corr_{hour}h"] = calculate_correlation(_gt, _infer)
            result_dict[f"TWH_improvement_percentage_{hour}h"] = (
                calculate_TWH_improvement_percentage(tideResidual=_gt, infer=_infer)
            )

    # if infer2 is not None:
    #     assert False, "write your elegant code here!"
    #     # TODO: 시계열 3종류 (gt, model_infer, model2_infer로 relative error계산하는 옵션 추가하기)

    for k, v in result_dict.items():
        result_dict[k] = np.round(v, rgrs_decimal_limit)

    return result_dict


def record_obs_infer_allCV(
    cfg: OmegaConf,
    yTe_or_None: Union[pd.Series, pd.DataFrame, None],
    test_infer_outputs: np.ndarray,
    obs_infer_allCV: pd.DataFrame,
    cv_idx: int,
) -> Tuple[pd.DataFrame, list, list]:
    """k-fold cv evaluation cv별 성능 기록 함수. 성능, obs-infer pair 기록
    debug 정보 station_{infer_hour}H_cv{cv_idx}" 이름 뒤에 기록함
    """
    # y_te이 None일때 코딩
    if yTe_or_None is None:
        obs_infer = pd.DataFrame(test_infer_outputs, columns=[f"infer_CV{cv_idx}"])
        obs_infer_allCV = pd.concat([obs_infer_allCV, obs_infer], axis=1)
        return obs_infer_allCV

    # 실제 정답, 예측 라벨 기록
    for i in range(yTe_or_None.shape[1]):
        column_name = yTe_or_None.columns[i]
        obs_infer = (
            yTe_or_None[column_name]
            .copy()
            .to_frame(name=column_name + f"_obs_CV{cv_idx}")
        )
        # record inference result
        obs_infer.loc[yTe_or_None.index, f"{column_name}_infer_CV{cv_idx}"] = (
            test_infer_outputs[:, i]
        )
        obs_infer.index = obs_infer_allCV.index
        obs_infer_allCV = pd.concat([obs_infer_allCV, obs_infer], axis=1)

    assert len(obs_infer_allCV.columns) == 2 * len(yTe_or_None.columns) * (
        cv_idx
    ), "obs, infer # column do not match!"

    return obs_infer_allCV


def merge_scores_allCV(
    cfg: OmegaConf, metric_names: list, scores_3cv_list: list
) -> dict:
    """k-fold cv evaluation 마무리 함수. 모든 cv별 성능 합침
    각 성분별 python int, float로 궂이 바꾸는 이유는 python 고유 데이터 타입이
    아니면, OmegaConf.save에서 AttributeError뱉기 때문임.
    """
    scores_dict = {}
    for metric in metric_names:
        values = [scores_3cv_list[i][metric] for i in range(len(cfg.cv_periods))]

        if "cm" in metric:  # integer values
            scores_dict[metric] = int(sum(values))

        elif metric in cfg.metrics["rgrs"]:
            scores_dict[metric] = float(
                np.mean(values).round(cfg.metrics.rgrs_decimal_limit)
            )  # hard coding 하긴 함...

        else:
            scores_dict[metric] = float(
                np.mean(values).round(cfg.metrics.clsf_decimal_limit)
            )  # hard coding 하긴 함...

    return scores_dict


def is_improved_score(
    direction: str = "maximize", before: float = None, after: float = None
) -> bool:
    assert (before is not None) and (after is not None)

    return (direction == "maximize" and after > before) or (
        (direction == "minimize" and after < before)
    )
