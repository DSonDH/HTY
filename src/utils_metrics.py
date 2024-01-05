from typing import Union, Tuple
from omegaconf import OmegaConf
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    jaccard_score,
    precision_score,
    recall_score,
    roc_auc_score,
    average_precision_score,
    r2_score,
)

""" TODO list
    1. weighted score calculation?
        각 인자별로 weight 주기
    2. 잘못된 개념 / 잘못된 구현 찾아주세용 ...
"""


def calculate_metrics_classification(
    obs: pd.Series = None, infer: np.ndarray = None, num_class: int = 2
) -> dict:
    """calculate classification scores
    # CAUTION !!!
    1. input obs, infer는 모두 round된 결과만 받음.
        (확률이 아닌, 라벨을 받음, float아닌 integer)
        함수 안에서 round, argmax 처리 안함 !
        assert obs.dtype() is np.int64 해서 제한 하기에는 ...
        np.float64나 다른 dtype으로 라벨 되어있는것도 허용하고 싶음.
        다만 확률을 가져다 쓰는거는 user가 알아서 피해야함.

    2. zero_division=1.로 설정함.
        즉 infer, gt 전부 0이면 f1-score는 100%인것임.
        다르게 설정해야되면 코드 바꿔야 함.

    3. class성분이 적어서 confusion matrix 일부 성분만 나와도 억지로 성분 채우도록 함.
        그런데 business logic에 의해 이런 경우는 제끼고자 한다면, 코드 수정할 것.
    """
    assert obs is not None, "give observation (ground truth) data"
    assert infer is not None, "give inference data"
    assert len(obs) == len(infer), "obs, infer length do not same !"

    real_classes = set(np.unique(obs)) | set(np.unique(infer))

    if len(real_classes) == 1 and obs[0] == 0:
        print("Only 0 class exist !!")

    # actually, using average='macro' in binary classification
    # is not an ordinary way.
    metrics = dict(
        ACC=accuracy_score(y_true=obs, y_pred=infer),
        CSI_macro=jaccard_score(
            y_true=obs, y_pred=infer, average="macro", zero_division=1.0
        ),
        PAG_macro=precision_score(
            y_true=obs, y_pred=infer, average="macro", zero_division=1.0
        ),
        POD_macro=recall_score(
            y_true=obs, y_pred=infer, average="macro", zero_division=1.0
        ),
        F1_macro=f1_score(y_true=obs, y_pred=infer, average="macro", zero_division=1.0),
    )
    if num_class <= 2:
        _metrics = dict(
            CSI=jaccard_score(
                y_true=obs, y_pred=infer, average="binary", zero_division=1.0
            ),
            PAG=precision_score(
                y_true=obs, y_pred=infer, average="binary", zero_division=1.0
            ),
            POD=recall_score(
                y_true=obs, y_pred=infer, average="binary", zero_division=1.0
            ),
            F1=f1_score(y_true=obs, y_pred=infer, average="binary", zero_division=1.0),
        )
    else:
        _metrics = dict(
            CSI_micro=jaccard_score(
                y_true=obs, y_pred=infer, average="micro", zero_division=1.0
            ),
            PAG_micro=precision_score(
                y_true=obs, y_pred=infer, average="micro", zero_division=1.0
            ),
            POD_micro=recall_score(
                y_true=obs, y_pred=infer, average="micro", zero_division=1.0
            ),
            F1_micro=f1_score(
                y_true=obs, y_pred=infer, average="micro", zero_division=1.0
            ),
        )
    metrics.update(_metrics)

    # confusion matrix 추가
    # confusion_matrix함수 안쓰고 직접 cm작성하는게 모든 경우 대처하며 심플하고 빠름
    _cm = np.zeros([num_class, num_class])
    for i in range(len(obs)):
        _cm[obs[i], infer[i]] += 1

    cm = _cm.flatten()
    # cm1, cm2, cm3, cm4, cm5, cm6, cm7, cm8, cm9 = cm
    # row1(col1, col2, col3), row2, row3 순서

    # KxK class 모두 반영!
    for i in range(len(cm)):
        metrics.update({f"cm{i + 1}": cm[i]})

    return metrics
    """ 아래 confusion matrix 재생산 테스트 케이스
    test case 1
        num_class = 3
        obs = np.array([0, 0, 0, 0, 0,])
        infer = np.array([0, 0, 0, 0, 0,])
        real_classes = set(np.unique(obs)) | set(np.unique(infer))

    test case 2
        num_class = 3
        obs = np.array([0, 0, 0, 0, 0,])
        infer = np.array([2, 2, 2, 2, 2,])
        real_classes = set(np.unique(obs)) | set(np.unique(infer))

    test case 3
        num_class = 3
        obs = np.array([2, 2, 2, 2, 2,])
        infer = np.array([2, 2, 2, 2, 2,])
        real_classes = set(np.unique(obs)) | set(np.unique(infer))

    test case 3
        num_class = 4
        obs = np.array([1, 2, 2, 2, 2,])
        infer = np.array([1, 2, 2, 2, 2,])
        real_classes = set(np.unique(obs)) | set(np.unique(infer))

    test case 4
        num_class = 3
        obs = np.array([1, 1, 1, 1, 1,])
        infer = np.array([0, 0, 0, 0, 0,])
        real_classes = set(np.unique(obs)) | set(np.unique(infer))
    
    test case 5
        num_class = 4
        obs = np.array([0, 1, 1, 2, 2,])
        infer = np.array([0, 0, 0, 0, 0,])
        real_classes = set(np.unique(obs)) | set(np.unique(infer))

    test case 5
        num_class = 4
        obs = np.array([0, 1, 2, 2, 2,])
        infer = np.array([0, 1, 0, 0, 0,])
        real_classes = set(np.unique(obs)) | set(np.unique(infer))

    test case 6
        num_class = 3
        obs = np.array([0, 0, 0, 2, 2,])
        infer = np.array([0, 0, 0, 0, 0,])
        real_classes = set(np.unique(obs)) | set(np.unique(infer))

    test case 7
        num_class = 5
        obs = np.array([0, 0, 0, 1, 2, 2, 3, 3, 3])
        infer = np.array([1, 2, 3, 1, 2, 2, 3, 3, 3])
        real_classes = set(np.unique(obs)) | set(np.unique(infer))
    """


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


def calculate_metrics_regression(
    obs: np.ndarray = None, infer: np.ndarray = None, infer2: np.ndarray = None,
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
        len(obs) > 0 and len(infer) > 0
    ), "Error of metric_all(): true or infer length is zero"
    assert len(obs) == len(infer), "obs, infer length do not same !"

    if type(obs) != np.ndarray:
        obs = np.array(obs).squeeze()
    if type(infer) != np.ndarray:
        infer = np.array(infer).squeeze()

    if infer.ndim > 1:
        infer = infer.squeeze()
    if obs.ndim > 1:
        obs = obs.squeeze()

    result_dict = dict(
        mae=np.mean(np.abs(infer - obs)),
        mse=np.mean((infer - obs) ** 2),
        # 주의 : 1차원 인데 squeeze안되서 ** 2 하면 element-wise가 아니라,
        # N x 1 * 1 X N = N x N 으로 결과 나와버림 !!
        rmse=np.sqrt(np.mean((infer - obs) ** 2)),
        # rmse는 개별로 루트 씌우는게 아님.
        # 주의 : 1차원 인데 squeeze안되서 ** 2 하면 element-wise가 아니라,
        # N x 1 * 1 X N = N x N 으로 결과 나와버림 !!
        corr=calculate_correlation(obs, infer),
        r2=r2_score(y_true=obs, y_pred=infer),
    )

    if infer2 is not None:
        assert False, "write your elegant code here!"
        # TODO: 시계열 3종류 (gt, model_infer, model2_infer로 relative error계산하는 옵션 추가하기)

    return result_dict


def convert_dict_dtypes(input_dict: dict, cfg: OmegaConf) -> dict:
    """성분별 python int, float로 궂이 바꾸는 이유는 python 고유 데이터 타입이
    아니면, _main_for_hydra()의 OmegaConf.save에서 AttributeError뱉기 때문임.
    """
    scores_dict = {}
    for metric in input_dict:
        if "cm" in metric:  # integer values
            scores_dict[metric] = int(input_dict[metric])
        elif metric in cfg.metrics["rgrs"]:
            # 원래 None이면 and 뒤에 조건 판별하면서 에러 뜨지만,
            # short circuit 적용되어 앞에 조건식이 false면 바로 넘어가서 에러 안남.
            scores_dict[metric] = float(
                input_dict[metric].round(5)
            )  # hard coding 하긴 함...
        else:
            scores_dict[metric] = float(
                (input_dict[metric]).round(4)
            )  # hard coding 하긴 함...

    return scores_dict


# def calculate_metrics_all(
#     true: np.ndarray = None, infer: np.ndarray = None, num_class: int = 2
# ) -> dict:
#     """true, infer로 성능 계산
#     1. calculate_metrics_regression()로 regression 먼저 계산
#     2. softmax로 라벨로 바꿈
#     3. calculate_metrics_classification()로 classification 성능 계산
#     4. 1, 3결과 merge and return
#     """
#     assert not np.isnan(true).any(), "there is nan in true label !"
#     assert not np.isnan(infer).any(), "there is nan in infer label or probability !"

#     if infer.ndim == 1:  # 이미 label화가 된 경우. ml모델들이 주로 이러함.
#         score_all = calculate_metrics_regression(true=true, infer=infer)
#         score_clsf = calculate_metrics_classification(
#             obs=true, infer=infer, num_class=num_class
#         )
#     else:  # one-hot inferiction probability로 반환받은 경우. dl모델들이 주로 이러함.
#         # FIXME infer.max(axis=1)이 아니라, 해당 gt의 class label에 해당하는거의 확률값이랑 거리비교해야함.
#         score_all = calculate_metrics_regression(true=true, infer=infer.max(axis=1))
#         infer_label = np.argmax(infer, axis=1)
#         score_clsf = calculate_metrics_classification(
#             obs=true, infer=infer_label, num_class=num_class
#         )

#     regression_metrics = list(score_all.keys())
#     score_all.update(score_clsf)

#     score_all_converted = convert_dict_dtypes(score_all, regression_metrics)
#     return score_all_converted


def record_one_cv_score(
    cfg: OmegaConf,
    name: str,
    scores: dict,
    df_debug: pd.DataFrame,
    scores_cv_list: list,
    y_te: Union[pd.Series, pd.DataFrame],
    test_infer_outputs: np.ndarray,
    obs_infer_allCV: pd.DataFrame,
) -> Tuple[pd.DataFrame, list, list]:
    """k-fold cv evaluation cv별 성능 기록 함수. 성능, obs-infer pair 기록
    debug 정보 station_{infer_hour}H_cv{cv_idx}" 이름 뒤에 기록함
    """
    for_debug_record = {"name": name}
    for_debug_record.update(scores)

    df_debug = pd.concat(
        [df_debug, pd.DataFrame([for_debug_record])], ignore_index=True
    )

    # cv 별 성능 모아서 나중에 합침
    scores_cv_list.append(scores)

    # 실제 정답, 예측 라벨 기록
    if y_te.ndim > 1:
        for i in range(y_te.shape[1]):
            # pretiction name
            column_name = y_te.columns[i]

            # recorde obs
            if "reproduce" in cfg.exp_name:
                obs_infer = y_te[column_name].copy().to_frame(name=column_name + "_obs")
                # record inference result
                if cfg.merging_each_site_fashion == "row":
                    obs_infer.loc[:, f'{column_name + "_infer"}'] = test_infer_outputs[
                        :, i
                    ]
                else:
                    obs_infer.loc[
                        y_te.index, f'{column_name + "_infer"}'
                    ] = test_infer_outputs[:, i]
            else:
                obs_infer = y_te[column_name].copy().to_frame(name=column_name + "_obs")
                # record inference result
                # 중복 timestamp에도 작동하려면
                # timestamp 일일이 지정하지말고, :로 일괄처리.
                # obs_infer는 y_te복사본이라 어차피 shape과 time순서는 같을테니까.
                obs_infer.loc[:, column_name + "_infer"] = test_infer_outputs[:, i]

            obs_infer_allCV = pd.concat([obs_infer_allCV, obs_infer], axis=1)
    else:
        # classification or one point prediction
        obs_infer = y_te.copy().to_frame(name="obs")
        obs_infer.loc[y_te.index, "infer"] = test_infer_outputs

        obs_infer_allCV = pd.concat([obs_infer_allCV, obs_infer], axis=1)

    assert len(obs_infer_allCV.columns) == 2 * len(
        y_te.columns
    ), "obs, infer information was not recorded !"

    return df_debug, scores_cv_list, obs_infer_allCV


def merge_all_cv_score(
    metric_names: list, scores_3cv_list: list, cfg: OmegaConf
) -> dict:
    """k-fold cv evaluation 마무리 함수. 모든 cv별 성능 합침
    각 성분별 python int, float로 궂이 바꾸는 이유는 python 고유 데이터 타입이
    아니면, _main_for_hydra()의 OmegaConf.save에서 AttributeError뱉기 때문임.
    """
    scores_dict = {}
    for metric in metric_names:
        values = [scores_3cv_list[i][metric] for i in range(len(cfg.cv_periods))]

        if "cm" in metric:  # integer values
            scores_dict[metric] = int(sum(values))
        elif metric in cfg.metrics["rgrs"]:
            # 원래 None이면 and 뒤에 조건 판별하면서 에러 뜨지만,
            # short circuit 적용되어 앞에 조건식이 false면 바로 넘어가서 에러 안남.
            scores_dict[metric] = float(
                np.mean(values).round(cfg.metrics.rgrs_decimal_limit)
            )  # hard coding 하긴 함...
        else:
            scores_dict[metric] = float(
                np.mean(values).round(cfg.metrics.clsf_decimal_limit)
            )  # hard coding 하긴 함...

    return scores_dict


def bootstraping_eval(df, num_iter):
    """
    FIXME 다른사람 코드에서 가져온 함수
    This function samples from the testing dataset to generate a list of
    performance metrics using bootstraping method
    """
    auroc_list = []
    auprc_list = []
    for _ in range(num_iter):
        sample = df.sample(frac=1, replace=True)
        auprc, auroc = None, None
        auroc_list.append(auroc)
        auprc_list.append(auprc)
    return auprc_list, auroc_list


def computing_confidence_intervals(list_, true_value):
    """
    FIXME 다른사람 코드에서 가져온 함수
    This function calcualts the 95% Confidence Intervals
    """
    delta = true_value - list_
    list(np.sort(delta))
    delta_lower = np.percentile(delta, 97.5)
    delta_upper = np.percentile(delta, 2.5)

    upper = true_value - delta_upper
    lower = true_value - delta_lower
    # print(f"CI 95% {round(true_value, 3)} ( {round(lower, 3)} , {round(upper, 3)} )")
    return (upper, lower)


def computeAUROC(obs, infer):
    """FIXME 다른사람 코드에서 가져온 함수"""
    y_true = np.array(y_true)
    infer = np.array(infer)

    auc_scores = roc_auc_score(y_true, infer, average=None)
    ave_auc_micro = roc_auc_score(y_true, infer, average="micro")
    ave_auc_macro = roc_auc_score(y_true, infer, average="macro")
    ave_auc_weighted = roc_auc_score(y_true, infer, average="weighted")

    auprc = average_precision_score(y_true, infer, average=None)

    auc_scores = []
    auprc_scores = []
    ci_auroc = []
    ci_auprc = []
    if len(y_true.shape) == 1:
        y_true = y_true[:, None]
        infer = infer[:, None]
    for i in range(y_true.shape[1]):
        df = pd.DataFrame({"y_truth": y_true[:, i], "y_infer": infer[:, i]})

        test_auprc, test_auroc = None, None  # evaluate_new(df)
        auprc_list, auroc_list = bootstraping_eval(df, num_iter=1000)
        upper_auprc, lower_auprc = computing_confidence_intervals(
            auprc_list, test_auprc
        )
        upper_auroc, lower_auroc = computing_confidence_intervals(
            auroc_list, test_auroc
        )

        auc_scores.append(test_auroc)
        auprc_scores.append(test_auprc)

        ci_auroc.append((lower_auroc, upper_auroc))
        ci_auprc.append((lower_auprc, upper_auprc))

    auc_scores = np.array(auc_scores)
    auprc_scores = np.array(auprc_scores)

    return {
        "auc_scores": auc_scores,
        "auroc_mean": np.mean(auc_scores),
        "auprc_mean": np.mean(auprc_scores),
        "auprc_scores": auprc_scores,
        "ci_auroc": ci_auroc,
        "ci_auprc": ci_auprc,
    }


def is_improved_score(
    direction: str = "maximize", before: float = None, after: float = None
) -> bool:
    assert (before is not None) and (after is not None)

    return (direction == "maximize" and after > before) or (
        (direction == "minimize" and after < before)
    )


if __name__ == "__main__":
    ...
