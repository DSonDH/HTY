from typing import Tuple, Optional, Union

import numpy as np
import pandas as pd
import torchvision.transforms as transforms

from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset
from sklearn.preprocessing import StandardScaler
from torch.utils.data.sampler import WeightedRandomSampler
from PIL import Image


def process_obs_img_3Dreshape_or_merge(
    modality_to_use: str,
    is_using_3d_obs: bool,
    is_using_3d_img: bool,
    labeling_by_cctv_or_vis: str,
    X_obs: pd.DataFrame,
    y_obs: pd.Series,
    X_img: pd.DataFrame,
    y_img: pd.DataFrame,
) -> Tuple[Union[np.ndarray, dict], pd.Series]:
    """3D format 처리, img와 obs각각 혹은 합쳐서 최종 X, y 만들어서 반환"""

    # Caution: ==, !=는 값 자체 비교, is, is not 은 개체 비교.
    # a is None 을 쓰고, a == None 를 쓰지 말것!
    X = None
    y = None
    if modality_to_use in ["obs", "both"]:
        # extract observation data 2D and 3D
        X_obs_dummy = X_obs.filter(like="vis")
        if is_using_3d_obs:
            # transpose 2d obs -> 3d obs
            X_obs_time = X_obs.filter(like="time_")  # 22년과 다름: 쓸모없어보여서 안씀
            X_obs_except_time = X_obs[
                X_obs.columns.drop(list(X_obs.filter(regex="time_")))
            ]
            columns1 = [item.split("_")[0] for item in X_obs_except_time.columns]
            columns2 = [item.split("_")[1] for item in X_obs_except_time.columns]
            # 다시 multi-index로 만들어서 xarray가 3차원으로 인식하도록 함
            X_obs_except_time.columns = [columns1, columns2]

            X_obs_3d = np.transpose(
                X_obs_except_time.stack(dropna=False).to_xarray().to_array().values,
                [1, 2, 0],
            ).astype(np.float32)
            X_obs_3d = X_obs_3d[:, ::-1, :]  # 뒤집어야지 과거->현재 순서 됨
            # 완성된 3d 값 : 인덱스0이 가장 과거, index12가 현재임

            # error check
            nan_mask = np.isnan(X_obs_3d).any(axis=(1, 2)) | y_obs.isna().values
            assert sum(nan_mask) == 0, "이미 ml함수에서 nan제거했기 때문에, 또 nan 생기면 안됨."

            """ 작년과 다른 시간대 정보 처리
            이 특징을 쓰는 이유는, 새벽에 해무가 잘 발생하므로 
            그 시간대 정보를 주입하기 위함임

            작년 : 
                시간정보를 2d로 가지고 있어서, 특정 timepoint에 대해 
                현재 시간의 scalar값만 가짐. 이로인해 3차원 입력자료로 못넣었음
                다만 classifier로 가기 전 2d로 만드는 과정에서 concat해서 썻을 뿐,
                시계열 처리 encoder에서는 전혀 시간대 정보를 알수 없었음.
                            
            올해 : 
                다른 연구에서는 어떤 방식으로 주고 있을까? 찾아봤더니 잘 안쓰는 듯 함.
                그래서 빼기로 함.
                3D로 넣을려면  lagging 자료 만드는 함수 재활용 해야함.
                (근데 이 방식을 다른 모든 관측자료에 적용하면, 전처리 완료 자료의 
                용량이 1/13(lagging 길이) 만큼 줄겠는데 ..? 처리 시간은 몇초 늘지만)
            """
            X_obs = X_obs_3d

        if modality_to_use == "obs":
            X = X_obs.values
            y = y_obs

    if modality_to_use in ["img", "both"]:
        # extract image data 2D and 3D
        if is_using_3d_img:
            assert 0, "write your elegant code here !"

        if modality_to_use == "img":
            X = X_img.values.squeeze()
            y = y_img

        elif modality_to_use == "both":
            # img, obs both use : 중복 timepoint만 추출

            X_both_dummy = X_obs_dummy.join(X_img, how="inner")  # 교집합만 추출,
            # TODO: 교집합 아니어도 학습이 가능하다면, 추후 연구해야 함. 
            # MedFuse 논문 보니까 쓰는거 같은데 .. 그럼 해무 현업화에 몹시 좋을듯 ?
            index = X_both_dummy.index # X_img 인덱스가 엉망이어도 정렬되서 합쳐짐

            # X_obs_dummy 중 index가 어디서 뽑혔는지 알면 3d에서 추출할 수 있음.
            selected_index_from_obs = [
                X_obs_dummy.index.get_loc(item) for item in index
            ]

            # obs, img에 최종 선택된 index 적용
            X_obs_select = X_obs[selected_index_from_obs]
            X_img_select = X_img.loc[index].values.squeeze()

            # labeling rule에 따른 선택
            if labeling_by_cctv_or_vis == "cctv":
                y_both = y_img.loc[index]
            else:  # "vis"
                y_both = y_obs.loc[index]

            X = {"X_obs": X_obs_select, "X_img": X_img_select}
            y = y_both

        assert len(y.columns) == 1, "In cctv dataset, too many labels to extract !"
        y = y[y.columns[0]]  # pd.Series로 변환

    assert (X is not None) and (y is not None), "obs_img_reshape_merge failed !"

    return X, y


class Dataset_multimodal(Dataset):
    """Dataset object class.
    obs만 쓰던, img만 쓰던, 둘 다 쓰던 무조건 이 class object로 생성되도록 통일함.
    image: load as lazy loading fashion
    """

    # https://d2.naver.com/helloworld/3773258
    # 모든 데이터를 메모리에 로드하고 사용할 수 없기 때문에 반드시 학습 중간에
    # IO 로딩을 거쳐야 한다. 이 과정에서 IO 로딩 속도 문제로 병목이 발생하므로
    # IO 로딩 병렬화와 캐시 기능이 제공되어야 한다.

    # torch.utils.data.DataLoader에서 num_workers와 prefetch_factor를 사용해
    # 병렬화와 메모리 캐시에 대한 기능을 제공한다.
    # num_workers > 0 일 때 두 기능 모두 활성화된다.

    # albumentations는 numpy, opencv 기반으로 구현된 image transform 라이브러리.
    # 사용법은 torchvision.transforms과 유사하며
    # torchvision보다 약 2~15배 빠른 속도를 나타낸다.
    def __init__(
        self,
        modality_to_use: str,
        X_obs: Union[np.ndarray, None],
        X_img_path: Union[pd.Series, None],
        y: list,
        transform: Optional[object] = None,
    ):
        self.modality_to_use = modality_to_use

        # obs는 미리 메모리에 올려놓고
        if self.modality_to_use in ["obs", "both"]:
            self.X_obs = X_obs.astype(np.float32)

        # img는 lazy loading
        if self.modality_to_use in ["img", "both"]:
            self.X_img_path = X_img_path

        # FIXME:
        if True:  # FIXME: is_regressor
            self.y = y.values.astype(np.float32)
        else:
            self.y = y.values.astype(np.int64)

        self.len = self.y.shape[0]
        self.transform = transform

    def __getitem__(self, idx):
        # return 에 None 쓰면 오류떠서 0 반환함.

        if self.modality_to_use == "obs":
            return self.X_obs[idx], 0, self.y[idx], 0

        elif self.modality_to_use == "img":
            image = Image.open(self.X_img_path[idx]).convert("RGB")
            image = self.transform(image)
            return 0, image, self.y[idx], 0

        elif self.modality_to_use == "both":
            image = Image.open(self.X_img_path[idx]).convert("RGB")
            image = self.transform(image)

            # TODO: 해무예측에서는 모든 seq길이 같고, img, obs 
            # 둘 다 있어야 한다고 강제 했지만,
            # 다른 분야에서는 multimodal을 둘 중 하나의 모달리티만 있어도,
            # sequence 길이가 달라도 돌아가도록 세팅하는 듯 하다.
            # 그래서 pairs로 obs, img 둘다 있는지 bool형으로 정보를 얻고,
            # seq_lengths로 시퀀스 실제 길이 정보를 미리 뽑는 듯 함.
            
            one_sample_obs = self.X_obs[idx]
            seq_lengths = one_sample_obs.shape[1]
            pairs = (one_sample_obs is not None) and (image is not None)

            accessories = {"pairs": pairs, "seq_lengths": seq_lengths}

            return one_sample_obs, image, self.y[idx], accessories

    def __len__(self):
        return self.len


class Dataset_multimodal_img_3D(Dataset):
    """when 3d data (time sequence is alive) is used"""

    # write your elegant code here !
    ...


def apply_3d_obs_scaler(X: np.ndarray, scaler: object) -> np.ndarray:
    for i in range(X.shape[1]):
        X[:, i, :] = scaler.transform(X[:, i, :])
    return X


def getDataLoader_and_obs_scaler(
    options: OmegaConf,
    X: Union[np.ndarray, dict],
    y: pd.Series,
    train_idx: list,
    valid_idx: list,
    test_idx: list,
    num_workers: int,
    class_weight: list,
) -> tuple:
    """X_obs, y_obs, X_img, y_img로 dataloader setting."""

    """ scaler 합치는 방법에 대한 고찰 3가지
    1. 22년에는 dataloader에서 샘플링 그룹 정하는게 ml코드랑 달랐는데,
        올해에는 ml이랑 통일시킴

    2. train에서 구한 scaler를 val, test에 적용하는걸로 바꿈
    
    3. 시간별(lag 별) scaler 뽑는 방식 변경 
        : lagging0의 feature별로 뽑아서 scaler만들고 
        이를 해당 feature 의 모든 lagging에 적용
        그러면 아래 언급한 시간별로 다른 scaler가 적용되는 문제 안생김

        문제점 : lagging마다 scaler 다르게 적용되서 시계열을 구축하고 있음.
        그러면 같은 특징이라도 시간별 scaling 정도에 따라 시계열이 
        구불구불 왜곡될수도 있고, 같은 관측자룐데 시간별로 다른
        scaler를 적용하는것도 상식적이지 않음. 
    
    4. ml 과 dl scaler 통합하는건 좀 대공사니깐 미루는 중.
    """
    assert options != None
    assert len(train_idx) > 0 and len(valid_idx) > 0 and len(test_idx) > 0
    assert options.modality_to_use in [
        "obs",
        "img",
        "both",
    ], "configure modality_to_use should be one of ['obs', 'img', 'both']"

    if options.modality_to_use == "obs":
        X_tr_obs = X[train_idx]
        X_tr_img = None
        X_val_obs = X[valid_idx]
        X_val_img = None
        X_te_obs = X[test_idx]
        X_te_img = None

    elif options.modality_to_use == "img":
        X_tr_obs = None
        X_tr_img = X[train_idx]
        X_val_obs = None
        X_val_img = X[valid_idx]
        X_te_obs = None
        X_te_img = X[test_idx]

    elif options.modality_to_use == "both":
        # dictionary이므로 위 조건문이랑 다르게 처리
        X_tr_obs = X["X_obs"][train_idx]
        X_tr_img = X["X_img"][train_idx]
        X_val_obs = X["X_obs"][valid_idx]
        X_val_img = X["X_img"][valid_idx]
        X_te_obs = X["X_obs"][test_idx]
        X_te_img = X["X_img"][test_idx]

    y_tr = y[train_idx]
    y_val = y[valid_idx]
    y_te = y[test_idx]

    if options.modality_to_use in ["obs", "both"]:
        """train에서 구한 scaler를 val, test에 적용.
        1. 22년 3d obs scaling 방식과 다름
            올해는 2d면 그냥 scaling, 3d면 lag00 기준으로 scale 적용, 
            나머지 lag에 대해 lag00의 scaler를 적용
        2. 이미지는 image path string이므로 scaling 안함
        """
        scaler = StandardScaler()
        if X_tr_obs.ndim == 2:
            X_tr_obs = scaler.fit_transform(X_tr_obs)
            X_val_obs = scaler.transform(X_val_obs)
            X_te_obs = scaler.transform(X_te_obs)
        elif X_tr_obs.ndim == 3:
            scaler.fit_transform(X_tr_obs[:, -1, :])  # 0이 가장 과거
            X_tr_obs = apply_3d_obs_scaler(X_tr_obs, scaler)
            X_val_obs = apply_3d_obs_scaler(X_val_obs, scaler)
            X_te_obs = apply_3d_obs_scaler(X_te_obs, scaler)
        else:
            raise Exception(f"Unexpected X_tr_obs dimension : {X_tr_obs.ndim}")
        
        # FIXME: regressor의 경우에는 y도 scaler 적용해야함. 
        # scaler2d, scaler3d 함수로 구현해서 ml에 scaler2d적용하기


    else:
        scaler = None

    # image transform setting
    if options.modality_to_use in ["img", "both"]:
        transform_train = transforms.Compose(
            [
                # if size is an int, smaller edge of the image will be matched to this number
                transforms.Resize(options.resize_len), 
                transforms.RandomHorizontalFlip(options.hflip_proba),
                transforms.RandomRotation(options.random_rotate_angle),
                transforms.ToTensor(),  # Tensor로 바꾸고 (0~1로 normalize)
                # ToTensor는 Normalize 앞에 있어야 함.
                # Normalize 파라미터는 0~1사이 값으로 세팅함
                transforms.Normalize(options.img_mean, options.img_std),
            ]
        )
        transform_val_test = transforms.Compose(
            [
                transforms.Resize(options.resize_len),
                transforms.ToTensor(),  # Tensor로 바꾸고 (0~1로 normalize)
                transforms.Normalize(options.img_mean, options.img_std),
            ]
        )
    else:
        transform_train = None
        transform_val_test = None

    # dataset preparation
    train_ds = Dataset_multimodal(
        options.modality_to_use, X_tr_obs, X_tr_img, y_tr, transform_train
    )
    val_ds = Dataset_multimodal(
        options.modality_to_use, X_val_obs, X_val_img, y_val, transform_val_test
    )
    test_ds = Dataset_multimodal(
        options.modality_to_use, X_te_obs, X_te_img, y_te, transform_val_test
    )

    # multiclass weightedsampler
    weight_for_sampler = np.array([class_weight[i] for i in y_tr], dtype=np.float32)
    """
    weight의 의미가 ml, dl 다름
        ml : tree 분기에 class weight를 주는 의미. label 0인 개체 weight 덜주기
            (간접적으로 1가중치 주는것임)
        dl : 
            1. 클래스 별 loss weight: 1을 틀리면 cost팍팍주기 (hparam으로 조절)
            2. 클래스 1인 개체 더 많이 뽑기 : WeightedRandomSampler로 
               항 별로 정해질 값으로 조절됨
               즉, ml보다 class imbalance 두배로 신경쓰긴 함. 오버피팅 조심할것!
    """

    # dataloader preparation
    train_loader = DataLoader(
        train_ds,
        sampler=WeightedRandomSampler(
            weight_for_sampler, len(weight_for_sampler), replacement=True
        ),
        # 두번째 인자만큼 sampling을 해서 뽑힌 아이의 index를반환.
        batch_size=options.batch_size,
        # shuffle=True,  # 위에 sampler가 알아서 shuffle 해줌.
        drop_last=True,
        persistent_workers=True,  # 켜놔야 좀더 빠름
        pin_memory=True,  # 켜놔야 좀더 빠름
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=options.batch_size,
        shuffle=True,
        persistent_workers=True,
        pin_memory=True,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=options.batch_size,
        shuffle=False,
        persistent_workers=True,
        pin_memory=True,
        num_workers=num_workers,
    )

    assert (
        (train_loader is not None)
        and (val_loader is not None)
        and (test_loader is not None)
    ), "deep learing preprocessing output have some problems !"

    return train_loader, val_loader, test_loader, scaler
