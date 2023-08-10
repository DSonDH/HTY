from typing import List
import os
import numpy as np
import torch.nn as nn

import torch
from torch import optim
from utils import DotDict


def save_model(epoch: int, lr: float, model: object, save_path: str) -> None:
    torch.save({"epoch": epoch, "lr": lr, "model": model.state_dict()}, save_path)
    print("saved model in ", save_path)


def load_model(model, file_name):
    if not os.path.exists(file_name):
        print(f'{file_name} do not exist!!! We cannot load that model\n\n')
        return
        
    with open(file_name, 'rb') as f:
        checkpoint = torch.load(f, map_location=lambda storage, loc: storage)
        print('This model was trained for {} epochs'.format(
            checkpoint['epoch']))
        model.load_state_dict(checkpoint['model'])
        epoch = checkpoint['epoch']
        lr = checkpoint['lr']
        print('loaded the model...', file_name,
              'now lr:', lr, 'now epoch:', epoch)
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
                    output_num_instances, *list(pred.size()[1:]),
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
