__all__ = ["PatchTST"]

# Cell
from typing import Callable, Optional
from torch import nn
from torch import Tensor

from src.model.layers.PatchTST_backbone import PatchTST_backbone
from src.model.layers.PatchTST_layers import series_decomp


class Model(nn.Module):
    def __init__(
        self,
        configs,
        max_seq_len: Optional[int] = 1024,
        d_k: Optional[int] = None,
        d_v: Optional[int] = None,
        norm: str = "BatchNorm",
        # attn_dropout: float = 0.0,
        act: str = "gelu",
        key_padding_mask: bool = "auto",
        padding_var: Optional[int] = None,
        attn_mask: Optional[Tensor] = None,
        res_attention: bool = True,
        pre_norm: bool = False,
        store_attn: bool = False,
        pe: str = "zeros",
        learn_pe: bool = True,
        is_selfsupervised: bool = False,
        verbose: bool = False,
        abstract_nvars: str = None,
        **kwargs
    ):

        super().__init__()

        # load parameters
        c_in = configs.enc_in
        context_window = configs.seq_len
        target_window = configs.pred_len

        n_layers = configs.e_layers
        n_heads = configs.n_heads
        d_model = configs.d_model
        d_ff = configs.d_ff
        dropout = configs.dropout
        head_dropout = configs.head_dropout
        attn_dropout = configs.attn_dropout

        individual = configs.individual

        patch_len = configs.patch_len
        stride = configs.stride
        padding_patch = configs.padding_patch

        revin = configs.revin
        affine = configs.affine
        subtract_last = configs.subtract_last

        decomposition = configs.decomposition
        kernel_size = configs.kernel_size
        abstract_nvars = configs.abstract_nvars

        if configs.is_selfsupervised is not None:
            is_selfsupervised = configs.is_selfsupervised
            mask_ratio = configs.mask_ratio

        # model
        self.decomposition = decomposition
        if self.decomposition:
            self.decomp_module = series_decomp(kernel_size)
            self.model_trend = PatchTST_backbone(
                c_in=c_in,
                context_window=context_window,
                target_window=target_window,
                patch_len=patch_len,
                stride=stride,
                max_seq_len=max_seq_len,
                n_layers=n_layers,
                d_model=d_model,
                n_heads=n_heads,
                d_k=d_k,
                d_v=d_v,
                d_ff=d_ff,
                norm=norm,
                attn_dropout=attn_dropout,
                dropout=dropout,
                act=act,
                key_padding_mask=key_padding_mask,
                padding_var=padding_var,
                attn_mask=attn_mask,
                res_attention=res_attention,
                pre_norm=pre_norm,
                store_attn=store_attn,
                pe=pe,
                learn_pe=learn_pe,
                padding_patch=padding_patch,
                individual=individual,
                revin=revin,
                affine=affine,
                subtract_last=subtract_last,
                verbose=verbose,
                abstract_nvars=abstract_nvars,  # FIXME
                is_selfsupervised=is_selfsupervised,
                mask_ratio=mask_ratio,
                **kwargs
            )
            self.model_res = PatchTST_backbone(
                c_in=c_in,
                context_window=context_window,
                target_window=target_window,
                patch_len=patch_len,
                stride=stride,
                max_seq_len=max_seq_len,
                n_layers=n_layers,
                d_model=d_model,
                n_heads=n_heads,
                d_k=d_k,
                d_v=d_v,
                d_ff=d_ff,
                norm=norm,
                attn_dropout=attn_dropout,
                dropout=dropout,
                act=act,
                key_padding_mask=key_padding_mask,
                padding_var=padding_var,
                attn_mask=attn_mask,
                res_attention=res_attention,
                pre_norm=pre_norm,
                store_attn=store_attn,
                pe=pe,
                learn_pe=learn_pe,
                head_dropout=head_dropout,
                padding_patch=padding_patch,
                individual=individual,
                revin=revin,
                affine=affine,
                subtract_last=subtract_last,
                verbose=verbose,
                abstract_nvars=abstract_nvars,  # FIXME
                is_selfsupervised=is_selfsupervised,
                mask_ratio=mask_ratio,
                **kwargs
            )
        else:
            self.model = PatchTST_backbone(
                c_in=c_in,
                context_window=context_window,
                target_window=target_window,
                patch_len=patch_len,
                stride=stride,
                max_seq_len=max_seq_len,
                n_layers=n_layers,
                d_model=d_model,
                n_heads=n_heads,
                d_k=d_k,
                d_v=d_v,
                d_ff=d_ff,
                norm=norm,
                attn_dropout=attn_dropout,
                dropout=dropout,
                act=act,
                key_padding_mask=key_padding_mask,
                padding_var=padding_var,
                attn_mask=attn_mask,
                res_attention=res_attention,
                pre_norm=pre_norm,
                store_attn=store_attn,
                pe=pe,
                learn_pe=learn_pe,
                head_dropout=head_dropout,
                padding_patch=padding_patch,
                individual=individual,
                revin=revin,
                affine=affine,
                subtract_last=subtract_last,
                verbose=verbose,
                abstract_nvars=abstract_nvars,  # FIXME
                is_selfsupervised=is_selfsupervised,
                mask_ratio=mask_ratio,
                **kwargs
            )

    def forward(self, x):  # x: [Batch, Input length, Channel]
        if self.decomposition:
            res_init, trend_init = self.decomp_module(x)
            res_init, trend_init = res_init.permute(0, 2, 1), trend_init.permute(
                0, 2, 1
            )  # x: [Batch, Channel, Input length]
            res = self.model_res(res_init)
            trend = self.model_trend(trend_init)
            x = res + trend
            x = x.permute(0, 2, 1)  # x: [Batch, Input length, Channel]
        else:
            x = x.permute(0, 2, 1)  # x: [Batch, Channel, Input length]
            x = self.model(x)

            if self.model.is_selfsupervised:
                self.y_ssl_oneBatch = self.model.y_ssl_oneBatch

            x.shape  # bs x num_patch x n_vars x patch_len
            
            sdkfjsdf
            series_decompasf
            # TODO:FIXME: SSL일때 output은 3d가 아니라 4d이니깐 shape 관련 조건문 다르게 처리해야함
            # output 받아서 loss계산 잘 되는지 확인하고
            # SSL 학습 for loop이랑 finetuning for loop을 어떻게 구분할건지 고민해야함
            # fine tuning loop는 원래논문에서 earlystop같은 복잡한 기법들 적용했는지 살펴보기
            # 프로그래밍을 어떤 컨셉으로 추상화했는지 살펴보는것도 재밌을듯

            x = x.permute(0, 2, 1)  # x: [Batch, Input length, Channel]

        return x
