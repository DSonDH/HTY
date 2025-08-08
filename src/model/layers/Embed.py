__all__ = ["PositionalEncoding", "SinCosPosEncoding", "positional_encoding"]

# Cell

import torch
from torch import nn
import math


# Cell
def PositionalEncoding(q_len, d_model, normalize=True):
    pe = torch.zeros(q_len, d_model)
    position = torch.arange(0, q_len).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    if normalize:
        pe = pe - pe.mean()
        pe = pe / (pe.std() * 10)
    return pe


SinCosPosEncoding = PositionalEncoding


def positional_encoding(pe, learn_pe, q_len, d_model):
    # Positional encoding
    if pe == None:
        W_pos = torch.empty(
            (q_len, d_model)
        )  # pe = None and learn_pe = False can be used to measure impact of pe
        nn.init.uniform_(W_pos, -0.02, 0.02)
        learn_pe = False
    elif pe == "zero":
        W_pos = torch.empty((q_len, 1))
        nn.init.uniform_(W_pos, -0.02, 0.02)
    elif pe == "zeros":
        W_pos = torch.empty((q_len, d_model))
        nn.init.uniform_(W_pos, -0.02, 0.02)
    elif pe == "normal" or pe == "gauss":
        W_pos = torch.zeros((q_len, 1))
        torch.nn.init.normal_(W_pos, mean=0.0, std=0.1)
    elif pe == "uniform":
        W_pos = torch.zeros((q_len, 1))
        nn.init.uniform_(W_pos, a=0.0, b=0.1)
    elif pe == "sincos":
        W_pos = PositionalEncoding(q_len, d_model, normalize=True)
    else:
        raise ValueError(
            f"{pe} is not a valid pe (positional encoder. Available types: 'gauss'=='normal', \
        'zeros', 'zero', uniform', 'sincos', None.)"
        )
    return nn.Parameter(W_pos, requires_grad=learn_pe)


class PositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEmbedding, self).__init__()
        # Compute the positional encodings once in log space.
        pe = torch.zeros(max_len, d_model).float()
        pe.require_grad = False

        position = torch.arange(0, max_len).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        ).exp()

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return self.pe[:, : x.size(1)]


class TokenEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(TokenEmbedding, self).__init__()
        padding = 1 if torch.__version__ >= "1.5.0" else 2
        self.tokenConv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=padding,
            padding_mode="circular",
            bias=False,
        )
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_in", nonlinearity="leaky_relu"
                )

    def forward(self, x):
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class FixedEmbedding(nn.Module):
    def __init__(self, c_in, d_model):
        super(FixedEmbedding, self).__init__()

        w = torch.zeros(c_in, d_model).float()
        w.require_grad = False

        position = torch.arange(0, c_in).float().unsqueeze(1)
        div_term = (
            torch.arange(0, d_model, 2).float() * -(math.log(10000.0) / d_model)
        ).exp()

        w[:, 0::2] = torch.sin(position * div_term)
        w[:, 1::2] = torch.cos(position * div_term)

        self.emb = nn.Embedding(c_in, d_model)
        self.emb.weight = nn.Parameter(w, requires_grad=False)

    def forward(self, x):
        return self.emb(x).detach()


class TemporalEmbedding(nn.Module):
    def __init__(self, d_model, embed_type="fixed", freq="h"):
        super(TemporalEmbedding, self).__init__()

        minute_size = 4
        hour_size = 24
        weekday_size = 7
        day_size = 32
        month_size = 13

        Embed = FixedEmbedding if embed_type == "fixed" else nn.Embedding
        if freq == "t":
            self.minute_embed = Embed(minute_size, d_model)
        self.hour_embed = Embed(hour_size, d_model)
        self.weekday_embed = Embed(weekday_size, d_model)
        self.day_embed = Embed(day_size, d_model)
        self.month_embed = Embed(month_size, d_model)

    def forward(self, x):
        x = x.long()
        minute_x = (
            self.minute_embed(x[:, :, 4]) if hasattr(self, "minute_embed") else 0.0
        )
        hour_x = self.hour_embed(x[:, :, 3])
        weekday_x = self.weekday_embed(x[:, :, 2])
        day_x = self.day_embed(x[:, :, 1])
        month_x = self.month_embed(x[:, :, 0])

        return hour_x + weekday_x + day_x + month_x + minute_x


class TimeFeatureEmbedding(nn.Module):
    def __init__(self, d_model, embed_type="timeF", freq="h"):
        super(TimeFeatureEmbedding, self).__init__()

        freq_map = {"h": 4, "t": 5, "s": 6, "m": 1, "a": 1, "w": 2, "d": 3, "b": 3}
        d_inp = freq_map[freq]
        self.embed = nn.Linear(d_inp, d_model, bias=False)

    def forward(self, x):
        return self.embed(x)


class DataEmbedding(nn.Module):
    def __init__(self, c_in, d_model, embed_type="fixed", freq="h", dropout=0.1):
        super(DataEmbedding, self).__init__()

        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.temporal_embedding = (
            TemporalEmbedding(d_model=d_model, embed_type=embed_type, freq=freq)
            if embed_type != "timeF"
            else TimeFeatureEmbedding(d_model=d_model, embed_type=embed_type, freq=freq)
        )
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        if x_mark is None:
            x = self.value_embedding(x) + self.position_embedding(x)
        else:
            x = (
                self.value_embedding(x)
                + self.temporal_embedding(x_mark)
                + self.position_embedding(x)
            )
        return self.dropout(x)


class DataEmbedding_inverted(nn.Module):
    def __init__(self, c_in, d_model, embed_type="fixed", freq="h", dropout=0.1):
        super(DataEmbedding_inverted, self).__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        x = x.permute(0, 2, 1)
        # x: [Batch Variate Time]
        if x_mark is None:
            x = self.value_embedding(x)
        else:
            x = self.value_embedding(torch.cat([x, x_mark.permute(0, 2, 1)], 1))
        # x: [Batch Variate d_model]
        return self.dropout(x)


class DataEmbedding_wo_pos(nn.Module):
    def __init__(self, c_in, d_model, embed_type="fixed", freq="h", dropout=0.1):
        super(DataEmbedding_wo_pos, self).__init__()

        self.value_embedding = TokenEmbedding(c_in=c_in, d_model=d_model)
        self.position_embedding = PositionalEmbedding(d_model=d_model)
        self.temporal_embedding = (
            TemporalEmbedding(d_model=d_model, embed_type=embed_type, freq=freq)
            if embed_type != "timeF"
            else TimeFeatureEmbedding(d_model=d_model, embed_type=embed_type, freq=freq)
        )
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        if x_mark is None:
            x = self.value_embedding(x)
        else:
            x = self.value_embedding(x) + self.temporal_embedding(x_mark)
        return self.dropout(x)


class PatchEmbedding(nn.Module):
    def __init__(self, d_model, patch_len, stride, padding, dropout):
        super(PatchEmbedding, self).__init__()
        # Patching
        self.patch_len = patch_len
        self.stride = stride
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))

        # Backbone, Input encoding: projection of feature vectors onto a d-dim vector space
        self.value_embedding = nn.Linear(patch_len, d_model, bias=False)

        # Positional embedding
        self.position_embedding = PositionalEmbedding(d_model)

        # Residual dropout
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # do patching
        n_vars = x.shape[1]
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        # Input encoding
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x), n_vars


class Deform_Temporal_Embedding(nn.Module):
    def __init__(self, d_inp, d_model, embed_type="fixed", freq="h", dropout=0.1):
        super(Deform_Temporal_Embedding, self).__init__()

        self.value_embedding = nn.Linear(d_inp, d_model, bias=False)
        self.position_embedding = PositionalEmbedding(d_model)

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        x = self.value_embedding(x) + self.position_embedding(x)
        return self.dropout(x)


class Local_Temporal_Embedding(nn.Module):
    def __init__(self, d_inp, d_model, padding, sub_groups=8, dropout=0.1):
        super(Local_Temporal_Embedding, self).__init__()

        d_out = (
            d_model // sub_groups
            if d_model % sub_groups == 0
            else d_model // sub_groups + 1
        )
        self.sub_seqlen = d_inp
        self.padding_patch_layer = nn.ReplicationPad1d((0, padding))
        self.value_embedding = nn.Linear(d_inp, d_out, bias=False)

        self.position_embedding = PositionalEmbedding(d_model)
        self.dropout = nn.Dropout(p=dropout)
        self.d_model = d_model

    def forward(self, x):
        # The in_channel is still fully conv with the out channel
        # the number of output channels (out_channels) determines
        # the number of filters applied to the input, and each filter
        # processes the input across all input channels
        B, L, C = x.shape
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.sub_seqlen, step=self.sub_seqlen)

        # b l g c -> (b g) l c
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(-1, x.shape[2], x.shape[3])

        # x = x.permute(0, 2, 1)
        x = self.value_embedding(x)
        # .permute(0, 2, 1)

        # x = rearrange(x, "(b g) l c -> b l (g c)", b=B)[:, :, : self.d_model]
        x = x.reshape(B, x.shape[0] // B, x.shape[1], x.shape[2])
        x = x.permute(0, 2, 1, 3)
        x = x.reshape(x.shape[0], x.shape[1], -1)[:, :, : self.d_model]

        x = x + self.position_embedding(x)
        return self.dropout(x)


class DataEmbedding_GNN(nn.Module):
    def __init__(
        self, c_in, d_model, embed_type="fixed", freq="h", num_nodes=7, dropout=0.1
    ):
        super(DataEmbedding_GNN, self).__init__()
        self.d_model = d_model
        self.value_embedding = nn.Linear(c_in, d_model)
        self.dropout = nn.Dropout(p=dropout)

        # spatial embeddings
        self.node_emb = nn.Parameter(torch.empty(num_nodes, self.d_model))
        nn.init.xavier_uniform_(self.node_emb)
        self.hour_embed = nn.Parameter(torch.empty(24, d_model))
        nn.init.xavier_uniform_(self.hour_embed)
        self.day_embed = nn.Parameter(torch.empty(7, d_model))
        nn.init.xavier_uniform_(self.day_embed)

    def forward(self, x, x_mark, x_mark_colNames=None):
        x = x.permute(0, 2, 1)
        # x: [Batch Variate Time]
        B, N, T = x.shape

        node_emb = self.node_emb.unsqueeze(0).expand(B, -1, -1)

        # _, _, f = x_mark.shape
        x = self.value_embedding(x) + node_emb

        if x_mark is not None:
            # 차라리 for loop으로 x_mark모든 embed를 더하는게 나을...려나? 말이 되는건가?
            # HourOfDay, DayOfWeek, DayOfMonth, DayOfYear
            x_mark_colNames
            idx_col1 = x_mark_colNames.index("HourOfDay")
            idx_col2 = x_mark_colNames.index("DayOfWeek")

            # 다른 논문에선 class FixedEmbedding 같은 일반적인 encoder를 시/주/일/월 별로 추출해서 더해줌.
            # 여기 논문에서만 특이하게 enrich node embedding할려고 추가했음.
            # ablation study결과로 개선율 5% 미만이지만 개선은 됬다고 주장함.
            # TODO FIXME 왜 LongTensor로 변환해서 다 0으로 날려버리는지 더더더모르겠음

            # FIXME 그래서 아래처럼 시간 인덱스를 추출할 수 있도록 복원하는 코드를 더함.
            hour_index = (
                ((x_mark[:, :, idx_col1] + 0.5) * 23).round().long()
            )  # shape: [B, T]
            hour_embed = self.hour_embed[
                (hour_index.unsqueeze(-1).expand(-1, -1, N)[:, -1, :])
                # [:, -1, :]를 한 이유는, lag00 (현재) 기준으로 시간정보를 줄려고
            ]

            day_index = (
                ((x_mark[:, :, idx_col2] + 0.5) * 6).round().long()
            )  # shape: [B, T]
            day_embed = self.day_embed[
                (day_index.unsqueeze(-1).expand(-1, -1, N)[:, -1, :])
            ]

            # x_mark: # B x T x num_feat
            # hour_index : B x T
            # self.hour_embed : 24 x d_model
            # hour_embed : B x N x d_model

            # hour_embed = self.hour_embed[
            #     (
            #         x_mark[:, :, idx_col1]
            #         .unsqueeze(-1)
            #         .expand(-1, -1, N)[:, -1, :]
            #         .type(torch.LongTensor)
            #     )  #
            # ]

            # day_embed = self.day_embed[
            #     (
            #         x_mark[:, :, idx_col2]
            #         .unsqueeze(-1)
            #         .expand(-1, -1, N)[:, -1, :]
            #         .type(torch.LongTensor)
            #     )
            # ]
            x += hour_embed + day_embed

        # x: [Batch Variate d_model]
        return self.dropout(x)
