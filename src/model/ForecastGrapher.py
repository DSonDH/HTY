import torch
import torch.nn as nn
import pickle
from src.model.layers.Embed import DataEmbedding_GNN
from src.model.layers.ForecastGrapher_Block import GNNBlock, Predict


class GNNLayer(nn.Module):
    def __init__(self, cfg):
        super(GNNLayer, self).__init__()
        """ GNN Layer for ForecastGrapher model.
        Args:
            configs: Configuration object containing model parameters.
        Attributes:
            seq_len: Length of the input sequence.
            pred_len: Length of the prediction sequence.
            k: ??? FIXME:
            c_out: Number of output channels.
            gnn_blocks: List of GNN blocks.
            scaler: Convolutional layer for scaling input.
            group_concatenate: Convolutional layer for concatenating groups.
        """
        self.seq_len = cfg.seq_len
        self.pred_len = cfg.pred_len
        self.k = cfg.k
        self.c_out = cfg.num_outputs

        self.gnn_blocks = nn.ModuleList()
        for i in range(self.k):
            self.gnn_blocks.append(
                GNNBlock(
                    cfg.c_out,
                    cfg.d_model,
                    cfg.z,
                    cfg.gcn_depth,
                    cfg.dropout,
                    cfg.propalpha,
                    cfg.seq_len,
                    cfg.node_dim,
                )
            )

        self.scaler = nn.Conv2d(1, cfg.z, (1, 1))
        self.group_concatenate = nn.Conv2d(cfg.z, cfg.d_model, (1, cfg.d_model))

    # (B, N, d_model)
    def forward(self, x, static_adj):
        out = x.unsqueeze(1)
        # (B, z, N, d_model)
        out = self.scaler(out)
        for i in range(self.k):
            out = self.gnn_blocks[i](out, static_adj)

        out = self.group_concatenate(out).squeeze(-1)
        out = out.transpose(2, 1)
        out = out + x

        return out


class Model(nn.Module):
    def __init__(self, cfg):
        super(Model, self).__init__()

        # TODO:FIXME: model parameter config에 설정하기
        # model 추가하면서 하드코딩해야되는 부분 줄이는 방법 고민해보기 (1시간)

        self.cfg = cfg
        # self.task_name = cfg.task_name
        self.seq_len = cfg.seq_len
        self.label_len = cfg.label_len
        self.pred_len = cfg.pred_len
        self.device = cfg.device
        self.c_out = cfg.num_outputs
        self.use_norm = cfg.use_norm

        self.static_adj = None  # FIXME: 이거의 쓰임새는?
        if cfg.adj_path != None:
            try:
                with open(cfg.adj_path, "rb") as f:
                    self.static_adj = torch.tensor(pickle.load(f)).to(self.device)
            except Exception as e:
                print(e)
                return

        self.model = nn.ModuleList([GNNLayer(cfg) for _ in range(cfg.e_layers)])
        self.enc_embedding = DataEmbedding_GNN(
            cfg.seq_len, cfg.d_model, cfg.embed, cfg.freq, self.c_out, cfg.dropout
        )
        self.layer = cfg.e_layers
        self.layer_norm = nn.LayerNorm(cfg.d_model)
        self.predict_linear = nn.Linear(self.seq_len, self.pred_len + self.seq_len)
        self.projection = nn.Linear(cfg.d_model, cfg.pred_len, bias=True)
        self.seq2pred = Predict(
            cfg.individual, cfg.c_out, cfg.seq_len, cfg.pred_len, cfg.dropout
        )

        # self.times = 0
        # self.dtw_distance = torch.zeros((self.c_out, self.c_out))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        # Normalization from Non-stationary Transformer.
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(
                torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5
            )
            x_enc /= stdev

        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        for i in range(self.layer):
            enc_out = self.layer_norm(self.model[i](enc_out, self.static_adj))

        # out (B, N, d_model)
        dec_out = self.projection(enc_out)
        dec_out = dec_out.transpose(2, 1)[:, :, : self.c_out]
        # dec_out = self.seq2pred(dec_out.transpose(1, 2)).transpose(1, 2)

        # De-Normalization from Non-stationary Transformer
        if self.use_norm:
            dec_out = dec_out * (
                stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            )
            dec_out = dec_out + (
                means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            )

        return dec_out[:, -self.pred_len :, :]
