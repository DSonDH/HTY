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
            num_blocks: Number of GFC-GNN blocks in a layer.
            c_out: Number of output channels.
            gnn_blocks: List of GNN blocks.
            scaler: Convolutional layer for scaling input.
            group_concatenate: Convolutional layer for concatenating groups.
        """
        self.seq_len = cfg.seq_len
        self.pred_len = cfg.pred_len
        self.num_blocks = cfg.num_blocks
        self.c_out = cfg.num_outputs
        self.z = cfg.z
        self.d_model = cfg.d_model
        self.graph_node_dim = cfg.graph_node_dim

        self.gnn_blocks = nn.ModuleList()
        for i in range(self.num_blocks):
            self.gnn_blocks.append(
                GNNBlock(
                    self.c_out, self.d_model, self.z, graph_node_dim=self.graph_node_dim
                )
            )

        # 논문에서 reference달면서 제안한 learnable scaler로 conv2d를 사용함
        self.scaler = nn.Conv2d(1, self.z, (1, 1))
        self.group_concatenate = nn.Conv2d(self.z, self.d_model, (1, self.d_model))

    # (B, N, d_model)
    def forward(self, x, static_adj):
        out = x.unsqueeze(1)
        # (B, z, N, d_model)
        out = self.scaler(out)

        for i in range(self.num_blocks):
            out = self.gnn_blocks[i](out, static_adj)

        out = self.group_concatenate(out).squeeze(-1)
        out = out.transpose(2, 1)
        out = out + x

        return out


class Model(nn.Module):
    def __init__(self, cfg):
        super(Model, self).__init__()

        self.cfg = cfg
        # self.task_name = cfg.task_name
        self.seq_len = cfg.seq_len
        self.label_len = cfg.label_len
        self.pred_len = cfg.pred_len
        self.device = cfg.device
        self.c_out = cfg.num_outputs
        self.use_norm = cfg.use_norm

        self.static_adj = None
        if cfg.adj_path != None:
            try:
                with open(cfg.adj_path, "rb") as f:
                    self.static_adj = torch.tensor(pickle.load(f)).to(self.device)
            except Exception as e:
                print(e)
                return

        self.enc_embedding = DataEmbedding_GNN(
            cfg.seq_len, cfg.d_model, cfg.embed, cfg.freq, self.c_out, cfg.dropout
        )
        self.layer = cfg.e_layers
        self.model = nn.ModuleList(
            [GNNLayer(cfg) for _ in range(cfg.e_layers)],
        )
        self.layer_norm = nn.LayerNorm(cfg.d_model)

        # self.predict_linear = nn.Linear(self.seq_len, self.pred_len + self.seq_len)
        self.projection = nn.Linear(cfg.d_model, cfg.pred_len, bias=True)
        # self.seq2pred = Predict(
        #     cfg.individual, cfg.c_out, cfg.seq_len, cfg.pred_len, cfg.dropout
        # )

        # self.times = 0
        # self.dtw_distance = torch.zeros((self.c_out, self.c_out))

    def forward(
        self,
        x_enc,
        x_mark_enc=None,
        x_dec=None,
        x_mark_dec=None,
        nan_mask=None,
        accessory=None,
    ):
        # Normalization from Non-stationary Transformer.
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(
                torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5
            )
            x_enc /= stdev

        x_mark_colNames = [item[0] for item in accessory["x_mark_colNames"]]

        enc_out = self.enc_embedding(x_enc, x_mark_enc, x_mark_colNames=x_mark_colNames)

        # encoder
        for i in range(self.layer):
            enc_out = self.layer_norm(self.model[i](enc_out, self.static_adj))

        # decoder
        # out (B, N, d_model)
        dec_out = self.projection(enc_out)
        dec_out = dec_out.transpose(2, 1)[:, :, : self.c_out]
        # dec_out = self.seq2pred(dec_out.transpose(1, 2)).transpose(1, 2)

        # post-processing
        # De-Normalization from Non-stationary Transformer
        if self.use_norm:
            dec_out = dec_out * (
                stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            )
            dec_out = dec_out + (
                means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            )

        return dec_out[:, -self.pred_len :, :]
