"""Gated decoder with the reference attention scaling."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .ResidualNorm import ResidualNorm
import math


class TSPModel(nn.Module):

    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        self.mode = model_params['mode']
        self.decoder = TSP_Decoder(**model_params)

    @property
    def device(self):
        return next(self.parameters()).device

    def forward(self, state, selected_node_list, solution, current_step, repair=False):
        data = state if torch.is_tensor(state) else state.data
        attention_size = None if repair else data.size(1)
        probs = self.decoder(data, selected_node_list, attention_size)
        selected = probs.argmax(dim=1)
        return selected, probs, 1, selected


class TSP_Decoder(nn.Module):

    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        encoder_layer_num = self.model_params['decoder_layer_num']
        self.embedding_first_node = nn.Linear(embedding_dim, embedding_dim, bias=True)
        self.embedding_last_node = nn.Linear(embedding_dim, embedding_dim, bias=True)
        self.layers = nn.ModuleList(
            [DecoderLayer(**model_params) for _ in range(encoder_layer_num)]
        )
        self.Linear_final = nn.Linear(embedding_dim, 1, bias=True)
        self.embedding = nn.Linear(2, embedding_dim, bias=True)

    @property
    def device(self):
        return next(self.parameters()).device

    def _get_new_data(self, data, selected_node_list, prob_size, B_V):
        new_list = torch.arange(prob_size, device=self.device)[None, :].repeat(B_V, 1)
        new_list_len = prob_size - selected_node_list.shape[1]
        index_2 = selected_node_list.type(torch.long)
        index_1 = torch.arange(B_V, dtype=torch.long, device=self.device)[
            :, None
        ].expand(B_V, index_2.shape[1])
        new_list[index_1, index_2] = -2
        unselect_list = new_list[torch.gt(new_list, -1)].view(B_V, new_list_len)
        new_data = data
        emb_dim = data.shape[-1]
        new_data_len = new_list_len
        index_2_ = unselect_list.repeat_interleave(repeats=emb_dim, dim=1)
        index_1_ = torch.arange(B_V, dtype=torch.long, device=self.device)[
            :, None
        ].expand(B_V, index_2_.shape[1])
        index_3_ = torch.arange(emb_dim, device=self.device)[None, :].repeat(
            repeats=(B_V, new_data_len)
        )
        new_data_ = new_data[index_1_, index_2_, index_3_].view(
            B_V, new_data_len, emb_dim
        )
        return new_data_

    def _get_encoding(self, encoded_nodes, node_index_to_pick):
        batch_size = node_index_to_pick.size(0)
        pomo_size = node_index_to_pick.size(1)
        embedding_dim = encoded_nodes.size(2)
        gathering_index = node_index_to_pick[:, :, None].expand(
            batch_size, pomo_size, embedding_dim
        )
        picked_nodes = encoded_nodes.gather(dim=1, index=gathering_index)
        return picked_nodes

    def forward(self, data, selected_node_list, nte):
        batch_size_V = data.shape[0]
        problem_size = data.shape[1]
        new_data = data
        left_node_coor = self._get_new_data(
            new_data, selected_node_list, problem_size, batch_size_V
        )
        left_node_num = left_node_coor.shape[1]
        first_and_last_node = self._get_encoding(
            new_data, selected_node_list[:, [0, -1]]
        )
        first_node_coor = first_and_last_node[:, [0]]
        last_node_coor = first_and_last_node[:, [1]]
        all_nodes_coor = torch.cat(
            (first_node_coor, left_node_coor, last_node_coor), dim=1
        )
        encoded_nodes = self.embedding(all_nodes_coor)
        first_node_embed = encoded_nodes[:, [0], :]
        last_node_embed = encoded_nodes[:, [-1], :]
        left_encoded_node = encoded_nodes[:, 1:-1, :]
        embedded_first_node_ = self.embedding_first_node(first_node_embed)
        embedded_last_node_ = self.embedding_last_node(last_node_embed)
        out = torch.cat(
            (embedded_first_node_, left_encoded_node, embedded_last_node_), dim=1
        )
        for layer in self.layers:
            out = layer(out, nte)
        out = self.Linear_final(out).squeeze(-1)
        out[:, [0, -1]] = out[:, [0, -1]] + float('-inf')
        props = F.softmax(out, dim=-1)
        props = props[:, 1:-1]
        unselected_mask = torch.ones(
            (batch_size_V, problem_size), dtype=torch.bool, device=self.device
        )
        unselected_mask.scatter_(1, selected_node_list.long(), False)
        candidates = torch.arange(problem_size, device=self.device).expand(
            batch_size_V, -1
        )
        candidates = candidates[unselected_mask].view(batch_size_V, left_node_num)
        probabilities = torch.zeros(batch_size_V, problem_size, device=self.device)
        probabilities.scatter_(1, candidates, props)
        return probabilities


class DecoderLayer(nn.Module):

    def __init__(self, **model_params):
        super().__init__()
        self.model_params = model_params
        embedding_dim = self.model_params['embedding_dim']
        head_num = self.model_params['head_num']
        qkv_dim = self.model_params['qkv_dim']
        dropout = self.model_params['dropout']
        batchnorm = self.model_params['batchnorm']
        self.rezero_norm = self.model_params['rezero_norm']
        self.ntr = 100
        self.Wq = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wk = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.Wv = nn.Linear(embedding_dim, head_num * qkv_dim, bias=False)
        self.multi_head_combine = nn.Linear(head_num * qkv_dim, embedding_dim)
        self.g_proj = nn.Linear(embedding_dim, embedding_dim, bias=True)
        self.feedForward = Feed_Forward_Module(**model_params)
        if self.rezero_norm:
            self.res_norm1 = ResidualNorm(embedding_dim, dropout, batchnorm)
            self.res_norm2 = ResidualNorm(embedding_dim, dropout, batchnorm)

    def forward(self, input1, nte):
        head_num = self.model_params['head_num']
        self.nte = nte
        gate_values = torch.sigmoid(self.g_proj(input1))
        q = reshape_by_heads(self.Wq(input1), head_num=head_num)
        k = reshape_by_heads(self.Wk(input1), head_num=head_num)
        v = reshape_by_heads(self.Wv(input1), head_num=head_num)
        out_concat = multi_head_attention(q, k, v, self.nte, self.ntr)
        gated_out_concat = out_concat * gate_values
        multi_head_out = self.multi_head_combine(gated_out_concat)
        if self.rezero_norm:
            out1 = self.res_norm1(input1, multi_head_out)
            out2 = self.feedForward(out1)
            out3 = self.res_norm2(out1, out2)
        else:
            out1 = input1 + multi_head_out
            out2 = self.feedForward(out1)
            out3 = out1 + out2
        return out3


def reshape_by_heads(qkv, head_num):
    batch_s = qkv.size(0)
    n = qkv.size(1)
    q_reshaped = qkv.reshape(batch_s, n, head_num, -1)
    q_transposed = q_reshaped.transpose(1, 2)
    return q_transposed


def multi_head_attention(q, k, v, nte, ntr):
    batch_s = q.size(0)
    head_num = q.size(1)
    n = q.size(2)
    key_dim = q.size(3)
    score = torch.matmul(q, k.transpose(2, 3))
    if nte is not None:
        score = score * (math.log(nte) / math.log(ntr))
    score_scaled = score / torch.sqrt(
        torch.tensor(key_dim, dtype=torch.float, device=q.device)
    )
    weights = nn.Softmax(dim=3)(score_scaled)
    out = torch.matmul(weights, v)
    out_transposed = out.transpose(1, 2)
    out_concat = out_transposed.reshape(batch_s, n, head_num * key_dim)
    return out_concat


class Feed_Forward_Module(nn.Module):

    def __init__(self, **model_params):
        super().__init__()
        embedding_dim = model_params['embedding_dim']
        ff_hidden_dim = model_params['ff_hidden_dim']
        self.W1 = nn.Linear(embedding_dim, ff_hidden_dim)
        self.W2 = nn.Linear(ff_hidden_dim, embedding_dim)

    def forward(self, input1):
        return self.W2(F.relu(self.W1(input1)))
