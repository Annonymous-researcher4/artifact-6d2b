import copy

import torch
import torch.nn.functional as F
from torch_geometric.nn import HANConv


class HANLayer(HANConv):
    """Heterogeneous attention layer with node-adaptive, type-specific semantic attention.

    Node-level attention is the standard HAN attention (PyG ``HANConv``). The semantic step, which blends the
    outputs of the incoming relations of a node, differs in three ways:

    * **Per-node weights.** The semantic score of a relation is *not* averaged over all nodes of the destination
      type; every node gets its own softmax over its incoming relations, so the blend depends on the node's own
      representations rather than being one constant per graph.
    * **Absent relations.** A relation with no edge into a node is left out of that node's softmax. The remaining
      relations are renormalized, so a modality that was not built for a pair does not still take attention.
    * **Per-type parameters.** Every destination node type has its own semantic parameters (q, W, b), so each
      modality (and the fusion node) learns its own scorer.

    Parameters
    ----------
    relation_relu : bool
        Apply a ReLU to every relation's output before the semantic blend. The output layer sets this to False so
        that the logits can be negative.
    """

    def __init__(self, in_channels, out_channels, metadata, heads=1, negative_slope=0.2,
                 dropout=0.0, relation_relu=True):
        super().__init__(in_channels, out_channels, metadata, heads=heads,
                         negative_slope=negative_slope, dropout=dropout)
        self.relation_relu = relation_relu

        # The shared semantic parameters created by HANConv (self.q, self.k_lin) only serve as the initial
        # values of the per-type copies below; the forward pass never uses them.
        self.q_type = torch.nn.ParameterDict()
        self.k_lin_type = torch.nn.ModuleDict()
        for node_type in metadata[0]:
            self.q_type[node_type] = torch.nn.Parameter(self.q.detach().clone())
            self.k_lin_type[node_type] = copy.deepcopy(self.k_lin)

    def _semantic_blend(self, xs, node_type, present=None):
        """Per-node softmax over the relations xs (list of [N, C]) with the parameters of `node_type`.

        ``present`` is a parallel list of [N] bool tensors. False means that relation has no edge into the node
        and is left out of the softmax.
        """
        if len(xs) == 0:
            return None, None
        q, k_lin = self.q_type[node_type], self.k_lin_type[node_type]
        out = torch.stack(xs)                                   # [T, N, C]
        T, N, C = out.shape
        x = out.unsqueeze(2)                                    # [T, N, 1, C]
        score = (q * torch.tanh(k_lin(x))).sum(-1)              # [T, N, 1]
        if present is not None:
            available = torch.stack(present, dim=0).unsqueeze(-1)
            score = score.masked_fill(~available, float("-inf"))
            attn = torch.nan_to_num(F.softmax(score, dim=0), nan=0.0)
        else:
            attn = F.softmax(score, dim=0)
        fused = (attn.unsqueeze(-1) * x).sum(0)                 # [N, 1, C]
        return fused.reshape(N, C), attn

    def forward(self, x_dict, edge_index_dict, return_semantic_attention_weights=False):
        H, D = self.heads, self.out_channels // self.heads
        x_node_dict, out_dict, present_dict = {}, {}, {}

        for node_type, x in x_dict.items():
            x_node_dict[node_type] = self.proj[node_type](x).view(-1, H, D)
            out_dict[node_type] = []
            present_dict[node_type] = []

        for edge_type, edge_index in edge_index_dict.items():
            src_type, _, dst_type = edge_type
            edge_type = '__'.join(edge_type)
            lin_src = self.lin_src[edge_type]
            lin_dst = self.lin_dst[edge_type]
            x_src = x_node_dict[src_type]
            x_dst = x_node_dict[dst_type]
            alpha_src = (x_src * lin_src).sum(dim=-1)
            alpha_dst = (x_dst * lin_dst).sum(dim=-1)
            out = self.propagate(edge_index, x=(x_src, x_dst), alpha=(alpha_src, alpha_dst))
            if self.relation_relu:
                out = F.relu(out)
            out_dict[dst_type].append(out)
            has_edge = torch.zeros(out.size(0), dtype=torch.bool, device=out.device)
            if edge_index.numel() > 0:
                has_edge[edge_index[1]] = True
            present_dict[dst_type].append(has_edge)

        semantic_attn_dict = {}
        for node_type, outs in out_dict.items():
            out, attn = self._semantic_blend(outs, node_type, present_dict[node_type])
            if out is None:
                reference = x_node_dict[node_type]
                out = reference.new_zeros((reference.size(0), self.out_channels))
            out_dict[node_type] = out
            semantic_attn_dict[node_type] = attn

        if return_semantic_attention_weights:
            return out_dict, semantic_attn_dict
        return out_dict


class HAN2(torch.nn.Module):
    """Two-layer heterogeneous attention network. Layer 1 has a residual connection from the input; the output
    layer has no per-relation ReLU (see HANLayer)."""

    def __init__(self, hidden_channels, seed, metadata, heads=8, activation='relu', residual=True):
        super().__init__()
        torch.manual_seed(seed)
        self.activation = activation
        self.residual = residual
        self.hidden_channels = hidden_channels
        self.node_types = metadata[0]

        self.conv1 = HANLayer(-1, hidden_channels, metadata, heads=heads, dropout=0.2)
        self.conv2 = HANLayer(hidden_channels, 2, metadata, heads=1, dropout=0.2, relation_relu=False)

        if residual:
            self.res_proj1 = torch.nn.ModuleDict({
                node_type: torch.nn.LazyLinear(hidden_channels) for node_type in self.node_types
            })

    def _activation(self, x):
        return F.relu(x) if self.activation == 'relu' else F.elu(x)

    def forward(self, x_dict, edge_index_dict):
        if self.residual:
            identity1 = {key: self.res_proj1[key](x) for key, x in x_dict.items()}
            x_dict = self.conv1(x_dict, edge_index_dict)
            x_dict = {key: self._activation(x + identity1[key]) for key, x in x_dict.items()}
        else:
            x_dict = self.conv1(x_dict, edge_index_dict)
            x_dict = {key: self._activation(x) for key, x in x_dict.items()}
        x_dict = {key: F.dropout(x, p=0.2, training=self.training) for key, x in x_dict.items()}

        x_dict = self.conv2(x_dict, edge_index_dict)
        return {key: F.log_softmax(x, dim=1) for key, x in x_dict.items()}


def get_model(gnn_model: str, hidden_channels: int, seed: int, gnn_layers: int,
              metadata=None, heads=2, activation='relu', residual=True):
    if gnn_model != "HAN":
        raise ValueError(f"This release only includes the HAN model; got '{gnn_model}'.")
    if metadata is None:
        raise ValueError("HAN model requires metadata (node_types, edge_types)")
    if gnn_layers != 2:
        raise ValueError("This release only includes the 2-layer HAN (gnn_layers=2).")
    return HAN2(hidden_channels, seed, metadata, heads=heads, activation=activation,
                residual=residual), False
