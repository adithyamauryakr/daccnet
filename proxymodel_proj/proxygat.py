import torch
from torch_geometric.nn import MessagePassing
import torch.nn as nn
from torch.nn import functional as F
from torch_geometric.nn import GraphNorm

import torch
from torch_geometric.nn import MessagePassing
import torch.nn as nn
from torch.nn import functional as F
from torch_geometric.nn import GraphNorm

class GATInteractionBlock(MessagePassing):
    def __init__(self, hidden_channels, num_filters, act=F.silu, num_heads=4):
        super().__init__(aggr='add')
        self.act = act
        self.num_heads = num_heads
        self.hidden_channels = hidden_channels
        self.num_filters = num_filters
        
        # Attention-related layers
        # Key, Query, Value for attention
        self.att_key = nn.Linear(hidden_channels, hidden_channels)
        self.att_query = nn.Linear(hidden_channels, hidden_channels)
        self.att_value = nn.Linear(hidden_channels, hidden_channels)
        self.lin_out = nn.Linear(hidden_channels, hidden_channels)
        
        # Layers for edge and node features
        self.lin_filter = nn.Linear(num_filters + 2 * hidden_channels, hidden_channels)
        self.graph_norm = GraphNorm(in_channels=hidden_channels)
        self.linear = nn.Linear(hidden_channels, hidden_channels)
    
    def forward(self, h, e, edge_index, edge_attr):
        # Concatenate node and edge features for the message
        e = torch.cat([e, h[edge_index[0]], h[edge_index[1]]], dim=1)
        e = self.act(self.lin_filter(e))
        
        # Propagate messages using attention
        h_updated = self.propagate(edge_index, x=h, W=e)
        
        # Post-propagation layers
        h_updated = self.act(self.graph_norm(h_updated))
        h_updated = self.act(self.linear(h_updated))
        
        return h_updated

    def message(self, x_i, x_j, edge_index, W):
        # Compute multi-head attention scores
        query = self.att_query(x_i).view(-1, self.num_heads, self.hidden_channels // self.num_heads)
        key = self.att_key(x_j).view(-1, self.num_heads, self.hidden_channels // self.num_heads)
        value = self.att_value(x_j).view(-1, self.num_heads, self.hidden_channels // self.num_heads)
        
        # Calculate scores and apply softmax
        scores = torch.einsum('bhd,bhd->bh', query, key) / torch.sqrt(torch.tensor(self.hidden_channels // self.num_heads, dtype=torch.float32))
        alpha = F.softmax(scores, dim=1)
        
        # Apply attention weights and reshape
        messages = torch.einsum('bhd,bh->bhd', value, alpha).reshape(-1, self.hidden_channels)
        
        # Modulate messages with edge features (W) and return
        return messages * W

class ProxyNetImproved(nn.Module):
    def __init__(self,
                 act=nn.SiLU(),
                 hidden_channels=128,
                 num_gaussians=64,
                 num_filters=128,
                 num_heads=4,
                 num_layers=4,
                 num_attention_blocks=10,
                 downscale=None
    ):
        super().__init__()
        self.act = act
        self.num_heads = num_heads
        self.hidden_channels = hidden_channels
        self.num_filters = num_filters
        self.num_layers = num_layers
        self.num_attention_blocks = num_attention_blocks

        self.num_gaussians = num_gaussians

        self.rbf_distance = GaussianSmearing(num_gaussians=self.num_gaussians)
        self.embeddings = EmbeddingBlock(num_filters=self.num_filters,
                                         hidden_channels=self.hidden_channels,
                                         num_gaussian=num_gaussians)

        self.interaction_layers = nn.ModuleList([
            GATInteractionBlock(hidden_channels=self.hidden_channels,
                              num_filters=self.num_filters,
                              act=F.silu,
                              num_heads=self.num_heads)
                              for _ in range(self.num_layers)
        ])

        # Cross-attention layer to model MOF-CO2 interaction
        self.cross_attention = nn.MultiheadAttention(
            embed_dim=self.hidden_channels,
            num_heads=self.num_heads,
            batch_first=True
        )

        self.energy_net = nn.Sequential(
            nn.Linear(hidden_channels, num_filters),
            nn.ReLU(),
            nn.Linear(num_filters, num_filters),
            nn.ReLU(),
            nn.Linear(num_filters, 1)
        )

    def forward(self, data):
        batch_size = data.num_graphs

        # Get features for MOF and CO2 separately
        h_mof, batch_mof = self._get_features(data, tag=0, r=10, max_num_neighbors=64)
        h_co2, batch_co2 = self._get_features(data, tag=1, r=3, max_num_neighbors=16)

        # Pool features to get a single representation for each graph
        h_mof = self._safe_mean_pool(h_mof, batch=batch_mof, batch_size=batch_size)
        h_co2 = self._safe_mean_pool(h_co2, batch=batch_co2, batch_size=batch_size)

        # Use cross-attention to model MOF-CO2 interaction
        # MOF features act as query, CO2 features as key and value
        query = h_mof.unsqueeze(1)
        key = h_co2.unsqueeze(1)
        value = h_co2.unsqueeze(1)

        # Apply cross-attention
        attn_output, _ = self.cross_attention(query, key, value)
        
        # The output of cross-attention is used for the final prediction
        energy = self.energy_net(attn_output.squeeze(1))
        
        # You can return the hidden state as well for further analysis
        preds = {'energy': energy, 'hidden_state': attn_output.squeeze(1)}

        return preds

    def _get_features(self, data, tag, r, max_num_neighbors):
        mask_tags = data.tags == tag
        z = data.atomic_numbers[mask_tags].long()
        batch = data.batch[mask_tags]
        pos = data.pos[mask_tags]

        edge_index = radius_graph(pos, r=r, batch=batch, max_num_neighbors=max_num_neighbors)
        rel_pos = pos[edge_index[0]] - pos[edge_index[1]]
        edge_weight = rel_pos.norm(dim=-1)
        edge_attr = self.rbf_distance(edge_weight)

        h, e = self.embeddings(z=z, rel_pos=rel_pos, edge_attr=edge_attr)

        for layer in self.interaction_layers:
            h = h + layer(h, e, edge_index=edge_index, edge_attr=edge_attr)

        return h, batch

    def _safe_mean_pool(self, x, batch, batch_size):
        return scatter_mean(x, batch, dim=0, dim_size=batch_size)