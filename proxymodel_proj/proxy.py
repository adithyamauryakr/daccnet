import torch
import pandas as pd
from mendeleev.fetch import fetch_ionization_energies, fetch_table
from torch_geometric.nn import radius_graph
from torch_geometric.nn import MessagePassing, GraphNorm, MessageNorm, summary
from torch_geometric.nn import global_mean_pool, global_add_pool, global_max_pool
import torch.nn as nn
from torch.nn import functional as F 
from torch_scatter import scatter_mean

class GaussianSmearing(nn.Module):
    r"""Smears a distance distribution by a Gaussian function."""

    def __init__(self, start=0.0, stop=5.0, num_gaussians=50):
        super().__init__()
        offset = torch.linspace(start, stop, num_gaussians)
        self.coeff = -0.5 / (offset[1] - offset[0]).item() ** 2
        self.register_buffer("offset", offset)

    def forward(self, dist):
        dist = dist.view(-1, 1) - self.offset.view(1, -1)
        return torch.exp(self.coeff * torch.pow(dist, 2))

class EmbeddingBlock(nn.Module):

    def __init__(
            self,
            num_filters,
            hidden_channels=128,
            act=F.silu,
            atom_prop_hidden_channels = 32,
            num_gaussian=50, # for gaussian smearing (output dim ig)
            use_mlp_phys=True
            
    ):
        super().__init__()
        self.act = act
        self.atom_prop_hidden_channels = atom_prop_hidden_channels
        properties = self._get_properties()
        self.register_buffer("properties", properties)
        n_properties = properties.shape[1]
        
        self.use_mlp_phys = use_mlp_phys
        self.hidden_channels = hidden_channels
        
        if self.use_mlp_phys:
            self.phy_learn= nn.Linear(n_properties, atom_prop_hidden_channels)
        else:
            atom_prop_hidden_channels = n_properties
        
        self.atom_embeds = nn.Embedding(118, hidden_channels - atom_prop_hidden_channels)
        self.e_lin_rij = nn.Linear(3, num_filters // 2) #! check embed dims prp
        self.e_lin_rbf = nn.Linear(num_gaussian, num_filters - (num_filters // 2)) #! check embed dims prp
        

    def forward(self, z, rel_pos, edge_attr):

        if not isinstance(z, torch.Tensor):
            torch.tensor(z, dtype=torch.float32)

        # ---edge embedding---
        e_rij = self.e_lin_rij(rel_pos)
        e_rbf = self.e_lin_rbf(edge_attr)

        e = torch.cat((e_rij, e_rbf), dim=1)
        self.act(e)
        

        # ---node embedding---
        h = self._get_properties().to(z.device)[z]
        h = self.act(self.phy_learn(h))
        h_embeds = self.atom_embeds(z) #! check embed dims prp
        h = torch.concat((h, h_embeds), dim=1) #! check embed dims prp

        return h, e
    
    @staticmethod
    def _get_properties():

        properties_list = [

            "atomic_radius",
            "atomic_volume",
            "density",
            "dipole_polarizability",
            "electron_affinity",
            "en_allen",
            "vdw_radius",
            "metallic_radius",
            "metallic_radius_c12",
            "covalent_radius_pyykko_double",
            "covalent_radius_pyykko_triple",
            "covalent_radius_pyykko",
            "IE1",
            "IE2",
        ]
        df = fetch_table('elements')
        df = df.set_index('atomic_number')

        ies = fetch_ionization_energies(degree=[1, 2])
        df = pd.concat([df, ies], axis=1)

        df = df[properties_list]
        df = (df - df.mean()) / df.std()
        properties_list = df.columns[
                    pd.isnull(df).sum() < int(1 / 2 * df.shape[0])
                ].tolist()
        df = df[properties_list]
        col_missing_val = df.columns[df.isna().any()].tolist()
        df[col_missing_val] = df[col_missing_val].fillna(
            value=df[col_missing_val].mean()
        )

        n_properties = len(df.columns)
        properties = torch.cat(
                    [
                        torch.zeros(1, n_properties),
                        torch.from_numpy(df.values).float(),
                    ]
                    )

        return properties


class InteractionBlock(MessagePassing):
    def __init__(
            self,
            hidden_channels,
            num_filters,
            act,
            graph_norm = True,
            num_heads=4,
            downscale = None,
            batch_first=True
    ):
        super().__init__(aggr='add')
        self.act = act
        self.graph_norm = graph_norm
        self.hidden_channels = hidden_channels
        self.num_filters = num_filters
        self.num_heads = num_heads

        # self.lin_down = nn.Linear(hidden_channels, hidden_channels)
        if graph_norm:
            self.graph_norm = GraphNorm(in_channels=hidden_channels) #! check embed dims prp

        # self.attention = nn.MultiheadAttention(embed_dim=hidden_channels,
        #                                        num_heads=self.num_heads,
        #                                        batch_first=batch_first) #! check embed dims prp

        
        
        self.lin_filter = nn.Linear(num_filters + 2*hidden_channels, hidden_channels)
        # self.lin_h = nn.Linear(hidden_channels, hidden_channels)
        #! lin_down missing (check forward func for clarification)
    def forward(self, h, e, edge_index, edge_attr):
        
        e = torch.cat([e, h[edge_index[0]], h[edge_index[1]]], dim=1)


        e = self.act(self.lin_filter(e))
        
        h = self.propagate(edge_index, x=h, W=e)  # propagate
        
        if self.graph_norm:
            h = self.act(self.graph_norm(h))
        # h = self.act(self.lin_up(h))  # upscale node rep

        # h = h.unsqueeze(1)

        # h, _ = self.attention(h, h, h)

        # h = h.squeeze(1)

        return h
    
    
    def message(self, x_j, W, local_env=None):

        return x_j * W


class ProxyNet(nn.Module):
    def __init__(self,
                act=nn.SiLU(),
                hidden_channels=128,
                num_gaussians=64,
                num_filters=128,
                num_heads=4,
                num_layers=4,
                downscale=None
    ):
        super().__init__()
        self.act = act
        self.num_heads = num_heads
        self.hidden_channels = hidden_channels
        self.num_filters = num_filters
        self.num_layers = num_layers

        self.num_gaussians = num_gaussians

        self.rbf_distance = GaussianSmearing(num_gaussians=self.num_gaussians)
        self.embeddings = EmbeddingBlock(num_filters=self.num_filters, 
                                         hidden_channels=self.hidden_channels,
                                         num_gaussian=num_gaussians)
        
        self.interaction_layers = nn.ModuleList([
            InteractionBlock(hidden_channels=self.hidden_channels, 
                          num_filters=self.num_filters,
                          act=F.silu)
                          for _ in range(self.num_layers)
        ])
        # self.self_attention = SelfAttnBlock(hidden_channels=self.hidden_channels, 
        #                                     num_filters=self.num_filters, 
        #                                     num_heads=self.num_heads,
        #                                     act=F.silu)
        
        self.self_attention = nn.MultiheadAttention(embed_dim=self.hidden_channels, num_heads=num_heads)
        self.cross_attention = nn.MultiheadAttention(embed_dim=self.hidden_channels, num_heads=self.num_heads) #! fill up

        # self.ads_lin_1 = nn.Linear(hidden_channels*2, hidden_channels*2)
        # self.ads_lin_2 = nn.Linear(hidden_channels*2, hidden_channels)

        self.energy_net = nn.Sequential(
            nn.Linear(hidden_channels, num_filters,), #! check again
            nn.ReLU(),
            nn.Linear(num_filters, num_filters),
            nn.ReLU(),
            nn.Linear(num_filters, 1)
        )

        ## To do: pooling and cross attention

    def forward(self, data):
        
        batch_size = data.num_graphs

        # h_h2o, batch_h2o = self._get_features(data, tag=2, r=1.5, max_num_neighbors=16)
        # h_co2, batch_co2 = self._get_features(data, tag=1, r=8, max_num_neighbors=32)
        h_mof, batch_mof = self._get_features(data, tag=0, r=10, max_num_neighbors=64)

        # h_h2o = self._safe_mean_pool(h_h2o, batch=batch_h2o, batch_size=batch_size)
        # h_co2 = self._safe_mean_pool(h_co2, batch=batch_co2, batch_size=batch_size)
        h_mof = self._safe_mean_pool(h_mof, batch=batch_mof, batch_size=batch_size)

        # h_ads = torch.concat([h_co2, h_h2o], dim=1)
        # h_ads = self.act(self.ads_lin_1(h_ads))

        # q = self.act(self.ads_lin_2(h_ads)).unsqueeze(1)
        q = h_mof.unsqueeze(1)
        k = h_mof.unsqueeze(1)
        v = h_mof.unsqueeze(1)

        out, _ = self.cross_attention(q, k, v)

        energy = self.energy_net(out.squeeze(1))

        preds = {'energy': energy, 'hidden_state': out.squeeze(1)}

        return preds   

  
    def _get_features(self, data, tag, r, max_num_neighbors):

        mask_tags = data.tags == tag

        z = data.atomic_numbers[mask_tags].long()
        batch= data.batch[mask_tags]
        pos = data.pos[mask_tags]
        
        edge_index = radius_graph(pos, r=r,batch=batch, max_num_neighbors=max_num_neighbors)
    
        
        rel_pos = pos[edge_index[0]] - pos[edge_index[1]]
        edge_weight = rel_pos.norm(dim=-1)
        edge_attr = self.rbf_distance(edge_weight)
        assert z.dim() == 1 and z.dtype == torch.long

        h, e = self.embeddings(z=z, rel_pos=rel_pos, edge_attr=edge_attr)

        for layer in self.interaction_layers:
            h = h + layer(h, e, edge_index=edge_index, edge_attr=edge_attr)

        
        h = h.unsqueeze(1)

        h, _ = self.self_attention(h, h, h)

        h = h.squeeze(1)

        return h, batch
    
    def _safe_mean_pool(self, x, batch, batch_size):
        return scatter_mean(x, batch, dim=0, dim_size=batch_size)
