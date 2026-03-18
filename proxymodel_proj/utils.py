from mendeleev.fetch import fetch_ionization_energies, fetch_table
import torch
import pandas as pd
from torch_geometric.nn import radius_graph

def get_properties():
    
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

from torch_geometric.data import Dataset

class NormalizeY:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, data):
        data.y_relaxed = (data.y_relaxed - self.mean) / self.std
        return data

class DenormalizeY:
    def __init__(self, mean, std):
        self.mean = mean
        self.std = std

    def __call__(self, y_pred):
        return y_pred * self.std + self.mean
    

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

from torch_geometric.data import Dataset

class TransformDataset(Dataset):
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        data = self.dataset[idx]
        return self.transform(data)
