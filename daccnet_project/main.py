import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.nn.parallel import DistributedDataParallel as DDP
import os

from faenet.transforms import FrameAveraging
# from faenet.model import FAENet
from daccnet import DACCNet
from fairchem.core.datasets import LmdbDataset

from torch_geometric.loader import DataLoader
import torch.nn as nn

from utils import NormalizeY, DenormalizeY, count_parameters, TransformDataset
from train import train, get_metrics
from ddp import setup_ddp, cleanup_ddp

rewiring_type = "remove-tag-0"
frame_averaging = "2D"
fa_method = "stochastic"

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"


num_gaussians= 64
num_filters= 128
hidden_channels= 128

num_heads = 4
num_layers = 3
graph_norm = True




max_epochs = 100
train_batch_size = 50
eval_batch_size = 50
num_workers=2
learning_rate = 0.0008

mean_train = -0.5245319459729249
stdev_train = 0.9288725786453241

mean_val = -0.584125346385698
stdev_val = 0.5876275002979329

project_name = 'daccnet5'

if not os.path.isdir("runs/run-" + str(project_name)):
    os.makedirs("./runs/run-" + str(project_name))
    os.makedirs("./runs/run-" + str(project_name) + "/models")

def main(rank, world_size):
    setup_ddp(rank, world_size)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = DACCNet(hidden_channels=hidden_channels,
                    num_filters=num_filters,
                    num_gaussians=num_gaussians,
                    num_heads=num_heads,
                    num_layers=num_layers
                    )
    
    if rank == 0:
        print(f"Number of trainable parameters: {count_parameters(model):,}")
    transform = FrameAveraging(frame_averaging=frame_averaging, fa_method=fa_method)

    train_src = '/scratch/adithya.maurya/is2r/train'
    val_src = '/scratch/adithya.maurya/is2r/val' 

 

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

    train_dataset = LmdbDataset({"src": train_src})
    val_dataset = LmdbDataset({'src': val_src})

    print('Using:',device)
    # train_energies = [data.y_relaxed for data in train_dataset]


    # mean_train = np.mean(train_energies)
    # stdev_train = np.std(train_energies)


    normalize_y_train = NormalizeY(mean_train, stdev_train)
    denormalize_y_train = DenormalizeY(mean_train, stdev_train)

    normalize_y_val = NormalizeY(mean_val, stdev_val)
    denormalize_y_val = DenormalizeY(mean_val, stdev_val)
    train_dataset = TransformDataset(train_dataset, normalize_y_train)
    val_dataset = TransformDataset(val_dataset, normalize_y_val)

    if rank ==0:
        print('Normalised energies...')

    train_loader = DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True,num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(val_dataset, batch_size=eval_batch_size,num_workers=num_workers, pin_memory=True)




    model.to(device)
    model = DDP(model, device_ids=[rank])

    scheduler = ReduceLROnPlateau(optimizer, patience=5, mode='min', verbose=True)


    train(max_epochs, model, optimizer, scheduler, train_loader, test_loader, transform, project_name)
    cleanup_ddp()


# # check on testing data:
# model.eval()
# loss, mae_loss = get_metrics(model, test_loader)
# print(f"Model performance on the testing data: Loss: {loss},  MAE_Loss: {mae_loss}")

if __name__ == '__main__':
    import os
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    main(rank, world_size)
