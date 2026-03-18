import torch
import torch.distributed as dist
import gc
import numpy as np
import pandas as pd
import os
from tqdm import tqdm
import sys

from faenet.transforms import FrameAveraging
from proxy import ProxyNet
from fairchem.core.datasets import LmdbDataset
from torch_geometric.data import Dataset
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader
import torch.nn as nn
from torch.cuda.amp import GradScaler
from torch.amp import autocast
from utils import NormalizeY, DenormalizeY

from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter('runs/')


device = 'cuda' if torch.cuda.is_available() else 'cpu'

loss_fn = torch.nn.MSELoss()
mae_loss_fn = torch.nn.L1Loss()
scaler = GradScaler()

mean_val = -0.2055942714214325
stdev_val = 0.4343223571777344

def unnormalize(y_pred, mean, stdev):
    return y_pred * stdev + mean

def get_metrics(model, transform, data_loader):
    valid_outputs = []
    valid_labels = []
    valid_loss = []
    valid_mae_loss = []
    for batch in data_loader:
        batch = transform(batch)
        batch = batch.to(device)

        with torch.no_grad():
            preds = model(data=batch)
            energy_pred = preds['energy'].squeeze().detach()
            labels = batch.y_relaxed.view_as(energy_pred).to(device)

            energy_pred = unnormalize(energy_pred, mean_val, stdev_val)
            labels = unnormalize(labels, mean_val, stdev_val)
            loss = loss_fn(energy_pred, labels)
            mae_loss = mae_loss_fn(energy_pred, labels)

            valid_outputs += energy_pred.cpu().tolist()
            valid_loss.append(loss.item())
            valid_mae_loss.append(mae_loss.item())
            valid_labels += labels.cpu().tolist()

    return np.mean(valid_loss), np.mean(valid_mae_loss)



def train(max_epochs, model, optimizer, scheduler, train_loader,transform, valid_loader, project_name):
    best_val_loss = 100
    writer.add_graph(model, train_loader)
    for epoch in range(max_epochs):
        
        rank = dist.get_rank() if dist.is_initialized() else 0
        model.train()
        running_loss = []
        # tq_loader = tqdm(train_loader, 
        #                 bar_format="{l_bar}{n_fmt}/{total_fmt} [{percentage:3.0f}%]") if rank == 0 else train_loader
        
        tq_loader = tqdm(
            train_loader,
            disable=(rank != 0),
            bar_format="{l_bar}{n_fmt}/{total_fmt} [{percentage:3.0f}%]",
            ascii=True,
            file=sys.stdout,
            # dynamic_ncols=True
            leave=False  # <- hides the bar after loop ends

            ) if rank == 0 else train_loader    
        
        for batch in tq_loader:
            
            batch = transform(batch)
            batch = batch.to(device)
            
            optimizer.zero_grad()

            with autocast(device_type=device, dtype=torch.float32):
                preds = model(batch)
                energy_pred = preds['energy'].squeeze()
                target = batch.y_relaxed.view_as(energy_pred).to(device)
                loss = loss_fn(energy_pred, target)


            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # loss.backward()
            # optimizer.step()
            
            running_loss.append(loss.item())
            if rank == 0:
        
                tq_loader.set_description(
                    f"Epoch {epoch + 1}  |"  + " Train loss  | " +  f" {np.mean(np.array(running_loss)):.4f} "
                    )
        
        model.eval()
        val_loss, mae_loss = get_metrics(model, transform, valid_loader)
        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar('Learning Rate', current_lr, global_step=epoch)


        writer.add_scalar('training loss', np.mean(np.array(running_loss)), global_step=epoch)
        writer.add_scalar('val loss', val_loss, global_step=epoch)
        writer.add_scalar('MAE loss (eV)', mae_loss, global_step=epoch)
        # writer.add_scalar('Learning rate', , global_step=epoch*len(tq_loader))

        if rank == 0:
            print(f" Epoch  |  {epoch + 1} "  + " Train loss " + f"{np.mean(np.array(running_loss)):.4f}" + " Val Loss " + f'{val_loss:.4f} eV' + " MAE Val_loss " + f'{mae_loss:.4f} eV')

        if rank == 0 and val_loss < best_val_loss:
            best_val_loss = val_loss
            state_dict = model.module.state_dict() if hasattr(model, "module") else model.state_dict()
            torch.save(state_dict, f"./runs/run-{project_name}/models/best_model.tar")

        del batch, preds, loss, energy_pred, target
        torch.cuda.empty_cache()
        gc.collect()

writer.close()