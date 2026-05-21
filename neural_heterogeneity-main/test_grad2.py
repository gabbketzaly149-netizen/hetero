import sys
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
sys.path.append(os.path.join(os.path.dirname(__file__), 'SuGD_code'))
import torch
from model import SNN
from SuSpike import SuSpike
spike_fn = SuSpike.apply
from data_gen import open_file, sparse_data_generator
from reg_loss import loss
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--dataset', type=str, default='SHD')
prms = {}
prms['nb_inputs'] = 700
prms['nb_hidden'] = [128]
prms['nb_outputs'] = 20
prms['time_step'] = 0.5e-3
prms['nb_steps'] = 20 # SHD (use small for fast debug)
prms['tau_syn'] = 10e-3
prms['tau_mem'] = 20e-3
prms['alpha'] = 0.9
prms['beta'] = 0.8
prms['tref'] = 0
prms['device'] = 'cpu'
prms['dtype'] = torch.float
prms['seed'] = 1000
prms['dist_prms'] = 3
prms['het_ab'] = 0
prms['train_ab'] = 0
prms['train_hom_ab'] = 0
prms['het_th'] = 0
prms['train_th'] = 0
prms['het_reset'] = 0
prms['train_reset'] = 0
prms['het_rest'] = 0
prms['train_rest'] = 0
prms['batch_size'] = 2
prms['rate'] = 0.0
prms['p_del'] = 0.0
prms['class_list'] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]

model = SNN(prms, rec=True)

# Generate dummy data
x_local = torch.rand(2, 20, 700) > 0.9
x_local = x_local.float()
y_local = torch.tensor([0, 1], dtype=torch.long)

# Hook into SpikingLayer to intercept `h`
original_forward = model.network[0].forward

def hooked_forward(inputs):
    h = torch.einsum("abc,cd->abd", (inputs[-1], model.network[0].w))
    h.retain_grad()
    model.network[0].h_saved = h
    
    batch_size = h.shape[0]

    syn = torch.zeros((batch_size, model.network[0].output_size), device=model.network[0].device, dtype=model.network[0].dtype)
    mem = torch.zeros((batch_size, model.network[0].output_size), device=model.network[0].device, dtype=model.network[0].dtype)
    ref = torch.zeros((batch_size, model.network[0].output_size), device=model.network[0].device, dtype=model.network[0].dtype)

    syn_rec = [syn]
    mem_rec = [mem]
    spk_rec = [mem]

    for t in range(model.network[0].nb_steps - 1):
        mthr = mem - model.network[0].th
        out = spike_fn(mthr)
        rst = torch.zeros_like(mem)
        c = (mthr > 0)
        rst[c] = torch.ones_like(mem)[c]
        ref[c] = model.network[0].tref * torch.ones_like(mem)[c]
        new_syn = model.network[0].alpha * syn + h[:, t]
        new_mem = (model.network[0].beta * mem + (1 - model.network[0].beta.detach())*syn - rst*model.network[0].th.detach()) * (ref[:] < 1.).type(model.network[0].dtype)
        
        ref[ref[:] > 0.] -= 1.

        mem = new_mem
        syn = new_syn

        syn_rec.append(syn)
        mem_rec.append(mem)
        spk_rec.append(out)

    syn_rec = torch.stack(syn_rec, dim=1)
    mem_rec = torch.stack(mem_rec, dim=1)
    spk_rec = torch.stack(spk_rec, dim=1)

    return (syn_rec, mem_rec, spk_rec)

import types
model.network[0].forward = hooked_forward

layer_recs = model([x_local])
out = layer_recs[-1]
m, _ = torch.max(out[1][:, 3:, :], 1)
print("max m:", m.detach().numpy())
print("argmax:", torch.argmax(m, 1).detach().numpy())

# Loss
prms['sl'] = 0
prms['su'] = 0
loss_val = loss(m, layer_recs, y_local, 2, prms)
print("loss:", loss_val.item())

# Backward
m.retain_grad()
out[1].retain_grad()
layer_recs[-2][2].retain_grad() # spk_rec from SpikingLayer
loss_val.backward()
print("Grad of max m abs sum:", m.grad.abs().sum().item() if m.grad is not None else None)
print("Grad of out[1] abs sum:", out[1].grad.abs().sum().item() if out[1].grad is not None else None)
print("Grad of SpikingLayer spk_rec abs sum:", layer_recs[-2][2].grad.abs().sum().item() if layer_recs[-2][2].grad is not None else None)
print("Grad of SpikingLayer h abs sum:", model.network[0].h_saved.grad.abs().sum().item() if model.network[0].h_saved.grad is not None else None)
print("Grad of SpikingLayer w max:", model.network[0].w.grad.abs().max().item() if model.network[0].w.grad is not None else None)
print("Grad of MembraneLayer w max:", model.network[1].w.grad.abs().max().item() if model.network[1].w.grad is not None else None)
