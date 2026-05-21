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
prms['nb_steps'] = 2000 # SHD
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
x_local = torch.rand(2, 2000, 700) > 0.9
x_local = x_local.float()
y_local = torch.tensor([0, 1], dtype=torch.long)

# SNN forward pass
def h_hook(module, input, output):
    module.h_tensor = output
    output.retain_grad()

# We need to hook the einsum somehow, but einsum is not a module.
# Let's just monkey patch the forward method of SpikingLayer.
old_forward = model.network[0].forward

def new_forward(self, inputs):
    h = torch.einsum("abc,cd->abd", (inputs[-1], self.w))
    self.h = h
    h.retain_grad()
    
    batch_size = h.shape[0]

    syn = torch.zeros((batch_size, self.output_size), device=self.device, dtype=self.dtype)
    mem = torch.zeros((batch_size, self.output_size), device=self.device, dtype=self.dtype)
    ref = torch.zeros((batch_size, self.output_size), device=self.device, dtype=self.dtype)

    syn_rec = [syn]
    mem_rec = [mem]
    spk_rec = [mem]

    for t in range(self.nb_steps - 1):
        mthr = mem - self.th
        out = spike_fn(mthr)
        rst = torch.zeros_like(mem)
        c = (mthr > 0)
        rst[c] = torch.ones_like(mem)[c]
        ref[c] = self.tref * torch.ones_like(mem)[c]
        new_syn = self.alpha * syn + h[:, t]
        new_mem = (self.beta * mem + (1 - self.beta.detach())*syn - rst*self.th.detach()) * (ref[:] < 1.).type(self.dtype)
        
        # WE RETAIN GRAD OF new_mem and new_syn
        new_syn.retain_grad()
        new_mem.retain_grad()
        out.retain_grad()

        if t == self.nb_steps - 2:
            self.last_new_mem = new_mem
            self.last_out = out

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

layer_recs = model([x_local])
out = layer_recs[-1]
m, _ = torch.max(out[1][:, 5:, :], 1)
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
print("Grad of SpikingLayer w max:", model.network[0].w.grad.abs().max().item() if model.network[0].w.grad is not None else None)
print("Grad of MembraneLayer w max:", model.network[1].w.grad.abs().max().item() if model.network[1].w.grad is not None else None)
