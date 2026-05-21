import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import torch
from SuGD_code.SuSpike import SuSpike
spike_fn = SuSpike.apply

torch.manual_seed(0)

# Simulate SpikingLayer backward
batch_size, output_size = 1, 1
h = torch.tensor([[1.0]], requires_grad=True)

syn = torch.zeros(batch_size, output_size)
mem = torch.zeros(batch_size, output_size)
ref = torch.zeros(batch_size, output_size)
th = torch.tensor([[1.0]])
beta = torch.tensor([[0.8]])
alpha = torch.tensor([[0.9]])

syn_rec = [syn]
mem_rec = [mem]
spk_rec = [mem]

for t in range(4):
    mthr = mem - th
    out = spike_fn(mthr)
    rst = torch.zeros_like(mem)
    c = (mthr > 0)
    rst[c] = torch.ones_like(mem)[c]
    ref[c] = 0.0 * torch.ones_like(mem)[c] # tref=0
    
    new_syn = alpha * syn + h
    new_mem = (beta * mem + (1 - beta)*syn - rst*th) * (ref[:] < 1.).float()
    
    ref[ref[:] > 0.] -= 1.

    mem = new_mem
    syn = new_syn

    syn_rec.append(syn)
    mem_rec.append(mem)
    spk_rec.append(out)

spk_rec = torch.stack(spk_rec, dim=1)

loss = spk_rec.sum()
loss.backward()

print("h.grad:", h.grad)
