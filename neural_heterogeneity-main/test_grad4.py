import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import torch
from SuGD_code.SuSpike import SuSpike
spike_fn = SuSpike.apply

torch.manual_seed(0)

# Simulate SpikingLayer -> MembraneLayer
batch_size, hidden_size, output_size = 2, 128, 20
seq_len = 5

x = torch.rand(batch_size, seq_len, 700) > 0.9
x = x.float()

w1 = torch.empty(700, hidden_size, requires_grad=True)
torch.nn.init.uniform_(w1, -0.1, 0.1)

h1 = torch.einsum("abc,cd->abd", (x, w1))
h1.retain_grad()

syn1 = torch.zeros(batch_size, hidden_size)
mem1 = torch.zeros(batch_size, hidden_size)
th1 = torch.tensor([1.0])
beta1 = torch.tensor([0.8])
alpha1 = torch.tensor([0.9])

spk_rec1 = [mem1]

for t in range(seq_len - 1):
    mthr = mem1 - th1
    if mthr.requires_grad:
        mthr.retain_grad()
    out = spike_fn(mthr)
    rst = torch.zeros_like(mem1)
    
    new_syn = alpha1 * syn1 + h1[:, t]
    new_mem = beta1 * mem1 + (1 - beta1)*syn1 - rst*th1
    
    mem1 = new_mem
    syn1 = new_syn
    spk_rec1.append(out)

spk_rec1 = torch.stack(spk_rec1, dim=1)
spk_rec1.retain_grad()

# MembraneLayer
w2 = torch.empty(hidden_size, output_size, requires_grad=True)
torch.nn.init.uniform_(w2, -0.1, 0.1)

h2 = torch.einsum("abc,cd->abd", (spk_rec1, w2))
h2.retain_grad()

syn2 = torch.zeros(batch_size, output_size)
mem2 = torch.zeros(batch_size, output_size)
beta2 = torch.tensor([0.8])
alpha2 = torch.tensor([0.9])

mem_rec2 = [mem2]

for t in range(seq_len - 1):
    new_syn = alpha2 * syn2 + h2[:, t]
    new_mem = beta2 * mem2 + (1 - beta2)*syn2
    
    mem2 = new_mem
    syn2 = new_syn
    mem_rec2.append(mem2)

mem_rec2 = torch.stack(mem_rec2, dim=1)
mem_rec2.retain_grad()

m, idx = torch.max(mem_rec2[:, 3:, :], 1)
print("max index:", idx)

loss = m.sum()
loss.backward()

print("spk_rec1 sum:", spk_rec1.sum().item())
print("w2 grad max:", w2.grad.abs().max().item())
print("spk_rec1 grad abs sum:", spk_rec1.grad.abs().sum().item())
print("h1 grad max:", h1.grad.abs().max().item() if h1.grad is not None else None)
print("w1 grad max:", w1.grad.abs().max().item() if w1.grad is not None else None)
print("mthr grad max:", mthr.grad.abs().max().item() if mthr.grad is not None else None)
