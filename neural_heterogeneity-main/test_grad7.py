import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import torch

torch.manual_seed(0)

# Simulate MembraneLayer
batch_size, seq_len, hidden_size, output_size = 2, 5, 128, 20

# Input to MembraneLayer (from SpikingLayer)
# Suppose it's EXACTLY 0
spk_rec1 = torch.zeros(batch_size, seq_len, hidden_size, requires_grad=True)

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

print("mem_rec2 grad abs sum:", mem_rec2.grad.abs().sum().item())
print("h2 grad abs sum:", h2.grad.abs().sum().item() if h2.grad is not None else None)
print("w2 grad max:", w2.grad.abs().max().item())
print("spk_rec1 grad abs sum:", spk_rec1.grad.abs().sum().item())
