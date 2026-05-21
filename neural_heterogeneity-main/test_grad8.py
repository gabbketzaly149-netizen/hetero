import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import torch
from SuGD_code.SuSpike import SuSpike
spike_fn = SuSpike.apply

torch.manual_seed(0)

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
outs = []
mthrs = []

for t in range(seq_len - 1):
    mthr = mem1 - th1
    if mthr.requires_grad:
        mthr.retain_grad()
    mthrs.append(mthr)
    
    out = spike_fn(mthr)
    if out.requires_grad:
        out.retain_grad()
    outs.append(out)
    
    rst = torch.zeros_like(mem1)
    
    new_syn = alpha1 * syn1 + h1[:, t]
    new_mem = beta1 * mem1 + (1 - beta1)*syn1 - rst*th1
    
    mem1 = new_mem
    syn1 = new_syn
    spk_rec1.append(out)

spk_rec1 = torch.stack(spk_rec1, dim=1)

w2 = torch.empty(hidden_size, output_size, requires_grad=True)
torch.nn.init.uniform_(w2, -0.1, 0.1)

h2 = torch.einsum("abc,cd->abd", (spk_rec1, w2))

loss = h2.sum()
loss.backward()

print("h1 grad max:", h1.grad.abs().max().item() if h1.grad is not None else None)
print("w1 grad max:", w1.grad.abs().max().item() if w1.grad is not None else None)
for i, out in enumerate(outs):
    print(f"out[{i}] grad abs sum:", out.grad.abs().sum().item() if out.grad is not None else None)
for i, mthr in enumerate(mthrs):
    print(f"mthr[{i}] grad abs sum:", mthr.grad.abs().sum().item() if mthr.grad is not None else None)


