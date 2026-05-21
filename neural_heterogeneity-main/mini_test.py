import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import torch
from SuGD_code.SuSpike import SuSpike
spike_fn = SuSpike.apply

w = torch.tensor([[1.0]], requires_grad=True)
x = torch.tensor([[0.5]])

h = x @ w # shape (1, 1)

syn = torch.zeros(1, 1)
mem = torch.zeros(1, 1)
th = 1.0

# step 0
new_syn = 0.5 * syn + h
new_mem = 0.5 * mem + 0.5 * new_syn

mem = new_mem
syn = new_syn

# step 1
mthr = mem - th
out = spike_fn(mthr)

loss = out.sum()
loss.backward()

print("w.grad:", w.grad)
