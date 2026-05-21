import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import torch
from SuGD_code.SuSpike import SuSpike
spike_fn = SuSpike.apply

mthr = torch.tensor([-1.5], requires_grad=True)
out = spike_fn(mthr)

out.backward()

print("out:", out.item())
print("mthr grad:", mthr.grad.item() if mthr.grad is not None else None)
