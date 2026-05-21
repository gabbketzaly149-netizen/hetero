import torch

# Sequence of 5 elements, all zeros
x = torch.zeros(2, 5, 3, requires_grad=True)

# Add a tiny bit of value to x to see if gradient flows
# x = x + torch.randn_like(x) * 1e-5

m, idx = torch.max(x, 1)

loss = m.sum()
loss.backward()

print("idx:", idx)
print("x.grad:")
print(x.grad)
