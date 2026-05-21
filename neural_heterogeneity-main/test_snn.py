import sys
import os
import torch
import argparse
sys.path.append(os.path.join(os.path.dirname(__file__), 'SuGD_code'))
from model import SNN

prms = {}
prms['nb_inputs'] = 700
prms['nb_hidden'] = [128]
prms['nb_outputs'] = 20
prms['time_step'] = 0.5e-3
prms['nb_steps'] = 100
prms['tau_syn'] = 10e-3
prms['tau_mem'] = 20e-3
prms['alpha'] = 0.9
prms['beta'] = 0.8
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

model = SNN(prms, rec=True)
x = torch.rand(2, 100, 700) > 0.9
x = x.float()

out = model([x])
print("out shape", len(out), len(out[0]))
print("mem shape", out[-1][1].shape) # membrane potential
m, _ = torch.max(out[-1][1], 1)
print("max mem", m)
loss = m.sum()
loss.backward()
print("grad sum", model.network[0].w.grad.sum())
