"""
Group-Hetero layer with trainable group-level threshold.

Extends the group-hetero concept (G groups share tau) to also share
threshold per group. Each group has its own:
  - alpha_groups[g] (synaptic decay)
  - beta_groups[g]  (membrane decay)
  - th_groups[g]     (spiking threshold)

Comparison target: main_sensitivity_k_hetero.py (tau-only K-hetero).
"""
import torch
import torch.nn as nn
import numpy as np
import math

from utils import set_seed
from SuSpike import SuSpike

spike_fn = SuSpike.apply


def dist_fn(dist):
    return {
        'gamma': lambda mean, k, size: np.random.gamma(k, scale=mean / k, size=size),
        'normal': lambda mean, k, size: np.random.normal(loc=mean, scale=mean / np.sqrt(k), size=size),
        'uniform': lambda _, maximum, size: np.random.uniform(low=0, high=maximum, size=size),
    }[dist.lower()]


class GroupHeteroThRecurrentSpikingLayer(nn.Module):
    """Recurrent LIF layer with G groups sharing tau AND threshold.

    Each group g has: alpha_groups[g], beta_groups[g], th_groups[g].
    Neurons in the same group share all three parameters.
    """

    def __init__(self, input_size, output_size, prms, group_assignment):
        super(GroupHeteroThRecurrentSpikingLayer, self).__init__()
        self.device = prms['device']
        self.dtype = prms['dtype']
        self.dist_prms = prms['dist_prms']
        set_seed(prms['seed'])

        self.output_size = output_size
        self.nb_steps = prms['nb_steps']

        G = int(group_assignment.max().item()) + 1
        self.G = G

        self.register_buffer('group_assignment', group_assignment.to(torch.long))

        # Group-level tau params
        self.alpha_groups = nn.Parameter(
            torch.empty((1, G), device=self.device, dtype=self.dtype),
            requires_grad=bool(prms['train_ab']))
        self.beta_groups = nn.Parameter(
            torch.empty((1, G), device=self.device, dtype=self.dtype),
            requires_grad=bool(prms['train_ab']))
        nn.init.constant_(self.alpha_groups, prms['alpha'])
        nn.init.constant_(self.beta_groups, prms['beta'])

        # Group-level threshold params
        self.th_groups = nn.Parameter(
            torch.empty((1, G), device=self.device, dtype=self.dtype),
            requires_grad=bool(prms['train_th']))
        nn.init.constant_(self.th_groups, prms.get('threshold', 1.))

        # Weights
        self.w = nn.Parameter(
            torch.empty((input_size, output_size), device=self.device, dtype=self.dtype, requires_grad=True))
        self.v = nn.Parameter(
            torch.empty((output_size, output_size), device=self.device, dtype=self.dtype, requires_grad=True))

        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.w)
        bound = 1 / math.sqrt(fan_in)
        nn.init.uniform_(self.w, -bound, bound)

        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.v)
        bound = 1 / math.sqrt(fan_in)
        nn.init.uniform_(self.v, -bound, bound)

        # Reset and rest (still per-neuron for now, could be grouped in future)
        self.reset = nn.Parameter(
            torch.empty((1, output_size), device=self.device, dtype=self.dtype),
            requires_grad=bool(prms['train_reset']))
        if prms['het_reset']:
            nn.init.uniform_(self.reset, a=-0.5, b=0.5)
        else:
            nn.init.constant_(self.reset, 0.)

        self.rest = nn.Parameter(
            torch.empty((1, output_size), device=self.device, dtype=self.dtype),
            requires_grad=bool(prms['train_rest']))
        if prms['het_rest']:
            nn.init.uniform_(self.rest, a=-0.5, b=0.5)
        else:
            nn.init.constant_(self.rest, 0.)

    def _build_effective_params(self):
        """Broadcast group-level alpha/beta/threshold to per-neuron."""
        alpha_eff = self.alpha_groups[:, self.group_assignment]
        beta_eff = self.beta_groups[:, self.group_assignment]
        th_eff = self.th_groups[:, self.group_assignment]
        return alpha_eff, beta_eff, th_eff

    def update_group_assignment(self, new_assignment):
        """Replace group_assignment and re-average group params."""
        old_assign = self.group_assignment
        new_assign = new_assignment.to(self.device, dtype=torch.long)
        new_G = int(new_assign.max().item()) + 1

        old_alpha_eff, old_beta_eff, old_th_eff = self._build_effective_params()

        new_alpha = torch.zeros(1, new_G, device=self.device, dtype=self.dtype)
        new_beta = torch.zeros(1, new_G, device=self.device, dtype=self.dtype)
        new_th = torch.zeros(1, new_G, device=self.device, dtype=self.dtype)

        for g in range(new_G):
            mask = (new_assign == g)
            if mask.any():
                new_alpha[0, g] = old_alpha_eff[0, mask].mean()
                new_beta[0, g] = old_beta_eff[0, mask].mean()
                new_th[0, g] = old_th_eff[0, mask].mean()

        self.alpha_groups = nn.Parameter(new_alpha, requires_grad=self.alpha_groups.requires_grad)
        self.beta_groups = nn.Parameter(new_beta, requires_grad=self.beta_groups.requires_grad)
        self.th_groups = nn.Parameter(new_th, requires_grad=self.th_groups.requires_grad)
        self.register_buffer('group_assignment', new_assign)
        self.G = new_G

    def forward(self, inputs):
        h = torch.einsum("abc,cd->abd", (inputs[-1], self.w))
        batch_size = h.shape[0]

        syn = torch.zeros((batch_size, self.output_size), device=self.device, dtype=self.dtype)
        mem = torch.zeros((batch_size, self.output_size), device=self.device, dtype=self.dtype)

        syn_rec = [syn]
        mem_rec = [mem]
        spk_rec = [mem]

        alpha_eff, beta_eff, th_eff = self._build_effective_params()

        for t in range(self.nb_steps - 1):
            mthr = mem - th_eff
            out = spike_fn(mthr)
            rst = torch.zeros_like(mem)
            c = (mthr > 0)
            rst[c] = torch.ones_like(mem)[c]

            new_syn = alpha_eff * syn + h[:, t] + torch.mm(out, self.v)
            new_mem = beta_eff * (mem - self.rest) + self.rest + \
                      (1 - beta_eff.detach()) * syn - rst * (th_eff.detach() - self.reset)

            mem = new_mem
            syn = new_syn

            syn_rec.append(syn)
            mem_rec.append(mem)
            spk_rec.append(out)

        syn_rec = torch.stack(syn_rec, dim=1)
        mem_rec = torch.stack(mem_rec, dim=1)
        spk_rec = torch.stack(spk_rec, dim=1)

        return (syn_rec, mem_rec, spk_rec)
