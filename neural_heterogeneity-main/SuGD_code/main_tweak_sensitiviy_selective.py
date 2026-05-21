"""
Gradual Tweak K-Hetero — Iterative one-at-a-time neuron selection.

Instead of selecting all K neurons at once after warmup (which causes
a sudden large disruption to the weight-tau co-adaptation), this script:

  Phase 1 (Warmup):   Full-hetero training, all N neurons personalized.
  Phase 2 (Tweak):    Iteratively remove ONE neuron from personalized set
                      → fine-tune 5 epochs → repeat. Each step only
                      prunes 1 redundant tau, giving weights time to adapt.
  Phase 3 (Final):    Continue training with K personalized + shared tau.

Comparison:
  - main_sensitivity_k_hetero.py  : all K selected at once (abrupt)
  - This script                   : K reached gradually (gentle)

Usage:
  python main_tweak_sensitivity_k.py --dataset SHD --model RSNN \
      --k_fraction 0.2 --tweak_interval 5 --sensitivity_method weighted_grad
"""

import os
import sys
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import importlib

from utils import *
from utils_plot import *
from reg_loss import loss, l1_weight_loss
from clipper import *
from data_gen import open_file, get_mini_batch
from SuSpike import SuSpike
spike_fn = SuSpike.apply

from tqdm import tqdm
import argparse
import numpy as np
import copy

# ===== Parameters =====
parser = argparse.ArgumentParser(
    description='Gradual Tweak K-Hetero: iteratively prune one neuron at a time')

parser.add_argument('--seed', type=int, default=1000)
parser.add_argument('--dataset', type=str, default='SHD')
parser.add_argument('--train_path', type=str, default='dataset/train.h5')
parser.add_argument('--test_path', type=str, default='dataset/test.h5')
parser.add_argument('--results_path', type=str, default='results/')
parser.add_argument('--class_list', type=int, nargs='+', default=[])
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--lr_ab', type=float, default=1e-3)
parser.add_argument('--betas', type=float, default=(0.9, 0.999))
parser.add_argument('--weight_decay', type=float, default=0.)
parser.add_argument('--l1_weight_decay', type=float, default=0.)
parser.add_argument('--nb_epochs', type=int, default=50)
parser.add_argument('--drop_last', type=bool, default=True)
parser.add_argument('--sl', type=float, default=0.)
parser.add_argument('--thetal', type=float, default=0.)
parser.add_argument('--su', type=float, default=0.)
parser.add_argument('--thetau', type=float, default=0.)
parser.add_argument('--rate', type=float, default=0.)
parser.add_argument('--p_del', type=float, default=0.)
parser.add_argument('--batch_size', type=int, default=74)
parser.add_argument('--nb_inputs', type=int, default=700)
parser.add_argument('--nb_hidden', type=int, nargs='+', default=[])
parser.add_argument('--nb_recurrent', type=int, nargs='+', default=32)
parser.add_argument('--nb_outputs', type=int, default=20)
parser.add_argument('--time_step', type=float, default=0.002)
parser.add_argument('--nb_steps', type=int, default=500)
parser.add_argument('--tau_syn', type=float, default=10e-3)
parser.add_argument('--tau_mem', type=float, default=20e-3)
parser.add_argument('--threshold', type=float, default=1.)
parser.add_argument('--tref', type=float, default=0.)
parser.add_argument('--dist', type=str, default="gamma")
parser.add_argument('--dist_prms', type=float, default=5)
parser.add_argument('--cuda', type=lambda x: x.lower() == 'true', default=True)
parser.add_argument('--train_ab', type=int, default=0)
parser.add_argument('--het_ab', type=int, default=0)
parser.add_argument('--train_hom_ab', type=int, default=0)
parser.add_argument('--train_th', type=int, default=0)
parser.add_argument('--het_th', type=int, default=0)
parser.add_argument('--train_reset', type=int, default=0)
parser.add_argument('--het_reset', type=int, default=0)
parser.add_argument('--train_rest', type=int, default=0)
parser.add_argument('--het_rest', type=int, default=0)
parser.add_argument('--sparse_data_generator', type=str, default="sparse_data_generator")
parser.add_argument('--time_scale', type=float, nargs='+', default=1.0)
parser.add_argument('--model', type=str, default="RSNN")
parser.add_argument("--savestep", type=int, default=5)
parser.add_argument('--clip', type=int, default=1)
parser.add_argument("--plot_step", type=int, default=50)
parser.add_argument('--k_fraction', type=float, default=0.2)
parser.add_argument('--warmup_epochs', type=int, default=10)
parser.add_argument('--tweak_interval', type=int, default=5,
                    help='Epochs per tweak step: every N epochs, prune 1 neuron & fine-tune')
parser.add_argument('--sensitivity_batches', type=int, default=20)
parser.add_argument('--sensitivity_method', '--method', dest='sensitivity_method',
                    type=str, default='weighted_grad',
                    choices=['grad_abs', 'fisher', 'weighted_grad', 'synaptic_aware'],
                    help='grad_abs=|g|, fisher=g^2, weighted_grad=|g*(p-mean(p))|, synaptic_aware=|g|*||W||')
parser.add_argument('--convert_method', type=str, default='weighted_mean',
                    choices=['mean', 'weighted_mean'],
                    help='mean=simple avg for shared tau; weighted_mean=gradient-weighted avg')
parser.add_argument('--resume', type=lambda x: x.lower() == 'true', default=False)

prms = vars(parser.parse_args())
prms['dtype'] = torch.float
prms['device'] = torch.device("cuda") if prms['cuda'] else torch.device("cpu")
set_seed(prms['seed'])

warmup_epochs = prms['warmup_epochs']
tweak_interval = prms['tweak_interval']
K_frac = prms['k_fraction']
//good
print("=" * 60)
print("Gradual Tweak K-Hetero Experiment")
print("Warmup: {} epochs | Tweak interval: {} epochs | K fraction: {:.0%}".format(
    warmup_epochs, tweak_interval, K_frac))
print("Sensitivity: method={} | Convert: method={}".format(
    prms['sensitivity_method'], prms['convert_method']))
print("Device:", prms['device'], "| Dataset:", prms['dataset'])
print("=" * 60)

sparse_data_generator = getattr(importlib.import_module("data_gen"), prms['sparse_data_generator'])
clipper = ZeroOneClipper()

IS_FEEDFORWARD = prms['model'] in ('SNN', 'SNN_KHetero')


# ===== Helpers =====
def model_forward(model, x_local):
    if IS_FEEDFORWARD:
        return model([x_local])
    else:
        return model(0, 0, x_local)


def get_layer_sizes(prms):
    if IS_FEEDFORWARD:
        return prms['nb_hidden'] if isinstance(prms['nb_hidden'], list) else [prms['nb_hidden']]
    else:
        return prms['nb_recurrent'] if isinstance(prms['nb_recurrent'], list) else [prms['nb_recurrent']]


def compute_tau_sensitivity(model, data_loader, prms, num_batches, method='weighted_grad'):
    device = prms['device']
    model.train()
    sensitivity = {}
    param_values = {}
    batches_seen = 0
    for batch in data_loader:
        if batches_seen >= num_batches:
            break
        x_local, y_local = batch[0].to(device), batch[1].to(device)
        model.zero_grad()
        layer_recs = model_forward(model, x_local)
        out = layer_recs[-1]
        m, _ = torch.max(out[1], 1)
        loss_val = loss(m, layer_recs, y_local, x_local.shape[0], prms)
        loss_val.backward()
        for name, param in model.named_parameters():
            if ('alpha' in name or 'beta' in name) and param.grad is not None:
                g = param.grad.detach()
                val = g.pow(2) if method == 'fisher' else g.abs()
                if name not in sensitivity:
                    sensitivity[name] = torch.zeros_like(val)
                sensitivity[name] += val
                if method == 'weighted_grad':
                    if name not in param_values:
                        param_values[name] = param.detach()
        batches_seen += 1
    for name in sensitivity:
        sensitivity[name] /= batches_seen
    if method == 'weighted_grad':
        return sensitivity, param_values
    return sensitivity, None


def compute_synaptic_aware_score(model, data_loader, prms, num_batches):
    device = prms['device']
    model.train()
    sensitivity = {}
    param_values = {}
    batches_seen = 0
    for batch in data_loader:
        if batches_seen >= num_batches:
            break
        x_local, y_local = batch[0].to(device), batch[1].to(device)
        model.zero_grad()
        layer_recs = model_forward(model, x_local)
        out = layer_recs[-1]
        m, _ = torch.max(out[1], 1)
        loss_val = loss(m, layer_recs, y_local, x_local.shape[0], prms)
        loss_val.backward()
        for name, param in model.named_parameters():
            if ('alpha' in name or 'beta' in name) and param.grad is not None:
                g = param.grad.detach().abs()
                if name not in sensitivity:
                    sensitivity[name] = torch.zeros_like(g)
                sensitivity[name] += g
                if name not in param_values:
                    param_values[name] = param.detach()
        batches_seen += 1
    for name in sensitivity:
        sensitivity[name] /= batches_seen

    layer_sizes = get_layer_sizes(prms)
    scores_per_layer = []
    for i, n_neurons in enumerate(layer_sizes):
        a_key = 'network.{}.alpha'.format(i)
        b_key = 'network.{}.beta'.format(i)
        w_key = 'network.{}.w'.format(i)
        sa = sensitivity.get(a_key, torch.zeros(n_neurons, device=device)).squeeze(0)
        sb = sensitivity.get(b_key, torch.zeros(n_neurons, device=device)).squeeze(0)
        tau_sens = sa + sb
        w_in = model.state_dict().get(w_key, torch.zeros(1, n_neurons))
        w_coupling = w_in.abs().sum(dim=0)
        v_key = 'network.{}.v'.format(i)
        v = model.state_dict().get(v_key)
        if v is not None:
            w_coupling = w_coupling.to(device) + v.abs().sum(dim=0).to(device) + v.abs().sum(dim=1).to(device)
        else:
            w_coupling = w_coupling.to(device)
        if w_coupling.max() > 0:
            w_coupling = w_coupling / (w_coupling.max() + 1e-8)
        scores_per_layer.append(tau_sens * w_coupling)
    return scores_per_layer, sensitivity, param_values


def compute_scores_for_personalized(model, prms, units_train, times_train, labels_train, sens_method):
    """Compute sensitivity scores for currently personalized neurons only.

    Returns:
        scores_per_layer: list of [current_K_i] tensors (scores of personalized neurons)
        sens_dict: full sensitivity dict
        param_vals: full param values dict
        k_indices_per_layer: current personalized indices per layer
    """
    sensitivity_loader = sparse_data_generator(
        units_train, times_train, labels_train, prms,
        shuffle=True, epoch=0, drop_last=False)

    if sens_method == 'synaptic_aware':
        all_scores, sens_dict, param_vals = compute_synaptic_aware_score(
            model, sensitivity_loader, prms, prms['sensitivity_batches'])
    else:
        sens_dict, param_vals = compute_tau_sensitivity(
            model, sensitivity_loader, prms, prms['sensitivity_batches'],
            method=sens_method)

    layer_sizes = get_layer_sizes(prms)
    scores_per_layer = []
    k_indices_per_layer = []

    for i, n_neurons in enumerate(layer_sizes):
        # Extract current K indices from the model
        k_idx = model.state_dict().get('network.{}.k_idx'.format(i))
        if k_idx is not None:
            k_idx = k_idx.cpu().tolist()
        else:
            k_idx = list(range(n_neurons))  # full-hetero warmup model

        if sens_method == 'synaptic_aware':
            full_scores = all_scores[i]  # [N]
        else:
            a_key = 'network.{}.alpha'.format(i)
            b_key = 'network.{}.beta'.format(i)
            sa = sens_dict.get(a_key, torch.zeros(n_neurons)).squeeze(0)
            sb = sens_dict.get(b_key, torch.zeros(n_neurons)).squeeze(0)
            raw = sa + sb
            if sens_method == 'weighted_grad' and param_vals is not None:
                full_scores = torch.zeros(n_neurons, device=prms['device'])
                has_contrib = False
                if a_key in param_vals:
                    pa = param_vals[a_key].squeeze(0)
                    full_scores = full_scores + sa * (pa - pa.mean()).abs()
                    has_contrib = True
                if b_key in param_vals:
                    pb = param_vals[b_key].squeeze(0)
                    full_scores = full_scores + sb * (pb - pb.mean()).abs()
                    has_contrib = True
                if not has_contrib:
                    full_scores = raw
            else:
                full_scores = raw

        # Only care about scores within the personalized set
        k_tensor = torch.tensor(k_idx, dtype=torch.long)
        personalized_scores = full_scores[k_tensor]
        scores_per_layer.append(personalized_scores)
        k_indices_per_layer.append(k_tensor)

    return scores_per_layer, sens_dict, param_vals, k_indices_per_layer


def move_neuron_to_shared(model, layer_idx, neuron_idx, sens_dict, convert_method):
    """In-place surgery: move one neuron from personalized (indiv) to shared group.

    Unlike convert_with_k which rebuilds the entire model (losing fine-tuned
    alpha_indiv values due to shape mismatch), this directly modifies the
    KHetero model's parameters without touching other neurons.

    The shared alpha/beta is updated as a running average:
      new_shared = (old_shared * N_old + neuron_alpha) / (N_old + 1)
    This preserves the fine-tuned shared value's influence.
    """
    layer = model.network[layer_idx]  # KHeteroRecurrentSpikingLayer

    device = model.network[0].alpha_indiv.device if hasattr(model.network[0], 'alpha_indiv') else 'cpu'

    # Find position in k_idx
    k_idx_list = layer.k_idx.cpu().tolist()
    try:
        pos = k_idx_list.index(neuron_idx)
    except ValueError:
        print("  [WARN] neuron {} not in personalized set, skipping".format(neuron_idx))
        return

    # Get current values BEFORE modification
    old_shared_count = len(k_idx_list)  # current shared group size = 0 at init, but we track via total
    # Actually count non-K neurons:
    N = layer.output_size
    current_shared_size = N - len(k_idx_list)

    alpha_j = layer.alpha_indiv[0, pos].detach().item()
    beta_j = layer.beta_indiv[0, pos].detach().item()

    old_alpha_shared = layer.alpha_shared.item()
    old_beta_shared = layer.beta_shared.item()

    if current_shared_size == 0:
        new_alpha = alpha_j
        new_beta = beta_j
    else:
        new_alpha = (old_alpha_shared * current_shared_size + alpha_j) / (current_shared_size + 1)
        new_beta = (old_beta_shared * current_shared_size + beta_j) / (current_shared_size + 1)

    # Remove neuron from personalized params
    keep_mask = torch.ones(len(k_idx_list), dtype=torch.bool, device=device)
    keep_mask[pos] = False

    new_alpha_indiv = layer.alpha_indiv[:, keep_mask].detach().clone()
    new_beta_indiv = layer.beta_indiv[:, keep_mask].detach().clone()

    # Update k_idx and k_mask
    new_k_idx = torch.tensor([idx for i, idx in enumerate(k_idx_list) if i != pos],
                             dtype=torch.long, device=device)
    new_k_mask = torch.zeros(N, dtype=torch.bool, device=device)
    new_k_mask[new_k_idx] = True

    # Replace parameters in-place
    layer.alpha_indiv = nn.Parameter(new_alpha_indiv, requires_grad=layer.alpha_indiv.requires_grad)
    layer.beta_indiv = nn.Parameter(new_beta_indiv, requires_grad=layer.beta_indiv.requires_grad)
    layer.alpha_shared = nn.Parameter(
        torch.tensor([new_alpha], device=device, dtype=layer.alpha_shared.dtype),
        requires_grad=layer.alpha_shared.requires_grad)
    layer.beta_shared = nn.Parameter(
        torch.tensor([new_beta], device=device, dtype=layer.beta_shared.dtype),
        requires_grad=layer.beta_shared.requires_grad)
    layer.register_buffer('k_idx', new_k_idx)
    layer.register_buffer('k_mask', new_k_mask)

    print("  [Surgery] neuron {}→shared | shared α: {:.4f}→{:.4f} (size {}→{})".format(
        neuron_idx, old_alpha_shared, new_alpha, current_shared_size, current_shared_size + 1))


def convert_with_k(warmup_src, k_indices_list, warmup_prms, sens_dict, convert_method, device, dtype):
    """Convert warmup model to KHetero model, keeping k_indices_list neurons personalized.

    warmup_src can be a model (uses .state_dict()) or a plain state_dict.
    Shared tau uses gradient-weighted or simple mean depending on convert_method.
    """
    prms_kh = copy.deepcopy(warmup_prms)
    prms_kh['seed'] = warmup_prms['seed'] + 1000
    set_seed(prms_kh['seed'])

    if IS_FEEDFORWARD:
        KH_class = getattr(importlib.import_module("model"), "SNN_KHetero")
    else:
        KH_class = getattr(importlib.import_module("model"), "RSNN_KHetero")

    kh_model = KH_class(prms_kh, rec=True, k_indices_list=k_indices_list).to(device)
    warmup_state = warmup_src if isinstance(warmup_src, dict) else warmup_src.state_dict()
    kh_state = kh_model.state_dict()

    def _shared_val(prefix, param_key, sens_prefix):
        wa = warmup_state[param_key]
        k_idx = kh_state.get(prefix + '.k_idx',
                             torch.tensor([], dtype=torch.long)).cpu().tolist()
        N = wa.shape[1]
        non_k = sorted(set(range(N)) - set(k_idx))
        if not non_k:
            return wa.mean().item()

        if convert_method == 'weighted_mean' and sens_dict is not None:
            weights = torch.zeros(N, device=device)
            sa = sens_dict.get(sens_prefix + 'alpha')
            sb = sens_dict.get(sens_prefix + 'beta')
            if sa is not None:
                weights += sa.squeeze(0).to(device)
            if sb is not None:
                weights += sb.squeeze(0).to(device)
            w = weights[non_k]
            if w.sum() > 0:
                return (wa[0, non_k].to(device) * w).sum().item() / w.sum().item()
        return wa[:, non_k].mean().item()

    new_state = {}
    for kh_key in kh_state.keys():
        if 'alpha_shared' in kh_key:
            prefix = kh_key.split('.alpha_shared')[0]
            val = _shared_val(prefix, prefix + '.alpha', prefix + '.')
            new_state[kh_key] = torch.tensor([val], device=device, dtype=dtype)
        elif 'beta_shared' in kh_key:
            prefix = kh_key.split('.beta_shared')[0]
            val = _shared_val(prefix, prefix + '.beta', prefix + '.')
            new_state[kh_key] = torch.tensor([val], device=device, dtype=dtype)
        elif 'alpha_indiv' in kh_key:
            prefix = kh_key.split('.alpha_indiv')[0]
            k_idx = kh_state[prefix + '.k_idx'].cpu().tolist()
            new_state[kh_key] = warmup_state[prefix + '.alpha'][:, k_idx]
        elif 'beta_indiv' in kh_key:
            prefix = kh_key.split('.beta_indiv')[0]
            k_idx = kh_state[prefix + '.k_idx'].cpu().tolist()
            new_state[kh_key] = warmup_state[prefix + '.beta'][:, k_idx]
        elif kh_key in warmup_state:
            new_state[kh_key] = warmup_state[kh_key]

    kh_model.load_state_dict(new_state, strict=False)
    return kh_model


def run_tweak_epochs(model, kh_prms, optimizer, scheduler, data_loader_info,
                     device, num_epochs, epoch_offset, desc_prefix="Tweak"):
    """Run N epochs of training + testing, return updated history."""
    units_train, times_train, labels_train = data_loader_info['train']
    units_test, times_test, labels_test = data_loader_info['test']
    num_train = data_loader_info['num_train']
    num_test = data_loader_info['num_test']
    batch_size = data_loader_info['batch_size']
    drop_last = data_loader_info['drop_last']

    train_losses, test_losses = [], []
    train_accs, test_accs = [], []

    for epoch in range(1, num_epochs + 1):
        actual_epoch = epoch_offset + epoch

        batch_train_loss, batch_train_acc = 0.0, 0.0
        train_loader = sparse_data_generator(
            units_train, times_train, labels_train, kh_prms,
            shuffle=True, epoch=actual_epoch, drop_last=drop_last)
        train_batches = num_train // batch_size if drop_last else -(-num_train // batch_size)

        for batch in tqdm(train_loader, total=train_batches,
                          desc="{} E{}".format(desc_prefix, actual_epoch), leave=False):
            x_local, y_local = batch[0].to(device), batch[1].to(device)
            layer_recs = model_forward(model, x_local)
            out = layer_recs[-1]
            m, _ = torch.max(out[1], 1)
            _, am = torch.max(m, 1)
            loss_val = loss(m, layer_recs, y_local, num_train, kh_prms)
            if kh_prms.get('l1_weight_decay', 0.) > 0:
                loss_val = loss_val + l1_weight_loss(model, kh_prms)
            optimizer.zero_grad()
            loss_val.backward()
            optimizer.step()
            if kh_prms['clip']:
                model.apply(clipper)
            batch_train_loss += loss_val.item()
            batch_train_acc += (y_local == am).sum().item()

        train_losses.append(batch_train_loss)
        train_accs.append(batch_train_acc / num_train)

        batch_test_loss, batch_test_acc = 0.0, 0.0
        with torch.no_grad():
            test_loader = sparse_data_generator(
                units_test, times_test, labels_test, kh_prms,
                shuffle=False, epoch=actual_epoch, drop_last=False)
            test_batches = -(-num_test // batch_size)
            for batch in tqdm(test_loader, total=test_batches,
                              desc="{} Test E{}".format(desc_prefix, actual_epoch), leave=False):
                x_local, y_local = batch[0].to(device), batch[1].to(device)
                layer_recs = model_forward(model, x_local)
                out = layer_recs[-1]
                m, _ = torch.max(out[1], 1)
                _, am = torch.max(m, 1)
                loss_val = loss(m, layer_recs, y_local, num_test, kh_prms)
                batch_test_loss += loss_val.item()
                batch_test_acc += (y_local == am).sum().item()

        test_losses.append(batch_test_loss)
        test_accs.append(batch_test_acc / num_test)

        print("{} E{}: train_loss={:.4e} test_loss={:.4e} train_acc={:.4f} test_acc={:.4f}".format(
            desc_prefix, actual_epoch, train_losses[-1], test_losses[-1],
            train_accs[-1], test_accs[-1]))

        scheduler.step()

    return train_losses, test_losses, train_accs, test_accs


# ===== Main Experiment =====
def run_gradual_tweak_experiment(prms, dir_save, dirName):
    lr = prms['lr']
    lr_ab = prms['lr_ab']
    betas = prms['betas']
    nb_epochs = prms['nb_epochs']
    batch_size = prms['batch_size']
    device = prms['device']
    sens_method = prms['sensitivity_method']
    convert_method = prms.get('convert_method', 'weighted_mean')

    prms['alpha'] = float(np.exp(-prms['time_step'] / prms['tau_syn']))
    prms['beta'] = float(np.exp(-prms['time_step'] / prms['tau_mem']))

    print(os.getcwd())
    units_train, times_train, labels_train = open_file(
        os.path.join(os.getcwd(), prms['train_path']))
    units_test, times_test, labels_test = open_file(
        os.path.join(os.getcwd(), prms['test_path']))

    if not prms['class_list']:
        prms['class_list'] = np.unique(labels_train).tolist()
    print("Class list:", prms['class_list'])

    num_train = len(np.where(np.isin(labels_train, prms['class_list']))[0])
    num_test = len(np.where(np.isin(labels_test, prms['class_list']))[0])
    if prms['drop_last']:
        num_train = (num_train // batch_size) * batch_size
    print("Train: {} | Test: {}".format(num_train, num_test))

    layer_sizes = get_layer_sizes(prms)
    N_total = sum(layer_sizes)
    K_target_per_layer = [max(1, int(n * K_frac)) for n in layer_sizes]
    print("Layer sizes: {} | K targets: {}".format(layer_sizes, K_target_per_layer))

    data_loader_info = {
        'train': (units_train, times_train, labels_train),
        'test': (units_test, times_test, labels_test),
        'num_train': num_train, 'num_test': num_test,
        'batch_size': batch_size, 'drop_last': prms['drop_last'],
    }

    ckpt_last = os.path.join(dir_save, dirName, "model_last.pth")

    # ==================== Phase 1: Warmup ====================
    print("\n" + "=" * 60)
    print("PHASE 1: Warmup RSNN (het_ab=1, train_ab=1) for {} epochs".format(warmup_epochs))
    print("=" * 60)

    warmup_prms = copy.deepcopy(prms)
    warmup_prms['het_ab'] = True
    warmup_prms['train_ab'] = True

    RSNN = importlib.import_module("model").RSNN
    model = RSNN(warmup_prms, rec=True).to(device)

    opt_warmup = torch.optim.Adam([
        {'params': [p for n, p in model.named_parameters() if 'alpha' not in n and 'beta' not in n]},
        {'params': [p for n, p in model.named_parameters() if 'alpha' in n or 'beta' in n], 'lr': lr_ab}
    ], lr=lr, betas=betas)
    sched_warmup = torch.optim.lr_scheduler.LambdaLR(
        opt_warmup, lr_lambda=[lambda e: 1, lambda e: 1])
    if prms['clip']:
        model.apply(clipper)

    train_loss_v, test_loss_v = [], []
    train_acc_v, test_acc_v = [], []

    tl, tsl, ta, tsa = run_tweak_epochs(
        model, warmup_prms, opt_warmup, sched_warmup, data_loader_info,
        device, warmup_epochs, 0, desc_prefix="Warmup")
    train_loss_v.extend(tl); test_loss_v.extend(tsl)
    train_acc_v.extend(ta); test_acc_v.extend(tsa)

    # Save warmup model state for reference (original per-neuron tau values)
    warmup_state_ref = {k: v.clone() for k, v in model.state_dict().items()}
    print("Warmup complete. Final acc: train={:.4f} test={:.4f}".format(
        train_acc_v[-1], test_acc_v[-1]))

    # ==================== Phase 2: Gradual Tweak ====================
    print("\n" + "=" * 60)
    print("PHASE 2: Gradual Tweak — prune 1 neuron / {} epochs".format(tweak_interval))
    print("  Start: all {} neurons personalized → Target: {} personalized".format(
        N_total, sum(K_target_per_layer)))
    print("=" * 60)

    # Initial: convert warmup to KHetero with ALL neurons personalized
    # k_indices = all neurons, shared tau unused (but initialized)
    current_k_indices = [torch.arange(n, dtype=torch.long) for n in layer_sizes]

    # Compute initial sensitivity
    scores_per_layer, sens_dict, param_vals, _ = compute_scores_for_personalized(
        model, prms, units_train, times_train, labels_train, sens_method)

    kh_prms = copy.deepcopy(prms)
    kh_prms['het_ab'] = True
    kh_prms['train_ab'] = True

    # Initial conversion: all neurons in K, shared tau = mean of all (placeholder)
    model_kh = convert_with_k(model, current_k_indices, kh_prms, sens_dict,
                              convert_method, device, prms['dtype'])
    del model
    torch.cuda.empty_cache()
    model = model_kh

    opt_tweak = torch.optim.Adam([
        {'params': [p for n, p in model.named_parameters() if 'alpha' not in n and 'beta' not in n]},
        {'params': [p for n, p in model.named_parameters() if 'alpha' in n or 'beta' in n], 'lr': lr_ab}
    ], lr=lr, betas=betas)
    sched_tweak = torch.optim.lr_scheduler.LambdaLR(
        opt_tweak, lr_lambda=[lambda e: 1, lambda e: 1])
    if prms['clip']:
        model.apply(clipper)

    current_epoch = warmup_epochs
    tweak_step = 0
    total_to_prune = sum(layer_sizes) - sum(K_target_per_layer)

    while sum(len(ki) for ki in current_k_indices) > sum(K_target_per_layer):
        tweak_step += 1
        pruned_this_step = False

        for i in range(len(layer_sizes)):
            current_K = len(current_k_indices[i])
            if current_K <= K_target_per_layer[i]:
                continue  # This layer already at target

            # Find the least important personalized neuron in this layer
            pers_scores = scores_per_layer[i]  # [current_K]
            _, min_pos = torch.min(pers_scores, dim=0)
            neuron_to_prune = current_k_indices[i][min_pos.item()].item()

            # Remove it from K
            new_k = torch.tensor([idx for idx in current_k_indices[i].tolist()
                                  if idx != neuron_to_prune], dtype=torch.long)
            current_k_indices[i] = new_k
            pruned_this_step = True
            break  # Only prune 1 neuron per tweak step (across all layers)

        if not pruned_this_step:
            break  # All layers at target

        # In-place surgery: move neuron from personalized → shared (no rebuild!)
        move_neuron_to_shared(model, i, neuron_to_prune, sens_dict, convert_method)

        # Rebuild optimizer for new parameter shapes (alpha_indiv shrunk by 1)
        opt_tweak = torch.optim.Adam([
            {'params': [p for n, p in model.named_parameters() if 'alpha' not in n and 'beta' not in n]},
            {'params': [p for n, p in model.named_parameters() if 'alpha' in n or 'beta' in n], 'lr': lr_ab}
        ], lr=lr, betas=betas)
        sched_tweak = torch.optim.lr_scheduler.LambdaLR(
            opt_tweak, lr_lambda=[lambda e: 1, lambda e: 1])
        if prms['clip']:
            model.apply(clipper)

        # Log the pruning step
        personalized_left = sum(len(ki) for ki in current_k_indices)
        print("\n  >> Tweak step {}: pruned neuron {} in layer {} | {}→{} personalized ({}/{})".format(
            tweak_step, neuron_to_prune, i,
            current_K, len(new_k), personalized_left, sum(layer_sizes)))

        # Fine-tune for tweak_interval epochs
        tl, tsl, ta, tsa = run_tweak_epochs(
            model, kh_prms, opt_tweak, sched_tweak, data_loader_info,
            device, tweak_interval, current_epoch,
            desc_prefix="Tweak-{}".format(tweak_step))

        train_loss_v.extend(tl); test_loss_v.extend(tsl)
        train_acc_v.extend(ta); test_acc_v.extend(tsa)
        current_epoch += tweak_interval

        print("  After tweak {}: acc train={:.4f} test={:.4f}".format(
            tweak_step, train_acc_v[-1], test_acc_v[-1]))

        # Recompute sensitivity for the NEW personalized set
        # (the landscape has changed after fine-tuning)
        if sum(len(ki) for ki in current_k_indices) > sum(K_target_per_layer):
            scores_per_layer, sens_dict, param_vals, _ = compute_scores_for_personalized(
                model, kh_prms, units_train, times_train, labels_train, sens_method)

        # Save checkpoint
        torch.save({
            'epoch': current_epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': opt_tweak.state_dict(),
            'train_loss_v': train_loss_v, 'test_loss_v': test_loss_v,
            'train_acc_v': train_acc_v, 'test_acc_v': test_acc_v,
            'k_indices_list': [ki.tolist() for ki in current_k_indices],
            'tweak_step': tweak_step,
        }, ckpt_last)

    # ==================== Phase 3: Final Training ====================
    remaining = nb_epochs - current_epoch
    if remaining > 0:
        print("\n" + "=" * 60)
        print("PHASE 3: Final training for {} epochs (K={} personalized per layer)".format(
            remaining, [len(ki) for ki in current_k_indices]))
        print("=" * 60)

        tl, tsl, ta, tsa = run_tweak_epochs(
            model, kh_prms, opt_tweak, sched_tweak, data_loader_info,
            device, remaining, current_epoch, desc_prefix="Final")

        train_loss_v.extend(tl); test_loss_v.extend(tsl)
        train_acc_v.extend(ta); test_acc_v.extend(tsa)
        current_epoch += remaining

        torch.save({
            'epoch': current_epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': opt_tweak.state_dict(),
            'train_loss_v': train_loss_v, 'test_loss_v': test_loss_v,
            'train_acc_v': train_acc_v, 'test_acc_v': test_acc_v,
            'k_indices_list': [ki.tolist() for ki in current_k_indices],
        }, ckpt_last)

    return train_loss_v, test_loss_v, train_acc_v, test_acc_v, current_k_indices


def main():
    with cd(prms['dataset']):
        dir_save = prms['results_path']
        k_str = str(prms['k_fraction']).replace('.', 'p')
        dirStr = "TweakKhetero_{}_{}k_{}warm_{}step_{}tweak".format(
            prms['model'], k_str, prms['warmup_epochs'],
            prms['nb_steps'], prms['tweak_interval'])
        dirName = os.path.join(dirStr, 'seed' + str(prms['seed']))
        if not os.path.exists(os.path.join(dir_save, dirName)):
            os.makedirs(os.path.join(dir_save, dirName))
            print("Created:", os.path.join(dir_save, dirName))
        else:
            print("Exists:", os.path.join(dir_save, dirName))

        train_loss_v, test_loss_v, train_acc_v, test_acc_v, k_indices = \
            run_gradual_tweak_experiment(prms, dir_save, dirName)

        print("\n" + "=" * 60)
        print("GRADUAL TWEAK EXPERIMENT COMPLETE")
        print("Final train acc: {:.4f}  test acc: {:.4f}".format(
            train_acc_v[-1], test_acc_v[-1]))
        for i, idx in enumerate(k_indices):
            sizes = get_layer_sizes(prms)
            print("Layer {}: {} personalized / {} total".format(i, len(idx), sizes[i]))
        print("=" * 60)


if __name__ == "__main__":
    main()
