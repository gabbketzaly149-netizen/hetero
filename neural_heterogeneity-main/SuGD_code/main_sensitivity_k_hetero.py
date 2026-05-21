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
    description='K-Hetero SNN/RSNN: top-K tau-sensitive neurons get personalized tau, rest share tau')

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
parser.add_argument('--time_scale', type=float, nargs='+', default= 1.0)
parser.add_argument('--model', type=str, default="RSNN")
parser.add_argument("--savestep", type=int, default=5)
parser.add_argument('--clip', type=int, default=1)
parser.add_argument("--plot_step", type=int, default=50)
parser.add_argument('--k_fraction', type=float, default=0.2)
parser.add_argument('--warmup_epochs', type=int, default=10)
parser.add_argument('--sensitivity_batches', type=int, default=20)
parser.add_argument('--sensitivity_method', '--method', dest='sensitivity_method',
                    type=str, default='weighted_grad',
                    choices=['grad_abs', 'fisher', 'weighted_grad', 'synaptic_aware'],
                    help='grad_abs=|g|, fisher=g^2, weighted_grad=|g*(p-mean(p))|, synaptic_aware=|g|*||W||')
parser.add_argument('--convert_method', type=str, default='mean',
                    choices=['mean', 'weighted_mean'],
                    help='mean=simple avg for shared tau; weighted_mean=gradient-weighted avg')
parser.add_argument('--resume', type=lambda x: x.lower() == 'true', default=False)

prms = vars(parser.parse_args())
prms['dtype'] = torch.float
prms['device'] = torch.device("cuda") if prms['cuda'] else torch.device("cpu")
set_seed(prms['seed'])
print("Dataset:", prms['dataset'])
print("Device:", prms['device'])
print("Model:", prms['model'])
print("K fraction: {}, Warmup: {} epochs".format(prms['k_fraction'], prms['warmup_epochs']))
print("Sensitivity: method={}, batches={}".format(prms['sensitivity_method'], prms['sensitivity_batches']))
print("Convert: method={}".format(prms.get('convert_method', 'mean')))
print("nb_steps: {}, time_step: {}".format(prms['nb_steps'], prms['time_step']))

sparse_data_generator = getattr(importlib.import_module("data_gen"), prms['sparse_data_generator'])
clipper = ZeroOneClipper()

# Determine if using feedforward (SNN) or recurrent (RSNN) model
IS_FEEDFORWARD = prms['model'] in ('SNN', 'SNN_KHetero')


# ===== Forward call helper =====
def model_forward(model, x_local):
    """Call model forward with correct convention for SNN vs RSNN."""
    if IS_FEEDFORWARD:
        return model([x_local])
    else:
        return model(0, 0, x_local)


# ===== Tau Sensitivity Computation =====
def compute_tau_sensitivity(model, data_loader, prms, num_batches, method='weighted_grad'):
    """Compute per-neuron sensitivity to tau changes.

    Methods:
      - grad_abs:    average |dL/dp| per parameter
      - fisher:      average (dL/dp)^2 per parameter (diagonal Fisher)
      - weighted_grad: returns both raw |grad| and param values for
        weighted scoring in Phase 2
    """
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
                if method == 'fisher':
                    val = g.pow(2)
                else:
                    val = g.abs()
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
    """Compute per-neuron STCS (Synaptic-Tau Co-adaptation Score).

    STCS_i = |grad_tau_i| * (||W_in[:,i]|| + ||V[:,i]|| + ||V[i,:]||)

    The weight coupling term captures how strongly each neuron is connected
    to the rest of the network through synapses. A neuron with large weight
    norms AND high tau sensitivity has tight weight-tau co-adaptation and
    should keep personalized tau.

    Returns:
        scores_per_layer: list of [N_i] tensors, higher = more important
        sensitivity: dict of per-param sensitivity (same format as compute_tau_sensitivity)
        param_vals: dict of per-param values
    """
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

    # Extract weight coupling per layer
    if IS_FEEDFORWARD:
        nb_hidden = prms['nb_hidden'] if isinstance(prms['nb_hidden'], list) else [prms['nb_hidden']]
        layer_sizes = nb_hidden
    else:
        layer_sizes = prms['nb_recurrent'] if isinstance(prms['nb_recurrent'], list) else [prms['nb_recurrent']]

    scores_per_layer = []
    for i, n_neurons in enumerate(layer_sizes):
        a_key = 'network.{}.alpha'.format(i)
        b_key = 'network.{}.beta'.format(i)
        w_key = 'network.{}.w'.format(i)

        sa = sensitivity.get(a_key, torch.zeros(n_neurons, device=device)).squeeze(0)
        sb = sensitivity.get(b_key, torch.zeros(n_neurons, device=device)).squeeze(0)
        tau_sens = sa + sb  # combined tau gradient magnitude

        # Weight coupling: ||W_in[:,j]||_1 + ||V[:,j]||_1 + ||V[j,:]||_1
        w_in = model.state_dict().get(w_key, torch.zeros(1, n_neurons))
        w_coupling = w_in.abs().sum(dim=0)  # [N] — incoming weight norm

        v_key = 'network.{}.v'.format(i)
        v = model.state_dict().get(v_key)
        if v is not None:
            v_coupling_in = v.abs().sum(dim=0)   # [N] — recurrent input to neuron j
            v_coupling_out = v.abs().sum(dim=1)  # [N] — recurrent output from neuron j
            weight_coupling = w_coupling.to(device) + v_coupling_in.to(device) + v_coupling_out.to(device)
        else:
            weight_coupling = w_coupling.to(device)

        # Normalize weight coupling to same scale as tau_sens (avoid one dominating)
        if weight_coupling.max() > 0:
            weight_coupling = weight_coupling / (weight_coupling.max() + 1e-8)

        # STCS = tau sensitivity * weight coupling
        scores = tau_sens * weight_coupling

        scores_per_layer.append(scores)

    return scores_per_layer, sensitivity, param_values


# ===== Model Conversion =====
def convert_warmup_to_khetero(warmup_model, k_indices_list, prms, seed_offset=0):
    """Convert warm-up model (SNN or RSNN) to KHetero version.

    Copies weights, maps alpha/beta to shared + individual parameters.
    """
    prms_kh = copy.deepcopy(prms)
    prms_kh['seed'] = prms['seed'] + seed_offset
    set_seed(prms_kh['seed'])

    if IS_FEEDFORWARD:
        KH_class = getattr(importlib.import_module("model"), "SNN_KHetero")
    else:
        KH_class = getattr(importlib.import_module("model"), "RSNN_KHetero")

    kh_model = KH_class(prms_kh, rec=True, k_indices_list=k_indices_list).to(prms['device'])
    warmup_state = warmup_model.state_dict()
    kh_state = kh_model.state_dict()

    new_state = {}
    for kh_key in kh_state.keys():
        if 'alpha_shared' in kh_key:
            prefix = kh_key.split('.alpha_shared')[0]
            wa_key = prefix + '.alpha'
            k_idx = kh_state.get(prefix + '.k_idx',
                                 torch.tensor([], dtype=torch.long)).cpu().tolist()
            wa = warmup_state[wa_key]
            N = wa.shape[1]
            non_k = sorted(set(range(N)) - set(k_idx))
            shared_val = wa[:, non_k].mean().item() if non_k else wa.mean().item()
            new_state[kh_key] = torch.tensor([shared_val], device=prms['device'], dtype=prms['dtype'])
        elif 'beta_shared' in kh_key:
            prefix = kh_key.split('.beta_shared')[0]
            wb_key = prefix + '.beta'
            k_idx = kh_state.get(prefix + '.k_idx',
                                 torch.tensor([], dtype=torch.long)).cpu().tolist()
            wb = warmup_state[wb_key]
            N = wb.shape[1]
            non_k = sorted(set(range(N)) - set(k_idx))
            shared_val = wb[:, non_k].mean().item() if non_k else wb.mean().item()
            new_state[kh_key] = torch.tensor([shared_val], device=prms['device'], dtype=prms['dtype'])
        elif 'alpha_indiv' in kh_key:
            prefix = kh_key.split('.alpha_indiv')[0]
            wa_key = prefix + '.alpha'
            k_idx = kh_state[prefix + '.k_idx'].cpu().tolist()
            new_state[kh_key] = warmup_state[wa_key][:, k_idx]
        elif 'beta_indiv' in kh_key:
            prefix = kh_key.split('.beta_indiv')[0]
            wb_key = prefix + '.beta'
            k_idx = kh_state[prefix + '.k_idx'].cpu().tolist()
            new_state[kh_key] = warmup_state[wb_key][:, k_idx]
        elif kh_key in warmup_state:
            new_state[kh_key] = warmup_state[kh_key]

    kh_model.load_state_dict(new_state, strict=False)
    return kh_model


def convert_warmup_to_khetero_weighted(warmup_model, k_indices_list, prms,
                                       sens_dict, seed_offset=0):
    """Convert warm-up model using gradient-weighted mean for shared tau.

    Instead of simple mean: τ_shared = mean(τ_j for j not in K)
    Uses weighted mean:  τ_shared = Σ |∇τ_j| · τ_j  /  Σ |∇τ_j|

    This prioritizes high-sensitivity neurons: the shared tau stays close
    to the values of neurons whose tau matters most for the loss. Low-
    sensitivity neurons can be pulled further from their original tau
    with less damage to accuracy.
    """
    prms_kh = copy.deepcopy(prms)
    prms_kh['seed'] = prms['seed'] + seed_offset
    set_seed(prms_kh['seed'])

    if IS_FEEDFORWARD:
        KH_class = getattr(importlib.import_module("model"), "SNN_KHetero")
    else:
        KH_class = getattr(importlib.import_module("model"), "RSNN_KHetero")

    kh_model = KH_class(prms_kh, rec=True, k_indices_list=k_indices_list).to(prms['device'])
    warmup_state = warmup_model.state_dict()
    kh_state = kh_model.state_dict()

    def _grad_weighted_mean(prefix, param_key, sens_prefix, device, dtype):
        wa = warmup_state[param_key]  # [1, N]
        k_idx = kh_state.get(prefix + '.k_idx',
                             torch.tensor([], dtype=torch.long)).cpu().tolist()
        N = wa.shape[1]
        non_k = sorted(set(range(N)) - set(k_idx))
        if not non_k:
            return wa.mean().item()

        # Build gradient-based weights: |∇α| + |∇β| for each neuron
        if sens_dict is not None:
            grad_weights = torch.zeros(N, device=device)
            sa = sens_dict.get(sens_prefix + 'alpha')
            sb = sens_dict.get(sens_prefix + 'beta')
            if sa is not None:
                grad_weights += sa.squeeze(0).to(device)
            if sb is not None:
                grad_weights += sb.squeeze(0).to(device)
            w = grad_weights[non_k]
            if w.sum() > 0:
                return (wa[0, non_k].to(device) * w).sum().item() / w.sum().item()

        return wa[:, non_k].mean().item()

    new_state = {}
    for kh_key in kh_state.keys():
        if 'alpha_shared' in kh_key:
            prefix = kh_key.split('.alpha_shared')[0]
            wa_key = prefix + '.alpha'
            val = _grad_weighted_mean(prefix, wa_key, prefix + '.',
                                      prms['device'], prms['dtype'])
            new_state[kh_key] = torch.tensor([val], device=prms['device'], dtype=prms['dtype'])
        elif 'beta_shared' in kh_key:
            prefix = kh_key.split('.beta_shared')[0]
            wb_key = prefix + '.beta'
            val = _grad_weighted_mean(prefix, wb_key, prefix + '.',
                                      prms['device'], prms['dtype'])
            new_state[kh_key] = torch.tensor([val], device=prms['device'], dtype=prms['dtype'])
        elif 'alpha_indiv' in kh_key:
            prefix = kh_key.split('.alpha_indiv')[0]
            wa_key = prefix + '.alpha'
            k_idx = kh_state[prefix + '.k_idx'].cpu().tolist()
            new_state[kh_key] = warmup_state[wa_key][:, k_idx]
        elif 'beta_indiv' in kh_key:
            prefix = kh_key.split('.beta_indiv')[0]
            wb_key = prefix + '.beta'
            k_idx = kh_state[prefix + '.k_idx'].cpu().tolist()
            new_state[kh_key] = warmup_state[wb_key][:, k_idx]
        elif kh_key in warmup_state:
            new_state[kh_key] = warmup_state[kh_key]

    kh_model.load_state_dict(new_state, strict=False)
    return kh_model


# ===== Full Experiment =====
def run_khetero_experiment(prms, dir_save, dirName):
    lr = prms['lr']
    lr_ab = prms['lr_ab']
    betas = prms['betas']
    nb_epochs = prms['nb_epochs']
    warmup_epochs = prms['warmup_epochs']
    batch_size = prms['batch_size']
    device = prms['device']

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

    num_train_samples = len(np.where(np.isin(labels_train, prms['class_list']))[0])
    num_test_samples = len(np.where(np.isin(labels_test, prms['class_list']))[0])
    if prms['drop_last']:
        num_train_samples = (num_train_samples // batch_size) * batch_size
    print("Training samples:", num_train_samples)
    print("Test samples:", num_test_samples)

    # ===== Checkpoint paths =====
    ckpt_warmup = os.path.join(dir_save, dirName, "checkpoint_warmup.pth")
    ckpt_phase2 = os.path.join(dir_save, dirName, "checkpoint_phase2.pth")
    ckpt_khetero = os.path.join(dir_save, dirName, "checkpoint_khetero.pth")
    ckpt_last = os.path.join(dir_save, dirName, "model_last.pth")

    # ===== Resume detection =====
    resume_phase = None  # None, 'warmup', 'phase2', 'khetero'
    resume_data = None
    savestep = prms['savestep']
    if prms.get('resume', False):
        if os.path.exists(ckpt_khetero):
            resume_phase = 'khetero'
            resume_data = torch.load(ckpt_khetero, map_location=device)
            print("Resume: found Phase 3 checkpoint (epoch {})".format(resume_data['epoch']))
        elif os.path.exists(ckpt_phase2):
            resume_phase = 'phase2'
            resume_data = torch.load(ckpt_phase2, map_location=device)
            print("Resume: found Phase 2 checkpoint (K selected)")
        elif os.path.exists(ckpt_warmup):
            resume_phase = 'warmup'
            resume_data = torch.load(ckpt_warmup, map_location=device)
            print("Resume: found Phase 1 checkpoint (epoch {})".format(resume_data['epoch']))
        else:
            print("Resume: no checkpoint found, starting from scratch")

    # Initialize history arrays
    if resume_phase == 'khetero':
        train_loss_v = resume_data['train_loss_v']
        test_loss_v = resume_data['test_loss_v']
        train_acc_v = resume_data['train_acc_v']
        test_acc_v = resume_data['test_acc_v']
        all_k_indices = [torch.tensor(idx).to(torch.long) for idx in resume_data['k_indices_list']]
    elif resume_phase == 'phase2':
        train_loss_v = resume_data['train_loss_v']
        test_loss_v = resume_data['test_loss_v']
        train_acc_v = resume_data['train_acc_v']
        test_acc_v = resume_data['test_acc_v']
        all_k_indices = [torch.tensor(idx).to(torch.long) for idx in resume_data['all_k_indices']]
    elif resume_phase == 'warmup':
        train_loss_v = resume_data['train_loss_v']
        test_loss_v = resume_data['test_loss_v']
        train_acc_v = resume_data['train_acc_v']
        test_acc_v = resume_data['test_acc_v']
    else:
        train_loss_v, test_loss_v = [], []
        train_acc_v, test_acc_v = [], []

    # ==================== PHASE 1: Warm-up ====================
    print("\n" + "=" * 60)
    print("PHASE 1: Warm-up {} (het_ab=1, train_ab=1) for {} epochs".format(
        prms['model'], warmup_epochs))
    print("=" * 60)

    warmup_prms = copy.deepcopy(prms)
    warmup_prms['het_ab'] = True
    warmup_prms['train_ab'] = True

    WarmupClass = getattr(importlib.import_module("model"), prms['model'])
    model = WarmupClass(warmup_prms, rec=True).to(device)

    optimizer = torch.optim.Adam([
        {'params': [p for n, p in model.named_parameters() if 'alpha' not in n and 'beta' not in n]},
        {'params': [p for n, p in model.named_parameters() if 'alpha' in n or 'beta' in n], 'lr': lr_ab}
    ], lr=lr, betas=betas)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=[lambda e: 1, lambda e: 1])
    if prms['clip']:
        model.apply(clipper)

    if resume_phase == 'warmup':
        model.load_state_dict(resume_data['model_state_dict'])
        optimizer.load_state_dict(resume_data['optimizer_state_dict'])
        scheduler.load_state_dict(resume_data['scheduler_state_dict'])
        start_warmup_epoch = resume_data['epoch'] + 1
    elif resume_phase in ('khetero', 'phase2'):
        start_warmup_epoch = warmup_epochs + 1  # skip Phase 1
    else:
        start_warmup_epoch = 1

    for epoch in range(start_warmup_epoch, warmup_epochs + 1):
        batch_train_loss, batch_train_acc = 0.0, 0.0
        training_data_loader = sparse_data_generator(
            units_train, times_train, labels_train, warmup_prms,
            shuffle=True, epoch=epoch, drop_last=prms['drop_last'])
        train_batches = num_train_samples // batch_size if prms['drop_last'] else -(-num_train_samples // batch_size)

        for batch in tqdm(training_data_loader, total=train_batches,
                          desc="Warmup {}".format(epoch), leave=False):
            x_local, y_local = batch[0].to(device), batch[1].to(device)
            layer_recs = model_forward(model, x_local)
            out = layer_recs[-1]
            m, _ = torch.max(out[1], 1)
            _, am = torch.max(m, 1)
            loss_val = loss(m, layer_recs, y_local, num_train_samples, warmup_prms)
            if prms.get('l1_weight_decay', 0.) > 0:
                loss_val = loss_val + l1_weight_loss(model, prms)
            optimizer.zero_grad()
            loss_val.backward()
            optimizer.step()
            if prms['clip']:
                model.apply(clipper)
            batch_train_loss += loss_val.item()
            batch_train_acc += (y_local == am).sum().item()

        train_loss_v.append(batch_train_loss)
        train_acc_v.append(batch_train_acc / num_train_samples)

        batch_test_loss, batch_test_acc = 0.0, 0.0
        with torch.no_grad():
            testing_data_loader = sparse_data_generator(
                units_test, times_test, labels_test, warmup_prms,
                shuffle=False, epoch=epoch, drop_last=False)
            test_batches = -(-num_test_samples // batch_size)
            for batch in tqdm(testing_data_loader, total=test_batches,
                              desc="Warmup Test {}".format(epoch), leave=False):
                x_local, y_local = batch[0].to(device), batch[1].to(device)
                layer_recs = model_forward(model, x_local)
                out = layer_recs[-1]
                m, _ = torch.max(out[1], 1)
                _, am = torch.max(m, 1)
                loss_val = loss(m, layer_recs, y_local, num_test_samples, warmup_prms)
                batch_test_loss += loss_val.item()
                batch_test_acc += (y_local == am).sum().item()

        test_loss_v.append(batch_test_loss)
        test_acc_v.append(batch_test_acc / num_test_samples)

        print("Warmup {}: train_loss={:.4e} test_loss={:.4e} train_acc={:.4f} test_acc={:.4f}".format(
            epoch, train_loss_v[-1], test_loss_v[-1], train_acc_v[-1], test_acc_v[-1]))

        if epoch % savestep == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_loss_v': train_loss_v,
                'test_loss_v': test_loss_v,
                'train_acc_v': train_acc_v,
                'test_acc_v': test_acc_v,
            }, ckpt_warmup)
            print("Warmup checkpoint saved at epoch {}".format(epoch))

    # ==================== PHASE 2: Select K neurons ====================
    if resume_phase in ('khetero', 'phase2'):
        print("\n" + "=" * 60)
        print("PHASE 2: Skipped (K already selected, loaded from checkpoint)")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("PHASE 2: Computing tau sensitivity, selecting K={:.0%} neurons".format(
            prms['k_fraction']))
        print("=" * 60)

        sensitivity_loader = sparse_data_generator(
            units_train, times_train, labels_train, warmup_prms,
            shuffle=True, epoch=0, drop_last=False)
        sens_method = prms['sensitivity_method']

        if sens_method == 'synaptic_aware':
            scores_per_layer, sens_dict, param_vals = compute_synaptic_aware_score(
                model, sensitivity_loader, warmup_prms, prms['sensitivity_batches'])
        else:
            sens_dict, param_vals = compute_tau_sensitivity(
                model, sensitivity_loader, warmup_prms, prms['sensitivity_batches'],
                method=sens_method)

        # Determine layers to select from
        if IS_FEEDFORWARD:
            nb_hidden = prms['nb_hidden'] if isinstance(prms['nb_hidden'], list) else [prms['nb_hidden']]
            layer_sizes = nb_hidden
        else:
            layer_sizes = prms['nb_recurrent'] if isinstance(prms['nb_recurrent'], list) else [prms['nb_recurrent']]

        all_k_indices = []
        for i, n_neurons in enumerate(layer_sizes):
            if sens_method == 'synaptic_aware' and scores_per_layer is not None:
                # STCS scores already computed, use directly
                scores = scores_per_layer[i]
            else:
                a_key = 'network.{}.alpha'.format(i)
                b_key = 'network.{}.beta'.format(i)

                def get_scores(sens, key):
                    if key in sens:
                        return sens[key].squeeze(0)
                    return None

                sa = get_scores(sens_dict, a_key)
                sb = get_scores(sens_dict, b_key)

                if sa is not None and sb is not None:
                    raw_scores = sa + sb
                elif sa is not None:
                    raw_scores = sa
                elif sb is not None:
                    raw_scores = sb
                else:
                    print("  Warning: no sensitivity data for layer {}, random select".format(i))
                    raw_scores = torch.rand(n_neurons)

                if sens_method == 'weighted_grad' and param_vals is not None:
                    scores = torch.zeros(n_neurons, device=prms['device'])
                    has_contrib = False
                    if sa is not None and a_key in param_vals:
                        pa = param_vals[a_key].squeeze(0)
                        scores = scores + sa * (pa - pa.mean()).abs()
                        has_contrib = True
                    if sb is not None and b_key in param_vals:
                        pb = param_vals[b_key].squeeze(0)
                        scores = scores + sb * (pb - pb.mean()).abs()
                        has_contrib = True
                    if not has_contrib:
                        scores = raw_scores
                else:
                    scores = raw_scores

            K = max(1, int(n_neurons * prms['k_fraction']))
            _, top_idx = torch.topk(scores, K)
            all_k_indices.append(top_idx.cpu().to(torch.long))
            print("  Layer {}: {} neurons -> top {} | score range [{:.2e}, {:.2e}] | method={}".format(
                i, n_neurons, K, scores.min().item(), scores.max().item(), sens_method))

        # Save Phase 2 checkpoint immediately
        torch.save({
            'warmup_model_state_dict': model.state_dict(),
            'all_k_indices': [idx.tolist() for idx in all_k_indices],
            'train_loss_v': train_loss_v,
            'test_loss_v': test_loss_v,
            'train_acc_v': train_acc_v,
            'test_acc_v': test_acc_v,
        }, ckpt_phase2)
        print("Phase 2 checkpoint saved (K selected)")

    # ==================== PHASE 3: K-Hetero Training ====================
    remaining = nb_epochs - warmup_epochs
    print("\n" + "=" * 60)
    print("PHASE 3: K-Hetero training for {} epochs".format(remaining))
    print("=" * 60)

    kh_prms = copy.deepcopy(prms)
    kh_prms['het_ab'] = True
    kh_prms['train_ab'] = True

    if resume_phase == 'khetero':
        if IS_FEEDFORWARD:
            KH_class = getattr(importlib.import_module("model"), "SNN_KHetero")
        else:
            KH_class = getattr(importlib.import_module("model"), "RSNN_KHetero")
        kh_model = KH_class(kh_prms, rec=True, k_indices_list=all_k_indices).to(device)
        kh_model.load_state_dict(resume_data['model_state_dict'])
    elif resume_phase == 'phase2':
        warmup_model = WarmupClass(warmup_prms, rec=True).to(device)
        warmup_model.load_state_dict(resume_data['warmup_model_state_dict'])
        # Resume: sens_dict not saved, fall back to simple mean
        kh_model = convert_warmup_to_khetero(warmup_model, all_k_indices, kh_prms,
                                             seed_offset=warmup_epochs)
        del warmup_model
        torch.cuda.empty_cache()
    else:
        convert_method = prms.get('convert_method', 'mean')
        if convert_method == 'weighted_mean' and sens_dict is not None:
            print("  Using gradient-weighted mean for shared tau")
            kh_model = convert_warmup_to_khetero_weighted(
                model, all_k_indices, kh_prms, sens_dict,
                seed_offset=warmup_epochs)
        else:
            print("  Using simple mean for shared tau")
            kh_model = convert_warmup_to_khetero(model, all_k_indices, kh_prms,
                                                 seed_offset=warmup_epochs)
        del model
        torch.cuda.empty_cache()

    ab_personal = sum(p.numel() for n, p in kh_model.named_parameters()
                      if 'indiv' in n)
    ab_shared = sum(p.numel() for n, p in kh_model.named_parameters()
                    if 'shared' in n)
    print("AB params: {} personal + {} shared = {} total".format(
        ab_personal, ab_shared, ab_personal + ab_shared))

    def kh_forward(m, xl):
        if IS_FEEDFORWARD:
            return m([xl])
        else:
            return m(0, 0, xl)

    kh_optimizer = torch.optim.Adam([
        {'params': [p for n, p in kh_model.named_parameters()
                    if 'alpha' not in n and 'beta' not in n]},
        {'params': [p for n, p in kh_model.named_parameters()
                    if 'alpha' in n or 'beta' in n], 'lr': lr_ab}
    ], lr=lr, betas=betas)
    kh_scheduler = torch.optim.lr_scheduler.LambdaLR(
        kh_optimizer, lr_lambda=[lambda e: 1, lambda e: 1])
    if prms['clip']:
        kh_model.apply(clipper)

    if resume_phase == 'khetero':
        kh_optimizer.load_state_dict(resume_data['optimizer_state_dict'])
        kh_scheduler.load_state_dict(resume_data['scheduler_state_dict'])
        start_kh_epoch = resume_data['epoch'] + 1
    else:
        start_kh_epoch = warmup_epochs + 1

    for epoch in range(start_kh_epoch, nb_epochs + 1):
        batch_train_loss, batch_train_acc = 0.0, 0.0
        training_data_loader = sparse_data_generator(
            units_train, times_train, labels_train, kh_prms,
            shuffle=True, epoch=epoch, drop_last=prms['drop_last'])
        train_batches = num_train_samples // batch_size if prms['drop_last'] else -(-num_train_samples // batch_size)

        for batch in tqdm(training_data_loader, total=train_batches,
                          desc="K-Hetero {}".format(epoch), leave=False):
            x_local, y_local = batch[0].to(device), batch[1].to(device)
            layer_recs = kh_forward(kh_model, x_local)
            out = layer_recs[-1]
            m, _ = torch.max(out[1], 1)
            _, am = torch.max(m, 1)
            loss_val = loss(m, layer_recs, y_local, num_train_samples, kh_prms)
            if prms.get('l1_weight_decay', 0.) > 0:
                loss_val = loss_val + l1_weight_loss(kh_model, prms)
            kh_optimizer.zero_grad()
            loss_val.backward()
            kh_optimizer.step()
            if prms['clip']:
                kh_model.apply(clipper)
            batch_train_loss += loss_val.item()
            batch_train_acc += (y_local == am).sum().item()

        train_loss_v.append(batch_train_loss)
        train_acc_v.append(batch_train_acc / num_train_samples)

        batch_test_loss, batch_test_acc = 0.0, 0.0
        with torch.no_grad():
            testing_data_loader = sparse_data_generator(
                units_test, times_test, labels_test, kh_prms,
                shuffle=False, epoch=epoch, drop_last=False)
            test_batches = -(-num_test_samples // batch_size)
            for batch in tqdm(testing_data_loader, total=test_batches,
                              desc="K-Hetero Test {}".format(epoch), leave=False):
                x_local, y_local = batch[0].to(device), batch[1].to(device)
                layer_recs = kh_forward(kh_model, x_local)
                out = layer_recs[-1]
                m, _ = torch.max(out[1], 1)
                _, am = torch.max(m, 1)
                loss_val = loss(m, layer_recs, y_local, num_test_samples, kh_prms)
                batch_test_loss += loss_val.item()
                batch_test_acc += (y_local == am).sum().item()

        test_loss_v.append(batch_test_loss)
        test_acc_v.append(batch_test_acc / num_test_samples)

        print("K-Hetero {}: train_loss={:.4e} test_loss={:.4e} train_acc={:.4f} test_acc={:.4f}".format(
            epoch, train_loss_v[-1], test_loss_v[-1], train_acc_v[-1], test_acc_v[-1]))

        if epoch % savestep == 0 or epoch == nb_epochs:
            torch.save({
                'epoch': epoch,
                'model_state_dict': kh_model.state_dict(),
                'optimizer_state_dict': kh_optimizer.state_dict(),
                'scheduler_state_dict': kh_scheduler.state_dict(),
                'train_loss_v': train_loss_v,
                'test_loss_v': test_loss_v,
                'train_acc_v': train_acc_v,
                'test_acc_v': test_acc_v,
                'k_indices_list': [idx.tolist() for idx in all_k_indices],
            }, ckpt_khetero)
            torch.save({
                'epoch': epoch,
                'model_state_dict': kh_model.state_dict(),
                'optimizer_state_dict': kh_optimizer.state_dict(),
                'scheduler_state_dict': kh_scheduler.state_dict(),
                'train_loss_v': train_loss_v,
                'test_loss_v': test_loss_v,
                'train_acc_v': train_acc_v,
                'test_acc_v': test_acc_v,
                'k_indices_list': [idx.tolist() for idx in all_k_indices],
            }, ckpt_last)
            print("K-Hetero checkpoint saved at epoch {}".format(epoch))

        kh_scheduler.step()

    return train_loss_v, test_loss_v, train_acc_v, test_acc_v, all_k_indices


def main():
    with cd(prms['dataset']):
        dir_save = prms['results_path']
        k_str = str(prms['k_fraction']).replace('.', 'p')
        dirStr = "Khetero_{}_{}k_{}warm_{}step".format(
            prms['model'], k_str, prms['warmup_epochs'], prms['nb_steps'])
        dirName = os.path.join(dirStr, 'seed' + str(prms['seed']))
        if not os.path.exists(os.path.join(dir_save, dirName)):
            os.makedirs(os.path.join(dir_save, dirName))
            print("Created:", os.path.join(dir_save, dirName))
        else:
            print("Exists:", os.path.join(dir_save, dirName))

        train_loss_v, test_loss_v, train_acc_v, test_acc_v, k_indices = \
            run_khetero_experiment(prms, dir_save, dirName)

        print("\n" + "=" * 60)
        print("EXPERIMENT COMPLETE")
        print("Final train acc: {:.4f}  test acc: {:.4f}".format(
            train_acc_v[-1], test_acc_v[-1]))
        print("Model: {}, K fraction: {}".format(prms['model'], prms['k_fraction']))
        for i, idx in enumerate(k_indices):
            if IS_FEEDFORWARD:
                sizes = prms['nb_hidden'] if isinstance(prms['nb_hidden'], list) else [prms['nb_hidden']]
            else:
                sizes = prms['nb_recurrent'] if isinstance(prms['nb_recurrent'], list) else [prms['nb_recurrent']]
            print("Layer {}: {} personalized / {} total".format(
                i, len(idx), sizes[i]))


if __name__ == "__main__":
    main()
