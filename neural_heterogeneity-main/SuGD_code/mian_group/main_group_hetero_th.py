"""
Group-Hetero with Threshold Training — Comparison Experiment.

Contrasts with main_sensitivity_k_hetero.py (tau-only K-hetero):
  - K-hetero: gradient-sensitivity selects top-K neurons for personalized tau only
  - This:     activation-clustering groups ALL neurons into G groups,
              each group shares tau (alpha/beta) AND threshold

Pipeline:
  Phase 1 (Warmup): Full hetero for tau AND threshold
                    (het_ab=1, train_ab=1, het_th=1, train_th=1)
  Phase 2 (Cluster): Collect per-neuron activation patterns,
                     K-means cluster into G groups
  Phase 3 (Group):   Group-shared tau + threshold training

Comparison: G = {2, 4, 8, 16}  vs  main_sensitivity_k_hetero.py
  - K-hetero:     only tau is personalized, threshold is uniform/homo
  - GroupHeteroTh: both tau AND threshold are grouped
  - Tests whether threshold heterogeneity matters beyond tau heterogeneity

Usage:
  cd SuGD_code
  python mian_group/main_group_hetero_th.py --group_num 4 --dataset SHD
  python mian_group/main_group_hetero_th.py --group_num 8 --dataset SHD --regroup_interval 10
"""

import os
import sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

# Paths: mian_group/ and SuGD_code/
_mian_dir = os.path.dirname(os.path.abspath(__file__))
_parent_dir = os.path.dirname(_mian_dir)
for d in [_mian_dir, _parent_dir]:
    if d not in sys.path:
        sys.path.insert(0, d)

import torch
import torch.nn as nn
import importlib
import copy

from utils import *
from utils_plot import *
from reg_loss import loss, l1_weight_loss
from clipper import ZeroOneClipper
from data_gen import open_file, get_mini_batch
from SuSpike import SuSpike
spike_fn = SuSpike.apply

from tqdm import tqdm
import argparse
import numpy as np

from layers_group_th import GroupHeteroThRecurrentSpikingLayer
from layers import MembraneLayer
from RecordingSequential import RecordingSequential


# ======================================== Model ======================================== #
def as_list(x):
    if type(x) is list:
        return x
    return [x]


class RSNN_GroupHeteroTh(nn.Module):
    """RSNN with group-level tau AND threshold.

    Each recurrent layer divides neurons into G groups.
    Each group shares: alpha, beta, AND threshold.
    """

    def __init__(self, prms, rec=False, group_assignments=None):
        super(RSNN_GroupHeteroTh, self).__init__()
        nb_iunits = prms['nb_inputs']
        nb_recurrent = as_list(prms['nb_recurrent'])
        nb_ounits = prms['nb_outputs']

        if group_assignments is None:
            group_assignments = [torch.zeros(n, dtype=torch.long) for n in nb_recurrent]

        module_list = []
        module_list.append(
            GroupHeteroThRecurrentSpikingLayer(
                nb_iunits, nb_recurrent[0], prms,
                group_assignment=group_assignments[0]))

        if len(nb_recurrent) > 1:
            for i in range(len(nb_recurrent) - 1):
                module_list.append(
                    GroupHeteroThRecurrentSpikingLayer(
                        nb_recurrent[i], nb_recurrent[i + 1], prms,
                        group_assignment=group_assignments[i + 1]))

        module_list.append(MembraneLayer(nb_recurrent[-1], nb_ounits, prms))

        if rec:
            self.network = RecordingSequential(module_list)
        else:
            self.network = nn.Sequential(*module_list)

    def forward(self, *args):
        return self.network(args)

    @property
    def recurrent_layers(self):
        return [m for m in self.network
                if isinstance(m, GroupHeteroThRecurrentSpikingLayer)]


# ======================================== Parameters ======================================== #
parser = argparse.ArgumentParser(
    description='Group-Hetero-Th: G groups share tau + threshold')

# Dataset
parser.add_argument('--seed', type=int, default=1000)
parser.add_argument('--dataset', type=str, default='SHD')
parser.add_argument('--train_path', type=str, default='dataset/train.h5')
parser.add_argument('--test_path', type=str, default='dataset/test.h5')
parser.add_argument('--results_path', type=str, default='results/')
parser.add_argument('--class_list', type=int, nargs='+', default=[])
# Simulation
parser.add_argument('--lr', type=float, default=1e-3)
parser.add_argument('--lr_ab', type=float, default=1e-3)
parser.add_argument('--lr_th', type=float, default=3e-4,
                    help='Learning rate for threshold parameters')
parser.add_argument('--betas', type=float, default=(0.9, 0.999))
parser.add_argument('--weight_decay', type=float, default=0.)
parser.add_argument('--l1_weight_decay', type=float, default=0.)
parser.add_argument('--nb_epochs', type=int, default=30)
parser.add_argument('--drop_last', type=bool, default=True)
# Regularization
parser.add_argument('--sl', type=float, default=0.)
parser.add_argument('--thetal', type=float, default=0.)
parser.add_argument('--su', type=float, default=0.)
parser.add_argument('--thetau', type=float, default=0.)
parser.add_argument('--rate', type=float, default=0.)
parser.add_argument('--p_del', type=float, default=0.)
# Network
parser.add_argument('--batch_size', type=int, default=74)
parser.add_argument('--nb_inputs', type=int, default=700)
parser.add_argument('--nb_hidden', type=int, nargs='+', default=[])
parser.add_argument('--nb_recurrent', type=int, nargs='+', default=32)
parser.add_argument('--nb_outputs', type=int, default=20)
parser.add_argument('--time_step', type=float, default=0.002)
parser.add_argument('--nb_steps', type=int, default=500)
# Neuron
parser.add_argument('--tau_syn', type=float, default=10e-3)
parser.add_argument('--tau_mem', type=float, default=20e-3)
parser.add_argument('--threshold', type=float, default=1.)
parser.add_argument('--tref', type=float, default=0.)
parser.add_argument('--dist', type=str, default="gamma")
parser.add_argument('--dist_prms', type=float, default=3)
# Training flags
parser.add_argument('--cuda', type=bool, default=True)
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
parser.add_argument("--savestep", type=int, default=10)
parser.add_argument('--clip', type=int, default=1)
parser.add_argument("--plot_step", type=int, default=50)

# Group-Hetero-Th specific
parser.add_argument('--group_num', type=int, default=4,
                    help='Number of groups G (tau + threshold both grouped)')
parser.add_argument('--warmup_epochs', type=int, default=10,
                    help='Full-hetero warmup epochs (het_ab + het_th)')
parser.add_argument('--cluster_batches', type=int, default=30,
                    help='Batches for activation-statistics collection')
parser.add_argument('--cluster_method', type=str, default='class_response',
                    choices=['firing_rate', 'class_response'],
                    help='firing_rate=1D quantile; class_response=per-class rate K-means')
parser.add_argument('--regroup_interval', type=int, default=0,
                    help='If >0, re-cluster every N epochs during Phase 3')
parser.add_argument('--kmeans_iters', type=int, default=30)
parser.add_argument('--resume', type=lambda x: x.lower() == 'true', default=False)

prms = vars(parser.parse_args())
prms['dtype'] = torch.float
prms['device'] = torch.device("cuda") if prms['cuda'] else torch.device("cpu")
set_seed(prms['seed'])

G = prms['group_num']
warmup_epochs = prms['warmup_epochs']

print("=" * 60)
print("Group-Hetero-Th Experiment: G = {} groups (tau + threshold)".format(G))
print("Warmup: {} epochs (full hetero: ab + th)".format(warmup_epochs))
print("Cluster: method={}, batches={}".format(prms['cluster_method'], prms['cluster_batches']))
print("LR: tau={}, th={}, base={}".format(prms['lr_ab'], prms['lr_th'], prms['lr']))
print("Device:", prms['device'], "| Dataset:", prms['dataset'])
print("=" * 60)

sparse_data_generator = getattr(importlib.import_module("data_gen"), prms['sparse_data_generator'])
clipper = ZeroOneClipper()


# ======================================== Helpers ======================================== #

def model_forward(model, x_local):
    return model(0, 0, x_local)


def collect_activation_stats(model, data_loader, prms, num_batches, num_classes):
    """Collect per-neuron per-class firing rate statistics."""
    device = prms['device']
    model.eval()

    nb_recurrent = prms['nb_recurrent']
    if isinstance(nb_recurrent, int):
        nb_recurrent = [nb_recurrent]
    layer_sizes = list(nb_recurrent)
    num_layers = len(layer_sizes)

    layer_class_spikes = [{c: torch.zeros(layer_sizes[i])
                           for c in range(num_classes)} for i in range(num_layers)]
    layer_class_counts = [{c: 0 for c in range(num_classes)} for i in range(num_layers)]

    batches_seen = 0
    with torch.no_grad():
        for batch in data_loader:
            if batches_seen >= num_batches:
                break
            x_local, y_local = batch[0].to(device), batch[1].to(device)
            layer_recs = model_forward(model, x_local)

            for i in range(num_layers):
                spk = layer_recs[i][2]
                for c in range(num_classes):
                    mask = (y_local == c)
                    if mask.any():
                        layer_class_spikes[i][c] += spk[mask].sum(dim=(0, 1)).cpu()
                        layer_class_counts[i][c] += mask.sum().item()
            batches_seen += 1

    features_per_layer = []
    for i in range(num_layers):
        N = layer_sizes[i]
        total_spikes = torch.zeros(N)
        total_samples = 0
        features = torch.zeros(N, num_classes)
        for c in range(num_classes):
            if layer_class_counts[i][c] > 0:
                rate = layer_class_spikes[i][c] / layer_class_counts[i][c]
                features[:, c] = rate
                total_spikes += layer_class_spikes[i][c]
                total_samples += layer_class_counts[i][c]

        if prms['cluster_method'] == 'firing_rate':
            overall_rate = total_spikes / max(total_samples, 1)
            features_per_layer.append(overall_rate.unsqueeze(1))
        else:
            features_per_layer.append(features)

    return features_per_layer


def kmeans_cluster(features, G, n_iter=30, seed=42):
    """K-means clustering without sklearn."""
    N, D = features.shape
    if G >= N:
        return torch.arange(N) % G

    rng = torch.Generator()
    rng.manual_seed(seed)
    perm = torch.randperm(N, generator=rng)
    centroids = features[perm[:1]].clone()

    for _ in range(G - 1):
        dists = torch.full((N,), float('inf'))
        for j in range(centroids.shape[0]):
            d = ((features - centroids[j]) ** 2).sum(dim=1)
            dists = torch.min(dists, d)
        next_idx = torch.argmax(dists)
        centroids = torch.cat([centroids, features[next_idx:next_idx + 1]], dim=0)

    assignments = torch.zeros(N, dtype=torch.long)
    for _ in range(n_iter):
        dists = torch.zeros(N, G)
        for g in range(G):
            dists[:, g] = ((features - centroids[g]) ** 2).sum(dim=1)
        new_assign = torch.argmin(dists, dim=1)
        if torch.equal(new_assign, assignments):
            break
        assignments = new_assign
        for g in range(G):
            mask = (assignments == g)
            if mask.any():
                centroids[g] = features[mask].mean(dim=0)

    return assignments


def cluster_neurons_by_activation(features_per_layer, G, prms):
    group_assignments = []
    for i, features in enumerate(features_per_layer):
        N = features.shape[0]
        actual_G = min(G, N)
        if actual_G < G:
            print("  Layer {}: G reduced {} -> {} (N < G)".format(i, G, actual_G))

        assignments = kmeans_cluster(features, actual_G,
                                     n_iter=prms['kmeans_iters'],
                                     seed=prms['seed'] + i * 1000)
        sizes = [(assignments == g).sum().item() for g in range(actual_G)]
        print("  Layer {}: N={}, G={}, sizes min={} max={} mean={:.1f}".format(
            i, N, actual_G, min(sizes), max(sizes), N / actual_G))

        group_assignments.append(assignments)
    return group_assignments


def convert_warmup_to_group_th(warmup_model, group_assignments, prms, seed_offset=0):
    """Convert full-hetero warmup RSNN to RSNN_GroupHeteroTh.

    Averages per-neuron alpha/beta/threshold within each group.
    """
    prms_gh = copy.deepcopy(prms)
    prms_gh['seed'] = prms['seed'] + seed_offset
    set_seed(prms_gh['seed'])

    gh_model = RSNN_GroupHeteroTh(prms_gh, rec=True,
                                  group_assignments=group_assignments).to(prms['device'])

    warmup_state = warmup_model.state_dict()
    gh_state = gh_model.state_dict()

    new_state = {}
    for gh_key in gh_state.keys():
        if 'alpha_groups' in gh_key:
            prefix = gh_key.split('.alpha_groups')[0]
            wa_key = prefix + '.alpha'
            ga = gh_state[prefix + '.group_assignment']
            wa = warmup_state[wa_key]
            new_val = torch.zeros_like(gh_state[gh_key])
            for g in range(new_val.shape[1]):
                mask = (ga == g)
                if mask.any():
                    new_val[0, g] = wa[0, mask].mean()
            new_state[gh_key] = new_val
        elif 'beta_groups' in gh_key:
            prefix = gh_key.split('.beta_groups')[0]
            wb_key = prefix + '.beta'
            ga = gh_state[prefix + '.group_assignment']
            wb = warmup_state[wb_key]
            new_val = torch.zeros_like(gh_state[gh_key])
            for g in range(new_val.shape[1]):
                mask = (ga == g)
                if mask.any():
                    new_val[0, g] = wb[0, mask].mean()
            new_state[gh_key] = new_val
        elif 'th_groups' in gh_key:
            prefix = gh_key.split('.th_groups')[0]
            wt_key = prefix + '.th'
            ga = gh_state[prefix + '.group_assignment']
            wt = warmup_state[wt_key]
            new_val = torch.zeros_like(gh_state[gh_key])
            for g in range(new_val.shape[1]):
                mask = (ga == g)
                if mask.any():
                    new_val[0, g] = wt[0, mask].mean()
            new_state[gh_key] = new_val
        elif gh_key in warmup_state:
            new_state[gh_key] = warmup_state[gh_key]

    gh_model.load_state_dict(new_state, strict=False)
    return gh_model


# ======================================== Main Experiment ======================================== #

def run_group_th_experiment(prms, dir_save, dirName):
    lr = prms['lr']
    lr_ab = prms['lr_ab']
    lr_th = prms['lr_th']
    betas = prms['betas']
    nb_epochs = prms['nb_epochs']
    warmup_epochs = prms['warmup_epochs']
    batch_size = prms['batch_size']
    device = prms['device']
    G = prms['group_num']
    regroup_interval = prms['regroup_interval']

    prms['alpha'] = float(np.exp(-prms['time_step'] / prms['tau_syn']))
    prms['beta'] = float(np.exp(-prms['time_step'] / prms['tau_mem']))

    # Load data
    print(os.getcwd())
    units_train, times_train, labels_train = open_file(
        os.path.join(os.getcwd(), prms['train_path']))
    units_test, times_test, labels_test = open_file(
        os.path.join(os.getcwd(), prms['test_path']))

    if not prms['class_list']:
        prms['class_list'] = np.unique(labels_train).tolist()
    num_classes = len(prms['class_list'])
    print("Class list:", prms['class_list'])

    num_train_samples = len(np.where(np.isin(labels_train, prms['class_list']))[0])
    num_test_samples = len(np.where(np.isin(labels_test, prms['class_list']))[0])
    if prms['drop_last']:
        num_train_samples = (num_train_samples // batch_size) * batch_size
    print("Train samples:", num_train_samples)
    print("Test samples:", num_test_samples)

    # Checkpoint paths
    ckpt_warmup = os.path.join(dir_save, dirName, "checkpoint_warmup.pth")
    ckpt_cluster = os.path.join(dir_save, dirName, "checkpoint_cluster.pth")
    ckpt_last = os.path.join(dir_save, dirName, "model_last.pth")

    # Resume
    resume_phase = None
    resume_data = None
    if prms.get('resume', False):
        if os.path.exists(ckpt_last):
            resume_phase = 'group'
            resume_data = torch.load(ckpt_last, map_location=device)
        elif os.path.exists(ckpt_cluster):
            resume_phase = 'cluster'
            resume_data = torch.load(ckpt_cluster, map_location=device)
        elif os.path.exists(ckpt_warmup):
            resume_phase = 'warmup'
            resume_data = torch.load(ckpt_warmup, map_location=device)
        else:
            print("Resume: no checkpoint found, starting fresh")

    if resume_phase == 'group':
        train_loss_v = resume_data['train_loss_v']
        test_loss_v = resume_data['test_loss_v']
        train_acc_v = resume_data['train_acc_v']
        test_acc_v = resume_data['test_acc_v']
        all_group_assignments = resume_data['group_assignments']
    elif resume_phase == 'cluster':
        train_loss_v = resume_data['train_loss_v']
        test_loss_v = resume_data['test_loss_v']
        train_acc_v = resume_data['train_acc_v']
        test_acc_v = resume_data['test_acc_v']
        all_group_assignments = resume_data['group_assignments']
    elif resume_phase == 'warmup':
        train_loss_v = resume_data['train_loss_v']
        test_loss_v = resume_data['test_loss_v']
        train_acc_v = resume_data['train_acc_v']
        test_acc_v = resume_data['test_acc_v']
    else:
        train_loss_v, test_loss_v = [], []
        train_acc_v, test_acc_v = [], []

    # ==================== Phase 1: Warmup (Full Hetero: tau + threshold) ====================
    print("\n" + "=" * 60)
    print("PHASE 1: Warmup RSNN (het_ab=1, train_ab=1, het_th=1, train_th=1)")
    print("         for {} epochs".format(warmup_epochs))
    print("=" * 60)

    warmup_prms = copy.deepcopy(prms)
    warmup_prms['het_ab'] = True
    warmup_prms['train_ab'] = True
    warmup_prms['het_th'] = True
    warmup_prms['train_th'] = True

    RSNN = importlib.import_module("model").RSNN
    model = RSNN(warmup_prms, rec=True).to(device)

    # Three param groups: weights, tau (alpha/beta), threshold
    optimizer = torch.optim.Adam([
        {'params': [p for n, p in model.named_parameters()
                    if 'alpha' not in n and 'beta' not in n and 'th' not in n]},
        {'params': [p for n, p in model.named_parameters()
                    if 'alpha' in n or 'beta' in n], 'lr': lr_ab},
        {'params': [p for n, p in model.named_parameters()
                    if 'th' in n], 'lr': lr_th},
    ], lr=lr, betas=betas)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=[lambda e: 1, lambda e: 1, lambda e: 1])
    if prms['clip']:
        model.apply(clipper)

    if resume_phase == 'warmup':
        model.load_state_dict(resume_data['model_state_dict'])
        optimizer.load_state_dict(resume_data['optimizer_state_dict'])
        start_warmup = resume_data['epoch'] + 1
    elif resume_phase in ('cluster', 'group'):
        start_warmup = warmup_epochs + 1
    else:
        start_warmup = 1

    for epoch in range(start_warmup, warmup_epochs + 1):
        batch_train_loss, batch_train_acc = 0.0, 0.0
        train_loader = sparse_data_generator(
            units_train, times_train, labels_train, warmup_prms,
            shuffle=True, epoch=epoch, drop_last=prms['drop_last'])
        train_batches = num_train_samples // batch_size if prms['drop_last'] else -(-num_train_samples // batch_size)

        for batch in tqdm(train_loader, total=train_batches,
                          desc="Warmup E{}".format(epoch), leave=False):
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
            test_loader = sparse_data_generator(
                units_test, times_test, labels_test, warmup_prms,
                shuffle=False, epoch=epoch, drop_last=False)
            test_batches = -(-num_test_samples // batch_size)
            for batch in tqdm(test_loader, total=test_batches,
                              desc="Warmup Test E{}".format(epoch), leave=False):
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

        print("Warmup E{}: train_loss={:.4e} test_loss={:.4e} train_acc={:.4f} test_acc={:.4f}".format(
            epoch, train_loss_v[-1], test_loss_v[-1], train_acc_v[-1], test_acc_v[-1]))

        if epoch % prms['savestep'] == 0:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss_v': train_loss_v, 'test_loss_v': test_loss_v,
                'train_acc_v': train_acc_v, 'test_acc_v': test_acc_v,
            }, ckpt_warmup)

    # ==================== Phase 2: Cluster ====================
    if resume_phase in ('cluster', 'group'):
        print("\n" + "=" * 60)
        print("PHASE 2: Skipped (loaded from checkpoint)")
        print("=" * 60)
    else:
        print("\n" + "=" * 60)
        print("PHASE 2: Clustering neurons into G={} groups".format(G))
        print("=" * 60)

        stats_loader = sparse_data_generator(
            units_train, times_train, labels_train, prms,
            shuffle=True, epoch=0, drop_last=False)

        features_per_layer = collect_activation_stats(
            model, stats_loader, prms, prms['cluster_batches'], num_classes)

        print("Clustering...")
        all_group_assignments = cluster_neurons_by_activation(features_per_layer, G, prms)

        torch.save({
            'warmup_model_state_dict': model.state_dict(),
            'group_assignments': [ga.tolist() for ga in all_group_assignments],
            'train_loss_v': train_loss_v, 'test_loss_v': test_loss_v,
            'train_acc_v': train_acc_v, 'test_acc_v': test_acc_v,
        }, ckpt_cluster)
        print("Cluster checkpoint saved")

    # ==================== Phase 3: Group-Hetero-Th Training ====================
    remaining = nb_epochs - warmup_epochs
    print("\n" + "=" * 60)
    print("PHASE 3: Group-Hetero-Th (G={}) training for {} epochs".format(G, remaining))
    print("         Grouped: alpha, beta, threshold")
    if regroup_interval > 0:
        print("         Re-group interval: every {} epochs".format(regroup_interval))
    print("=" * 60)

    gh_prms = copy.deepcopy(prms)
    gh_prms['het_ab'] = True
    gh_prms['train_ab'] = True
    gh_prms['het_th'] = True
    gh_prms['train_th'] = True

    if resume_phase == 'group':
        gh_model = RSNN_GroupHeteroTh(gh_prms, rec=True,
                                      group_assignments=all_group_assignments).to(device)
        gh_model.load_state_dict(resume_data['model_state_dict'])
    elif resume_phase == 'cluster':
        warmup_model = RSNN(warmup_prms, rec=True).to(device)
        warmup_model.load_state_dict(resume_data['warmup_model_state_dict'])
        gh_model = convert_warmup_to_group_th(warmup_model, all_group_assignments,
                                              gh_prms, seed_offset=warmup_epochs)
        del warmup_model
        torch.cuda.empty_cache()
    else:
        gh_model = convert_warmup_to_group_th(model, all_group_assignments,
                                              gh_prms, seed_offset=warmup_epochs)
        del model
        torch.cuda.empty_cache()

    # Report param counts
    tau_params = sum(p.numel() for n, p in gh_model.named_parameters()
                     if 'alpha_groups' in n or 'beta_groups' in n)
    th_params = sum(p.numel() for n, p in gh_model.named_parameters()
                    if 'th_groups' in n)
    print("Group params: tau={}, threshold={}, total={}".format(
        tau_params, th_params, tau_params + th_params))

    gh_optimizer = torch.optim.Adam([
        {'params': [p for n, p in gh_model.named_parameters()
                    if 'alpha' not in n and 'beta' not in n and 'th' not in n]},
        {'params': [p for n, p in gh_model.named_parameters()
                    if 'alpha' in n or 'beta' in n], 'lr': lr_ab},
        {'params': [p for n, p in gh_model.named_parameters()
                    if 'th' in n], 'lr': lr_th},
    ], lr=lr, betas=betas)
    gh_scheduler = torch.optim.lr_scheduler.LambdaLR(
        gh_optimizer, lr_lambda=[lambda e: 1, lambda e: 1, lambda e: 1])
    if prms['clip']:
        gh_model.apply(clipper)

    if resume_phase == 'group':
        gh_optimizer.load_state_dict(resume_data['optimizer_state_dict'])
        start_gh = resume_data['epoch'] + 1
    else:
        start_gh = warmup_epochs + 1

    for epoch in range(start_gh, nb_epochs + 1):
        if regroup_interval > 0 and epoch > warmup_epochs + 1 and \
                (epoch - warmup_epochs - 1) % regroup_interval == 0:
            print("\n  >> Re-clustering at epoch {}...".format(epoch))
            stats_loader = sparse_data_generator(
                units_train, times_train, labels_train, prms,
                shuffle=True, epoch=0, drop_last=False)
            features_per_layer = collect_activation_stats(
                gh_model, stats_loader, prms, prms['cluster_batches'], num_classes)
            new_assign = cluster_neurons_by_activation(features_per_layer, G, prms)
            for i, layer in enumerate(gh_model.recurrent_layers):
                layer.update_group_assignment(new_assign[i])
            all_group_assignments = new_assign

        batch_train_loss, batch_train_acc = 0.0, 0.0
        train_loader = sparse_data_generator(
            units_train, times_train, labels_train, gh_prms,
            shuffle=True, epoch=epoch, drop_last=prms['drop_last'])
        train_batches = num_train_samples // batch_size if prms['drop_last'] else -(-num_train_samples // batch_size)

        for batch in tqdm(train_loader, total=train_batches,
                          desc="GroupHeteroTh E{}".format(epoch), leave=False):
            x_local, y_local = batch[0].to(device), batch[1].to(device)
            layer_recs = model_forward(gh_model, x_local)
            out = layer_recs[-1]
            m, _ = torch.max(out[1], 1)
            _, am = torch.max(m, 1)
            loss_val = loss(m, layer_recs, y_local, num_train_samples, gh_prms)
            if prms.get('l1_weight_decay', 0.) > 0:
                loss_val = loss_val + l1_weight_loss(gh_model, prms)
            gh_optimizer.zero_grad()
            loss_val.backward()
            gh_optimizer.step()
            if prms['clip']:
                gh_model.apply(clipper)
            batch_train_loss += loss_val.item()
            batch_train_acc += (y_local == am).sum().item()

        train_loss_v.append(batch_train_loss)
        train_acc_v.append(batch_train_acc / num_train_samples)

        batch_test_loss, batch_test_acc = 0.0, 0.0
        with torch.no_grad():
            test_loader = sparse_data_generator(
                units_test, times_test, labels_test, gh_prms,
                shuffle=False, epoch=epoch, drop_last=False)
            test_batches = -(-num_test_samples // batch_size)
            for batch in tqdm(test_loader, total=test_batches,
                              desc="GroupHeteroTh Test E{}".format(epoch), leave=False):
                x_local, y_local = batch[0].to(device), batch[1].to(device)
                layer_recs = model_forward(gh_model, x_local)
                out = layer_recs[-1]
                m, _ = torch.max(out[1], 1)
                _, am = torch.max(m, 1)
                loss_val = loss(m, layer_recs, y_local, num_test_samples, gh_prms)
                batch_test_loss += loss_val.item()
                batch_test_acc += (y_local == am).sum().item()

        test_loss_v.append(batch_test_loss)
        test_acc_v.append(batch_test_acc / num_test_samples)

        print("GroupHeteroTh E{}: train_loss={:.4e} test_loss={:.4e} train_acc={:.4f} test_acc={:.4f}".format(
            epoch, train_loss_v[-1], test_loss_v[-1], train_acc_v[-1], test_acc_v[-1]))

        if epoch % prms['savestep'] == 0 or epoch == nb_epochs:
            torch.save({
                'epoch': epoch,
                'model_state_dict': gh_model.state_dict(),
                'optimizer_state_dict': gh_optimizer.state_dict(),
                'train_loss_v': train_loss_v, 'test_loss_v': test_loss_v,
                'train_acc_v': train_acc_v, 'test_acc_v': test_acc_v,
                'group_assignments': [ga if isinstance(ga, list) else ga.tolist()
                                      for ga in all_group_assignments],
                'group_num': G,
            }, ckpt_last)
            print("Checkpoint saved (epoch {})".format(epoch))

        gh_scheduler.step()

    return train_loss_v, test_loss_v, train_acc_v, test_acc_v, all_group_assignments


def main():
    with cd(prms['dataset']):
        dir_save = prms['results_path']
        g_str = str(prms['group_num'])
        dirStr = "GroupHeteroTh_G{}_W{}_RSNN".format(g_str, prms['warmup_epochs'])
        dirName = os.path.join(dirStr, 'seed' + str(prms['seed']))

        if not os.path.exists(os.path.join(dir_save, dirName)):
            os.makedirs(os.path.join(dir_save, dirName))
            print("Created:", os.path.join(dir_save, dirName))
        else:
            print("Exists:", os.path.join(dir_save, dirName))

        train_loss, test_loss, train_acc, test_acc, group_assignments = \
            run_group_th_experiment(prms, dir_save, dirName)

        print("\n" + "=" * 60)
        print("EXPERIMENT COMPLETE - G={} groups (tau + threshold)".format(prms['group_num']))
        print("Final train acc: {:.4f}  test acc: {:.4f}".format(
            train_acc[-1], test_acc[-1]))
        for i, ga in enumerate(group_assignments):
            gvals = ga if isinstance(ga, list) else ga.tolist()
            unique_g = len(set(gvals))
            print("  Layer {}: {} neurons -> {} groups".format(i, len(gvals), unique_g))
        print("=" * 60)


if __name__ == "__main__":
    main()
