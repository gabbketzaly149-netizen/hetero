"""
Group-Heterogeneity Comparison Experiment.

Pipeline:
  Phase 1 (Warmup): Train full-hetero RSNN (het_ab=1, train_ab=1) for W epochs.
  Phase 2 (Cluster): Collect per-neuron activation patterns, K-means cluster
                     into G groups, convert model to GroupHetero.
  Phase 3 (Group):   Continue training with group-shared tau for remaining epochs.

Comparison targets:
  - main_full_hetero.py  (G = N, every neuron has own tau)
  - main_full_homo.py    (G = 1, all neurons share one tau)
  - This experiment      (G = 2, 4, 8, 16)

Usage:
  cd SuGD_code
  python mian_group/main_group_hetero.py --group_num 4 --dataset SHD
"""

import os
import sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

_parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

import torch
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

# ======================================== Parameters ======================================== #
parser = argparse.ArgumentParser(
    description='Group-Hetero RSNN: cluster neurons into G groups, each group shares tau')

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
parser.add_argument('--nb_epochs', type=int, default=30)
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
parser.add_argument('--dist_prms', type=float, default=3)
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

# Group-Hetero specific
parser.add_argument('--group_num', type=int, default=4,
                    help='Number of groups G (neurons clustered into G groups)')
parser.add_argument('--warmup_epochs', type=int, default=10,
                    help='Full-hetero warmup epochs before clustering')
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
print("Group-Hetero Experiment: G = {} groups".format(G))
print("Warmup: {} epochs (full hetero)".format(warmup_epochs))
print("Cluster: method={}, batches={}".format(prms['cluster_method'], prms['cluster_batches']))
print("Device:", prms['device'], "| Dataset:", prms['dataset'])
print("=" * 60)

sparse_data_generator = getattr(importlib.import_module("data_gen"), prms['sparse_data_generator'])
clipper = ZeroOneClipper()


# ======================================== Helpers ======================================== #

def model_forward(model, x_local):
    """RSNN uses model(0, 0, x) convention."""
    return model(0, 0, x_local)


def collect_activation_stats(model, data_loader, prms, num_batches, num_classes):
    """Collect per-neuron activation statistics.

    Returns:
        features_per_layer: list of [N_i, D] tensors
          - 'firing_rate': D=1 (mean firing rate)
          - 'class_response': D=num_classes (per-class firing rate)
    """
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
                spk = layer_recs[i][2]  # [B, T, N]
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
    """Simple K-means clustering (no sklearn needed).

    Returns:
        assignments: [N] tensor, values in [0, G-1]
    """
    N, D = features.shape
    if G >= N:
        return torch.arange(N) % G

    rng = torch.Generator()
    rng.manual_seed(seed)
    perm = torch.randperm(N, generator=rng)
    centroids = features[perm[:1]].clone()

    # k-means++ init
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
    """Cluster neurons in each layer into G groups."""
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


def convert_warmup_to_group(warmup_model, group_assignments, prms, seed_offset=0):
    """Convert full-hetero RSNN to RSNN_GroupHetero.

    Averages per-neuron alpha/beta within each group.
    """
    prms_gh = copy.deepcopy(prms)
    prms_gh['seed'] = prms['seed'] + seed_offset
    set_seed(prms_gh['seed'])

    from model_group import RSNN_GroupHetero
    gh_model = RSNN_GroupHetero(prms_gh, rec=True,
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
        elif gh_key in warmup_state:
            new_state[gh_key] = warmup_state[gh_key]

    gh_model.load_state_dict(new_state, strict=False)
    return gh_model


# ======================================== Main Experiment ======================================== #

def run_group_experiment(prms, dir_save, dirName):
    lr = prms['lr']
    lr_ab = prms['lr_ab']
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

    # Resume detection
    resume_phase = None
    resume_data = None
    if prms.get('resume', False):
        if os.path.exists(ckpt_last):
            resume_phase = 'group'
            resume_data = torch.load(ckpt_last, map_location=device)
            print("Resume: Phase 3 checkpoint (epoch {})".format(resume_data['epoch']))
        elif os.path.exists(ckpt_cluster):
            resume_phase = 'cluster'
            resume_data = torch.load(ckpt_cluster, map_location=device)
            print("Resume: Cluster checkpoint (K selected)")
        elif os.path.exists(ckpt_warmup):
            resume_phase = 'warmup'
            resume_data = torch.load(ckpt_warmup, map_location=device)
            print("Resume: Warmup checkpoint (epoch {})".format(resume_data['epoch']))
        else:
            print("Resume: no checkpoint found, starting fresh")

    # Init history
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

    # ==================== Phase 1: Warmup (Full Hetero) ====================
    print("\n" + "=" * 60)
    print("PHASE 1: Warmup RSNN (het_ab=1, train_ab=1) for {} epochs".format(warmup_epochs))
    print("=" * 60)

    warmup_prms = copy.deepcopy(prms)
    warmup_prms['het_ab'] = True
    warmup_prms['train_ab'] = True

    RSNN = importlib.import_module("model").RSNN
    model = RSNN(warmup_prms, rec=True).to(device)

    optimizer = torch.optim.Adam([
        {'params': [p for n, p in model.named_parameters() if 'alpha' not in n and 'beta' not in n]},
        {'params': [p for n, p in model.named_parameters() if 'alpha' in n or 'beta' in n], 'lr': lr_ab}
    ], lr=lr, betas=betas)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=[lambda e: 1, lambda e: 1])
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
        print("PHASE 2: Collecting activation stats, clustering into G={} groups".format(G))
        print("=" * 60)

        if resume_phase == 'warmup':
            model.load_state_dict(resume_data['model_state_dict'])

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

    # ==================== Phase 3: Group-Hetero Training ====================
    remaining = nb_epochs - warmup_epochs
    print("\n" + "=" * 60)
    print("PHASE 3: Group-Hetero (G={}) training for {} epochs".format(G, remaining))
    if regroup_interval > 0:
        print("  Re-group interval: every {} epochs".format(regroup_interval))
    print("=" * 60)

    gh_prms = copy.deepcopy(prms)
    gh_prms['het_ab'] = True
    gh_prms['train_ab'] = True

    if resume_phase == 'group':
        from model_group import RSNN_GroupHetero
        gh_model = RSNN_GroupHetero(gh_prms, rec=True,
                                    group_assignments=all_group_assignments).to(device)
        gh_model.load_state_dict(resume_data['model_state_dict'])
    elif resume_phase == 'cluster':
        warmup_model = RSNN(warmup_prms, rec=True).to(device)
        warmup_model.load_state_dict(resume_data['warmup_model_state_dict'])
        gh_model = convert_warmup_to_group(warmup_model, all_group_assignments,
                                           gh_prms, seed_offset=warmup_epochs)
        del warmup_model
        torch.cuda.empty_cache()
    else:
        gh_model = convert_warmup_to_group(model, all_group_assignments,
                                           gh_prms, seed_offset=warmup_epochs)
        del model
        torch.cuda.empty_cache()

    # Report param counts
    total_ab = sum(p.numel() for n, p in gh_model.named_parameters()
                   if 'alpha_groups' in n or 'beta_groups' in n)
    full_hetero_ab = 0
    for n, p in gh_model.named_parameters():
        if 'alpha' in n or 'beta' in n:
            if 'groups' not in n and 'group' not in n:
                full_hetero_ab += p.numel()
    print("Tau params: {} (group-hetero G={}) vs {} (full-hetero)".format(
        total_ab, G, total_ab + full_hetero_ab))

    gh_optimizer = torch.optim.Adam([
        {'params': [p for n, p in gh_model.named_parameters()
                    if 'alpha' not in n and 'beta' not in n]},
        {'params': [p for n, p in gh_model.named_parameters()
                    if 'alpha' in n or 'beta' in n], 'lr': lr_ab}
    ], lr=lr, betas=betas)
    gh_scheduler = torch.optim.lr_scheduler.LambdaLR(
        gh_optimizer, lr_lambda=[lambda e: 1, lambda e: 1])
    if prms['clip']:
        gh_model.apply(clipper)

    if resume_phase == 'group':
        gh_optimizer.load_state_dict(resume_data['optimizer_state_dict'])
        start_gh = resume_data['epoch'] + 1
    else:
        start_gh = warmup_epochs + 1

    for epoch in range(start_gh, nb_epochs + 1):
        # Re-cluster if interval hit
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
                          desc="GroupHetero E{}".format(epoch), leave=False):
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
                              desc="GroupHetero Test E{}".format(epoch), leave=False):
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

        print("GroupHetero E{}: train_loss={:.4e} test_loss={:.4e} train_acc={:.4f} test_acc={:.4f}".format(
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
        dirStr = "GroupHetero_G{}_W{}_RSNN".format(g_str, prms['warmup_epochs'])
        dirName = os.path.join(dirStr, 'seed' + str(prms['seed']))

        if not os.path.exists(os.path.join(dir_save, dirName)):
            os.makedirs(os.path.join(dir_save, dirName))
            print("Created:", os.path.join(dir_save, dirName))
        else:
            print("Exists:", os.path.join(dir_save, dirName))

        train_loss, test_loss, train_acc, test_acc, group_assignments = \
            run_group_experiment(prms, dir_save, dirName)

        print("\n" + "=" * 60)
        print("EXPERIMENT COMPLETE - G={} groups".format(prms['group_num']))
        print("Final train acc: {:.4f}  test acc: {:.4f}".format(
            train_acc[-1], test_acc[-1]))
        for i, ga in enumerate(group_assignments):
            gvals = ga if isinstance(ga, list) else ga.tolist()
            unique_g = len(set(gvals))
            print("  Layer {}: {} neurons → {} groups".format(
                i, len(gvals), unique_g))
        print("=" * 60)


if __name__ == "__main__":
    main()
