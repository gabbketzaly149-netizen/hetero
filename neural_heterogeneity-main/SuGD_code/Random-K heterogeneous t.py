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
    description='Random-K Hetero SNN/RSNN: randomly select K neurons for personalized tau (NO warmup)')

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
parser.add_argument('--nb_hidden', type=int, nargs='+', default=36)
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
parser.add_argument("--savestep", type=int, default=10)
parser.add_argument('--clip', type=int, default=1)
parser.add_argument("--plot_step", type=int, default=50)
parser.add_argument('--k_fraction', type=float, default=0.2)
parser.add_argument('--random_seed_offset', type=int, default=0,
                    help='offset added to seed for random K selection (use different values for multiple runs)')

prms = vars(parser.parse_args())
prms['dtype'] = torch.float
prms['device'] = torch.device("cuda") if prms['cuda'] else torch.device("cpu")
set_seed(prms['seed'])
print("Dataset:", prms['dataset'])
print("Device:", prms['device'])
print("Model:", prms['model'])
print("K fraction: {}, Random seed offset: {}".format(
    prms['k_fraction'], prms['random_seed_offset']))
print("nb_steps: {}, time_step: {}".format(prms['nb_steps'], prms['time_step']))

sparse_data_generator = getattr(importlib.import_module("data_gen"), prms['sparse_data_generator'])
clipper = ZeroOneClipper()

IS_FEEDFORWARD = prms['model'] in ('SNN', 'SNN_KHetero')


# ===== Forward helper =====
def model_forward(model, x_local):
    if IS_FEEDFORWARD:
        return model([x_local])
    else:
        return model(0, 0, x_local)


# ===== Random K Selection =====
def select_random_k(n_neurons, k, rng):
    """Randomly select k neuron indices from n_neurons without replacement."""
    indices = rng.choice(n_neurons, size=k, replace=False)
    return torch.from_numpy(indices).to(torch.long)


def create_khetero_model(prms, k_indices_list):
    """Directly create a KHetero model (no warmup needed).

    K neurons get personalized tau (distribution-init),
    remaining N-K neurons share a single tau (constant-init).
    """
    if IS_FEEDFORWARD:
        KH_class = getattr(importlib.import_module("model"), "SNN_KHetero")
    else:
        KH_class = getattr(importlib.import_module("model"), "RSNN_KHetero")

    prms_kh = copy.deepcopy(prms)
    prms_kh['het_ab'] = True
    prms_kh['train_ab'] = True
    set_seed(prms_kh['seed'])

    model = KH_class(prms_kh, rec=True, k_indices_list=k_indices_list).to(prms['device'])
    return model, prms_kh


# ===== Full Experiment (No Warmup) =====
def run_random_k_experiment(prms, dir_save, dirName):
    lr = prms['lr']
    lr_ab = prms['lr_ab']
    betas = prms['betas']
    nb_epochs = prms['nb_epochs']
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

    # ============ Phase 1: Randomly select K neurons (no warmup) ============
    print("\n" + "=" * 60)
    print("PHASE 1: Randomly selecting K={:.0%} neurons per layer (no warmup)".format(
        prms['k_fraction']))
    print("=" * 60)

    rng_seed = prms['seed'] + prms['random_seed_offset']
    rng = np.random.RandomState(rng_seed)
    print("Random selection RNG seed: {}".format(rng_seed))

    if IS_FEEDFORWARD:
        nb_hidden = prms['nb_hidden'] if isinstance(prms['nb_hidden'], list) else [prms['nb_hidden']]
        layer_sizes = nb_hidden
    else:
        layer_sizes = prms['nb_recurrent'] if isinstance(prms['nb_recurrent'], list) else [prms['nb_recurrent']]

    all_k_indices = []
    for i, n_neurons in enumerate(layer_sizes):
        K = max(1, int(n_neurons * prms['k_fraction']))
        selected = select_random_k(n_neurons, K, rng)
        selected = torch.sort(selected).values
        all_k_indices.append(selected)
        print("  Layer {}: {} neurons -> randomly selected {} | indices: {}".format(
            i, n_neurons, K, selected.tolist()))

    # ============ Phase 2: Direct K-Hetero Training (from scratch) ============
    print("\n" + "=" * 60)
    print("PHASE 2: Random-K Hetero training for {} epochs (from scratch)".format(nb_epochs))
    print("=" * 60)

    model, kh_prms = create_khetero_model(prms, all_k_indices)

    ab_personal = sum(p.numel() for n, p in model.named_parameters()
                      if 'indiv' in n)
    ab_shared = sum(p.numel() for n, p in model.named_parameters()
                    if 'shared' in n)
    print("AB params: {} personal + {} shared = {} total".format(
        ab_personal, ab_shared, ab_personal + ab_shared))

    def kh_forward(m, xl):
        if IS_FEEDFORWARD:
            return m([xl])
        else:
            return m(0, 0, xl)

    optimizer = torch.optim.Adam([
        {'params': [p for n, p in model.named_parameters()
                    if 'alpha' not in n and 'beta' not in n]},
        {'params': [p for n, p in model.named_parameters()
                    if 'alpha' in n or 'beta' in n], 'lr': lr_ab}
    ], lr=lr, betas=betas)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=[lambda e: 1, lambda e: 1])
    if prms['clip']:
        model.apply(clipper)

    train_loss_v, test_loss_v = [], []
    train_acc_v, test_acc_v = [], []

    for epoch in range(1, nb_epochs + 1):
        batch_train_loss, batch_train_acc = 0.0, 0.0
        training_data_loader = sparse_data_generator(
            units_train, times_train, labels_train, kh_prms,
            shuffle=True, epoch=epoch, drop_last=prms['drop_last'])
        train_batches = num_train_samples // batch_size if prms['drop_last'] else -(-num_train_samples // batch_size)

        for batch in tqdm(training_data_loader, total=train_batches,
                          desc="Random-K E{}".format(epoch), leave=False):
            x_local, y_local = batch[0].to(device), batch[1].to(device)
            layer_recs = kh_forward(model, x_local)
            out = layer_recs[-1]
            m, _ = torch.max(out[1], 1)
            _, am = torch.max(m, 1)
            loss_val = loss(m, layer_recs, y_local, num_train_samples, kh_prms)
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
                units_test, times_test, labels_test, kh_prms,
                shuffle=False, epoch=epoch, drop_last=False)
            test_batches = -(-num_test_samples // batch_size)
            for batch in tqdm(testing_data_loader, total=test_batches,
                              desc="Random-K Test E{}".format(epoch), leave=False):
                x_local, y_local = batch[0].to(device), batch[1].to(device)
                layer_recs = kh_forward(model, x_local)
                out = layer_recs[-1]
                m, _ = torch.max(out[1], 1)
                _, am = torch.max(m, 1)
                loss_val = loss(m, layer_recs, y_local, num_test_samples, kh_prms)
                batch_test_loss += loss_val.item()
                batch_test_acc += (y_local == am).sum().item()

        test_loss_v.append(batch_test_loss)
        test_acc_v.append(batch_test_acc / num_test_samples)

        print("Random-K E{}: train_loss={:.4e} test_loss={:.4e} train_acc={:.4f} test_acc={:.4f}".format(
            epoch, train_loss_v[-1], test_loss_v[-1], train_acc_v[-1], test_acc_v[-1]))

        if epoch % prms['savestep'] == 0 or epoch == nb_epochs:
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss_v': train_loss_v,
                'test_loss_v': test_loss_v,
                'train_acc_v': train_acc_v,
                'test_acc_v': test_acc_v,
                'k_indices_list': [idx.tolist() for idx in all_k_indices],
            }, os.path.join(dir_save, dirName, "model_last.pth"))
            print("Checkpoint saved")

        scheduler.step()

    return train_loss_v, test_loss_v, train_acc_v, test_acc_v, all_k_indices


def main():
    with cd(prms['dataset']):
        dir_save = prms['results_path']
        k_str = str(prms['k_fraction']).replace('.', 'p')
        dirStr = "RandomKhetero_{}_{}k_noWarmup_{}step".format(
            prms['model'], k_str, prms['nb_steps'])
        dirName = os.path.join(dirStr, 'seed' + str(prms['seed']))
        if not os.path.exists(os.path.join(dir_save, dirName)):
            os.makedirs(os.path.join(dir_save, dirName))
            print("Created:", os.path.join(dir_save, dirName))
        else:
            print("Exists:", os.path.join(dir_save, dirName))

        train_loss_v, test_loss_v, train_acc_v, test_acc_v, k_indices = \
            run_random_k_experiment(prms, dir_save, dirName)

        print("\n" + "=" * 60)
        print("EXPERIMENT COMPLETE")
        print("Final train acc: {:.4f}  test acc: {:.4f}".format(
            train_acc_v[-1], test_acc_v[-1]))
        print("Model: {}, K fraction: {}, Random seed offset: {}".format(
            prms['model'], prms['k_fraction'], prms['random_seed_offset']))
        for i, idx in enumerate(k_indices):
            if IS_FEEDFORWARD:
                sizes = prms['nb_hidden']
            else:
                sizes = prms['nb_recurrent']
            print("Layer {}: {} personalized / {} total".format(
                i, len(idx), sizes[i]))


if __name__ == "__main__":
    main()
