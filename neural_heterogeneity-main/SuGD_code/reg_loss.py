import torch
import torch.nn as nn
import numpy as np


def loss(m, layer_recs, y_local, N_samp, prms):
    log_softmax_fn = nn.LogSoftmax(dim=1)
    loss_fn = nn.NLLLoss(reduction='sum')

    log_p_y = log_softmax_fn(m)

    # Compute loss
    loss_low_spk = low_spk_count_loss(layer_recs, prms, N_samp)
    loss_up_spk = up_spk_count_loss(layer_recs, prms, N_samp)
    loss_val = loss_fn(log_p_y, y_local)/N_samp + loss_low_spk + loss_up_spk

    return loss_val


def low_spk_count_loss(layer_recs, prms, N_samp):
    sl = prms['sl']
    if not sl:
        return 0.

    thetal = prms['thetal']
    T = prms['nb_steps']
    # N_samp = prms['batch_size']
    N = sum([layer[0].shape[2] for layer in layer_recs])  # Total number of neurons in the network

    L1_batch = 0.
    for layer in layer_recs:
        if len(layer) == 3:
            tmp = (torch.clamp((1/T)*torch.sum(layer[-1], 1)-thetal, min=0.))**2
            L1_batch += torch.sum(tmp, (0, 1))
        else:
            continue
    return (sl/(N_samp+N))*L1_batch


def up_spk_count_loss(layer_recs, prms, N_samp):
    su = prms['su']
    if not su:
        return 0.

    thetau = prms['thetau']
    # N_samp = prms['batch_size']

    L2_batch = 0.
    for layer in layer_recs:
        if len(layer) == 3:
            N = layer[-1].shape[2]
            tmp = (torch.clamp((1/N)*torch.sum(layer[-1], (1, 2))-thetau, min=0.))**2
            L2_batch += torch.sum(tmp)
        else:
            continue
    return (su/N_samp)*L2_batch


def l2_weight_loss(model, prms):
    #weight_decay,常是一个很小的数字，比如 1e-4 或 1e-5）。数值越大，惩罚越狠。惩罚那些训练权重过大的突触
    weight_decay = prms['weight_decay']
    #l2_reg：这是用来记录全网络“超标体重”的总罚单，初始值为 0
    l2_reg = 0
    #这个生成器会把你网络里所有需要学习的参数（包括权重矩阵 w、异质性时间常数 alpha和beta、偏置等）全部倒出来，挨个检查
    for param in model.parameters():
        #极其重要的“神经元体质参数”（比如漏电系数 $\beta$、电流衰减 $\alpha$），它们通常是被定义为一维常量或形状中包含 1 的张量
        #这些alpha和beta是不应该被惩罚的,所以计算参数的形状,故意漏掉any 形状是一的参数
        if not np.any(np.array(param.shape) == 1):
            l2_reg += 0.5*param.norm(2)**2
    l2_reg *= weight_decay
    return l2_reg


def l1_weight_loss(model, prms):
    l1_weight_decay = prms.get('l1_weight_decay', 0.)
    if not l1_weight_decay:
        return 0.
    
    l1_reg = 0.
    for param in model.parameters():
        if not np.any(np.array(param.shape) == 1):
            l1_reg += param.norm(1)
            
    l1_reg *= l1_weight_decay
    return l1_reg
