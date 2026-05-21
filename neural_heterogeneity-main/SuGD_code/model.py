import torch.nn as nn

from layers import *
from RecordingSequential import RecordingSequential

#防止出现错误的as_list
def as_list(x):
    if type(x) is list:
        return x
    else:
        return [x]


class SNN(nn.Module):
    def __init__(self, prms, rec=False):
        super(SNN, self).__init__()#super(...)表示“调用父类的方法”
        #下面整体在定义这个网络每一层的个数。
        nb_iunits = prms['nb_inputs']
        nb_hidden = as_list(prms['nb_hidden'])#从 prms 里取出隐藏层配置，并且强制转换成列表形式
        nb_ounits = prms['nb_outputs']
        #准备一个空的购物车module_list = []，准备往里面塞神经网络层。
        module_list = []#你可以把它看成一个“层的清单”
        #这里的hidden[0]表明，只是搭建了第一层
        #放入第一层。把一个普通的SpikingLayer塞进购物车，连接输入层（nb_iunits）和第一个隐藏层（nb_hidden[0]）。
        module_list.append(SpikingLayer(nb_iunits, nb_hidden[0], prms))
        #搭建隐藏层
        if len(nb_hidden) > 1:
            for i in range(len(nb_hidden)-1):
                module_list.append(SpikingLayer(nb_hidden[i], nb_hidden[i+1], prms))
        #搭建最后一层
        module_list.append(MembraneLayer(nb_hidden[-1], nb_ounits, prms))
        #连接所有的层，真正的组成网络
        if rec:
            self.network = RecordingSequential(module_list)#如果你想分析每层神经元活动、做可视化、画 raster，很可能就要这个版本。
        #nn.Sequential就像一条自动化管道带。它把购物车里的层按照顺序连接起来。以后的数据，就会自动传入第一层、第二层...直到最后一层
        # 如果开启了rec=True,  就换成一条标有「监控摄像头」的管道带（RecordingSequential），方便你事后画图分析  
        else:
            self.network = nn.Sequential(*module_list)

    def forward(self, x):
        return self.network(x)#如果 self.network 是 nn.Sequential，那它就会自动按顺序执行所有层，返回结果值


class SNN_mem(nn.Module):#带前馈和单层循环
    def __init__(self, prms, rec=False):
        super(SNN_mem, self).__init__()
        nb_iunits = prms['nb_inputs']
        nb_hidden = as_list(prms['nb_hidden'])
        nb_recurrent = prms['nb_recurrent']
        nb_ounits = prms['nb_outputs']

        module_list = []

        module_list.append(SpikingLayer(nb_iunits, nb_hidden[0], prms))

        if len(nb_hidden) > 1:
            for i in range(len(nb_hidden)-1):
                module_list.append(SpikingLayer(nb_hidden[i], nb_hidden[i+1], prms))
        #隐藏层本质上就是更新这一层的膜电位的时候，更新方法不一样罢了。多了一个矩阵v
        module_list.append(RecurrentSpikingLayer(nb_hidden[-1], nb_recurrent, prms))
        module_list.append(MembraneLayer(nb_recurrent, nb_ounits, prms))
        #输入层 -> 若干个SpikingLayer隐藏层 -> RecurrentSpikingLayer -> MembraneLayer输出层
        if rec:
            self.network = RecordingSequential(module_list)
        else:
            self.network = nn.Sequential(*module_list)

    def forward(self, x):
        return self.network(x)

#全都是rsnn网络
class RSNN(nn.Module):
    def __init__(self, prms, rec=False):
        super(RSNN, self).__init__()
        nb_iunits = prms['nb_inputs']
        #as_list() 这个工具当”保安”。不管你刚才查出来的是什么，保安都会把它强行装进一个列表（中括号 []）里
        #如果查出来是 256，保安把它变成 [256]
        #如果查出来已经是 [256, 128]，保安就原样放行
        #字典prms['nb_recurrent']里可能是一串数字 [256, 128]，表示就是”我想要两个循环层，第一层 256 个神经元，第二层 128 个神经元”
        nb_recurrent = as_list(prms['nb_recurrent'])
        nb_ounits = prms['nb_outputs']

        module_list = []

        module_list.append(RecurrentSpikingLayer(nb_iunits, nb_recurrent[0], prms))

        if len(nb_recurrent) > 1:
            for i in range(len(nb_recurrent)-1):
                #这里实际是在搭建第二层[i+1]输出的个数才是这一层的精髓
                module_list.append(RecurrentSpikingLayer(nb_recurrent[i], nb_recurrent[i+1], prms))

        module_list.append(MembraneLayer(nb_recurrent[-1], nb_ounits, prms))

        if rec:
            self.network = RecordingSequential(module_list)
        else:
            self.network = nn.Sequential(*module_list)

    def forward(self, *args):
        return self.network(args)


class RSNN_KHetero(nn.Module):
    """RSNN with K-personalized tau - same topology as RSNN but uses
    KHeteroRecurrentSpikingLayer for the recurrent layers.

    Each recurrent layer receives k_indices specifying which neurons get
    personalized tau; remaining neurons share a trainable tau.
    """
    def __init__(self, prms, rec=False, k_indices_list=None):
        super(RSNN_KHetero, self).__init__()
        nb_iunits = prms['nb_inputs']
        nb_recurrent = as_list(prms['nb_recurrent'])
        nb_ounits = prms['nb_outputs']

        if k_indices_list is None:
            k_indices_list = [None] * len(nb_recurrent)

        module_list = []

        module_list.append(
            KHeteroRecurrentSpikingLayer(nb_iunits, nb_recurrent[0], prms,
                                         k_indices=k_indices_list[0] if k_indices_list[0] is not None else []))

        if len(nb_recurrent) > 1:
            for i in range(len(nb_recurrent) - 1):
                ki = k_indices_list[i + 1] if k_indices_list[i + 1] is not None else []
                module_list.append(
                    KHeteroRecurrentSpikingLayer(nb_recurrent[i], nb_recurrent[i + 1], prms,
                                                 k_indices=ki))

        module_list.append(MembraneLayer(nb_recurrent[-1], nb_ounits, prms))

        if rec:
            self.network = RecordingSequential(module_list)
        else:
            self.network = nn.Sequential(*module_list)

    def forward(self, *args):
        return self.network(args)


class SNN_KHetero(nn.Module):
    """Feedforward SNN with K-personalized tau in hidden layers.

    Architecture: (KHeteroSpikingLayer)*N + MembraneLayer.
    No recurrent connections - much faster than RSNN_KHetero.
    Uses nb_hidden list: e.g. [256, 128] = 2 hidden layers.
    """
    def __init__(self, prms, rec=False, k_indices_list=None):
        super(SNN_KHetero, self).__init__()
        nb_iunits = prms['nb_inputs']
        nb_hidden = as_list(prms['nb_hidden'])
        nb_ounits = prms['nb_outputs']

        if not nb_hidden:
            nb_hidden = [256]

        if k_indices_list is None:
            k_indices_list = [[] for _ in nb_hidden]

        module_list = []
        module_list.append(
            KHeteroSpikingLayer(nb_iunits, nb_hidden[0], prms,
                                k_indices=k_indices_list[0]))

        for i in range(len(nb_hidden) - 1):
            ki = k_indices_list[i + 1] if i + 1 < len(k_indices_list) else []
            module_list.append(
                KHeteroSpikingLayer(nb_hidden[i], nb_hidden[i + 1], prms,
                                    k_indices=ki))

        module_list.append(MembraneLayer(nb_hidden[-1], nb_ounits, prms))

        if rec:
            self.network = RecordingSequential(module_list)
        else:
            self.network = nn.Sequential(*module_list)

    def forward(self, x):
        return self.network(x)