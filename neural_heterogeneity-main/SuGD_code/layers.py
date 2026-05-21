import torch
import torch.nn as nn
import numpy as np
import math

from utils import set_seed
from SuSpike import SuSpike
from RecordingSequential import RecordingSequential
spike_fn = SuSpike.apply


def dist_fn(dist):
    return {
        'gamma': lambda mean, k, size: np.random.gamma(k, scale=mean/k, size=size),
        'normal': lambda mean, k, size: np.random.normal(loc=mean, scale=mean/np.sqrt(k), size=size), #change standard deviation to match gamma
        'uniform': lambda _, maximum, size: np.random.uniform(low=0, high=maximum, size=size),
    }[dist.lower()]


class SpikingLayer(nn.Module):
    # Implements LIF synaptic filtering + membrane filtering,
    # 就是首先定义一批神经元内部参数，以及权重参数，以及怎么初始化这些参数
    def __init__(self, input_size, output_size, prms):
        super(SpikingLayer, self).__init__()
        self.device = prms['device']
        self.dtype = prms['dtype']
        self.tref = prms['tref']
        #保存分布函数，distribution，后面如果要做异质初始化，就需要用某种分布去采样 tau_syn、tau_mem 等参数，这里会用到。
        self.dist_prms = prms['dist_prms']
        set_seed(prms['seed'])

        # Create variables
        self.w = nn.Parameter(#nn.Parameter(...)把一个普通张量包装成“模型参数”,这里创建的是这一层的权重矩阵 w
            #torch.empty((input_size, output_size), ...)创建一个指定形状的张量，但里面的值还没初始化好
            torch.empty((input_size, output_size), device=self.device, dtype=self.dtype, requires_grad=True))
        self.alpha = nn.Parameter(torch.empty((1, output_size), device=self.device, dtype=self.dtype), requires_grad=bool(prms['train_ab']))
        self.beta = nn.Parameter(torch.empty((1, output_size), device=self.device, dtype=self.dtype), requires_grad=bool(prms['train_ab']))
        self.th = nn.Parameter(torch.empty((1, output_size), device=self.device, dtype=self.dtype), requires_grad=bool(prms['train_th']))

        # Init variables
        #为了得到 fan_in，扇入系数，也就是输入连接数，用于后面的权重初始化范围计算
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.w)
        bound = 1 / math.sqrt(fan_in)
        if prms['het_ab']:
            ##把权重 w 初始化为均匀分布随机数,在范围-bound至bound之间随机生成数字赋给self.w
            nn.init.uniform_(self.w, -bound, bound)
            #根据 prms['dist'] 指定的分布名称，拿到一个分布函数，例如可能是：normal，gamma，lognormal
            #在 `dist_fn` 函数中，目前只有 gamma, normal, uniform分布。您可以加lognormal对数正态分布 (Log-Normal)等新的时间常数初始化方式。
            #这里的distribution已经是一个可以接收参数的函数了
            distribution = dist_fn(prms['dist'])
            #distribution, prms['tau_syn']（均值/基准值），self.dist_prms方差就是某种分布的参数，
            # 输出形状 (1, output_size),放进字典里
            dist_alpha = np.exp(-prms['time_step'] / distribution(prms['tau_syn'], self.dist_prms, (1, output_size)))
            #distribution 现在已经化身为某个具体的分布生成函数（比如 torch.normal 或者作者自定义的某个采样函数），
            #那它当然就可以接收参数来干活了,所以可以接收3个参数进来，所以经过distribution输出的是一个矩阵
            #本质上就是利用某种分布来生成一批参数tau，经过计算生成矩阵alpha
            dist_beta = np.exp(-prms['time_step'] / distribution(prms['tau_mem'], self.dist_prms, (1, output_size)))
            ##torch.from_numpy(...)：把 numpy 数组转成 torch 张量，.data.copy_(...)：把值复制到参数里
            self.alpha.data.copy_(torch.from_numpy(dist_alpha))
            self.beta.data.copy_(torch.from_numpy(dist_beta))
        else:
            #constant_：原地初始化为常数,直接把所有神经元的 alpha、beta 初始化成相同固定值。
            nn.init.constant_(self.alpha, prms['alpha'])
            nn.init.constant_(self.beta, prms['beta'])
        if prms['het_th']:
            #如果是异质阈值，就给每个神经元一个随机阈值，范围在 0.5 到 1.5 之间。
            nn.init.uniform_(self.th, a=0.5, b=1.5)
        else:
            #如果不是异质阈值，就把所有神经元阈值都设为 1.0。
            nn.init.constant_(self.th, 1.)

        self.nb_steps = prms['nb_steps']
        self.output_size = output_size


    def forward(self, inputs):
        #输入 × 权重 = 突触输入电流
        #inputs 很可能不是单个张量，而是一个元组或列表，最后一个元素才是真正的脉冲输出。
        #对每个时间步，把输入脉冲乘以权重，算出该层每个神经元收到的输入电流。
        #einsum 相当于一个超级矩阵乘法器。它的意思是：“帮我把 [2, 2000, 700] 的数据和 [700, 1000] 的权重乘起来，把 700 那个维度消掉，变成 [2, 2000, 1000]”
        #这个c很明显就是这一层的输入神经元个数，d是输出神经元个数。a是batch，b是timestep
        h = torch.einsum("abc,cd->abd", (inputs[-1], self.w))
        #这里的shape[0]也证明了，a就是batch size
        batch_size = h.shape[0]

        #syn（突触电流）、mem（膜电位）和 ref（不应期倒计时）这三个变量，扮演的是**“状态寄存器（State Registers）”**的角色
        #根本不需要时间维度。所以没有timestep维度它们只需要记录“现在是多少”就可以了。因为按照时间步接收信号
        #为什么是batch_size是因为，不同的batch之间并行计算，需要有不同的存储空间。
        syn = torch.zeros((batch_size, self.output_size), device=self.device, dtype=self.dtype)
        mem = torch.zeros((batch_size, self.output_size), device=self.device, dtype=self.dtype)
        ref = torch.zeros((batch_size, self.output_size), device=self.device, dtype=self.dtype)

        syn_rec = [syn]
        mem_rec = [mem]
        #开始的mem就是零，无所谓，其实写0也是一样的，record
        spk_rec = [mem]

        # Compute hidden layer activity
        for t in range(self.nb_steps - 1):
            #minus threshold，标志位，如果大于0，就应该发放脉冲了
            mthr = mem - self.th
            #mthr > 0 时输出 1，out就是判断脉冲是否发放
            out = spike_fn(mthr)
            rst = torch.zeros_like(mem)
            #为了得知哪些位置超过了阈值，得知哪些地方发放了脉冲
            c = (mthr > 0)
            #找出满足条件 c 的那些位置，把 rst 在这些位置上的值，全部替换成 1
            #照着 mem 的“模子”（形状、数据类型、所在的 GPU 设备），原封不动地刻出一个新矩阵，只不过把里面的数值全变成 1。
            rst[c] = torch.ones_like(mem)[c]
            #tref 是 Time of Refractory
            #发送了神经元的脉冲都被乘上了time of refractory，规定多少个时间步内不能响应。
            ref[c] = self.tref * torch.ones_like(mem)[c]
            # h是一个[2, 2000, 1000] 的大仓库，里面装满了所有时间的电流，每一步的输入在算法里是已的，每一步的输入已经算完了
            #h[:, t] 拿出来的数据形状是 [2, 1000]，具体拿出某一时间步下的突触电流
            new_syn = self.alpha * syn + h[:, t]
            # new_mem = (self.beta * mem + self.rest + syn - rst*self.th.detach()) * (ref[:] < 1.).type(self.dtype)
            #detach() = 从梯度图里断开，意思是不从这里传梯度
            #用 (1 - beta) 这个数值去按比例缩小输入电流，但在算梯度更新 beta 时，会直接无视这一项。这是一种防止梯度计算互相干扰、让模型更稳定收敛的高级黑魔法
            #beta不仅用来衰减膜电位量，还用来控制突出电流的进入量。alpha用来控制突出电流的衰减，这个beta干了两件事情
            #如果正在冷却，(ref[:] < 1.).type(self.dtype),前面算出来的新电位乘以 0，直接被清零死死锁住；如果冷却完毕，新电位乘以 1，正常保留。
            #小于1的是ture，大于1的是false，经过.type(self.dtype),ture是1.0，false变成0
            new_mem = (self.beta * mem + (1 - self.beta.detach())*syn - rst*self.th.detach()) * (ref[:] < 1.).type(self.dtype)
            #先像扫描仪一样，把 ref 矩阵（记录每个神经元剩余冷却时间的矩阵）扫一遍，找出所有数值大于 0 的位置（也就是目前正在处于冷却状态、且还没有冷却完毕的神经元）
            ref[ref[:] > 0.] -= 1.

            mem = new_mem
            syn = new_syn

            #记录当前时刻syn值
            syn_rec.append(syn)
            mem_rec.append(mem)
            spk_rec.append(out)
        #dim决定了数据要插在哪个维度，每一个时间步算出来
        syn_rec = torch.stack(syn_rec, dim=1)
        mem_rec = torch.stack(mem_rec, dim=1)
        spk_rec = torch.stack(spk_rec, dim=1)

        return (syn_rec, mem_rec, spk_rec)


#这个membranelayer是用来最后分类的，没有rst和refractory time
class MembraneLayer(nn.Module):
    # Implements LIF synaptic filtering + membrane filtering
    def __init__(self, input_size, output_size, prms):
        super(MembraneLayer, self).__init__()
        self.device = prms['device']
        self.dtype = prms['dtype']
        self.dist_prms = prms['dist_prms']
        set_seed(prms['seed'])

        # Variables in each layer
        self.w = nn.Parameter(torch.empty((input_size, output_size), device=self.device, dtype=self.dtype, requires_grad=True))

        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.w)
        bound = 1 / math.sqrt(fan_in)
        #给self.w在（-bound,bound）范围内随机生成，initialization
        nn.init.uniform_(self.w, -bound, bound)

        # self.alpha = nn.Parameter(torch.empty((1, output_size), device=self.device, dtype=self.dtype), requires_grad=bool(prms['train_ab']))
        # self.beta = nn.Parameter(torch.empty((1, output_size), device=self.device, dtype=self.dtype), requires_grad=bool(prms['train_ab']))
        self.alpha = nn.Parameter(torch.empty((1, output_size), device=self.device, dtype=self.dtype), requires_grad=False)
        self.beta = nn.Parameter(torch.empty((1, output_size), device=self.device, dtype=self.dtype), requires_grad=False)

        if prms['het_ab']:
            distribution = dist_fn(prms['dist'])
            dist_alpha = np.exp(-prms['time_step'] / distribution(prms['tau_syn'], self.dist_prms, (1, output_size)))
            dist_beta = np.exp(-prms['time_step'] / distribution(prms['tau_mem'], self.dist_prms, (1, output_size)))
            self.alpha.data.copy_(torch.from_numpy(dist_alpha))
            self.beta.data.copy_(torch.from_numpy(dist_beta))
        else:
            if not prms['train_ab']:
                self.alpha = nn.Parameter(torch.empty((1), device=self.device, dtype=self.dtype), requires_grad=False)
                self.beta = nn.Parameter(torch.empty((1), device=self.device, dtype=self.dtype), requires_grad=False)
            nn.init.constant_(self.alpha, prms['alpha'])
            nn.init.constant_(self.beta, prms['beta'])

        self.nb_steps = prms['nb_steps']
        self.output_size = output_size

    def forward(self, inputs):
        h = torch.einsum("abc,cd->abd", (inputs[-1], self.w))

        batch_size = h.shape[0]

        syn = torch.zeros((batch_size, self.output_size), device=self.device, dtype=self.dtype)
        mem = torch.zeros((batch_size, self.output_size), device=self.device, dtype=self.dtype)

        syn_rec = [syn]
        mem_rec = [mem]

        # Compute hidden layer activity
        for t in range(self.nb_steps - 1):
            new_syn = self.alpha * syn + h[:, t]
            # new_mem = self.beta * mem + syn
            new_mem = self.beta * mem + (1 - self.beta.detach())*syn

            mem = new_mem
            syn = new_syn

            syn_rec.append(syn)
            mem_rec.append(mem)

        syn_rec = torch.stack(syn_rec, dim=1)
        mem_rec = torch.stack(mem_rec, dim=1)

        return (syn_rec, mem_rec)


class SynapticLayer(nn.Module):
    # Implements LIF synaptic filtering + membrane filtering
    def __init__(self, input_size, output_size, prms):
        super(SynapticLayer, self).__init__()
        self.device = prms['device']
        self.dtype = prms['dtype']
        self.dist_prms = prms['dist_prms']
        set_seed(prms['seed'])

        # Variables in each layer
        self.w = nn.Parameter(torch.empty((input_size, output_size), device=self.device, dtype=self.dtype, requires_grad=True))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.w)
        bound = 1 / math.sqrt(fan_in)
        nn.init.uniform_(self.w, -bound, bound)

        self.alpha = nn.Parameter(torch.empty((1, output_size), device=self.device, dtype=self.dtype), requires_grad=bool(prms['train_ab']))

        if prms['het_ab']:
            distribution = dist_fn(prms['dist'])
            dist_alpha = np.exp(-prms['time_step'] / distribution(prms['tau_syn'], self.dist_prms, (1, output_size)))
            self.alpha.data.copy_(torch.from_numpy(dist_alpha))
        else:
            nn.init.constant_(self.alpha, prms['alpha'])

        self.nb_steps = prms['nb_steps']
        self.output_size = output_size

    def forward(self, inputs):
        h = torch.einsum("abc,cd->abd", (inputs[-1], self.w))
        batch_size = h.shape[0]
        syn = torch.zeros((batch_size, self.output_size), device=self.device, dtype=self.dtype)

        syn_rec = [syn]

        # Compute hidden layer activity
        for t in range(self.nb_steps - 1):
            # new_syn = self.alpha * syn + h[:, t]
            new_syn = self.alpha * (1 - self.beta.detach())*syn + h[:, t]

            syn = new_syn

            syn_rec.append(syn)

        syn_rec = torch.stack(syn_rec, dim=1)

        return (syn_rec, )


class PerceptronLayer(nn.Module):
    # Implements LIF perceptron layer (just einsum of spiking layer)
    def __init__(self, input_size, output_size, prms):
        super(PerceptronLayer, self).__init__()
        self.device = prms['device']
        self.dtype = prms['dtype']
        set_seed(prms['seed'])

        # Variables in each layer
        self.w = nn.Parameter(torch.empty((input_size, output_size), device=self.device, dtype=self.dtype, requires_grad=True))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.w)
        bound = 1 / math.sqrt(fan_in)
        nn.init.uniform_(self.w, -bound, bound)

        self.nb_steps = prms['nb_steps']
        self.output_size = output_size

    def forward(self, inputs):
        h = torch.einsum("abc,cd->abd", (inputs[1], self.w))
        return h


class RecurrentSpikingLayer(nn.Module):
    # Implements LIF synaptic filtering + membrane filtering
    def __init__(self, input_size, output_size, prms):
        super(RecurrentSpikingLayer, self).__init__()
        self.device = prms['device']
        self.dtype = prms['dtype']
        self.dist_prms = prms['dist_prms']
        set_seed(prms['seed'])

        # Create variables
        self.w = nn.Parameter(
            torch.empty((input_size, output_size), device=self.device, dtype=self.dtype, requires_grad=True))
        #这个v矩阵是给这一层神经元之间自己用的矩阵，权重系数
        self.v = nn.Parameter(
            torch.empty((output_size, output_size), device=self.device, dtype=self.dtype, requires_grad=True))

        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.w)
        bound = 1 / math.sqrt(fan_in)
        nn.init.uniform_(self.w, -bound, bound)

        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.v)
        bound = 1 / math.sqrt(fan_in)
        nn.init.uniform_(self.v, -bound, bound)

        self.alpha = nn.Parameter(torch.empty((1, output_size), device=self.device, dtype=self.dtype), requires_grad=bool(prms['train_ab']))
        self.beta = nn.Parameter(torch.empty((1, output_size), device=self.device, dtype=self.dtype), requires_grad=bool(prms['train_ab']))
        if prms['het_ab']:
            distribution = dist_fn(prms['dist'])
            dist_alpha = np.exp(-prms['time_step'] / distribution(prms['tau_syn'], self.dist_prms, (1, output_size)))
            dist_beta = np.exp(-prms['time_step'] / distribution(prms['tau_mem'], self.dist_prms, (1, output_size)))
            self.alpha.data.copy_(torch.from_numpy(dist_alpha))
            self.beta.data.copy_(torch.from_numpy(dist_beta))
        else:
            if not prms['train_ab']:
                self.alpha = nn.Parameter(torch.empty((1), device=self.device, dtype=self.dtype), requires_grad=bool(prms['train_hom_ab']))
                self.beta = nn.Parameter(torch.empty((1), device=self.device, dtype=self.dtype), requires_grad=bool(prms['train_hom_ab']))
            nn.init.constant_(self.alpha, prms['alpha'])
            nn.init.constant_(self.beta, prms['beta'])

        self.th = nn.Parameter(torch.empty((1, output_size), device=self.device, dtype=self.dtype), requires_grad=bool(prms['train_th']))
        if prms['het_th']:
            nn.init.uniform_(self.th, a=0.5, b=1.5)
        else:
            nn.init.constant_(self.th, 1.)

        self.reset = nn.Parameter(torch.empty((1, output_size), device=self.device, dtype=self.dtype), requires_grad=bool(prms['train_reset']))
        if prms['het_reset']:
            nn.init.uniform_(self.reset, a=-0.5, b=0.5)
        else:
            nn.init.constant_(self.reset, 0.)

        self.rest = nn.Parameter(torch.empty((1, output_size), device=self.device, dtype=self.dtype), requires_grad=bool(prms['train_rest']))
        if prms['het_rest']:
            nn.init.uniform_(self.rest, a=-0.5, b=0.5)
        else:
            nn.init.constant_(self.rest, 0.)

        self.nb_steps = prms['nb_steps']
        self.output_size = output_size

    def forward(self, inputs):
        h = torch.einsum("abc,cd->abd", (inputs[-1], self.w))

        batch_size = h.shape[0]

        syn = torch.zeros((batch_size, self.output_size), device=self.device, dtype=self.dtype)
        mem = torch.zeros((batch_size, self.output_size), device=self.device, dtype=self.dtype)

        syn_rec = [syn]
        mem_rec = [mem]
        spk_rec = [mem]

        # Compute hidden layer activity
        for t in range(self.nb_steps - 1):
            mthr = mem - self.th
            out = spike_fn(mthr)
            rst = torch.zeros_like(mem)
            c = (mthr > 0)
            rst[c] = torch.ones_like(mem)[c]
            #out：是这 1000 个神经元在上一毫秒是否发射了脉冲（全都是 0 或 1 的矩阵，形状是 [Batch, 1000]
            #self.v：是这 1000 个神经元内部互相连接的权重矩阵（形状是 [1000, 1000]
            #torch.mm：是 PyTorch 里最纯粹的二维矩阵乘法（Matrix Multiplication）
            new_syn = self.alpha * syn + h[:, t] + torch.mm(out, self.v)
            # new_mem = self.beta * mem + syn - rst
            #引入了 self.rest。它的物理意义是：神经元不再是漏向绝对的 0，而是向着“静息电位”自然回落。
            #如果现在的电压正好等于静息电位（$mem = rest$），那么这一整块算出来就是 $beta \times 0 + rest = rest$。神经元稳稳地停在休息状态，极其符合物理直觉！
            #重置有两种方式。以前的代码是简单的 - rst * th。而现在变成了减去 (th - reset)
            new_mem = self.beta * (mem - self.rest) + self.rest + (1 - self.beta.detach())*syn - rst*(self.th.detach()-self.reset)

            mem = new_mem
            syn = new_syn

            syn_rec.append(syn)
            mem_rec.append(mem)
            spk_rec.append(out)

        syn_rec = torch.stack(syn_rec, dim=1)
        mem_rec = torch.stack(mem_rec, dim=1)
        spk_rec = torch.stack(spk_rec, dim=1)

        return (syn_rec, mem_rec, spk_rec)


class ThreeLayerSNN(nn.Module):
    """3-layer Spiking Neural Network for SHD dataset.

    Architecture: Input -> SpikingLayer(hidden1) -> SpikingLayer(hidden2) -> MembraneLayer(output)
    Total: 3 weight/processing layers (2 hidden + 1 output).
    """
    def __init__(self, prms, rec=False):
        super(ThreeLayerSNN, self).__init__()
        nb_inputs = prms['nb_inputs']
        nb_hidden = prms.get('nb_hidden', [1024, 512])
        nb_outputs = prms['nb_outputs']

        if len(nb_hidden) < 2:
            nb_hidden = [1024, 512]

        module_list = []
        module_list.append(SpikingLayer(nb_inputs, nb_hidden[0], prms))
        for i in range(len(nb_hidden) - 1):
            module_list.append(SpikingLayer(nb_hidden[i], nb_hidden[i + 1], prms))
        module_list.append(MembraneLayer(nb_hidden[-1], nb_outputs, prms))

        if rec:
            self.network = RecordingSequential(module_list)
        else:
            self.network = nn.Sequential(*module_list)

    def forward(self, x):
        return self.network(x)


class KHeteroRecurrentSpikingLayer(nn.Module):
    """Recurrent LIF layer with K personalized τ + shared τ for remaining neurons.

    For the top-K neurons (selected by τ sensitivity to loss):
        Uses individual alpha, beta (personalized time constants).
    For the remaining N-K neurons:
        Uses a single shared alpha, beta (trainable, tied across neurons).

    This enables studying how many neurons actually need heterogeneous τ
    to maintain accuracy — key for accelerator design.
    """
    def __init__(self, input_size, output_size, prms, k_indices):
        super(KHeteroRecurrentSpikingLayer, self).__init__()
        self.device = prms['device']
        self.dtype = prms['dtype']
        self.dist_prms = prms['dist_prms']
        set_seed(prms['seed'])

        K = len(k_indices)
        self.output_size = output_size
        self.nb_steps = prms['nb_steps']

        # Register which neurons are personalized
        k_mask = torch.zeros(output_size, dtype=torch.bool, device=self.device)
        k_mask[k_indices] = True
        self.register_buffer('k_mask', k_mask)

        # k_indices as long tensor on device (for indexing)
        self.register_buffer('k_idx', torch.as_tensor(k_indices, dtype=torch.long, device=self.device))

        # Shared alpha/beta for non-K neurons (shape [1])
        self.alpha_shared = nn.Parameter(
            torch.empty(1, device=self.device, dtype=self.dtype),
            requires_grad=bool(prms['train_ab']))
        self.beta_shared = nn.Parameter(
            torch.empty(1, device=self.device, dtype=self.dtype),
            requires_grad=bool(prms['train_ab']))

        # Personalized alpha/beta for top-K neurons (shape [1, K])
        self.alpha_indiv = nn.Parameter(
            torch.empty((1, K), device=self.device, dtype=self.dtype),
            requires_grad=bool(prms['train_ab']))
        self.beta_indiv = nn.Parameter(
            torch.empty((1, K), device=self.device, dtype=self.dtype),
            requires_grad=bool(prms['train_ab']))

        # Init shared + personal alpha/beta (mirrors KHeteroSpikingLayer)
        nn.init.constant_(self.alpha_shared, prms['alpha'])
        nn.init.constant_(self.beta_shared, prms['beta'])
        distribution = dist_fn(prms['dist'])
        dist_alpha = np.exp(-prms['time_step'] / distribution(prms['tau_syn'], self.dist_prms, (1, K)))
        dist_beta = np.exp(-prms['time_step'] / distribution(prms['tau_mem'], self.dist_prms, (1, K)))
        self.alpha_indiv.data.copy_(torch.from_numpy(dist_alpha))
        self.beta_indiv.data.copy_(torch.from_numpy(dist_beta))

        # Weights (same as RecurrentSpikingLayer)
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

        # Threshold, reset, rest (same as RecurrentSpikingLayer)
        self.th = nn.Parameter(
            torch.empty((1, output_size), device=self.device, dtype=self.dtype),
            requires_grad=bool(prms['train_th']))
        if prms['het_th']:
            nn.init.uniform_(self.th, a=0.5, b=1.5)
        else:
            nn.init.constant_(self.th, 1.)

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

    def _build_effective_ab(self):
        """Build effective alpha/beta of shape [1, output_size].

        Gradients flow back to alpha_indiv/beta_indiv at K positions
        and to alpha_shared/beta_shared at non-K positions.
        Uses indexed assignment into empty tensors for proper gradient tracking.
        """
        N = self.output_size
        non_k_mask = torch.ones(N, dtype=torch.bool, device=self.device)
        non_k_mask[self.k_idx] = False
        non_k_idx = non_k_mask.nonzero(as_tuple=True)[0]

        alpha_eff = torch.empty(1, N, device=self.device, dtype=self.dtype)
        alpha_eff[:, self.k_idx] = self.alpha_indiv
        alpha_eff[:, non_k_idx] = self.alpha_shared.expand(1, len(non_k_idx))

        beta_eff = torch.empty(1, N, device=self.device, dtype=self.dtype)
        beta_eff[:, self.k_idx] = self.beta_indiv
        beta_eff[:, non_k_idx] = self.beta_shared.expand(1, len(non_k_idx))

        return alpha_eff, beta_eff

    def forward(self, inputs):
        h = torch.einsum("abc,cd->abd", (inputs[-1], self.w))

        batch_size = h.shape[0]

        syn = torch.zeros((batch_size, self.output_size), device=self.device, dtype=self.dtype)
        mem = torch.zeros((batch_size, self.output_size), device=self.device, dtype=self.dtype)

        syn_rec = [syn]
        mem_rec = [mem]
        spk_rec = [mem]

        alpha_eff, beta_eff = self._build_effective_ab()

        for t in range(self.nb_steps - 1):
            mthr = mem - self.th
            out = spike_fn(mthr)
            rst = torch.zeros_like(mem)
            c = (mthr > 0)
            rst[c] = torch.ones_like(mem)[c]

            new_syn = alpha_eff * syn + h[:, t] + torch.mm(out, self.v)
            new_mem = beta_eff * (mem - self.rest) + self.rest + \
                      (1 - beta_eff.detach()) * syn - rst * (self.th.detach() - self.reset)

            mem = new_mem
            syn = new_syn

            syn_rec.append(syn)
            mem_rec.append(mem)
            spk_rec.append(out)

        syn_rec = torch.stack(syn_rec, dim=1)
        mem_rec = torch.stack(mem_rec, dim=1)
        spk_rec = torch.stack(spk_rec, dim=1)

        return (syn_rec, mem_rec, spk_rec)


class KHeteroSpikingLayer(nn.Module):
    """Feedforward LIF layer with K personalized tau + shared tau (NO recurrent V).

    Faster than KHeteroRecurrentSpikingLayer - removes O(N^2) torch.mm per step.
    Uses SpikingLayer dynamics (tref, no rest/reset).
    """
    def __init__(self, input_size, output_size, prms, k_indices):
        super(KHeteroSpikingLayer, self).__init__()
        self.device = prms['device']
        self.dtype = prms['dtype']
        self.tref = prms['tref']
        self.dist_prms = prms['dist_prms']
        set_seed(prms['seed'])

        K = len(k_indices)
        self.output_size = output_size
        self.nb_steps = prms['nb_steps']

        k_mask = torch.zeros(output_size, dtype=torch.bool, device=self.device)
        k_mask[k_indices] = True
        self.register_buffer('k_mask', k_mask)
        self.register_buffer('k_idx', torch.as_tensor(k_indices, dtype=torch.long, device=self.device))

        self.alpha_shared = nn.Parameter(
            torch.empty(1, device=self.device, dtype=self.dtype),
            requires_grad=bool(prms['train_ab']))
        self.beta_shared = nn.Parameter(
            torch.empty(1, device=self.device, dtype=self.dtype),
            requires_grad=bool(prms['train_ab']))
        self.alpha_indiv = nn.Parameter(
            torch.empty((1, K), device=self.device, dtype=self.dtype),
            requires_grad=bool(prms['train_ab']))
        self.beta_indiv = nn.Parameter(
            torch.empty((1, K), device=self.device, dtype=self.dtype),
            requires_grad=bool(prms['train_ab']))

        self.w = nn.Parameter(
            torch.empty((input_size, output_size), device=self.device, dtype=self.dtype, requires_grad=True))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.w)
        bound = 1 / math.sqrt(fan_in)
        nn.init.uniform_(self.w, -bound, bound)

        nn.init.constant_(self.alpha_shared, prms['alpha'])
        nn.init.constant_(self.beta_shared, prms['beta'])
        distribution = dist_fn(prms['dist'])
        dist_alpha = np.exp(-prms['time_step'] / distribution(prms['tau_syn'], self.dist_prms, (1, K)))
        dist_beta = np.exp(-prms['time_step'] / distribution(prms['tau_mem'], self.dist_prms, (1, K)))
        self.alpha_indiv.data.copy_(torch.from_numpy(dist_alpha))
        self.beta_indiv.data.copy_(torch.from_numpy(dist_beta))

        self.th = nn.Parameter(
            torch.empty((1, output_size), device=self.device, dtype=self.dtype),
            requires_grad=bool(prms['train_th']))
        if prms['het_th']:
            nn.init.uniform_(self.th, a=0.5, b=1.5)
        else:
            nn.init.constant_(self.th, 1.)

    def _build_effective_ab(self):
        N = self.output_size
        non_k_mask = torch.ones(N, dtype=torch.bool, device=self.device)
        non_k_mask[self.k_idx] = False
        non_k_idx = non_k_mask.nonzero(as_tuple=True)[0]

        alpha_eff = torch.empty(1, N, device=self.device, dtype=self.dtype)
        alpha_eff[:, self.k_idx] = self.alpha_indiv
        alpha_eff[:, non_k_idx] = self.alpha_shared.expand(1, len(non_k_idx))

        beta_eff = torch.empty(1, N, device=self.device, dtype=self.dtype)
        beta_eff[:, self.k_idx] = self.beta_indiv
        beta_eff[:, non_k_idx] = self.beta_shared.expand(1, len(non_k_idx))

        return alpha_eff, beta_eff

    def forward(self, inputs):
        h = torch.einsum("abc,cd->abd", (inputs[-1], self.w))
        batch_size = h.shape[0]

        syn = torch.zeros((batch_size, self.output_size), device=self.device, dtype=self.dtype)
        mem = torch.zeros((batch_size, self.output_size), device=self.device, dtype=self.dtype)
        ref = torch.zeros((batch_size, self.output_size), device=self.device, dtype=self.dtype)

        syn_rec = [syn]
        mem_rec = [mem]
        spk_rec = [mem]

        alpha_eff, beta_eff = self._build_effective_ab()

        for t in range(self.nb_steps - 1):
            mthr = mem - self.th
            out = spike_fn(mthr)
            rst = torch.zeros_like(mem)
            c = (mthr > 0)
            rst[c] = torch.ones_like(mem)[c]
            ref[c] = self.tref * torch.ones_like(mem)[c]

            new_syn = alpha_eff * syn + h[:, t]
            new_mem = (beta_eff * mem + (1 - beta_eff.detach()) * syn
                       - rst * self.th.detach()) * (ref[:] < 1.).type(self.dtype)
            ref[ref[:] > 0.] -= 1.

            mem = new_mem
            syn = new_syn

            syn_rec.append(syn)
            mem_rec.append(mem)
            spk_rec.append(out)

        syn_rec = torch.stack(syn_rec, dim=1)
        mem_rec = torch.stack(mem_rec, dim=1)
        spk_rec = torch.stack(spk_rec, dim=1)

        return (syn_rec, mem_rec, spk_rec)
