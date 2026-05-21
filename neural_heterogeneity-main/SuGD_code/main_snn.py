import os
import sys
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import torch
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
from torchinfo import summary
from contextlib import redirect_stdout

# ------------------------------------------------ Parameters ---------------------------------------------------- #
parser = argparse.ArgumentParser(description='PyTorch Spiking Neural Network')
# Dataset
parser.add_argument('--seed', type=int, default=1000, help='Seed')
parser.add_argument('--dataset', type=str, default='SHD', help='Choose Dataset to train')
parser.add_argument('--train_path', type=str, default='dataset/train.h5', help='Training dataset file path')
parser.add_argument('--test_path', type=str, default='dataset/test.h5', help='Test dataset file path')
parser.add_argument('--results_path', type=str, default='results/', help='Save results file path')
parser.add_argument('--class_list', type=int, nargs='+', default=[])
# Simulation
parser.add_argument('--lr', type=float, default=3e-3, help='Learning Rate')  # 3e-3 for SHD
parser.add_argument('--lr_ab', type=float, default=1e-3, help='Learning Rate of taus (alpha and betas)')
parser.add_argument('--betas', type=float, default=(0.9, 0.999), help='Betas for optimizer')  # (0.9, 0.999)
parser.add_argument('--weight_decay', type=float, default=1e-5, help='Weight decay')  # 1e-5 for SHD
parser.add_argument('--l1_weight_decay', type=float, default=0., help='L1 Weight decay')  # 0.
parser.add_argument('--nb_epochs', type=int, default=300, help='Number of epochs')  # 300 for SHD 96%
parser.add_argument('--drop_last', type=bool, default=True, help='Drop the last (incomplete) batch in training')  # >100
# Regularization
parser.add_argument('--sl', type=float, default=0., help='l1 spike loss')  # 1.
parser.add_argument('--thetal', type=float, default=0., help='l1 spike loss')  # 0.01
parser.add_argument('--su', type=float, default=0., help='l2 spike loss')  # 0.06
parser.add_argument('--thetau', type=float, default=0., help='l2 spike loss')  # 100.
parser.add_argument('--rate', type=float, default=0., help='Rate input Poisson noise')  # 1.6
parser.add_argument('--p_del', type=float, default=0., help='prob spike deletion')  # 0.0008
# Network layout
parser.add_argument('--batch_size', type=int, default=64, help='Batch size')  # 64
parser.add_argument('--nb_inputs', type=int, default=700, help='Number of input neurons')  # 700
parser.add_argument('--nb_hidden', type=int, nargs='+', default=[512, 256], help='List of hidden neurons per layer (3-layer for SHD: 512, 256)')
#`128` 是作为这层网络输出个数和经元数量，这 128 个神经元会接收来自前一层（输入层或上一个隐藏层）的输入，并在它们自己内部产生循环连接（Recurrent）
#每一层输入是多少主要看前面一层的输出
parser.add_argument('--nb_recurrent', type=int, nargs='+', default=[], help='recurrent layer size')  # 128
parser.add_argument('--nb_outputs', type=int, default=20, help='Number of output neurons')  # 20
parser.add_argument('--time_step', type=float, default=1e-3, help='Time step')  # 1ms for faster training
parser.add_argument('--nb_steps', type=int, default=500, help='Number of time steps')  # 500ms at 1ms step
# Neuron
parser.add_argument('--tau_syn', type=float, default=10e-3, help='time constant for synapse')  # 10e-3
parser.add_argument('--tau_mem', type=float, default=20e-3, help='time constant for membrane potential')  # 20e-3
parser.add_argument('--threshold', type=float, default=1., help='spiking threshold')  # 1.
parser.add_argument('--tref', type=float, default=0., help='refractory time')  # 0
parser.add_argument('--dist', type=str, default="gamma", help='Choose the model to train')
parser.add_argument('--dist_prms', type=float, default=5, help='parameters for time constants distributions (shape of gamma/sd of normal/max of uniform)')
# Training Setup
parser.add_argument('--cuda', type=lambda x: x.lower() == 'true', default=True, help='use cuda (true/false)?')
parser.add_argument('--train_ab', type=int, default=1, help='train heterogeneous time constants')#是否训练 $\alpha$ 和 $\beta$（突触和膜电位时间常数）。

parser.add_argument('--het_ab', type=int, default=1, help='initialise with heterogeneous time constants')
#train_hom_ab的意思是，所有的神经元公用一组alpha和beta但是，是可以被训练的。
parser.add_argument('--train_hom_ab', type=int, default=0, help='train homogeneous time constants')
parser.add_argument('--train_th', type=int, default=0, help='train threshold')#是否训练神经元的脉冲发放阈值（Threshold）

parser.add_argument('--het_th', type=int, default=0, help='initialise with heterogeneous thresholds')
parser.add_argument('--train_reset', type=int, default=0, help='train reset potentials')#是否训练神经元在发射脉冲后的重置电位（Reset potential）

parser.add_argument('--het_reset', type=int, default=0, help='initialise with heterogeneous reset potentials')
parser.add_argument('--train_rest', type=int, default=0, help='train rest potentials')#是否训练神经元的静息电位（Resting potential）

parser.add_argument('--het_rest', type=int, default=0, help='initialise with heterogeneous rest potentials')
parser.add_argument('--sparse_data_generator', type=str, default="sparse_data_generator", help='Choose the data generator')
parser.add_argument('--time_scale', type=float, nargs='+', default=[0.5, 1.0], help='Choose the time scale (Only apply to sparse_data_generator_scale)')
parser.add_argument('--model', type=str, default="ThreeLayerSNN", help='Choose the model to train')
parser.add_argument("--savestep", type=int, default=10, help="Sets saving step of model parameters")
parser.add_argument('--clip', type=int, default=1, help='clip alpha beta in range of 0 and 1')
parser.add_argument("--plot_step", type=int, default=50, help="Sets saving step of model parameters")

prms = vars(parser.parse_args())#__`vars(...)`__ 这一步会将解析出来的对象转换成一个普通的 Python 字典，并赋值给变量 `prms`。
#`prms` 现在就是一个包含了所有参数和值的字典


# PyTorch
prms['dtype'] = torch.float
prms['device'] = torch.device("cuda") if prms['cuda'] else torch.device("cpu")
set_seed(prms['seed'])
print("Dataset:", prms['dataset'])
print("Device:", prms['device'])
print("Seed:", prms['seed'])
if prms['sparse_data_generator'] == "sparse_data_generator_scale":
    print("Time Scale: ", prms["time_scale"])

# Global Routines
sparse_data_generator = getattr(importlib.import_module("data_gen"), prms['sparse_data_generator'])
#main functionality“去model.py这个文件里找一找，根据配置文件里写的名字prms['model']比如叫‘RSNN’），把对应的那个图纸（类）给我讲来！”
#prms是你的参数字典。这通常是你写在配置.yaml或.json配置文件里的东西。
#假设你的配置文件里写着model: "RSNN"。那么prms['model']取出来的就是一个纯字符串"RSNN"。
#"model"指的是你当前项目目录下的一个叫model.py的文件
model_type = getattr(importlib.import_module("model"), prms['model'])
clipper = ZeroOneClipper()

#test_net=False，是否只测试网络，默认是 False
def run(dir_save, dirName, prms, test_net=False):
    #调用 train_experiment(...) 开始训练或测试实验。返回5个结果
    learn_prms, train_loss, test_loss, train_acc_v, test_acc_v = train_experiment(prms, dir_save, dirName, test_net=test_net)
    prms['train_loss'] = train_loss
    prms['test_loss'] = test_loss
    prms['train_acc_v'] = train_acc_v
    prms['test_acc_v'] = test_acc_v
    # Save results
    #创建一个空字典 parameters
    parameters = dict()
    parameters['prms'] = prms
    parameters['learn_prms'] = learn_prms
    save_results(dir_save, dirName, parameters)
    # Plot params and loss
    plot_param_dist(dir_save, dirName, prms, learn_prms)
    plot_loss(dir_save, dirName, prms)


def compute_classification_accuracy(units, times, labels, prms, model):
    """ Computes classification accuracy on supplied data in batches. """

    device = prms['device']

    num_samples = len(labels)  # Number of samples in data
    accs = 0
    with torch.no_grad():
        for batch in sparse_data_generator(units, times, labels, prms, shuffle=False, drop_last=False):
            x_local, y_local = batch[0].to(device), batch[1].to(device)
            if prms['model'] in ['SNN', 'ThreeLayerSNN']:
                layer_recs = model([x_local])
            else:
                layer_recs = model(0, 0, x_local)
            out = layer_recs[-1]
            m, _ = torch.max(out[1][:, 1:, :], 1)  # max over time, skipping t=0
            _, am = torch.max(m, 1)  # argmax over output units
            tmp = (y_local == am)  # compare to labels
            accs += tmp.sum().item()

    return accs/num_samples

def train_experiment(prms, dir_save, dirName, test_net=False):
    # Get Parameters
    lr = prms['lr']
    lr_ab = prms['lr_ab']
    betas = prms['betas']
    #nb_epochs 通常表示 number of epochs
    nb_epochs = prms['nb_epochs']
    batch_size = prms['batch_size']
    device = prms['device']
    #float(...) 的作用是：把 np.exp(...) 计算出来的 NumPy 数值转换成 Python 原生的 float 类型。
    prms['alpha'] = float(np.exp(-prms['time_step'] / prms['tau_syn']))
    #根据时间步长 time_step 和突触时间常数 tau_syn，计算突触电流的衰减因子 alpha
    prms['beta'] = float(np.exp(-prms['time_step'] / prms['tau_mem']))

    # Model and optimiser
    #rec=True ，表示是否记录，record。画图的时候不仅仅需要最终结果还需要中间结果
    # .to(prms['device']) 把模型放到指定设备上，比如 GPU 或 CPU
    #这里的model_type已经是具体的某种导入进来的网络了，从model导入的，可能是rsnn
    model = model_type(prms, rec=True).to(prms['device'])
    optimizer = torch.optim.Adam([
        #model.named_parameters() 会打印出模型里所有参数的”全名”
        {'params': [param for name, param in model.named_parameters() if 'alpha' not in name and 'beta' not in name]},
        {'params': [param for name, param in model.named_parameters() if 'alpha' in name or 'beta' in name],
         'lr': lr_ab}#'lr': lr_ab：关键操作！单独给这组参数指定一个独特的学习率lr_ab
    ], lr=lr, betas=betas, weight_decay=prms['weight_decay'])#lr=lr：设置全局默认学习率（给第1组用的）。
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=80, gamma=0.5)

    # with redirect_stdout(sys.stderr):
        # summary(model, [[prms['nb_steps'], prms['nb_inputs']]]*3, batch_dim=0, col_names=("input_size","output_size", "num_params"), mode='eval')

    # ============================= For Parallel Multiple GPU Processing =====================================
    # if torch.cuda.device_count() > 1:
    #     with open('./results/results2.txt', 'a') as f:
    #         f.write("Let's use %d GPUs! \r\n" % torch.cuda.device_count())
    #     model = nn.DataParallel(model)

    # Load Checkpoint if exists
    file_path = os.path.join(dir_save, dirName, "model_last.pth")
    if os.path.isfile(file_path):#  如果文件存在，就加载checkpoint
        checkpoint = torch.load(file_path)#checkpoint 加载成了一个dictionary
        #checkpoint 里面保存的模型参数，model_state_dic重新加载回 model
        #load state dictionary装载状态函数
        #给这个模型装载参数
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_epoch = checkpoint['epoch']
        train_loss_v = checkpoint['train_loss_v']
        test_loss_v = checkpoint['test_loss_v']
        train_acc_v = checkpoint['train_acc_v']
        test_acc_v = checkpoint['test_acc_v']
        #第一个 占位符{} 用 file_path 替换,第二个 {} 用 start_epoch 替换
        print("=> loaded checkpoint '{} (iter {})'".format(file_path, start_epoch))
        #上传的数据集通常是“原始事件数据”；sparse_data_generator 是把原始数据加工成模型每次能吃的 batch 张量。
        #把同一批原始事件数据按照不同的 time scale 时间尺度 重新编码
        #时间尺度，理解成同一个动作 / 声音 / 事件序列，被拉快或拉慢之后送进模型。
        if prms['sparse_data_generator'] == "sparse_data_generator_scale":
            print("Epoch {:d}".format(start_epoch))#{:d} 也是格式化占位符，decimal表示10进制
            #i会取0，1，2，3等等;ts会取真实的遍历字典里面的值
            #把每一个time scale下的数据都打印下来
            for i, ts in enumerate(prms['time_scale']):
                print("Timescale %g: Loss: train=%.4e, test=%.4e, Acc: train=%.3f, test=%.3f" % (
                    ts, train_loss_v[ts][-1], test_loss_v[ts][-1], train_acc_v[ts][-1], test_acc_v[ts][-1]))
        else:
            print("Epoch %i: Loss: train=%.4e, test=%.4e, Acc: train=%.4f, test=%.4f" % (
            start_epoch, train_loss_v[-1], test_loss_v[-1], train_acc_v[-1], test_acc_v[-1]))
    else:# 如果文件不存在，就从头开始
        print("=> no checkpoint found at '{}'".format(file_path))
        start_epoch = 0
        if prms['sparse_data_generator'] == "sparse_data_generator_scale":
            train_loss_v = dict()#新建4个空字典，用于存不同时间刻度下的指标。
            test_loss_v = dict()
            train_acc_v = dict()
            test_acc_v = dict()
            for ts in prms['time_scale']:
                #字典里面的每一个元素对应的都是一个列表
                train_loss_v[ts] = []#直接创建 4 个空列表。
                test_loss_v[ts] = []
                train_acc_v[ts] = []
                test_acc_v[ts] = []
        else:
            # Loss
            train_loss_v = []
            test_loss_v = []
            train_acc_v = []
            test_acc_v = []

    # Obtain data samples and labels
    print(os.getcwd())
    print(os.path.join(os.getcwd(), prms['train_path']))
    #open_file(...)：调用函数读文件
    #这个train_path就是dataset/trian.h5
    #把原始数据加载进来
    units_train, times_train, labels_train = open_file(os.path.join(os.getcwd(), prms['train_path']))
    units_test, times_test, labels_test = open_file(os.path.join(os.getcwd(), prms['test_path']))

    if not prms['class_list']:
        #np.unique(labels_train)：找出不重复的标签,如果没有class label,就去给找出来
        #把所有标签去重
        prms['class_list'] = np.unique(labels_train).tolist()
    print("Class list:", prms['class_list'])

    if prms['clip']:#对模型某些参数做裁剪，不用深究
        model.apply(clipper)  #不用深究      #Clip the taus before training starts

    if start_epoch == nb_epochs:
        #model.named_parameters()，返回模型里的参数，每个参数通常长这样：(名字, 参数张量)
        learn_prms = [(p[0], p[1].detach().cpu().numpy()) for p in model.named_parameters()]
        return learn_prms, train_loss_v, test_loss_v, train_acc_v, test_acc_v
    #np.isin(a, b)：判断 a 里每个元素是否属于 b
    # 获取真正的样本数量（过滤掉不在 class_list 里的异常数据）
    num_train_samples = len(np.where(np.isin(labels_train, prms['class_list']))[0])
    #np.where(条件)：返回满足条件的位置
    num_test_samples = len(np.where(np.isin(labels_test, prms['class_list']))[0])

    if prms['drop_last']:
        num_train_samples = (num_train_samples // batch_size) * batch_size

    print("Number of training data:", num_train_samples)
    print("Number of test data:", num_test_samples)

    #生成进度条
    pbar = tqdm(total=nb_epochs, initial=start_epoch, desc=str(prms['train_ab'])+'ab_'+str(prms['het_ab'])+'het')

    # ===================== Can be used for faster implementation if enough memory is available ======================
    training_data_loader = None
    testing_data_loader = None
    if prms['sparse_data_generator'] == "sparse_data_generator_fast":
        #用generator处理原始数据
        training_data_loader = sparse_data_generator(units_train, times_train, labels_train, prms, shuffle=True, epoch=start_epoch+1, drop_last=prms['drop_last'])
        testing_data_loader = sparse_data_generator(units_test, times_test, labels_test, prms, shuffle=False, epoch=start_epoch+1, drop_last=False)
    # ================================================================================================================

    # Training,深度学习的“双层套娃循环”，必须刻在脑子里,训练大循环（Epoch & Batch）
    for epoch in range(start_epoch + 1, nb_epochs + 1):
            #模型不是一次性看完所有数据的（显存装不下），而是一个 Batch（批次）一个 Batch 吞进去的。
            #这决定后面 loss / acc 是用普通列表统计，还是按不同 time scale 分开统计
        if prms['sparse_data_generator'] == "sparse_data_generator_scale":
            #创建一个全是 0 的数组，用来记录每个 time scale 的训练 loss
            #eg：prms['time_scale'] = [0.5, 1.0, 2.0]，len(prms['time_scale']) = 3，np.zeros(3)=[0.0, 0.0, 0.0]
            batch_train_loss = np.zeros(len(prms['time_scale']))
            batch_train_acc = np.zeros(len(prms['time_scale']))
            num_data_train_ts = np.zeros(len(prms['time_scale']))
        else:
            batch_train_loss = 0.0
            batch_train_acc = 0.0
            num_data_train_ts = None

        if prms['sparse_data_generator'] != "sparse_data_generator_fast":
             #training_data_loader: 这是一个发卷机器（迭代器）。它负责把几万个样本，切分成一个个小 Batch（比如每次 64 张图）发给你。
            training_data_loader = sparse_data_generator(units_train, times_train, labels_train, prms, shuffle=True, epoch=epoch, drop_last=prms['drop_last'])
        #如果只是测试，就不想训练
        if test_net:
            break
        #总体是在算一个 epoch 里面有多少个 batch
        #A if 条件 else B，如果条件成立，用 A；否则用 B。
        #103 // 32 = 3，表示只保留 3 个完整 batch，最后 7 个样本丢掉
        train_batches = num_train_samples // batch_size if prms['drop_last'] else -(-num_train_samples // batch_size)
        print(f"Starting Epoch {epoch} loop...")
        for b, batch in enumerate(tqdm(training_data_loader, total=train_batches, desc=f"Epoch {epoch} Training", leave=False)):
            if b == 0:
                print("First batch generated successfully!")
            # if b>1:
            #     break
            # Forward Pass
            #从当前 batch 里取出输入 x_local 和标签 y_local，并放到 CPU/GPU 上
            #一般 batch 结构是,batch[0] = 输入数据,batch[1] = 标签          
            x_local, y_local = batch[0].to(device), batch[1].to(device)
            #把输入 x_local 送进模型，得到每一层的记录结果
            #layer_recs 可能保存了每一层的,spiking发放情况，membrane potential，syn current
            #layer_recs = [第一层记录, 第二层记录, 输出层记录]

            # layer_recs = model(0, 0, x_local)

            # 把第 320 行替换成下面这几段代码：
            if prms['model'] in ['SNN', 'ThreeLayerSNN']:
            # 如果是普通 SNN / ThreeLayerSNN，只喂数据 x_local
                # x_local is already [batch_size, nb_steps, nb_inputs] based on data_gen.py
                layer_recs = model([x_local])
            # 如果是 RSNN 或其他，按照作者原来的写法喂 3 个参数
            else:
                layer_recs = model([0, 0, x_local])
            #取出最后一层的记录。
            out = layer_recs[-1]
            #从输出层记录 out[1] 里，在第 1 个维度上取最大值
            #torch.max(张量, 维度) 会返回两个东西，最大值, 最大值的位置
            #out[1]是一个张量，eg：out[1].shape = [batch, time, output_neuron]，torch.max(out[1], 1)，就是沿着 time 维度取最大值。
            #m.shape = [batch, output_neuron]
            m, _ = torch.max(out[1][:, 1:, :], 1)
            #因为m已经是[batch, output_neuron]，再次沿着维度1，则取出的是两个分别两个batch中的最大值对应的位置
            _, am = torch.max(m, 1)  # argmax over output units
            #eg：y_local = [2, 1, 0, 3]，am      = [2, 0, 0, 3]，acc_val = [True, False, True, True]
            acc_val = (y_local == am)  # compare to labels

            # Compute Loss
            loss_val = loss(m, layer_recs, y_local, num_train_samples, prms)
            #如果参数字典里设置了 L1 正则权重，并且大于 0，就启用 L1 正则。
            if prms.get('l1_weight_decay', 0.) > 0:
                loss_val = loss_val + l1_weight_loss(model, prms)
 
            # Backward pass
            #固定模板
            optimizer.zero_grad()
            loss_val.backward()
            optimizer.step()
            if prms['clip']:
                model.apply(clipper)

            if prms['sparse_data_generator'] == "sparse_data_generator_scale":
                # Save for different timescales
                #batch[0] = 输入 batch[1] = 标签 batch[2] = time scale
                timescale_batch = batch[2]
                #for incident timescale_batch = [0.5, 1.0, 0.5, 2.0]
                #i是索引，ts是字典里面的真实值
                for i, ts in enumerate(prms['time_scale']):
                    #因为是for循环，确定每次的i和ts对应的，到底是哪个timescale的样本，就是来筛选样本的
                    idx_ts = (timescale_batch == ts)
                    #.any() 的意思是，只要有一个 True，就返回 True
                    if idx_ts.any():
                        num_data_train_ts[i] += idx_ts.sum()
                        batch_train_loss[i] += loss(m[idx_ts], None, y_local[idx_ts], 1, prms).item()
                        batch_train_acc[i] += acc_val[idx_ts].sum().item()
            else:
                #把当前 batch 的 loss 加到总训练 loss 里
                batch_train_loss += loss_val.item()
                batch_train_acc += acc_val.sum().item()
            #画训练 raster 图
            if b == 0 and ((epoch % prms['plot_step']) == 0 or epoch == 1):
                layer_recs_train_v = [(epoch, layer_recs)]
                plot_raster(dir_save, dirName, prms, layer_recs_train_v, mode='train', batch=0)

        if prms['sparse_data_generator'] == "sparse_data_generator_scale":
            for i, ts in enumerate(prms['time_scale']):
                mean_train_loss = batch_train_loss[i]/num_data_train_ts[i]
                mean_train_acc = batch_train_acc[i]/num_data_train_ts[i]
                train_loss_v[ts].append(mean_train_loss)
                train_acc_v[ts].append(mean_train_acc)
        else:
            # mean_train_loss = batch_train_loss/num_train_samples
            mean_train_loss = batch_train_loss
            mean_train_acc = batch_train_acc / num_train_samples
            train_loss_v.append(mean_train_loss)
            train_acc_v.append(mean_train_acc)

        # Testing
        if prms['sparse_data_generator'] == "sparse_data_generator_scale":
            batch_test_loss = np.zeros(len(prms['time_scale']))
            batch_test_acc = np.zeros(len(prms['time_scale']))
            num_data_test_ts = np.zeros(len(prms['time_scale']))
        else:
            batch_test_loss = 0.0
            batch_test_acc = 0.0
            num_data_test_ts = None

        if prms['sparse_data_generator'] != "sparse_data_generator_fast":
            testing_data_loader = sparse_data_generator(units_test, times_test, labels_test, prms, shuffle=False, epoch=epoch, drop_last=False)
        #进入测试模式，不计算梯度
        with torch.no_grad():
            test_batches = -(-num_test_samples // batch_size)
            for b, batch in enumerate(tqdm(testing_data_loader, total=test_batches, desc=f"Epoch {epoch} Testing", leave=False)):
                x_local, y_local = batch[0].to(device), batch[1].to(device)
                # Forward Pass
                if prms['model'] in ['SNN', 'ThreeLayerSNN']:
                    layer_recs = model([x_local])
                else:
                    layer_recs = model([0, 0, x_local])
                out = layer_recs[-1]
                m, _ = torch.max(out[1][:, 1:, :], 1)
                _, am = torch.max(m, 1)  # argmax over output units
                acc_val = (y_local == am)  # compare to labels

                # Compute Loss
                if prms['sparse_data_generator'] == "sparse_data_generator_scale":
                    # Save for different timescales
                    timescale_batch = batch[2]
                    for i, ts in enumerate(prms['time_scale']):
                        idx_ts = (timescale_batch == ts)
                        if idx_ts.any():
                            num_data_test_ts[i] += idx_ts.sum()
                            batch_test_loss[i] += loss(m[idx_ts], None, y_local[idx_ts], 1, prms).item()
                            batch_test_acc[i] += acc_val[idx_ts].sum().item()
                else:
                    loss_val = loss(m, layer_recs, y_local, num_test_samples, prms)
                    batch_test_loss += loss_val.item()
                    batch_test_acc += acc_val.sum().item()

                if b == 0 and ((epoch % prms['plot_step']) == 0 or epoch == 1):
                    layer_recs_test_v = [(epoch, layer_recs)]
                    plot_raster(dir_save, dirName, prms, layer_recs_test_v, mode='test', batch=0)

            if prms['sparse_data_generator'] == "sparse_data_generator_scale":
                for i, ts in enumerate(prms['time_scale']):
                    mean_test_loss = batch_test_loss[i] / num_data_test_ts[i]
                    mean_test_acc = batch_test_acc[i] / num_data_test_ts[i]
                    test_loss_v[ts].append(mean_test_loss)
                    test_acc_v[ts].append(mean_test_acc)
            else:
                # mean_test_loss = batch_test_loss / num_test_samples
                mean_test_loss = batch_test_loss
                mean_test_acc = batch_test_acc / num_test_samples
                test_loss_v.append(mean_test_loss)
                test_acc_v.append(mean_test_acc)

        if prms['sparse_data_generator'] == "sparse_data_generator_scale":
            pbar.write("Epoch {:d}".format(epoch))
            for i, ts in enumerate(prms['time_scale']):
                pbar.write("Timescale %g: Loss: train=%.4e, test=%.4e, Acc: train=%.3f, test=%.3f" % (
                ts, train_loss_v[ts][-1], test_loss_v[ts][-1], train_acc_v[ts][-1], test_acc_v[ts][-1]), file=sys.stderr)
        else:
            pbar.write("Epoch %i: Loss: train=%.4e, test=%.4e, Acc: train=%.3f, test=%.3f" % (epoch, train_loss_v[-1], test_loss_v[-1], train_acc_v[-1], test_acc_v[-1]), file=sys.stderr)

        #Save checkpoint
        #default是10，所以10个epoch保存一次
        if epoch % prms['savestep'] == 0 or epoch == nb_epochs:
            save_checkpoint(dir_save, dirName, epoch, model, optimizer, train_loss_v, test_loss_v, train_acc_v, test_acc_v)
            pbar.write("Checkpoint saved")

        scheduler.step()
        pbar.update(1)
    pbar.close()

    if test_net:
        x_batch, y_batch = get_mini_batch(training_data_loader, device)
        if prms['model'] in ['SNN', 'ThreeLayerSNN']:
            layer_recs = model([x_batch])
        else:
            layer_recs = model(0, 0, x_batch)
        plot_input(x_batch, y_batch)
        plot_layers(layer_recs)
        train_acc_v.append(0.)
        test_acc_v.append(0.)

    learn_prms = [(p[0], p[1].detach().cpu().numpy()) for p in model.named_parameters()]

    return learn_prms, train_loss_v, test_loss_v, train_acc_v, test_acc_v


def main():
    test_net = False
    #在 with 代码块里临时把当前目录切到newdir，出来后自动恢复。
    # 之所以没有在代码中看到明显的等式（类似于 prms['dataset'] = "SHD"），
    # 是因为这个值过 Python 的命令行参数解析库 argparse动态生成的__。
    #main函数在这个SuGD_code里面，但是SHD却不在这个文件夹下，如果直接在这个文件夹下面运行这个文件会出现找不到SHD文件夹的状况，所以要在上一级用python ./SuGD_code/main.py
    #但是如果我把这个SHD文件夹建在这个main函数同一个父目录下面就可以了里面就可以了
    with cd(prms['dataset']):
        dir_save = prms['results_path']
        #train_th等这些东西是开关按键，可以决定是否homo和hetero initialization or training
        dirStr = "{}{}th_{}{}{}ab_{}{}rest_{}{}reset".format(prms['train_th'], prms['het_th'],
                                                             prms['train_ab'], prms['het_ab'], prms['train_hom_ab'],
                                                             #rest 是静息电位，不是reset
                                                             prms['train_rest'], prms['het_rest'],
                                                             prms['train_reset'], prms['het_reset'])
        dirName = os.path.join(dirStr, 'seed' + str(prms['seed']))#同一组参数下，不同随机种子的实验结果也能分开存。

        if not os.path.exists(os.path.join(dir_save, dirName)):
            os.makedirs(os.path.join(dir_save, dirName))
            print("Directory", os.path.join(dir_save, dirName), "Created ")
        else:
            print("Directory", os.path.join(dir_save, dirName), "already exists")

        # Run
        run(dir_save, dirName, prms, test_net=test_net)



if __name__ == "__main__":
    main()
    # plt.show()