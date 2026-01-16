import copy
import torch
import numpy as np
from torch import nn
from torchvision import datasets, transforms
from sampling import mnist_iid, mnist_noniid, mnist_noniid_unequal, cifar_iid, cifar_noniid
from models import (get_fc_rank, get_fc_layer,
                    CNNCifar, CNNMnist, CNNFashion_Mnist, MLP, LeNet5, AlexNet)
from uav_utils import init_gt_coords, pso_uav_optimize


def get_dataset(args):
    """保留原有数据加载逻辑，适配 IID/Non-IID 分布"""
    if args.dataset == 'cifar':
        data_dir = '../data/cifar/'
        apply_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])
        train_dataset = datasets.CIFAR10(data_dir, train=True, download=True, transform=apply_transform)
        test_dataset = datasets.CIFAR10(data_dir, train=False, download=True, transform=apply_transform)
        args.num_channels = 3
        if args.iid:
            raw_groups = cifar_iid(train_dataset, args.num_users)
        else:
            raw_groups = cifar_noniid(train_dataset, args.num_users, classes_per_user=args.classes_per_user)
    else:
        data_dir = f'../data/{args.dataset}/'
        dataset_cls = datasets.MNIST if args.dataset == 'mnist' else datasets.FashionMNIST
        apply_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        train_dataset = dataset_cls(data_dir, train=True, download=True, transform=apply_transform)
        test_dataset = dataset_cls(data_dir, train=False, download=True, transform=apply_transform)
        args.num_channels = 1
        if args.iid:
            raw_groups = mnist_iid(train_dataset, args.num_users)
        else:
            raw_groups = mnist_noniid(train_dataset, args.num_users, classes_per_user=args.classes_per_user)
    user_groups = {int(k): list(v) for k, v in raw_groups.items()}
    return train_dataset, test_dataset, user_groups


def init_uav_and_gt(args):
    """保留无人机部署与信道速率计算逻辑"""
    gt_coords, gt_powers = init_gt_coords(args)
    uav_coord, gt_rates = pso_uav_optimize(args, gt_coords, gt_powers)
    gt_rates = np.maximum(gt_rates, 1.0)  # 避免速率为0导致计算错误
    return uav_coord, gt_coords, gt_rates


def init_global_fisher(model):
    """FedFCP专属：初始化全局Fisher信息矩阵（解决冷启动问题）"""
    global_fisher = {}
    for name, param in model.backbone.named_parameters():
        # 初始化为1e-4（而非全0），避免第0轮Fisher项失效
        global_fisher[name] = torch.ones_like(param, device=param.device) * 1e-4
    return global_fisher


# ===================== FedFCP 核心函数（严格对齐方案） =====================
def inverse_fisher_reshaping(w_rec, global_fisher_layer, lambda_smooth, gamma_current):
    """
    权重逆映射（严格对齐方案还原公式）
    公式：ΔW_rec = (U_r·diag(S_r)·V_r⊤) ⊘ (λ1 + γ_current·F_global)
    逐元素除法，确保与加权公式逆运算
    """
    denominator = lambda_smooth * torch.ones_like(w_rec) + gamma_current * global_fisher_layer
    return w_rec / (denominator + 1e-8)  # 加1e-8避免除零


def update_global_fisher(global_fisher, local_fishers, beta_ema=0.9):
    """
    全局Fisher演进（处理稀疏上传的Fisher）
    公式：F_global = (1-β)F_global + β·(1/|K_sel|)ΣF_k
    """
    if not local_fishers or not global_fisher:
        return global_fisher
    updated_global_fisher = copy.deepcopy(global_fisher)
    # 遍历每个客户端的稀疏Fisher
    for local_fisher in local_fishers:
        if local_fisher is None:
            continue
        # 遍历每个层的稀疏Fisher（indices, values）
        for layer_name, (indices, values) in local_fisher.items():
            if layer_name not in updated_global_fisher:
                continue
            # 还原稀疏Fisher到完整矩阵
            layer_shape = updated_global_fisher[layer_name].shape
            local_fisher_full = torch.zeros_like(updated_global_fisher[layer_name])
            local_fisher_full = local_fisher_full.flatten()
            indices = indices.to(local_fisher_full.device)
            values = values.to(local_fisher_full.device)
            local_fisher_full[indices] = values
            local_fisher_full = local_fisher_full.reshape(layer_shape)
            # EMA更新
            updated_global_fisher[layer_name] = (1 - beta_ema) * updated_global_fisher[
                layer_name] + beta_ema * local_fisher_full
    return updated_global_fisher


def momentum_smoothing(prev_momentum, current_delta, beta_momentum):
    """
    服务器动量平滑（严格对齐方案公式）
    公式：V_t = β·V_{t-1} + (1-β)·ΔW_t
    """
    if prev_momentum is None:
        prev_momentum = {k: torch.zeros_like(v) for k, v in current_delta.items()}
    updated_momentum = {}
    for k in current_delta.keys():
        updated_momentum[k] = beta_momentum * prev_momentum[k] + (1 - beta_momentum) * current_delta[k]
    return updated_momentum


def fedfcp_aggregate_payloads(local_payloads, global_fisher, device):
    """
    FedFCP 专属聚合函数（严格对齐方案算法2）
    流程：子空间恢复 → Fisher逆映射 → 加权聚合
    """
    if not local_payloads:
        return {}
    total_samples = sum(p['n_samples'] for p in local_payloads)
    agg_params = {k: torch.zeros_like(v, device=device) for k, v in global_fisher.items()}
    lambda_smooth = 1.0  # 与客户端保持一致

    for payload in local_payloads:
        state = payload['state']
        n_samples = payload['n_samples']
        weight = n_samples / total_samples
        current_gamma = payload['current_gamma']  # 接收客户端的动态Gamma

        # 1. 子空间恢复
        U_r = state['U_r'].to(device)
        S_r_noisy = state['S_r_noisy'].to(device)
        Vh_r = state['Vh_r'].to(device)
        target_layer_name = state['target_layer_name']
        w_rec = U_r @ torch.diag(S_r_noisy) @ Vh_r

        # 2. 逆Fisher重塑（严格对齐方案公式）
        global_fisher_layer = global_fisher[target_layer_name]
        delta_W = inverse_fisher_reshaping(w_rec, global_fisher_layer, lambda_smooth, current_gamma)

        # 3. 加权累加
        agg_params[target_layer_name] += delta_W * weight

    return agg_params


# ===================== 基础FedAvg聚合函数（独立定义） =====================
def fedavg_aggregate_payloads(payloads):
    """基础FedAvg专属聚合函数：适配delta_W dict结构，按层加权聚合"""
    if not payloads:
        return {}
    total_samples = sum(int(p.get('n_samples', 1)) for p in payloads)
    agg_state = {}
    # 从第一个payload获取所有层名称，初始化聚合参数
    first_payload = payloads[0]
    delta_W_dict = first_payload['state']['delta_W']
    for layer_name, layer_tensor in delta_W_dict.items():
        agg_state[layer_name] = torch.zeros_like(layer_tensor)
    # 遍历每个客户端的payload，按层加权聚合
    for p in payloads:
        state = p['state']
        weight = float(p.get('n_samples', 1)) / float(total_samples)
        delta_W_dict = state['delta_W']
        for layer_name, layer_tensor in delta_W_dict.items():
            if layer_name in agg_state:
                agg_state[layer_name] += layer_tensor.float() * weight
    return agg_state


# ===================== 原有函数修改 =====================
def build_global_model(args):
    """仅返回包含共享骨干层的全局模型（适配拆分结构）"""
    if args.model == 'cnn':
        if args.dataset == 'cifar':
            model = AlexNet(args)
        elif args.dataset in ['mnist', 'fmnist']:
            model = LeNet5(args)
        else:
            model = CNNCifar(args)
    elif args.model == 'lenet':
        model = LeNet5(args)
    elif args.model == 'alexnet':
        model = AlexNet(args)
    elif args.model == 'mlp':
        dim_in = 3072 if args.dataset == 'cifar' else 784
        model = MLP(dim_in=dim_in, dim_hidden=64, dim_out=args.num_classes)
    else:
        raise ValueError(f"Unknown model: {args.model}")
    # 校验模型是否包含共享骨干层（FedFCP核心要求）
    if not hasattr(model, 'backbone'):
        raise AttributeError(f"Model {args.model} must have 'backbone' attribute (split backbone + personal_head)")
    return model.to(torch.device('cuda' if args.gpu and args.gpu != 'None' else 'cpu'))


# ===================== 兼容保留函数（非FedFCP策略用） =====================
def aggregate_payloads(payloads):
    """保留原有聚合逻辑（适配旧策略，FedFCP/基础FedAvg均不使用）"""
    if not payloads:
        return {}
    total_samples = sum(int(p.get('n_samples', 1)) for p in payloads)
    agg_state = {}
    for p in payloads:
        state = p['state']
        weight = float(p.get('n_samples', 1)) / float(total_samples)
        user_restored_state = {}
        compressed_keys = set()
        # 解压：处理 .W1/.W2 格式的SVD压缩
        for k in state.keys():
            if '.W1' in k:
                base_name = k.replace('.W1', '')
                if base_name + '.W2' in state:
                    w1 = state[base_name + '.W1']
                    w2 = state[base_name + '.W2']
                    user_restored_state[base_name + '.weight'] = torch.matmul(w1, w2)
                    compressed_keys.add(base_name + '.W1')
                    compressed_keys.add(base_name + '.W2')
        # 合并未压缩参数
        for k, v in state.items():
            if k not in compressed_keys:
                user_restored_state[k] = v
        # 加权聚合
        for k, v in user_restored_state.items():
            if k not in agg_state:
                agg_state[k] = v.float() * weight
            else:
                agg_state[k] += v.float() * weight
    return agg_state


def choose_optimal_ro(args, gt_rates, model_size_bits):
    """保留原有客户端选择阈值计算（非FedFCP策略用）"""
    candidate_ro = np.unique(gt_rates[gt_rates > 0])
    if candidate_ro.size == 0:
        return np.mean(gt_rates), np.ones(args.num_users), 0
    min_time, optimal_ro, optimal_X = float('inf'), float(np.mean(gt_rates)), np.ones(args.num_users)
    for ro in candidate_ro:
        X = (gt_rates >= ro).astype(int)
        if X.sum() == 0:
            continue
        T = calculate_fl_time(args, X, gt_rates, model_size_bits)
        if T < min_time:
            min_time, optimal_ro, optimal_X = T, float(ro), X.copy()
    return optimal_ro, optimal_X, min_time


def calculate_fl_time(args, X, gt_rates, model_size_bits):
    """保留原有FL时间计算（非FedFCP策略用）"""
    model = build_global_model(args)
    first_layer = args.compress_layers.split(',')[0].strip() if args.compress_layers else ''
    fc_layer = get_fc_layer(model, first_layer) if first_layer else None
    lambda_total = max(1, get_fc_rank(fc_layer)) if fc_layer else 1
    eta = float(args.compress_rank) / lambda_total
    T_list = []
    for m in range(args.num_users):
        rate_m = max(float(gt_rates[m]), 1.0)
        upload_size = model_size_bits * X[m] + (model_size_bits * eta) * (1 - X[m])
        T_list.append(6.0 + upload_size / rate_m)
    return float(np.mean(T_list))


def exp_details(args):
    """适配 FedFCP 策略的实验信息打印"""
    print(f"\n策略: {args.strategy} | 模型: {args.model} | 数据集: {args.dataset}")
    print(f"IID: {'是' if args.iid else '否'} | 每个用户类别数: {args.classes_per_user if not args.iid else 'N/A'}")
    if args.strategy == 'fedfcp':
        print(
            f"FedFCP参数：τ={args.tau} | λ={args.lambda_fisher} | γ_base={args.gamma} | ρ={args.rho} | β_ema={args.beta_ema} | β_momentum={args.beta_momentum}")
        print(f"隐私预算 ε={args.epsilon} | δ={args.delta} | C0={args.C_clip}")
        print(f"动态秩参数：r_th={args.r_th} | T_max={args.T_max}s | Q={args.Q}-bit")
    elif args.strategy == 'fedavg':
        print(
            f"基础FedAvg参数：学习率={args.lr} | 动量={args.momentum} | 本地轮次={args.local_ep} | 本地批大小={args.local_bs}")
    else:
        print(f"压缩层: {args.compress_layers} | 目标秩: {args.compress_rank}")
        print(f"隐私预算 ε: {args.epsilon} | 噪声类型: {args.dp_type}")
    print()