#!/usr/bin/env python
# -*- coding: utf-8 -*-
import copy
import numpy as np
import torch
import gc
from torch import nn
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F

# ===================== 辅助函数：DP与裁剪（严格对齐FedFCP方案） =====================
def calculate_dp_sigma(epsilon, delta=1e-5, C=1.0, q=0.1, T=30):
    if epsilon <= 0:
        return 0.0
    ln_term = np.log(1.25 / delta)
    # 修复：加入C因子，符合标准DP噪声公式
    sigma = (C * q * np.sqrt(T * ln_term)) / epsilon
    return sigma

def l2_clip_vector(vec, C):
    vec_norm = torch.norm(vec, p=2)
    scale = torch.max(torch.tensor(1.0, device=vec.device), vec_norm / C)
    return vec / scale

# ===================== 新增辅助函数（适配方案核心特性） =====================
def calculate_current_gamma(gamma_base, global_round, total_epochs, min_gamma=15.0):  # 最小Gamma从5→15
    if global_round < 0 or total_epochs <= 0:
        return gamma_base
    current_gamma = gamma_base * (1 - 0.6 * global_round / total_epochs)
    return max(current_gamma, min_gamma)

def sparse_fisher(fisher_dict, top_k_percent=1.0):
    sparse_fisher = {}
    for layer_name, fisher_tensor in fisher_dict.items():
        k = max(1, int(fisher_tensor.numel() * top_k_percent / 100))
        values, indices = torch.topk(fisher_tensor.flatten(), k)
        sparse_fisher[layer_name] = (indices, values)
    return sparse_fisher

def fine_tune_local_head(model, trainloader, device, epochs=3, lr=0.005):  #  epochs从6→3，lr从0.03→0.005
    model.personal_head.train()
    optimizer = torch.optim.AdamW(
        model.personal_head.parameters(),
        lr=lr,  # 极小学习率，灵活适配而非冻结（Gemini核心优化）
        weight_decay=1e-3  # 增强正则化，抑制过拟合
    )
    criterion = nn.CrossEntropyLoss().to(device)
    for _ in range(epochs):
        for batch_idx, (images, labels) in enumerate(trainloader):
            if batch_idx >= 8:  # batch数从10→8，减少过拟合
                break
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.no_grad(): feats = model.backbone(images)
            outputs = model.personal_head(feats)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
    model.personal_head.eval()
    return model

# ===================== 数据集拆分（FedFCP与FedAvg共享） =====================
class DatasetSplit(Dataset):
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = [int(i) for i in idxs]
    def __len__(self):
        return len(self.idxs)
    def __getitem__(self, index):
        image, label = self.dataset[self.idxs[index]]
        return image, label

# ===================== 统一本地更新类（兼容FedAvg与FedFCP，修复本地头保留逻辑） =====================
class LocalUpdate(object):
    def __init__(self, args, dataset, idxs, logger=None):
        self.args = args
        self.idxs = list(idxs)
        self.device = torch.device(f'cuda:{args.gpu}' if args.gpu and args.gpu != 'None' else 'cpu')
        self.trainloader, self.validloader, self.testloader = self.train_val_test(dataset, self.idxs)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        # FedFCP核心参数
        self.lambda_smooth = 1.0
        self.tau = getattr(args, 'tau', 0.008)
        self.delta = getattr(args, 'delta', 1e-5)
        self.lambda_fisher = getattr(args, 'lambda_fisher', 0.01)
        self.C0 = getattr(args, 'C_clip', 5.0)
        self.T_max = getattr(args, 'T_max', 0.5)
        self.r_th = getattr(args, 'r_th', 350)
        self.Q = getattr(args, 'Q', 16)
        self.gamma_base = getattr(args, 'gamma', 40.0)
        self.rho = getattr(args, 'rho', 0.92)
        self.top_k_percent = 1.0
        # FedProx参数
        self.mu = getattr(args, 'mu', 0.01)
        # 学习率调度器开关
        self.lr_scheduler = args.lr_scheduler if hasattr(args, 'lr_scheduler') else True
        if not hasattr(args, 'local_head_params'):
            args.local_head_params = {}
        else:
            args.local_head_params.clear()  # 确保每轮训练前为空，避免污染

    def train_val_test(self, dataset, idxs):
        train_idxs = idxs[:int(0.8 * len(idxs))]
        val_idxs = idxs[int(0.8 * len(idxs)):int(0.9 * len(idxs))]
        test_idxs = idxs[int(0.9 * len(idxs)):]
        base_bs = self.args.local_bs
        if self.args.iid == 0:
            base_bs = min(base_bs, 16)
        local_bs = max(1, min(len(train_idxs), base_bs))
        trainloader = DataLoader(DatasetSplit(dataset, train_idxs), batch_size=local_bs, shuffle=True)
        validloader = DataLoader(DatasetSplit(dataset, val_idxs), batch_size=max(1, len(val_idxs) // 10))
        testloader = DataLoader(DatasetSplit(dataset, test_idxs), batch_size=max(1, len(test_idxs) // 10))
        return trainloader, validloader, testloader

    def estimate_fisher(self, model, dataloader, sample_num=1000):
        model.eval()
        fisher_dict = {}
        for name, param in model.backbone.named_parameters():
            if param.requires_grad:
                fisher_dict[name] = torch.zeros_like(param, device=self.device)
        total_samples = 0
        for batch_idx, (images, labels) in enumerate(dataloader):
            if total_samples >= sample_num:
                break
            images, labels = images.to(self.device), labels.to(self.device)
            model.zero_grad()
            outputs = model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            for name, param in model.backbone.named_parameters():
                if param.grad is not None:
                    fisher_dict[name] += param.grad.detach().pow(2) * len(labels)
            total_samples += len(labels)
        # 层内归一化
        for name in fisher_dict.keys():
            if total_samples > 0:
                fisher_dict[name] /= total_samples
            min_val = fisher_dict[name].min()
            max_val = fisher_dict[name].max()
            if max_val > min_val + 1e-12:
                fisher_dict[name] = (fisher_dict[name] - min_val) / (max_val - min_val + 1e-12)
            else:
                fisher_dict[name] = torch.zeros_like(fisher_dict[name])
        # 跨层归一化
        all_fisher_values = []
        for name in fisher_dict.keys():
            all_fisher_values.extend(fisher_dict[name].cpu().numpy().flatten())
        global_max = torch.tensor(max(all_fisher_values), device=self.device) if all_fisher_values else 1.0
        global_min = torch.tensor(min(all_fisher_values), device=self.device) if all_fisher_values else 0.0
        for name in fisher_dict.keys():
            if global_max > global_min + 1e-12:
                fisher_dict[name] = (fisher_dict[name] - global_min) / (global_max - global_min + 1e-12)
            else:
                fisher_dict[name] = torch.zeros_like(fisher_dict[name])
        model.train()
        return fisher_dict

    def dynamic_calculate_rank(self, layer_shape, S):
        m, n = layer_shape
        R_k = self.args.gt_rates[self.args.user_idx]
        r_delay = int(np.floor((R_k * self.T_max) / (self.Q * (m + n + 1))))
        S_square = S.pow(2)
        total_energy = S_square.sum()
        cumulative_energy = 0.0
        r_ρ = 1
        for i in range(len(S)):
            cumulative_energy += S_square[i]
            if cumulative_energy / total_energy >= self.rho:
                r_ρ = i + 1
                break
        return max(1, min(max(r_delay, r_ρ), self.r_th, min(m, n)))

    def _select_target_compress_layer(self, local_backbone_params):
        target_layer_name = None
        max_params = 0
        for name, param in local_backbone_params.items():
            if 'weight' in name and len(param.shape) == 2 and param.numel() > max_params:
                max_params = param.numel()
                target_layer_name = name
        if not target_layer_name:
            raise ValueError("未找到适合SVD压缩的全连接层，请检查模型结构")
        return target_layer_name

    def update_weights(self, model, global_model, global_round, global_fisher=None, local_head_params_dict=None):
        """
        核心修复：加载全局模型时仅更新骨干层，保留本地个性化头
        local_head_params_dict: 从federated_main传递的所有客户端本地头参数字典
        """
        # 1. 本地模型初始化（复制全局模型骨干层）
        local_model = copy.deepcopy(model)
        local_model.train()
        local_model.to(self.device)

        # ===================== 核心修复：保留本地个性化头 =====================
        if self.args.strategy == 'fedfcp' and local_head_params_dict is not None:
            # 获取当前客户端索引
            client_idx = self.args.user_idx
            # 如果本客户端有历史保存的本地头，替换当前模型的personal_head
            if client_idx in local_head_params_dict:
                local_head_params = local_head_params_dict[client_idx]
                for name, param in local_model.personal_head.named_parameters():
                    if name in local_head_params:
                        param.data.copy_(local_head_params[name].to(self.device))
        # =====================================================================

        # 学习率兜底
        local_lr = self.args.lr if self.args.lr > 0 else 0.012
        # AdamW优化器
        optimizer = torch.optim.AdamW(
            local_model.parameters(),
            lr=local_lr,
            weight_decay=1e-4,
            betas=(0.9, 0.999)
        )
        # 学习率调度器
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.5) if self.lr_scheduler else None
        epoch_loss = []

        # 阶段1：冻结骨干层，训练分类头（首轮不预热）
        if global_round > 0:
            for param in local_model.backbone.parameters():
                param.requires_grad = False
            # 训练分类头：轮次2→6，batch5→10（与federated_main.py预热一致）
            for warmup_ep in range(6):
                for batch_idx, (images, labels) in enumerate(self.trainloader):
                    if batch_idx >= 10:
                        break
                    images, labels = images.to(self.device), labels.to(self.device)
                    optimizer.zero_grad()
                    with torch.no_grad():
                        feats = local_model.backbone(images)
                    outputs = local_model.personal_head(feats)
                    loss = self.criterion(outputs, labels)
                    loss.backward()
                    optimizer.step()
            # 解冻骨干层
            for param in local_model.backbone.parameters():
                param.requires_grad = True

        # 阶段2：联合训练（剩余轮次）
        for ep in range(self.args.local_ep):
            batch_loss = []
            for batch_idx, (images, labels) in enumerate(self.trainloader):
                images, labels = images.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = local_model(images)
                loss = self.criterion(outputs, labels)
                # FedProx正则化
                if self.mu > 0:
                    proximal_term = 0.0
                    for w_local, w_global in zip(local_model.parameters(), global_model.parameters()):
                        proximal_term += torch.norm(w_local - w_global.detach().to(self.device), p=2)
                    loss += (self.mu / 2.0) * proximal_term
                if torch.isnan(loss):
                    print(f"客户端{self.args.user_idx} 第{ep + 1}轮batch{batch_idx} loss为nan，跳过")
                    continue
                loss.backward()
                torch.nn.utils.clip_grad_norm_(local_model.parameters(), max_norm=2.5)
                optimizer.step()
                batch_loss.append(loss.item())
            if scheduler is not None:
                scheduler.step()
            epoch_loss.append(np.mean(batch_loss) if batch_loss else 0.0)

        # 强化本地头适配（使用修改后的fine_tune_local_head参数）
        local_model = fine_tune_local_head(local_model, self.trainloader, self.device)

        # 本地测试准确率
        local_test_acc, _ = test_inference(self.args, local_model, self.testloader.dataset)
        print(f"客户端{self.args.user_idx} 本地训练后准确率：{local_test_acc:.2%}")

        # 计算骨干层权重增量ΔW
        global_backbone_params = {k: v.detach().to(self.device) for k, v in model.backbone.named_parameters()}
        local_backbone_params = {k: v.detach() for k, v in local_model.backbone.named_parameters()}
        delta_W_dict = {}
        for k in global_backbone_params.keys():
            delta_W_dict[k] = local_backbone_params[k] - global_backbone_params[k]

        # ΔW均值统计
        delta_vals = [v for v in delta_W_dict.values() if v.numel() > 0]
        delta_W_mean = torch.mean(torch.stack([v.mean() for v in delta_vals])).item() if delta_vals else 0.0
        print(f"客户端{self.args.user_idx} 本地训练后ΔW均值：{delta_W_mean:.6f}")

        # 策略分支：FedAvg
        if self.args.strategy == 'fedavg':
            full_delta_W_dict = {}
            for name, param in local_model.named_parameters():
                global_param = global_model.state_dict()[name].detach().to(self.device)
                full_delta_W_dict[name] = param.detach() - global_param
            upload_payload = {
                'state': {'delta_W': full_delta_W_dict},
                'n_samples': len(self.idxs),
                'local_fisher': None,
                'local_acc': local_test_acc
            }
            total_params = sum(p.numel() for p in model.parameters())
            actual_bits = total_params * 32
            return upload_payload, np.mean(epoch_loss) if epoch_loss else 0.0, actual_bits

        # 策略分支：FedFCP
        else:
            # Fisher信息估计
            fisher_dict = self.estimate_fisher(local_model, self.trainloader)
            # 选择目标压缩层
            target_layer_name = self._select_target_compress_layer(local_backbone_params)
            target_layer_shape = local_backbone_params[target_layer_name].shape
            # Fisher软加权
            delta_W_target = delta_W_dict[target_layer_name]
            fisher_target = fisher_dict[target_layer_name]
            current_gamma = calculate_current_gamma(self.gamma_base, global_round, self.args.epochs)
            weight_factor = self.lambda_smooth * torch.ones_like(delta_W_target) + current_gamma * fisher_target
            delta_W_reshaped = delta_W_target * weight_factor
            # SVD低秩压缩
            U, S, Vh = torch.linalg.svd(delta_W_reshaped, full_matrices=False)
            r = self.dynamic_calculate_rank(target_layer_shape, S)
            U_r = U[:, :r].detach().cpu()
            S_r = S[:r].detach().cpu()
            Vh_r = Vh[:r, :].detach().cpu()
            # 自适应DP裁剪
            q = len(self.args.selected_users) / self.args.num_users
            sigma = calculate_dp_sigma(self.args.epsilon, self.args.delta, self.C0, q, self.args.epochs)
            # 新修改：让C随ε自适应（ε越大，C越大，且不低于默认值5）
            epsilon_scale = self.args.epsilon / 10  # 以ε=10为基准缩放
            current_C = max(self.C0, self.C0 * epsilon_scale)  # 最低保持C=5，ε=1000时C=5*100=500（足够覆盖有效梯度）
            S_r_clipped = l2_clip_vector(S_r, current_C)
            # S_r_noisy = S_r_clipped + torch.randn_like(S_r_clipped) * (sigma * current_C)
            S_r_noisy = S_r_clipped + torch.randn_like(S_r_clipped) * sigma
            # 稀疏上传Fisher
            sparse_fisher_dict = sparse_fisher(fisher_dict, self.top_k_percent)
            # 封装Payload
            upload_payload = {
                'state': {
                    'U_r': U_r, 'S_r_noisy': S_r_noisy, 'Vh_r': Vh_r,
                    'target_layer_name': target_layer_name, 'layer_shape': target_layer_shape
                },
                'n_samples': len(self.idxs),
                'local_fisher': sparse_fisher_dict,
                'local_acc': local_test_acc,
                'current_gamma': current_gamma
            }
            # 通信量统计
            delta_bits = (target_layer_shape[0] * r + r + target_layer_shape[1] * r) * self.Q
            fisher_bits = sum(v[1].numel() * 32 for v in sparse_fisher_dict.values())
            actual_bits = delta_bits + fisher_bits
            # 保存更新后的本地头参数（覆盖历史参数）
            if hasattr(self.args, 'local_head_params'):
                self.args.local_head_params.update({k: v.detach().cpu() for k, v in local_model.personal_head.named_parameters()})
            else:
                self.args.local_head_params = {k: v.detach().cpu() for k, v in local_model.personal_head.named_parameters()}
            # 显存清理
            del local_model, delta_W_dict, U, S, Vh
            gc.collect()
            torch.cuda.empty_cache()
            return upload_payload, np.mean(epoch_loss) if epoch_loss else 0.0, actual_bits

# ===================== 模型验证/推理函数（适配双策略） =====================
def test_inference(args, model, test_dataset, local_head_params=None):
    model.eval()
    device = torch.device(f'cuda:{args.gpu}' if args.gpu and args.gpu != 'None' else 'cpu')
    testloader = DataLoader(test_dataset, batch_size=128, shuffle=False)
    criterion = nn.CrossEntropyLoss().to(device)
    correct, total, total_loss = 0, 0, 0.0
    # 加载本地个性化头
    if args.strategy == 'fedfcp' and local_head_params is not None:
        for name, param in model.personal_head.named_parameters():
            if name in local_head_params:
                param.data.copy_(local_head_params[name].to(device))
    # 验证预测值
    debug_preds = []
    debug_targets = []
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            # 收集前10个预测值和标签
            if len(debug_preds) < 10:
                debug_preds.extend(outputs.max(1)[1].cpu().numpy()[:10 - len(debug_preds)])
                debug_targets.extend(labels.cpu().numpy()[:10 - len(debug_targets)])
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            _, pred = torch.max(outputs, 1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
    # 打印Debug信息
    print(f"DEBUG - 策略{args.strategy}：前10个预测值={debug_preds[:10]}, 前10个标签={debug_targets[:10]}")
    accuracy = correct / total if total > 0 else 0
    avg_loss = total_loss / len(testloader) if len(testloader) > 0 else 0
    model.train()
    return accuracy, avg_loss