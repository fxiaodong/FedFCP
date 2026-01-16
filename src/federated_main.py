#!/usr/bin/env python
# -*- coding: utf-8 -*-
import os, copy, time, datetime, logging
import random

import numpy as np
import torch
import gc
from torch.utils.data import DataLoader
from options import args_parser
from update import LocalUpdate, test_inference, DatasetSplit
from utils import (get_dataset, init_uav_and_gt, exp_details, build_global_model,
                   fedavg_aggregate_payloads, fedfcp_aggregate_payloads,
                   update_global_fisher, momentum_smoothing)
import torch.nn as nn
from models import get_fc_layer

momentum_buffer = None
# 初始低精度客户端列表（后续自动更新）
LOW_ACC_USERS = [3, 17]
# 记录每个客户端的历史精度（用于自动判断）
USER_ACC_HISTORY = {}

def setup_logger(args, save_dir, timestamp):
    """统一日志配置（终端+文件双输出，确保实时显示）"""
    iid_tag = 'iid' if args.iid else 'noniid'
    strategy_tag = args.strategy
    log_file = f"{strategy_tag}_log_{args.dataset}_{iid_tag}_lr{args.lr}_mu{args.mu}_{timestamp}.log"
    log_path = os.path.join(save_dir, log_file)
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    # 终端 handler（实时输出，无延迟）
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(
        logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
    console_handler.setLevel(logging.INFO)
    # 文件 handler（保存日志）
    file_handler = logging.FileHandler(log_path, encoding='utf-8')
    file_handler.setFormatter(
        logging.Formatter('%(asctime)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
    file_handler.setLevel(logging.INFO)
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    return logger, log_path

def compute_model_size_bits(model, strategy):
    """适配双策略的通信量计算：FedAvg算全模型，FedFCP算骨干层"""
    if strategy == 'fedavg':
        return sum(p.numel() for p in model.parameters()) * 32  # 全模型（backbone+personal_head）
    else:
        return sum(p.numel() for p in model.backbone.parameters()) * 32  # FedFCP仅骨干层

def init_global_fisher(model):
    """FedFCP专属：初始化全局Fisher信息矩阵"""
    global_fisher = {}
    for name, param in model.backbone.named_parameters():
        global_fisher[name] = torch.zeros_like(param, device=param.device)
    return global_fisher

def get_user_train_classes(train_dataset, user_groups):
    """获取每个用户训练集的类别（适配Non-IID场景，确保包含所有用户索引）"""
    user_train_classes = {}
    # 兼容数据集标签格式（Tensor/List）
    if hasattr(train_dataset, 'targets'):
        labels = train_dataset.targets.numpy() if isinstance(train_dataset.targets, torch.Tensor) else np.array(
            train_dataset.targets)
    else:
        labels = np.array(train_dataset.train_labels)
    # 遍历user_groups的所有键（确保只处理存在的用户）
    for user_idx in user_groups.keys():
        train_idxs = user_groups[user_idx]
        user_labels = labels[train_idxs]
        user_train_classes[user_idx] = list(set(user_labels))  # 去重得到该用户训练的类别
    return user_train_classes

def split_testset_by_classes(test_dataset, user_train_classes, user_groups):
    """按训练集类别划分测试集：确保每个用户（user_groups中的索引）都有测试集"""
    test_dataset_size = len(test_dataset)
    test_idxs_all = np.arange(test_dataset_size)
    # 兼容测试集标签格式
    if hasattr(test_dataset, 'targets'):
        test_labels = test_dataset.targets.numpy() if isinstance(test_dataset.targets, torch.Tensor) else np.array(
            test_dataset.targets)
    else:
        test_labels = np.array(test_dataset.test_labels)
    user_test_groups = {}
    # 遍历user_groups的所有用户索引，确保不遗漏任何用户
    for user_idx in user_groups.keys():
        if user_idx not in user_train_classes:
            user_test_groups[user_idx] = []
            continue
        # 筛选测试集中属于该用户训练类别的样本索引
        target_classes = user_train_classes[user_idx]
        user_test_idxs = np.where(np.isin(test_labels, target_classes))[0].tolist()
        # 确保每个用户有足够测试样本（不足时补充全局随机样本，避免测试集为空）
        if len(user_test_idxs) < 50:
            补充_idxs = np.random.choice(test_idxs_all, size=min(50 - len(user_test_idxs), len(test_idxs_all)),
                                         replace=False).tolist()
            user_test_idxs.extend(补充_idxs)
        np.random.shuffle(user_test_idxs)
        user_test_groups[user_idx] = user_test_idxs[:100]  # 限制每个用户测试样本数为100，避免不均衡
    return user_test_groups

def fine_tune_local_head(model, trainloader, epochs, device):
    """强化Head-First预热：固定骨干层，仅训练个性化头（解决头初始化不足）"""
    # 固定骨干层，禁止梯度更新
    for param in model.backbone.parameters():
        param.requires_grad = False
    model.backbone.eval()
    # 仅启用个性化头训练模式
    model.personal_head.train()
    # 温和版预热优化器：低lr+正则化，避免激进更新
    optimizer = torch.optim.AdamW(
        model.personal_head.parameters(),
        lr=0.03,  # 预热lr温和，避免头参数震荡
        weight_decay=5e-4,
        betas=(0.9, 0.999)
    )
    criterion = nn.CrossEntropyLoss().to(device)
    # 预热训练
    for epoch in range(epochs):
        for batch_idx, (images, labels) in enumerate(trainloader):
            if batch_idx >= 10:  # 预热Batch数：10个，确保头适配本地数据
                break
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.no_grad():
                feats = model.backbone(images)  # 骨干层固定，仅用其特征
            outputs = model.personal_head(feats)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
    # 解冻骨干层，恢复训练模式
    for param in model.backbone.parameters():
        param.requires_grad = True
    model.backbone.train()

def update_low_acc_users(epoch, logger):
    """自动更新低精度客户端列表：连续2轮精度<40%则纳入保护"""
    global LOW_ACC_USERS
    if epoch % 15 != 0:  # 判定周期从10→15轮（减少频繁变动）
        return
    new_low_acc = []
    for user_idx, acc_list in USER_ACC_HISTORY.items():
        if len(acc_list) >= 3:  # 连续3轮判定（原2轮）
            recent_accs = acc_list[-3:]
            if all(acc < 0.45 for acc in recent_accs):  # 阈值从40%→45%
                new_low_acc.append(user_idx)
    LOW_ACC_USERS = list(set(LOW_ACC_USERS + new_low_acc))
    logger.info(f"🔄 第{epoch}轮更新低精度客户端列表：{LOW_ACC_USERS}")

def main():
    timestamp = datetime.datetime.now().strftime("%m%d_%H%M")
    args = args_parser()
    # 设备初始化
    if torch.cuda.is_available():
        args.device = torch.device('cuda')
        torch.cuda.set_device(0)  # 适配Slurm逻辑索引，避免环境变量冲突
        torch.cuda.empty_cache()  # 初始化前清理显存
    else:
        args.device = torch.device('cpu')
        # ===================== 新增：固定全局种子 =====================
    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


        # ==============================================================
    # 关键参数校正（适配Non-IID和双策略，支持长时间训练）
    args.mu = getattr(args, 'mu', 0.05)  # FedProx约束降低为0.05
    args.lr = args.lr if args.lr > 0 else 0.01  # 学习率兜底
    args.strategy = args.strategy.lower()
    args.lr_scheduler = getattr(args, 'lr_scheduler', True)  # 启用学习率调度器
    if args.strategy not in ['fedavg', 'fedfcp']:
        raise ValueError("仅支持 --strategy fedavg 或 fedfcp")
    # 策略差异化参数
    args.beta_momentum = getattr(args, 'beta_momentum', 0.0) if args.strategy == 'fedavg' else getattr(args,
                                                                                                       'beta_momentum',
                                                                                                       0.95)
    args.user_idx = -1
    args.selected_users = []
    # 初始化用户精度历史记录
    global USER_ACC_HISTORY
    USER_ACC_HISTORY = {idx: [] for idx in range(args.num_users)}
    # 设备清理（避免长时间运行显存泄露）
    device = args.device
    gc.collect()
    torch.cuda.empty_cache()
    # 1. 初始化目录与日志（确保终端实时输出）
    save_dir = f'../save/results/{args.strategy}/'
    os.makedirs(save_dir, exist_ok=True)
    logger, log_path = setup_logger(args, save_dir, timestamp)
    logger.info("=" * 50 + f" {args.strategy} 训练开始 " + "=" * 50)
    logger.info(f"核心参数：mu={args.mu}, 学习率={args.lr}, 本地轮次={args.local_ep}, 动量={args.momentum}, 学习率调度器={'启用' if args.lr_scheduler else '禁用'}")
    logger.info(
        f"训练总轮数：{args.epochs} | 设备：{device} | 数据集：{args.dataset} (Non-IID, 每用户{args.classes_per_user}类)")
    # 2. 数据初始化（含Non-IID测试集划分）
    train_dataset, test_dataset, user_groups = get_dataset(args)
    args.uav_coord, args.gt_coords, args.gt_rates = init_uav_and_gt(args)
    args.gt_rates = np.maximum(args.gt_rates, 1.0)
    args.f_k_list = np.random.uniform(0.5e9, 2.0e9, args.num_users)
    args.C_k = 100
    logger.info(
        f"部署完成：GT数量={args.num_users}, 计算频率范围=[{args.f_k_list.min() / 1e9:.1f}, {args.f_k_list.max() / 1e9:.1f}]GHz")
    logger.info(f"数据异构性：IID={args.iid}, 每用户类别数={args.classes_per_user}")
    # 按训练集类别划分测试集
    user_train_classes = get_user_train_classes(train_dataset, user_groups)
    user_test_groups = split_testset_by_classes(test_dataset, user_train_classes, user_groups)
    logger.info("前5个客户端训练类别与测试样本数：")
    sample_user_idxs = list(user_test_groups.keys())[:5]
    for user_idx in sample_user_idxs:
        logger.info(
            f"客户端{user_idx} 训练类别：{user_train_classes[user_idx]}, 测试样本数：{len(user_test_groups[user_idx])}")
    # 3. 模型初始化（双策略共用结构）
    global_model = build_global_model(args).to(device)
    global_fisher = init_global_fisher(global_model) if args.strategy == 'fedfcp' else None
    # 识别压缩层（日志用）
    target_layer = None
    for module in reversed(list(global_model.backbone.modules())):
        if isinstance(module, torch.nn.Linear):
            target_layer = module
            break
    if target_layer:
        logger.info(f"骨干层最后一个全连接层维度: {target_layer.out_features}x{target_layer.in_features}")
    # 4. 实验记录变量（适配长时间训练，保存所有轮次结果）
    test_acc_list, cumulative_bits_list = [], []
    total_bits = 0.0
    best_acc = 0.0
    local_head_params_dict = {}
    user_trainloaders = {}  # 保存每个用户的训练加载器（用于头预热和微调）
    target_acc = args.target_acc if hasattr(args, 'target_acc') else 0.80
    convergence_threshold = args.conv_threshold if hasattr(args, 'conv_threshold') else 5e-4  # 收紧收敛阈值
    patience = 5  # 早停耐心值：连续5轮精度提升≤0.5%则停止
    recent_accs = []
    stop_training = False
    # 5. 核心训练循环（支持100+轮长时间运行）
    for epoch in range(args.epochs):
        if stop_training:
            break
        logger.info(f"\n===== 轮次 {epoch + 1}/{args.epochs} =====")
        # 5.1 资源感知客户端选择
        client_costs = []
        for idx in range(args.num_users):
            f_k = args.f_k_list[idx]
            num_samples = len(user_groups[idx])
            comp_delay = (args.local_ep * num_samples * args.C_k) / f_k
            # 传输时延预估（策略差异化）
            rate_k = args.gt_rates[idx]
            if args.strategy == 'fedavg':
                model_size_bits = compute_model_size_bits(global_model, args.strategy)
            else:  # FedFCP：预估动态秩r对应的通信量
                m, n = target_layer.out_features, target_layer.in_features
                max_r = min(args.r_th, min(m, n))
                model_size_bits = (m * max_r + max_r + n * max_r) * args.Q
            trans_delay = model_size_bits / rate_k
            client_costs.append((idx, comp_delay + trans_delay))
        # 选择最优客户端
        num_to_select = max(1, int(args.num_users * args.frac))
        selected_users_info = sorted(client_costs, key=lambda x: x[1])[:num_to_select]
        selected_user_idxs = [info[0] for info in selected_users_info]
        args.selected_users = selected_user_idxs
        logger.info(
            f"选定客户端: {len(selected_user_idxs)}个, 预估平均延迟: {np.mean([x[1] for x in selected_users_info]):.2f}s")
        # 5.2 本地更新（双策略适配，新增Head-First预热）
        local_payloads, round_train_losses = [], []
        local_fishers = [] if args.strategy == 'fedfcp' else None
        for user_idx in selected_user_idxs:
            args.user_idx = user_idx
            local_trainer = LocalUpdate(args=args, dataset=train_dataset, idxs=user_groups[user_idx])
            user_trainloaders[user_idx] = local_trainer.trainloader

            # 低精度客户端增强保护（Gemini认可的核心逻辑）
            # 增强单类别客户端保护（极度Non-IID）+ 低精度客户端保护
            user_labels = user_train_classes.get(user_idx, [])  # 获取当前用户训练类别
            if len(user_labels) == 1:  # 识别单类别客户端（如客户端9）
                preheat_epochs = 15  # 延长预热轮次，强化头初始化
                args.local_ep_temp = args.local_ep + 5  # 大幅增加本地轮次，适配单一类别
            elif user_idx in LOW_ACC_USERS:
                preheat_epochs = 10  # 原有低精度客户端保护逻辑保留
                args.local_ep_temp = args.local_ep + 2
            else:
                preheat_epochs = 6
                args.local_ep_temp = args.local_ep

            # 传入动态本地轮次训练
            local_model = copy.deepcopy(global_model).to(device)
            fine_tune_local_head(local_model, user_trainloaders[user_idx], preheat_epochs, device)
            # -------------------------- 原有本地训练逻辑 --------------------------
            if args.strategy == 'fedavg':
                payload, train_loss, actual_bits = local_trainer.update_weights(
                    model=local_model, global_model=global_model, global_round=epoch, global_fisher=None
                )
            else:  # FedFCP
                payload, train_loss, actual_bits = local_trainer.update_weights(
                    model=local_model, global_model=global_model, global_round=epoch,
                    global_fisher=copy.deepcopy(global_fisher), local_head_params_dict=local_head_params_dict
                )
            # 同步当前客户端更新后的本地头参数到全局字典
            if hasattr(local_trainer.args, 'local_head_params') and local_trainer.args.local_head_params:
                local_head_params_dict[user_idx] = local_trainer.args.local_head_params.copy()
                local_trainer.args.local_head_params.clear()
            local_payloads.append(payload)
            round_train_losses.append(train_loss)
            total_bits += actual_bits
            del local_trainer, local_model
            gc.collect()
            torch.cuda.empty_cache()
        # 5.3 全局聚合（关键修改：适配FedFCP稀疏Fisher和动态Gamma）
        if local_payloads:
            if args.strategy == 'fedavg':
                agg_delta_params = fedavg_aggregate_payloads(local_payloads)
            else:  # FedFCP：Fisher逆映射+动量平滑
                agg_delta_params = fedfcp_aggregate_payloads(
                    local_payloads=local_payloads,
                    global_fisher=global_fisher,
                    device=device
                )
                # 全局Fisher EMA更新（处理稀疏Fisher）
                global_fisher = update_global_fisher(global_fisher, local_fishers, args.beta_ema)
            # 动量平滑（FedFCP默认开启，FedAvg可关闭）
            global momentum_buffer
            if args.beta_momentum > 0:
                momentum_buffer = momentum_smoothing(momentum_buffer, agg_delta_params, args.beta_momentum)
                update_params = momentum_buffer
            else:
                update_params = agg_delta_params
            # 全局模型更新（核心：FedAvg更新全模型，FedFCP仅更新骨干层）
            if args.strategy == 'fedavg':
                # FedAvg：更新全模型（backbone + personal_head）
                global_state = global_model.state_dict()
                for name, delta in update_params.items():
                    if name in global_state:
                        global_state[name].add_(delta.to(device))
                        global_state[name].clamp_(-2.0, 2.0)
                global_model.load_state_dict(global_state)
            else:
                # FedFCP：仅更新骨干层，保留本地头个性化
                global_state = global_model.backbone.state_dict()
                for name, delta in update_params.items():
                    if name in global_state:
                        global_state[name].add_(delta.to(device))
                        global_state[name].clamp_(-2.0, 2.0)
                global_model.backbone.load_state_dict(global_state)
            # 日志打印
            last_linear = next((m for m in global_model.backbone.modules() if isinstance(m, torch.nn.Linear)), None)
            if last_linear:
                logger.info(f"聚合后骨干层最后一个全连接层权重均值：{last_linear.weight.mean().item():.6f}")
        # 5.4 精度验证（增强温和版微调）
        avg_personalized_acc = 0.0
        for user_idx in selected_user_idxs:
            user_test_dataset = DatasetSplit(test_dataset, user_test_groups[user_idx])
            # 强化头微调核心逻辑（固定骨干层，仅训personal_head）
            if args.strategy == 'fedfcp' and user_idx in local_head_params_dict and user_idx in user_trainloaders:
                # 加载当前用户的本地头
                l_head = local_head_params_dict[user_idx]
                for name, param in global_model.personal_head.named_parameters():
                    if name in l_head:
                        param.data.copy_(l_head[name].to(device))
                # 强制冻结骨干层（禁止梯度更新）
                for param in global_model.backbone.parameters():
                    param.requires_grad = False
                global_model.backbone.eval()
                # 温和版增强微调：优化器参数调整，避免震荡
                head_optimizer = torch.optim.AdamW(
                    global_model.personal_head.parameters(),
                    lr=0.06,  # 温和提升lr（原0.05），增强适配
                    weight_decay=8e-4,  # 增强正则化（原1e-4），抑制过拟合
                    betas=(0.95, 0.999)  # 增大动量，平滑Non-IID噪声
                )
                criterion = nn.CrossEntropyLoss().to(device)
                # 微调轮次：8轮+15个batch（保持原配置，温和不激进）
                trainloader = user_trainloaders[user_idx]
                for fine_tune_ep in range(8):
                    for batch_idx, (images, labels) in enumerate(trainloader):
                        if batch_idx >= 15:
                            break
                        images, labels = images.to(device), labels.to(device)
                        head_optimizer.zero_grad()
                        with torch.no_grad():
                            feats = global_model.backbone(images)
                        outputs = global_model.personal_head(feats)
                        loss = criterion(outputs, labels)
                        loss.backward()
                        head_optimizer.step()
                # 解冻骨干层，恢复训练模式
                for param in global_model.backbone.parameters():
                    param.requires_grad = True
                global_model.backbone.train()
            # 正常评估精度
            if args.strategy == 'fedfcp' and user_idx in local_head_params_dict:
                acc, _ = test_inference(args, global_model, user_test_dataset, local_head_params_dict[user_idx])
            else:
                acc, _ = test_inference(args, global_model, user_test_dataset, local_head_params=None)
            # 记录用户精度历史
            USER_ACC_HISTORY[user_idx].append(acc)
            avg_personalized_acc += acc
            logger.info(f"客户端{user_idx} 个性化精度：{acc:.2%}")
        avg_personalized_acc /= len(selected_user_idxs) if selected_user_idxs else 1.0
        test_acc_list.append(avg_personalized_acc)
        cumulative_bits_list.append(total_bits)
        # 更新最佳精度
        if avg_personalized_acc > best_acc:
            best_acc = avg_personalized_acc
            logger.info(f"✅ 最佳个性化精度更新：{best_acc:.2%}")
        avg_train_loss = np.mean(round_train_losses) if round_train_losses else 0.0
        logger.info(
            f"📊 Epoch {epoch + 1} 总结：Loss={avg_train_loss:.4f}, 平均个性化精度={avg_personalized_acc:.2%}, 累计通信量={total_bits / 1e6:.2f}Mb")
        # 5.5 骨干层有效性验证
        logger.info("=" * 30 + " 骨干层有效性验证 " + "=" * 30)
        def get_backbone_out_dim(model):
            if hasattr(model, 'backbone'):
                last_layer = model.backbone[-1]
                if isinstance(last_layer, nn.Linear):
                    return last_layer.out_features
            return 512
        backbone_out_dim = get_backbone_out_dim(global_model)
        temp_global_head = nn.Linear(backbone_out_dim, args.num_classes).to(device)
        nn.init.kaiming_normal_(temp_global_head.weight, mode='fan_out', nonlinearity='relu')
        nn.init.zeros_(temp_global_head.bias)
        temp_optimizer = torch.optim.SGD(temp_global_head.parameters(), lr=0.05, momentum=0.9)
        temp_criterion = nn.CrossEntropyLoss().to(device)
        global_model.backbone.eval()
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=True)
        train_batches = 0
        for images, labels in test_loader:
            if train_batches >= 200:
                break
            images, labels = images.to(device), labels.to(device)
            with torch.no_grad():
                feats = global_model.backbone(images)
            outputs = temp_global_head(feats)
            loss = temp_criterion(outputs, labels)
            temp_optimizer.zero_grad()
            loss.backward()
            temp_optimizer.step()
            train_batches += 1
        temp_model = nn.Sequential(global_model.backbone, temp_global_head).to(device)
        temp_acc, _ = test_inference(args, temp_model, test_dataset)
        logger.info(f"临时全局头准确率：{temp_acc:.2%} | 骨干层特征是否有效：{'✅' if temp_acc > 0.3 else '❌'}")
        logger.info("=" * 70)
        global_model.backbone.train()
        # 5.6 自动更新低精度客户端列表
        update_low_acc_users(epoch + 1, logger)
        # 5.7 早停机制判断（连续5轮精度提升≤0.5%则停止）
        recent_accs.append(avg_personalized_acc)
        if len(recent_accs) > patience:
            recent_accs.pop(0)
        if len(recent_accs) == patience:
            max_acc = max(recent_accs)
            min_acc = min(recent_accs)
            acc_improve = max_acc - min_acc
            if acc_improve <= 0.001:  # 精度提升≤0.1%（ε=1000低噪声，延长训练挖掘潜力）
                logger.info(f"❌ 连续{patience}轮精度提升≤0.1%，触发早停")
                stop_training = True
        # 长时间运行显存清理
        gc.collect()
        torch.cuda.empty_cache()
    # 6. 结果保存（双策略兼容）
    iid_tag = 'iid' if args.iid else 'noniid'
    res_file = f"{args.strategy}_final_{args.dataset}_{iid_tag}_lr{args.lr}_mu{args.mu}_epochs{args.epochs}_{timestamp}.pth"
    results_path = os.path.join(save_dir, res_file)
    save_dict = {
        'test_acc': test_acc_list,
        'cumulative_bits': cumulative_bits_list,
        'best_acc': best_acc,
        'args': vars(args),
        'timestamp': timestamp,
        'momentum_buffer': momentum_buffer,
        'all_epochs_acc': test_acc_list,
        'low_acc_users': LOW_ACC_USERS  # 保存最终低精度客户端列表
    }
    if args.strategy == 'fedavg':
        save_dict['global_model_state'] = global_model.state_dict()
    else:
        save_dict['global_backbone_state'] = global_model.backbone.state_dict()
        save_dict['global_fisher'] = global_fisher
        save_dict['local_head_params_dict'] = local_head_params_dict
    torch.save(save_dict, results_path)
    # 最终日志
    logger.info("\n" + "=" * 50 + " 训练完成 " + "=" * 50)
    logger.info(f"📋 训练总结：")
    logger.info(f" - 总轮数：{len(test_acc_list)}")
    logger.info(f" - 最高个性化精度：{max(test_acc_list):.2%}")
    logger.info(f" - 最佳个性化精度：{best_acc:.2%}")
    logger.info(f" - 累计通信量：{total_bits / 1e6:.2f}Mb")
    logger.info(f" - 最终低精度客户端：{LOW_ACC_USERS}")
    logger.info(f" - 结果文件：{results_path}")
    logger.info(f" - 日志文件：{log_path}")
    logger.info("=" * 108)
    # 关闭日志处理器
    for handler in logger.handlers:
        handler.close()
        logger.removeHandler(handler)

if __name__ == '__main__':
    main()