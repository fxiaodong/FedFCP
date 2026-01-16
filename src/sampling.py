#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Python version: 3.6
# sampling.py：IID/Non-IID 数据划分（复现论文核心数据场景）
# 修改说明：mnist_noniid 和 cifar_noniid 现已支持 classes_per_user 参数动态调整异构度
# 修复点：cifar_noniid 函数中 idx/labels 长度不匹配问题

import numpy as np
from torchvision import datasets, transforms
import torch

def mnist_iid(dataset, num_users):
    """
    Sample I.I.D. client data from MNIST dataset
    :param dataset:
    :param num_users:
    :return: dict of image index
    """
    num_items = int(len(dataset) / num_users)  # 每个客户端的数据量
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    for i in range(num_users):
        # 随机选择数据，确保每个客户端数据分布与全局一致
        dict_users[i] = set(np.random.choice(all_idxs, num_items, replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users


def mnist_noniid(dataset, num_users, classes_per_user=2):
    """
    Sample non-I.I.D client data from MNIST dataset
    :param dataset: MNIST 数据集
    :param num_users: 客户端数量
    :param classes_per_user: (新增) 每个客户端拥有的类别数，默认2
    :return:
    """
    # 动态计算总碎片数：用户数 * 每用户类别数
    # 例如：30用户 * 2类 = 60个碎片；30用户 * 1类 = 30个碎片
    num_shards = num_users * classes_per_user

    # 动态计算每个碎片的图片数量（确保总数量不超过数据集长度）
    total_imgs = len(dataset)
    num_imgs = total_imgs // num_shards  # 整数除法避免小数
    remaining_imgs = total_imgs % num_shards  # 处理余数

    idx_shard = [i for i in range(num_shards)]
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    # 修正：使用数据集完整长度的索引，而非num_shards*num_imgs
    idxs = np.arange(total_imgs)

    # 兼容性处理：获取标签 (适配新版torchvision的dataset.targets和旧版的train_labels)
    if hasattr(dataset, 'targets'):
        labels = dataset.targets.numpy() if isinstance(dataset.targets, torch.Tensor) else np.array(dataset.targets)
    else:
        labels = dataset.train_labels.numpy() if hasattr(dataset, 'train_labels') else np.array([])

    # 关键：按标签排序（论文“ Non-IID”核心步骤）
    # 排序后数据结构类似：[0,0,0... 1,1,1... 9,9,9]
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]  # 按标签升序排列
    idxs = idxs_labels[0, :]  # 排序后的样本索引

    # 分配逻辑（处理余数，避免数据遗漏）
    for i in range(num_users):
        # 随机选择指定数量的碎片 (classes_per_user)
        rand_set = set(np.random.choice(idx_shard, classes_per_user, replace=False))
        idx_shard = list(set(idx_shard) - rand_set)

        for rand in rand_set:
            # 计算碎片的起始/结束索引（处理最后一个碎片的余数）
            start_idx = rand * num_imgs
            end_idx = start_idx + num_imgs
            # 最后一个碎片包含剩余所有样本
            if rand == num_shards - 1:
                end_idx = total_imgs
            # 拼接碎片样本索引，形成客户端数据
            dict_users[i] = np.concatenate(
                (dict_users[i], idxs[start_idx:end_idx]), axis=0)

    return dict_users


def mnist_noniid_unequal(dataset, num_users):
    """
    Sample non-I.I.D client data from MNIST dataset s.t clients
    have unequal amount of data
    (保留此函数用于未来可能的对比实验：数据量偏斜场景)
    """
    # 60,000 training imgs --> 50 imgs/shard X 1200 shards
    num_shards, num_imgs = 1200, 50
    idx_shard = [i for i in range(num_shards)]
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    total_imgs = len(dataset)
    idxs = np.arange(total_imgs)

    # 标签兼容性处理
    if hasattr(dataset, 'targets'):
        labels = dataset.targets.numpy() if isinstance(dataset.targets, torch.Tensor) else np.array(dataset.targets)
    else:
        labels = dataset.train_labels.numpy() if hasattr(dataset, 'train_labels') else np.array([])

    # sort labels
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]
    idxs = idxs_labels[0, :]

    # Minimum and maximum shards assigned per client:
    min_shard = 1
    max_shard = 30

    random_shard_size = np.random.randint(min_shard, max_shard + 1, size=num_users)
    random_shard_size = np.around(random_shard_size / sum(random_shard_size) * num_shards)
    random_shard_size = random_shard_size.astype(int)

    if sum(random_shard_size) > num_shards:
        for i in range(num_users):
            rand_set = set(np.random.choice(idx_shard, 1, replace=False))
            idx_shard = list(set(idx_shard) - rand_set)
            for rand in rand_set:
                dict_users[i] = np.concatenate(
                    (dict_users[i], idxs[rand * num_imgs:(rand + 1) * num_imgs]), axis=0)

        random_shard_size = random_shard_size - 1

        for i in range(num_users):
            if len(idx_shard) == 0:
                continue
            shard_size = random_shard_size[i]
            if shard_size > len(idx_shard):
                shard_size = len(idx_shard)
            rand_set = set(np.random.choice(idx_shard, shard_size, replace=False))
            idx_shard = list(set(idx_shard) - rand_set)
            for rand in rand_set:
                dict_users[i] = np.concatenate(
                    (dict_users[i], idxs[rand * num_imgs:(rand + 1) * num_imgs]), axis=0)
    else:
        for i in range(num_users):
            shard_size = random_shard_size[i]
            rand_set = set(np.random.choice(idx_shard, shard_size, replace=False))
            idx_shard = list(set(idx_shard) - rand_set)
            for rand in rand_set:
                dict_users[i] = np.concatenate(
                    (dict_users[i], idxs[rand * num_imgs:(rand + 1) * num_imgs]), axis=0)

        if len(idx_shard) > 0:
            shard_size = len(idx_shard)
            k = min(dict_users, key=lambda x: len(dict_users.get(x)))
            rand_set = set(np.random.choice(idx_shard, shard_size, replace=False))
            idx_shard = list(set(idx_shard) - rand_set)
            for rand in rand_set:
                dict_users[k] = np.concatenate(
                    (dict_users[k], idxs[rand * num_imgs:(rand + 1) * num_imgs]), axis=0)

    return dict_users


def cifar_iid(dataset, num_users):
    """
    Sample I.I.D. client data from CIFAR10 dataset
    """
    num_items = int(len(dataset) / num_users)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    for i in range(num_users):
        dict_users[i] = set(np.random.choice(all_idxs, num_items, replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users


def cifar_noniid(dataset, num_users, classes_per_user=2):
    """
    Sample non-I.I.D client data from CIFAR10 dataset
    :param classes_per_user: (新增) 控制 CIFAR 的异构度
    修复点：解决idxs和labels长度不匹配导致的vstack错误
    """
    # 动态计算碎片数，逻辑同 MNIST
    num_shards = num_users * classes_per_user
    total_imgs = len(dataset)  # CIFAR10训练集固定50000
    num_imgs = total_imgs // num_shards  # 整数除法，避免小数
    remaining_imgs = total_imgs % num_shards  # 处理余数（50000 % 60 = 20）

    idx_shard = [i for i in range(num_shards)]
    dict_users = {i: np.array([], dtype='int64') for i in range(num_users)}
    # 核心修复：使用数据集完整长度的索引，而非num_shards*num_imgs
    idxs = np.arange(total_imgs)

    # 标签兼容性处理（CIFAR10的targets是list，转numpy）
    if hasattr(dataset, 'targets'):
        labels = np.array(dataset.targets)
    else:
        labels = np.array(dataset.train_labels) if hasattr(dataset, 'train_labels') else np.array([])

    # 关键修复：验证索引和标签长度一致（避免vstack报错）
    assert len(idxs) == len(labels), f"索引长度{len(idxs)}与标签长度{len(labels)}不匹配！"

    # 按标签排序（Non-IID核心逻辑）
    idxs_labels = np.vstack((idxs, labels))
    idxs_labels = idxs_labels[:, idxs_labels[1, :].argsort()]  # 按标签升序排列
    idxs = idxs_labels[0, :]  # 排序后的样本索引

    # 分配逻辑（处理余数，确保所有样本都被分配）
    for i in range(num_users):
        # 随机选择指定数量的碎片（classes_per_user）
        rand_set = set(np.random.choice(idx_shard, classes_per_user, replace=False))
        idx_shard = list(set(idx_shard) - rand_set)

        for rand in rand_set:
            # 计算碎片的起始/结束索引（处理最后一个碎片的余数）
            start_idx = rand * num_imgs
            end_idx = start_idx + num_imgs
            # 最后一个碎片包含剩余所有样本，避免数据遗漏
            if rand == num_shards - 1:
                end_idx = total_imgs
            # 拼接碎片样本索引到客户端
            dict_users[i] = np.concatenate(
                (dict_users[i], idxs[start_idx:end_idx]), axis=0)

    return dict_users


if __name__ == '__main__':
    # 简单的测试代码（验证CIFAR Non-IID划分是否正常）
    # 测试MNIST
    dataset_mnist = datasets.MNIST('../data/mnist/', train=True, download=True,
                                   transform=transforms.Compose([
                                       transforms.ToTensor(),
                                       transforms.Normalize((0.1307,), (0.3081,))
                                   ]))
    num = 30
    d_mnist = mnist_noniid(dataset_mnist, num, classes_per_user=2)
    print(f"MNIST Non-IID: 用户0数据长度={len(d_mnist[0])}")

    # 测试CIFAR10（验证修复效果）
    dataset_cifar = datasets.CIFAR10('../data/cifar/', train=True, download=True,
                                     transform=transforms.Compose([
                                         transforms.ToTensor(),
                                         transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                                     ]))
    d_cifar = cifar_noniid(dataset_cifar, num, classes_per_user=2)
    print(f"CIFAR10 Non-IID: 用户0数据长度={len(d_cifar[0])}")