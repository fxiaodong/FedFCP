#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os

# 解决多重加载 libiomp5md.dll 的冲突
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import numpy as np
import matplotlib.pyplot as plt

# 设置全局字体（Arial 适合英文论文）
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False


class PlotManager:
    def __init__(self, data_root='../save/results/', plot_root='../save/plots/'):
        self.data_root = data_root
        self.plot_root = plot_root
        os.makedirs(plot_root, exist_ok=True)

    def _load_files(self, sub_path):
        """加载指定子目录下的.pth文件（适配exp2/iid、exp2/non_iid结构）"""
        data = []
        full_path = os.path.join(self.data_root, sub_path)
        if not os.path.exists(full_path):
            print(f"警告: 找不到目录 {full_path}，请检查子目录名称是否正确！")
            return data

        files = [f for f in os.listdir(full_path) if f.endswith('.pth')]
        if len(files) == 0:
            print(f"警告: {full_path} 目录下没有找到.pth文件！")
            return data

        for f in files:
            try:
                res = torch.load(os.path.join(full_path, f), map_location=torch.device('cpu'))
                res['filename'] = f  # 记录文件名用于识别
                data.append(res)
            except Exception as e:
                print(f"解析文件 {f} 失败: {e}")
        return data

    # ================= 实验 2: 隐私预算对比 (Acc vs. Rounds) =================
    def plot_exp2_privacy_comparison(self):
        """生成 1x2 子图：对比 ϵ=25/10/5 在 IID/Non-IID 下的性能（统一截取前100轮）"""
        # 加载 exp2 下的 iid 和 non_iid 子目录文件（适配你的结构）
        iid_data = self._load_files('exp2/iid')
        non_iid_data = self._load_files('exp2/noniid')

        print(f"成功加载: IID数据 {len(iid_data)} 个，Non-IID数据 {len(non_iid_data)} 个")
        if len(iid_data) == 0 and len(non_iid_data) == 0:
            print("错误: 未加载到任何有效数据，无法绘图！")
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

        # 绘制子图（匹配你的实验编号）
        self._plot_round_ax(ax1, non_iid_data, "Non-IID Privacy Analysis")
        self._plot_round_ax(ax2, iid_data, "IID Privacy Analysis")

        plt.tight_layout()
        save_path = os.path.join(self.plot_root, "exp2_privacy_comparison.png")
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"实验 2 隐私对比图已保存至: {save_path}")
        plt.show()

    def _plot_round_ax(self, ax, results, title):
        # 辅助函数：提取文件名中的隐私预算 ϵ 值
        def get_epsilon_value(res):
            filename = res['filename'].lower()
            if 'eps25.0' in filename or 'eps25' in filename:
                return 25.0
            elif 'eps10.0' in filename or 'eps10' in filename:
                return 10.0
            elif 'eps5.0' in filename or 'eps5' in filename:
                return 5.0
            else:
                return 0.0  # 未知值排最后

        # 按 ϵ 从大到小排序（低噪声曲线优先显示）
        results.sort(key=lambda x: get_epsilon_value(x), reverse=True)

        has_data = False  # 标记是否有有效曲线

        for res in results:
            f = res['filename'].lower()
            eps = get_epsilon_value(res)
            if eps == 0:
                continue  # 跳过无有效ϵ值的文件

            # 匹配隐私预算，设置曲线样式
            if eps == 25.0:
                label = r'$\epsilon=25$ (Low Noise)'
                color = '#1F77B4'
                style = '-'
            elif eps == 10.0:
                label = r'$\epsilon=10$ (Medium Noise)'
                color = '#2CA02C'
                style = '-.'
            elif eps == 5.0:
                label = r'$\epsilon=5$ (High Noise)'
                color = '#D62728'
                style = '--'
            else:
                continue

            # 处理准确率数据（截取前100轮）
            acc = res.get('test_acc', [])
            if len(acc) == 0:
                print(f"警告: 文件 {res['filename']} 缺少'test_acc'字段，跳过！")
                continue

            acc = [a * 100 if a <= 1.0 else a for a in acc]
            acc = acc[:100]  # 统一截取前100轮
            rounds = range(1, len(acc) + 1)

            # 绘制曲线
            ax.plot(rounds, acc, label=label, color=color, linestyle=style, linewidth=2.5)
            has_data = True

        # 设置子图样式
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel("Communication Rounds", fontsize=12)
        ax.set_ylabel("Test Accuracy (%)", fontsize=12)
        ax.set_ylim(0, 100)
        ax.set_xlim(1, 100)  # 固定横坐标为1-100轮
        ax.grid(True, linestyle=':', alpha=0.7)

        # 仅当有有效数据时显示图例，避免警告
        if has_data:
            ax.legend(loc='lower right', fontsize=11)
        else:
            ax.text(0.5, 0.5, "No Valid Data", ha='center', va='center', transform=ax.transAxes, fontsize=12)


if __name__ == "__main__":
    # 初始化管理器（路径适配你的src目录：../save/results 对应上级目录的save/results）
    pm = PlotManager(data_root='../save/results/')

    # 生成实验2对比图
    print("正在生成实验 2 对比图...")
    pm.plot_exp2_privacy_comparison()