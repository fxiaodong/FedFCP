#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import torch
import numpy as np
import matplotlib.pyplot as plt

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# 设置全局字体
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 12


class PlotManagerAblation:
    def __init__(self, data_root='../save/results/', plot_dir='../save/plots/ablation/'):
        self.data_root = data_root
        self.plot_dir = plot_dir
        os.makedirs(plot_dir, exist_ok=True)
        self.ablation_data = self._load_ablation_data()

    def _load_ablation_data(self):
        """修正文件-实验对应关系，严格读取实验实际通信量"""
        data_sets = {}
        base_path = os.path.join(self.data_root, 'exp3')
        max_rounds = 200  # 统一截取前200轮

        # 明确三个文件对应的实验（匹配你的实际实验）
        configs = [
            {
                'key': 'main_exp',  # 主实验：FedLRP Full（有压缩）
                'file': 'FedLRP_mnist_noniid_eps25.0_rho0.05_rank64_round500.pth',
                'label': 'FedLRP (Full)',
                'color': '#D62728', 'marker': 'o', 'style': '-'
            },
            {
                'key': 'no_fgo',  # 无FGO（Exp2）
                'file': 'FedLRP_mnist_noniid_eps25.0_rank64_rho0_comfc1.pth.pth',
                'label': 'w/o FGO (Sharpness)',
                'color': '#1F77B4', 'marker': '^', 'style': '-.'
            },
            {
                'key': 'no_lrp',  # 无LRP（全量上传，Exp3）
                'file': 'fgs_csmcFL_mnist_noniid_eps25.0_rho0.05_noLLRCom.pth',
                'label': 'w/o LRP (No Comp.)',
                'color': '#2CA02C', 'marker': 's', 'style': '--'
            }
        ]

        for cfg in configs:
            path = os.path.join(base_path, cfg['file'])
            if not os.path.exists(path):
                print(f"警告: 文件不存在 {path}")
                continue
            try:
                res = torch.load(path, map_location=torch.device('cpu'))
                # 严格截取前200轮数据（保证和实验轮数一致）
                if 'test_acc' in res:
                    res['test_acc'] = res['test_acc'][:max_rounds]
                if 'cumulative_bits' in res:
                    res['cumulative_bits'] = res['cumulative_bits'][:max_rounds]
                    print(
                        f"已截取 {cfg['label']} 的数据至{max_rounds}轮，通信量: {res['cumulative_bits'][-1] / (1024 ** 2):.2f}Mb")

                # 绑定标签和样式
                res['display_label'] = cfg['label']
                res['plot_color'] = cfg['color']
                res['plot_marker'] = cfg['marker']
                res['plot_style'] = cfg['style']
                data_sets[cfg['key']] = res
            except Exception as e:
                print(f"加载 {cfg['label']} 失败: {e}")
        return data_sets

    def plot_accuracy_comparison(self):
        """准确率对比图（修正后）"""
        if not self.ablation_data:
            print("无消融实验数据可绘制")
            return

        plt.figure(figsize=(9, 6))
        # 按“主实验→no_fgo→no_lrp”顺序绘图
        for key in ['main_exp', 'no_fgo', 'no_lrp']:
            if key not in self.ablation_data:
                continue
            res = self.ablation_data[key]
            acc = [a * 100 if a <= 1.0 else a for a in res['test_acc']]
            plt.plot(range(1, len(acc) + 1), acc,
                     label=res['display_label'],
                     color=res['plot_color'],
                     linestyle=res['plot_style'],
                     marker=res['plot_marker'],
                     markevery=10, markersize=7, linewidth=2)

        plt.title("Ablation Study: Accuracy Comparison (Non-IID)", fontsize=15, fontweight='bold', pad=15)
        plt.xlabel("Communication Rounds", fontsize=14)
        plt.ylabel("Test Accuracy (%)", fontsize=14)
        plt.ylim(0, 80)  # 适配实验准确率范围
        plt.grid(True, linestyle='--', alpha=0.5)
        plt.legend(loc='lower right', frameon=True)

        save_path = os.path.join(self.plot_dir, "ablation_accuracy_all.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

    def plot_communication_bar(self):
        """通信量柱状图（修正核心：用实验实际值，去掉错误默认值）"""
        if not self.ablation_data:
            print("无消融实验数据可绘制")
            return

        labels = []
        comm_values = []
        colors = []

        # 按“主实验→no_fgo→no_lrp”顺序整理数据（保证主实验在最左）
        for key in ['main_exp', 'no_fgo', 'no_lrp']:
            if key not in self.ablation_data:
                continue
            res = self.ablation_data[key]
            labels.append(res['display_label'])
            colors.append(res['plot_color'])

            # 严格读取实验实际通信量（不再用默认值）
            if 'cumulative_bits' not in res or len(res['cumulative_bits']) == 0:
                print(f"警告: {res['display_label']} 无通信量数据")
                comm_values.append(0)
                continue
            # 转换为Mb
            total_mb = res['cumulative_bits'][-1] / (1024 * 1024)
            comm_values.append(total_mb)

        plt.figure(figsize=(10, 6))
        bars = plt.bar(labels, comm_values, color=colors, edgecolor='black', alpha=0.8, width=0.6)

        # 柱子上方标注实际数值
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2, height + 5000,
                     f'{height:.2f} Mb', ha='center', va='bottom', fontweight='bold')

        plt.title("Ablation Study: Total Communication Overhead (200 Rounds)", fontsize=15, fontweight='bold', pad=20)
        plt.ylabel("Total Communication (Mb)", fontsize=14)
        plt.grid(axis='y', linestyle='--', alpha=0.5)
        plt.ylim(0, max(comm_values) * 1.1)  # 适配数值范围

        # 计算主实验相对no_lrp的带宽节省（修正逻辑）
        if 'FedLRP (Full)' in labels and 'w/o LRP (No Comp.)' in labels:
            ours_idx = labels.index('FedLRP (Full)')
            no_lrp_idx = labels.index('w/o LRP (No Comp.)')
            ours_comm = comm_values[ours_idx]
            no_lrp_comm = comm_values[no_lrp_idx]
            if no_lrp_comm > 0:
                reduction = (no_lrp_comm - ours_comm) / no_lrp_comm * 100
                plt.text(0.5, max(comm_values) * 0.8,
                         f"Bandwidth Saved: {reduction:.1f}%",
                         bbox=dict(facecolor='white', alpha=0.8),
                         fontsize=12, color='green', fontweight='bold')

        save_path = os.path.join(self.plot_dir, "ablation_communication_bar.png")
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()


if __name__ == "__main__":
    pm = PlotManagerAblation()
    pm.plot_accuracy_comparison()
    pm.plot_communication_bar()