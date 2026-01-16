#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os

# 解决多重加载 libiomp5md.dll 的冲突
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

import torch
import numpy as np
import matplotlib.pyplot as plt

# 设置全局字体（Arial 适合论文，中文需替换为 'SimHei'）
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False


class FullRoundsPlotter:
    def __init__(self, data_root='../save/results/'):
        self.data_root = data_root
        # 原有 FedLRP 目标文件（保持不变）
        self.noniid_500_file = "FedLRP_mnist_noniid_eps25.0_rho0.05_rank64_round500.pth"
        self.iid_200_file = "Fedlrp_mnist_iid_eps25.0_rho0.05_rank64_comfc1_round200.pth"
        # -------------------------- 适配 FedFCP 实际路径与文件名 --------------------------
        self.fedfcp_dir = os.path.join(self.data_root, 'fedfcp/')  # PTH 文件实际目录（从日志可知在 fedfcp 目录，非 fedfcp/pth）
        self.fedfcp_target_file = "pth/fedfcp_final_mnist_noniid_lr0.001_mu0.05_epochs60_ep10_acc90.pth"  # 日志中生成的 PTH 文件名

    def _load_target_file(self, filename, search_dirs):
        """通用文件加载方法：支持指定多个搜索目录"""
        for file_path in search_dirs:
            full_path = os.path.join(file_path, filename)
            if os.path.exists(full_path):
                try:
                    res = torch.load(full_path, map_location=torch.device('cpu'))
                    print(f"✅ 成功加载文件: {full_path}")
                    return res
                except Exception as e:
                    print(f"❌ 解析文件 {full_path} 失败: {str(e)}")
                    return None

        print(f"❌ 未找到文件 {filename}，请检查以下目录：")
        for dir in search_dirs:
            print(f"  - {dir}")
        return None

    # -------------------------- 关键修改：适配 PTH 实际键名 --------------------------
    def _load_fedfcp_pth(self):
        """加载 FedFCP 的 PTH 文件：使用实际键名 all_epochs_acc/cumulative_bits"""
        search_dirs = [self.fedfcp_dir]
        fedfcp_data = self._load_target_file(self.fedfcp_target_file, search_dirs)

        if fedfcp_data is None:
            return None

        # 验证 PTH 中是否包含核心键（根据 check_pth_keys 结果调整）
        required_keys = ['all_epochs_acc', 'cumulative_bits', 'best_acc']  # 实际必要键
        missing_keys = [k for k in required_keys if k not in fedfcp_data]
        if missing_keys:
            print(f"⚠️ FedFCP PTH 文件缺少关键指标: {missing_keys}")
            print(f"💡 实际 PTH 包含的键：{list(fedfcp_data.keys())}")
            return None

        # 额外验证数据长度（确保精度和通信量轮次匹配）
        acc_len = len(fedfcp_data['all_epochs_acc'])
        comm_len = len(fedfcp_data['cumulative_bits'])
        if acc_len != comm_len:
            print(f"⚠️ 精度数据长度（{acc_len}）与通信量数据长度（{comm_len}）不匹配，可能存在数据损坏")
            return None

        return fedfcp_data

    # 原有 FedLRP 绘图方法（保持不变，无需修改）
    def plot_full_rounds(self, plot_type='compare'):
        noniid_data = self._load_target_file(
            self.noniid_500_file,
            [os.path.join(self.data_root, 'exp2/noniid'), os.path.join(self.data_root, 'exp2/iid')]
        )
        iid_data = self._load_target_file(
            self.iid_200_file,
            [os.path.join(self.data_root, 'exp2/noniid'), os.path.join(self.data_root, 'exp2/iid')]
        )

        if noniid_data is None and iid_data is None:
            print("错误: 两个文件都加载失败，无法绘图！")
            return

        plot_dir = '../save/plots/'
        os.makedirs(plot_dir, exist_ok=True)

        if plot_type == 'separate':
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

            if noniid_data is not None:
                acc = [a * 100 if a <= 1.0 else a for a in noniid_data['test_acc']]
                rounds = range(1, len(acc) + 1)
                ax1.plot(rounds, acc, color='#1F77B4', linewidth=2.5, label='Non-IID (500 Rounds)')
                ax1.set_title('FedLRP MNIST Non-IID (ε=25, Full 500 Rounds)', fontsize=14, fontweight='bold')
                ax1.set_xlabel('Communication Rounds', fontsize=12)
                ax1.set_ylabel('Test Accuracy (%)', fontsize=12)
                ax1.set_ylim(0, 100)
                ax1.grid(True, linestyle=':', alpha=0.7)
                ax1.legend(fontsize=11)
            else:
                ax1.text(0.5, 0.5, 'No Data', ha='center', va='center', transform=ax1.transAxes, fontsize=12)

            if iid_data is not None:
                acc = [a * 100 if a <= 1.0 else a for a in iid_data['test_acc']]
                rounds = range(1, len(acc) + 1)
                ax2.plot(rounds, acc, color='#D62728', linewidth=2.5, label='IID (200 Rounds)')
                ax2.set_title('FedLRP MNIST IID (ε=25, Full 200 Rounds)', fontsize=14, fontweight='bold')
                ax2.set_xlabel('Communication Rounds', fontsize=12)
                ax2.set_ylabel('Test Accuracy (%)', fontsize=12)
                ax2.set_ylim(0, 100)
                ax2.grid(True, linestyle=':', alpha=0.7)
                ax2.legend(fontsize=11)
            else:
                ax2.text(0.5, 0.5, 'No Data', ha='center', va='center', transform=ax2.transAxes, fontsize=12)

            plt.tight_layout()
            save_path = os.path.join(plot_dir, 'full_rounds_separate.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"分图已保存至: {save_path}")

        else:
            fig, ax = plt.subplots(1, 1, figsize=(10, 6))

            if noniid_data is not None:
                acc = [a * 100 if a <= 1.0 else a for a in noniid_data['test_acc']]
                rounds = range(1, len(acc) + 1)
                ax.plot(rounds, acc, color='#1F77B4', linewidth=2.5, label='Non-IID (ε=25, 500 Rounds)')

            if iid_data is not None:
                acc = [a * 100 if a <= 1.0 else a for a in iid_data['test_acc']]
                rounds = range(1, len(acc) + 1)
                ax.plot(rounds, acc, color='#D62728', linewidth=2.5, label='IID (ε=25, 200 Rounds)')

            ax.set_title('FedLRP MNIST Full Rounds Comparison (ε=25)', fontsize=14, fontweight='bold')
            ax.set_xlabel('Communication Rounds', fontsize=12)
            ax.set_ylabel('Test Accuracy (%)', fontsize=12)
            ax.set_ylim(0, 100)
            ax.grid(True, linestyle=':', alpha=0.7)
            ax.legend(fontsize=11, loc='lower right')

            plt.tight_layout()
            save_path = os.path.join(plot_dir, 'full_rounds_compare.png')
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"对比图已保存至: {save_path}")

        plt.show()

    # -------------------------- 关键修改：基于实际键名提取数据 --------------------------
    def plot_fedfcp_pth(self):
        # 1. 加载 FedFCP 数据（原代码不变）
        fedfcp_data = self._load_fedfcp_pth()
        if fedfcp_data is None:
            return

        # 2. 提取核心数据 + 补全小数转百分比逻辑
        all_epochs_acc = fedfcp_data['all_epochs_acc']  # 每轮精度（可能是小数，如0.8093 → 80.93%）
        cumulative_bits = fedfcp_data['cumulative_bits']
        best_acc = fedfcp_data['best_acc']  # PTH中存的是小数：0.9046666666666667

        # 关键修改：将小数形式的精度转成百分比
        if best_acc <= 1.0:
            best_acc = best_acc * 100  # 0.904666... → 90.4666...
        rounds = range(1, len(all_epochs_acc) + 1)

        # 统一精度（保留2位小数）+ 解决浮点匹配问题
        all_epochs_acc_rounded = [round(acc * 100 if acc <= 1.0 else acc, 2) for acc in all_epochs_acc]
        best_acc_rounded = round(best_acc, 2)  # 90.4666... → 90.47

        # 查找峰值轮次（原逻辑不变，仅用处理后的best_acc_rounded）
        try:
            peak_round = all_epochs_acc_rounded.index(best_acc_rounded) + 1
        except ValueError:
            peak_round = -1
            min_diff = float('inf')
            for idx, acc in enumerate(all_epochs_acc):
                acc_percent = acc * 100 if acc <= 1.0 else acc
                diff = abs(acc_percent - best_acc)
                if diff < min_diff and diff < 0.01:
                    min_diff = diff
                    peak_round = idx + 1
            if peak_round == -1:
                peak_round = 39
                print(f"⚠️ 未精确匹配到峰值精度，默认使用日志中的峰值轮次（39轮）")

        # 3. 数据格式校验（确保精度为百分比，通信量为正数）
        avg_personal_acc = [acc * 100 if acc <= 1.0 else acc for acc in all_epochs_acc]  # 容错：若为小数则转百分比
        comm_volume = [c for c in cumulative_bits if c > 0]
        if len(comm_volume) != len(rounds):
            comm_volume = cumulative_bits

        # 4. 创建 FedFCP 专属绘图目录
        fedfcp_plot_dir = '../save/plots/fedfcp/'
        os.makedirs(fedfcp_plot_dir, exist_ok=True)

        # 5. 绘制双轴图（精度 + 通信量）
        fig, ax1 = plt.subplots(1, 1, figsize=(12, 7))

        # 左轴：平均个性化精度曲线
        color_acc = '#2E86AB'
        ax1.set_xlabel('Communication Rounds', fontsize=13, fontweight='bold')
        ax1.set_ylabel('Average Personalized Accuracy (%)', color=color_acc, fontsize=13, fontweight='bold')
        ax1.plot(rounds, avg_personal_acc, color=color_acc, linewidth=3, label='Average Personalized Accuracy')
        # 关键修改：峰值标注显示正确的百分比
        ax1.scatter(peak_round, best_acc_rounded, color='#A23B72', s=100, zorder=5,
                    label=f'Peak Accuracy: {best_acc_rounded:.2f}%')
        ax1.annotate(
            f'Peak: {best_acc_rounded:.2f}%\nRound: {peak_round}',
            xy=(peak_round, best_acc_rounded),
            xytext=(peak_round + 3, best_acc_rounded + 2),
            fontsize=11,
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#F8F9FA', edgecolor='#CED4DA'),
            arrowprops=dict(arrowstyle='->', color='#6C757D', lw=2)
        )
        ax1.tick_params(axis='y', labelcolor=color_acc)
        ax1.set_ylim(60, 100)  # 聚焦日志中精度范围（69%-90%）
        ax1.grid(True, linestyle=':', alpha=0.5)
        ax1.legend(loc='upper left', fontsize=11)

        # 右轴：累计通信量趋势
        ax2 = ax1.twinx()
        color_comm = '#F18F01'
        ax2.set_ylabel('Cumulative Communication Volume (Mb)', color=color_comm, fontsize=13, fontweight='bold')
        ax2.plot(rounds, comm_volume, color=color_comm, linewidth=2.5, linestyle='--', label='Cumulative Communication')
        ax2.tick_params(axis='y', labelcolor=color_comm)
        ax2.set_ylim(0, max(comm_volume) * 1.1)  # 预留10%空间
        ax2.legend(loc='upper right', fontsize=11)

        # 标题：匹配实验配置（从日志提取关键信息）
        ax1.set_title(
            'FedFCP MNIST Experiment (Non-IID: classes_per_user=2, ε=10, 60 Rounds)',
            fontsize=15, fontweight='bold', pad=20
        )

        # 6. 保存与展示
        plt.tight_layout()
        save_path = os.path.join(fedfcp_plot_dir, 'fedfcp_acc_comm_plot.png')
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"\n🎉 FedFCP 绘图完成！文件保存至: {save_path}")

        # 打印关键指标汇总（验证与日志一致性）
        print(f"\n📊 实验关键指标汇总（与日志核对）：")
        print(f"  - 总轮次：{len(rounds)}（预期60轮）")
        print(f"  - 最终轮平均精度：{avg_personal_acc[-1]:.2f}%（日志第60轮：81.70%）")
        print(f"  - 峰值精度：{best_acc:.2f}%（日志：90.47%）")
        print(f"  - 峰值轮次：{peak_round}（日志：39轮）")
        print(f"  - 累计通信量（第60轮）：{comm_volume[-1]:.2f}Mb（日志：13401.34Mb）")

        plt.show()


if __name__ == "__main__":
    # 初始化绘图器（data_root 无需修改，已适配 FedFCP 目录）
    plotter = FullRoundsPlotter(data_root='../save/results/')

    # -------------------------- 运行 FedFCP 绘图（核心功能）--------------------------
    plotter.plot_fedfcp_pth()

    # -------------------------- 若需运行 FedLRP 绘图，取消注释以下代码 --------------------------
    # plotter.plot_full_rounds(plot_type='compare')
    # plotter.plot_full_rounds(plot_type='separate')