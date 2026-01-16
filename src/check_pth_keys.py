import torch
import numpy as np

# 替换为你的PTH文件实际路径（与绘图脚本中加载的路径一致）
pth_path = "../save/results/fedfcp/pth/fedfcp_final_mnist_noniid_lr0.001_mu0.05_epochs60_ep10_acc90.pth"

# 加载PTH文件并打印所有键名
try:
    data = torch.load(pth_path, map_location=torch.device('cpu'))
    print("✅ PTH文件中所有的键名：")
    for key in data.keys():
        print(f"  - {key}")
    # 额外打印部分键的数据类型（帮助判断是否是目标指标）
    print("\n📊 部分键的数据预览（帮助判断指标）：")
    for key in data.keys():
        # 打印前10个数据（如果是列表/数组类型）
        if isinstance(data[key], (list, torch.Tensor, np.ndarray)):
            print(f"  {key}: 长度={len(data[key])}, 前5个值={data[key][:5] if len(data[key])>=5 else data[key]}")
        else:
            print(f"  {key}: {data[key]}")
except Exception as e:
    print(f"❌ 读取PTH文件失败：{e}")