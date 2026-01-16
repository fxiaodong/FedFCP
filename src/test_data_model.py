import numpy as np
import torch
from torch.utils.data import DataLoader
from utils import get_dataset, build_global_model  # 直接调用你的utils.py核心函数
from options import args_parser
from update import test_inference  # 复用已有的测试函数

if __name__ == '__main__':
    # 1. 解析参数（模拟你之前的实验配置）
    args = args_parser()
    args.dataset = 'cifar'
    args.model = 'cnn'
    args.iid = 0  # 非IID
    args.num_users = 20
    args.classes_per_user = 2  # 每个客户端2类，匹配你的实验
    args.gpu = '0'  # 用GPU或CPU（CPU传None）
    args.num_classes = 10
    args.lr = 0.001
    args.epochs = 5  # 只训5轮，快速验证

    # 2. 验证数据加载（核心：数据是否正常、标签是否有效）
    print("=" * 50 + " 验证数据加载 " + "=" * 50)
    train_dataset, test_dataset, user_groups = get_dataset(args)
    # 检查训练集标签分布（CIFAR10正常应为每个类别~5000个）
    train_labels = train_dataset.targets.numpy() if isinstance(train_dataset.targets, torch.Tensor) else np.array(
        train_dataset.targets)
    print(f"训练集标签分布：{np.bincount(train_labels)}")  # 关键：若某类占比100%或标签范围异常，直接定位数据问题
    print(f"标签范围：{train_labels.min()}~{train_labels.max()}")  # 正常应为0~9
    print(f"训练集样本数：{len(train_dataset)}")  # CIFAR10训练集应为50000
    print(f"测试集样本数：{len(test_dataset)}")  # 测试集应为10000
    print(f"Non-IID划分后，用户0的数据量：{len(user_groups[0])}")  # 正常应为50000/20=2500左右

    # 检查数据形状和归一化（CIFAR10应为3通道，归一化后范围~[-1,1]）
    sample_img, sample_label = train_dataset[0]
    print(f"样本图片形状：{sample_img.shape}")  # 正常应为torch.Size([3,32,32])
    print(f"样本归一化后范围：{sample_img.min():.3f}~{sample_img.max():.3f}")  # 正常应为-1.0~1.0

    # 3. 验证模型构建（核心：模型结构是否正确、维度是否匹配）
    print("\n" + "=" * 50 + " 验证模型构建 " + "=" * 50)
    device = torch.device(f'cuda:{args.gpu}' if args.gpu and args.gpu != 'None' else 'cpu')
    model = build_global_model(args).to(device)
    print(f"模型结构：\n{model}")
    # 验证backbone输出维度与personal_head输入维度是否匹配（关键！）
    test_input = torch.randn(1, 3, 32, 32).to(device)  # CIFAR10样本形状
    with torch.no_grad():
        backbone_feat = model.backbone(test_input)
        model_output = model(test_input)
    print(f"Backbone输出维度：{backbone_feat.shape}")  # AlexNet应为torch.Size([1,4096])
    print(f"Personal_head输入维度：{model.personal_head.in_features}")  # 应等于backbone输出维度（4096）
    print(f"模型最终输出维度：{model_output.shape}")  # 应为torch.Size([1,10])（10类）

    # 4. 验证模型可训练性（核心：用集中式训练1个batch，看损失和梯度是否正常）
    print("\n" + "=" * 50 + " 验证模型可训练性 " + "=" * 50)
    # 构建训练加载器（用用户0的数据，避免Non-IID划分影响）
    trainloader = DataLoader(
        [train_dataset[idx] for idx in user_groups[0]],
        batch_size=32, shuffle=True
    )
    criterion = torch.nn.NLLLoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    model.train()
    for batch_idx, (images, labels) in enumerate(trainloader):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        print(f"第1个batch - 损失值：{loss.item():.4f}")  # 正常初始损失应为~2.3（10类随机猜测的log(10)≈2.3）
        print(f"输出概率范围：{outputs.min().item():.3f}~{outputs.max().item():.3f}")  # 应为log概率，范围~[-5,0]
        print(f"梯度是否存在（以backbone第一层卷积为例）：{model.backbone[0].weight.grad is not None}")  # 应为True

        break  # 只训1个batch，快速验证

    # 5. 验证测试函数是否正常
    test_acc, test_loss = test_inference(args, model, test_dataset)
    print(f"\n1个batch训练后，测试准确率：{test_acc:.2%}")  # 即使是随机，也应接近10%，若为0或100%则测试函数有问题