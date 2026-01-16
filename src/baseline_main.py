'''baseline.py：集中式训练基线（对比实验）
该文件实现 “传统集中式 SGD 训练”，用于与 FedFCP 联邦训练对比，凸显其优势
适配 models.py 中“共享骨干层 + 本地个性化分类头”的拆分结构，训练完整模型'''

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader
from utils import get_dataset
from options import args_parser
from update import test_inference
from models import MLP, CNNMnist, CNNFashion_Mnist, CNNCifar, LeNet5, AlexNet  # 导入所有模型


if __name__ == '__main__':
    # 解析命令行参数
    args = args_parser()
    # 设置GPU设备
    device = torch.device(f'cuda:{args.gpu}' if args.gpu and args.gpu != 'None' else 'cpu')

    # 加载训练和测试数据集
    train_dataset, test_dataset, _ = get_dataset(args)

    # 构建完整模型（适配拆分后的 backbone + personal_head 结构）
    if args.model == 'cnn':
        # cnn 自动匹配数据集对应的模型
        if args.dataset == 'mnist':
            global_model = CNNMnist(args=args)
        elif args.dataset == 'fmnist':
            global_model = CNNFashion_Mnist(args=args)
        elif args.dataset == 'cifar':
            global_model = CNNCifar(args=args)
        else:
            exit('Error: unrecognized dataset for cnn model')
    elif args.model == 'mlp':
        # 多层感知机模型（适配拆分结构）
        img_size = train_dataset[0][0].shape
        len_in = 1
        for x in img_size:
            len_in *= x
        global_model = MLP(dim_in=len_in, dim_hidden=64, dim_out=args.num_classes)
    elif args.model == 'lenet':
        # LeNet5 模型（拆分结构）
        global_model = LeNet5(args=args)
    elif args.model == 'alexnet':
        # AlexNet 模型（拆分结构）
        global_model = AlexNet(args=args)
    else:
        exit('Error: unrecognized model')

    # 将模型设置为训练模式并移至指定设备
    global_model.to(device)
    global_model.train()
    print("集中式基线模型结构：")
    print(global_model)

    # 训练准备：设置优化器和损失函数
    if args.optimizer == 'sgd':
        optimizer = torch.optim.SGD(global_model.parameters(), lr=args.lr, momentum=0.5)
    elif args.optimizer == 'adam':
        optimizer = torch.optim.Adam(global_model.parameters(), lr=args.lr, weight_decay=1e-4)
    else:
        exit('Error: unrecognized optimizer')

    trainloader = DataLoader(train_dataset, batch_size=64, shuffle=True)
    criterion = torch.nn.NLLLoss().to(device)
    epoch_loss = []

    # 模型训练过程（训练完整模型：backbone + personal_head）
    for epoch in range(args.epochs):
        batch_loss = []
        for batch_idx, (images, labels) in enumerate(trainloader):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = global_model(images)  # 自动调用拆分后的 forward 逻辑
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            if batch_idx % 50 == 0:
                print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                    epoch + 1, batch_idx * len(images), len(trainloader.dataset),
                    100. * batch_idx / len(trainloader), loss.item()))
            batch_loss.append(loss.item())

        loss_avg = sum(batch_loss) / len(batch_loss)
        print('\nTrain loss:', loss_avg)
        epoch_loss.append(loss_avg)

    # 绘制训练损失曲线
    plt.figure()
    plt.plot(range(len(epoch_loss)), epoch_loss)
    plt.xlabel('epochs')
    plt.ylabel('Train loss')
    plt.title(f'Baseline Train Loss ({args.dataset}, {args.model})')
    plt.savefig('../save/baseline_{}_{}_{}.png'.format(args.dataset, args.model, args.epochs))

    # 模型测试（使用拆分结构的完整模型）
    test_acc, test_loss = test_inference(args, global_model, test_dataset)
    print('Test on', len(test_dataset), 'samples')
    print("Baseline Test Accuracy: {:.2f}%".format(100 * test_acc))