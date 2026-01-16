import torch
import torch.nn as nn
import torch.nn.functional as F

class LowRankFC(nn.Module):
    """保留并适配动态秩输入，支持 Fisher 重塑后的 SVD 分解逻辑"""
    def __init__(self, in_features, out_features, rank, device='cpu'):
        super().__init__()
        self.rank = int(rank)  # 支持动态秩传递
        self.W1 = nn.Parameter(torch.randn(out_features, self.rank, device=device) * 0.01)
        self.W2 = nn.Parameter(torch.randn(self.rank, in_features, device=device) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_features, device=device))

    def forward(self, x):
        # 动态合并低秩矩阵，适配不同秩输入
        weight = torch.matmul(self.W1, self.W2)
        return F.linear(x, weight, self.bias)

def replace_fc_with_lowrank(model, layer_name: str, rank: int):
    """保留原有低秩替换逻辑，适配拆分后的模型结构"""
    parts = layer_name.split('.')
    module = model
    for p in parts[:-1]:
        module = getattr(module, p)
    orig = getattr(module, parts[-1])

    device = orig.weight.device
    W = orig.weight.data.detach()
    bias = orig.bias.data.detach() if orig.bias is not None else None

    try:
        W_cpu = W.detach().cpu().to(torch.float32)
        U, S, Vh = torch.linalg.svd(W_cpu, full_matrices=False)
        U, S, Vh = U.to(W.device), S.to(W.device), Vh.to(W.device)
        k = min(rank, S.shape[0])
        U_r = U[:, :k] * torch.sqrt(S[:k]).unsqueeze(0)
        V_r = torch.sqrt(S[:k]).unsqueeze(1) * Vh[:k, :]
        new_layer = LowRankFC(orig.in_features, orig.out_features, k, device=device)
        new_layer.W1.data, new_layer.W2.data = U_r, V_r
        if bias is not None:
            new_layer.bias.data = bias
    except Exception as e:
        new_layer = LowRankFC(orig.in_features, orig.out_features, rank, device=device)
        if bias is not None:
            new_layer.bias.data = bias

    setattr(module, parts[-1], new_layer)
    return model

# 统一个性化分类头（根治塌陷核心结构：固定256维中间层+Dropout(0.3)）
class PersonalHead(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, 256)  # 固定中间层维度，增强表达能力
        self.dropout = nn.Dropout(0.3)     # 强制Dropout，抑制过拟合与塌陷
        self.fc2 = nn.Linear(256, out_dim)
        self._init_weights()

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.dropout(x)  # 激活后立即Dropout，效果更直接
        return self.fc2(x)

    def _init_weights(self):
        """He初始化，适配ReLU激活"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

# --- 架构定义（共享骨干层不变，仅替换统一个性化头）---

class MLP(nn.Module):
    def __init__(self, dim_in=784, dim_hidden=200, dim_out=10):
        super().__init__()
        # 共享骨干层：保持原有结构
        self.backbone = nn.Sequential(
            nn.Linear(dim_in, dim_hidden),
            nn.ReLU()
        )
        # 统一个性化分类头（in_dim=骨干层输出维度，out_dim=分类数）
        self.personal_head = PersonalHead(in_dim=dim_hidden, out_dim=dim_out)
        # 骨干层初始化
        self._init_backbone_weights()

    def forward(self, x):
        x = x.view(x.size(0), -1)
        feat = self.backbone(x)
        return self.personal_head(feat)

    def _init_backbone_weights(self):
        for m in self.backbone.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

class CNNMnist(nn.Module):
    def __init__(self, args):
        super().__init__()
        in_ch = getattr(args, 'num_channels', 1)
        num_classes = getattr(args, 'num_classes', 10)
        # 共享骨干层：保持原有结构
        self.backbone = nn.Sequential(
            nn.Conv2d(in_ch, 10, kernel_size=5),
            nn.BatchNorm2d(10),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(10, 20, kernel_size=5),
            nn.BatchNorm2d(20),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(320, 50),
            nn.ReLU()
        )
        # 统一个性化分类头（in_dim=50，骨干层最后一层输出维度）
        self.personal_head = PersonalHead(in_dim=50, out_dim=num_classes)
        # 骨干层初始化
        self._init_backbone_weights()

    def forward(self, x):
        feat = self.backbone(x)
        return self.personal_head(feat)

    def _init_backbone_weights(self):
        for m in self.backbone.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

class CNNFashion_Mnist(CNNMnist):
    """继承CNNMnist，自动复用统一个性化头"""
    pass

class CNNCifar(nn.Module):
    def __init__(self, args):
        super().__init__()
        num_classes = getattr(args, 'num_classes', 10)
        # 共享骨干层：保持原有增强结构
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 1024),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
        )
        # 统一个性化分类头（in_dim=512，骨干层最后一层输出维度）
        self.personal_head = PersonalHead(in_dim=512, out_dim=num_classes)
        # 骨干层初始化
        self._init_backbone_weights()

    def forward(self, x):
        feat = self.backbone(x)
        return self.personal_head(feat)

    def _init_backbone_weights(self):
        for m in self.backbone.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

class LeNet5(nn.Module):
    def __init__(self, args):
        super(LeNet5, self).__init__()
        in_ch = getattr(args, 'num_channels', 1)
        num_classes = getattr(args, 'num_classes', 10)
        # 共享骨干层：保持原有结构
        self.backbone = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=5, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 1024),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.ReLU()
        )
        # 统一个性化分类头（in_dim=512，骨干层最后一层输出维度）
        self.personal_head = PersonalHead(in_dim=512, out_dim=num_classes)
        # 骨干层初始化
        self._init_backbone_weights()

    def forward(self, x):
        feat = self.backbone(x)
        return self.personal_head(feat)

    def _init_backbone_weights(self):
        for m in self.backbone.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

class AlexNet(nn.Module):
    def __init__(self, args):
        super().__init__()
        num_classes = getattr(args, 'num_classes', 10)
        # 共享骨干层：保持原有简化结构
        self.backbone = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.BatchNorm2d(384),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Flatten(),
            nn.Dropout(),
            nn.Linear(256 * 4 * 4, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(),
            nn.Linear(512, 512),
        )
        # 统一个性化分类头（in_dim=512，骨干层最后一层输出维度）
        self.personal_head = PersonalHead(in_dim=512, out_dim=num_classes)
        # 骨干层初始化
        self._init_backbone_weights()

    def forward(self, x):
        feat = self.backbone(x)
        return self.personal_head(feat)

    def _init_backbone_weights(self):
        for m in self.backbone.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

def get_fc_layer(model, layer_name):
    """适配拆分后的模型结构，正确获取全连接层"""
    if ',' in layer_name:
        layer_name = layer_name.split(',')[0].strip()

    parts = layer_name.split('.')
    module = model
    for p in parts:
        if hasattr(module, p):
            module = getattr(module, p)
        else:
            raise AttributeError(f"Model has no layer: {layer_name}")
    return module

def get_fc_rank(layer):
    """保留原有逻辑，支持 LowRankFC 动态秩获取"""
    if isinstance(layer, torch.nn.Linear):
        return min(layer.in_features, layer.out_features)
    if hasattr(layer, 'in_features') and hasattr(layer, 'out_features'):
        return min(layer.in_features, layer.out_features)
    if hasattr(layer, 'rank'):
        return layer.rank
    return 0