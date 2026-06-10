import torch  # PyTorch 主库，用于张量计算和自动求导
import torch.nn as nn  # PyTorch 的神经网络模块，含常用层定义
import torch.nn.functional as F  # 函数化的神经网络操作，例如激活函数、归一化等
from torchvision import models  # 视觉相关的模型和工具，这里导入但本文件中未使用


class CNNModel6D(torch.nn.Module):
    def __init__(self, fixed_weight=False):
        super(CNNModel6D, self).__init__()
        # data calibration: 简单的卷积自编码器结构，用于输入图像的校准处理
        self.cali = torch.nn.Sequential(
            torch.nn.Conv2d(3, 6, kernel_size=3),   # 3通道输入 -> 6通道输出，空间尺寸从5x5变为3x3
            torch.nn.ReLU(),
            torch.nn.Conv2d(6, 12, kernel_size=3),  # 6通道输入 -> 12通道输出，空间尺寸从3x3变为1x1
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(12, 6, kernel_size=3, stride=1),  # 反卷积，恢复空间尺寸
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(6, 3, kernel_size=3, stride=1)  # 反卷积恢复到3通道输出
        )
        self.conv1 = torch.nn.Conv2d(3, 100, kernel_size=1)  # 1x1卷积，仅改变通道数，不改变高宽
        self.conv2 = torch.nn.Conv2d(100, 100, kernel_size=3)  # 3x3卷积，空间尺寸从5x5变为3x3
        self.conv3 = torch.nn.Conv2d(100, 100, kernel_size=3)  # 3x3卷积，空间尺寸从3x3变为1x1
        self.activate = torch.nn.ReLU()  # 激活函数 ReLU
        self.fc1 = torch.nn.Linear(100, 70)  # 全连接层，将特征维度从100降为70
        self.fc2 = torch.nn.Linear(70, 40)  # 全连接层，将特征维度从70降为40
        if fixed_weight:
            # 如果 fixed_weight=True，则冻结模型所有参数，不在训练时更新
            for param in self.parameters():
                param.requires_grad = False
        # 三个方向的旋转输出用三个小的全连接层分别预测
        self.fc_pos = torch.nn.Linear(40, 3)  # 位置输出，3个值
        self.fc_ori1 = torch.nn.Linear(40, 2)  # 第一组方向向量，2个值
        self.fc_ori2 = torch.nn.Linear(40, 2)  # 第二组方向向量，2个值
        self.fc_ori3 = torch.nn.Linear(40, 2)  # 第三组方向向量，2个值

        init_modules = [self.conv1, self.conv2, self.conv3, self.fc1, self.fc_pos,
                        self.fc_ori1, self.fc_ori2, self.fc_ori3]
        for module in init_modules:
            if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight)  # 用 Kaiming 正态分布初始化权重
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)  # 将偏置初始化为0

    def forward(self, x):
        (data_cali, x) = x  # 期望输入是一个元组，包含校准标记和实际图像数据
        batch_size = x.size(0)  # batch 的大小
        if data_cali[0]:
            x = self.cali(x)  # 如果需要校准，则先通过校准网络
        # 输入 x 的形状通常为 (batch_size, 3, 5, 5)
        x = self.activate(self.conv1(x))  # -> (batch_size, 100, 5, 5)
        x = self.activate(self.conv2(x))  # -> (batch_size, 100, 3, 3)
        x = self.activate(self.conv3(x))  # -> (batch_size, 100, 1, 1)
        x = x.view(batch_size, -1)  # 将张量展平为 (batch_size, 100)
        x = self.activate(self.fc1(x))  # -> (batch_size, 70)
        x = self.activate(self.fc2(x))  # -> (batch_size, 40)
        pos = self.fc_pos(x)  # 直接预测位置向量
        # 下面用三个归一化向量来构造方向信息，保证每个方向向量长度为1
        ori1 = self.fc_ori1(x)
        ori1 = F.normalize(ori1, p=2, dim=1)
        ori2 = self.fc_ori2(x)
        ori2 = F.normalize(ori2, p=2, dim=1)
        ori3 = self.fc_ori3(x)
        ori3 = F.normalize(ori3, p=2, dim=1)
        ori = torch.cat((ori1, ori2, ori3), 1)  # 拼接为 6 维方向输出
        return pos, ori  # 返回位置和方向预测结果


class LinearModel(torch.nn.Module):
    def __init__(self):
        super(LinearModel, self).__init__()
        # 这是一个纯全连接网络，不使用卷积层
        self.linear1 = torch.nn.Linear(75, 150, bias=True)  # 第一层，输入75维，输出150维
        self.linear2 = torch.nn.Linear(150, 150, bias=True)  # 第二层，150->150
        self.linear3 = torch.nn.Linear(150, 80, bias=True)  # 第三层，150->80
        self.linear4 = torch.nn.Linear(80, 50, bias=True)  # 第四层，80->50
        self.sigmoid = torch.nn.ReLU()  # 激活函数这里使用 ReLU
        # self.sigmoid = torch.nn.Tanh()  # 备选激活函数，当前未启用
        self.fc_pos = torch.nn.Linear(50, 3)  # 位置回归输出
        self.fc_ori = torch.nn.Linear(50, 4)  # 方向回归输出，4个值（例如四元数）

        init_modules = [self.linear1, self.linear2, self.linear3,
                        self.linear4, self.fc_pos, self.fc_ori]
        for module in init_modules:
            if isinstance(module, nn.Conv2d) or isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight)  # 权重初始化
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)  # 偏置初始化为0

    def forward(self, x):
        x = self.sigmoid(self.linear1(x))  # 通过第一层并激活
        x = self.sigmoid(self.linear2(x))  # 通过第二层并激活
        x = self.sigmoid(self.linear3(x))  # 通过第三层并激活
        x = self.sigmoid(self.linear4(x))  # 通过第四层并激活
        pos = self.fc_pos(x)  # 位置预测
        ori = self.fc_ori(x)  # 方向预测
        return pos, ori  # 返回位置和方向


class BasicBlock(nn.Module):
    expansion = 1  # ResNet 模块扩展系数，BasicBlock 不改变通道数

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)  # 批归一化层
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()  # 恒等映射，默认不改变形状
        if stride != 1 or in_planes != self.expansion*planes:
            # 如果需要改变通道数或下采样，则使用 1x1 卷积调整形状
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))  # 先卷积再 BN 再 ReLU
        out = self.bn2(self.conv2(out))  # 第二次卷积和 BN
        out += self.shortcut(x)  # 残差连接，将输入加到输出上
        out = F.relu(out)  # 最后再激活一次
        return out


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNet, self).__init__()
        self.in_planes = 64  # 当前卷积块的输入通道数
        self.feat_out = 512  # 最后特征向量的维度

        # data calibration: 一段简单的卷积网络，用于输入图像校准
        self.cali = torch.nn.Sequential(
            torch.nn.Conv2d(3, 6, kernel_size=3),
            torch.nn.ReLU(),
            torch.nn.Conv2d(6, 12, kernel_size=3),
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(12, 6, kernel_size=3, stride=1),
            torch.nn.ReLU(),
            torch.nn.ConvTranspose2d(6, 3, kernel_size=3, stride=1)
        )

        # backbone: 这里是一个小型 ResNet 网络
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3,
                               stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(64)  # 批归一化层，用于稳定训练
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)

        # head: 最终的回归输出层，输出位置和方向
        self.fc_pos = torch.nn.Linear(self.feat_out, 3, bias=False)
        self.fc_ori1 = torch.nn.Linear(self.feat_out, 2, bias=False)
        self.fc_ori2 = torch.nn.Linear(self.feat_out, 2, bias=False)
        self.fc_ori3 = torch.nn.Linear(self.feat_out, 2, bias=False)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)  # 第一个块可能需要下采样，其后保持步长1
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes  # 更新下一层输入通道数
        return nn.Sequential(*layers)

    def forward(self, x):
        (data_cali, x) = x  # 输入也是一个元组，包含校准标记和实际数据
        batch_size = x.size(0)
        if data_cali[0]:
            x = self.cali(x)  # 如果开启校准，则先经过校准网络

        out = F.relu(self.bn1(self.conv1(x)))  # 第一层卷积 + BN + ReLU
        out = self.layer1(out)  # 第一组残差层
        out = self.layer2(out)  # 第二组残差层，通常会下采样
        out = self.layer3(out)  # 第三组残差层
        out = self.layer4(out)  # 第四组残差层
        out = F.avg_pool2d(out, 4)  # 全局平均池化，最终变成 512x1x1
        out = out.view(batch_size, -1)  # 展平成 (batch_size, 512)

        pos = self.fc_pos(out)  # 位置回归
        ori1 = self.fc_ori1(out)
        ori1 = F.normalize(ori1, p=2, dim=1)  # 归一化向量，保证长度为1
        ori2 = self.fc_ori2(out)
        ori2 = F.normalize(ori2, p=2, dim=1)
        ori3 = self.fc_ori3(out)
        ori3 = F.normalize(ori3, p=2, dim=1)
        ori = torch.cat((ori1, ori2, ori3), 1)  # 拼接成6维方向输出
        return pos, ori


class BasicBlock2(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock2, self).__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet2(nn.Module):
    def __init__(self, block, num_blocks, freeze_bn=False):
        super(ResNet2, self).__init__()
        self.in_planes = 64
        self.feat_out = 256  # 最终全连接层输入特征维度
        self.freeze_bn = freeze_bn  # 是否冻结 BatchNorm 层

        # data calibration: 这是一个简单的去噪自编码器结构
        self.dae = torch.nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(32, 3, kernel_size=1, bias=False),
        )
        self.ae_loss = 0  # 记录自编码器的重建损失

        # backbone: ResNet 风格的卷积特征提取器
        self.conv1 = nn.Conv2d(3, 64, kernel_size=1,
                               stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)

        # head: 最终输出位置、方向和一个额外的 bt 值
        self.fc_pos = torch.nn.Linear(self.feat_out, 3, bias=False)
        self.fc_ori1 = torch.nn.Linear(self.feat_out, 2, bias=False)
        self.fc_ori2 = torch.nn.Linear(self.feat_out, 2, bias=False)
        self.fc_ori3 = torch.nn.Linear(self.feat_out, 2, bias=False)
        self.fc_bt = torch.nn.Linear(self.feat_out, 1, bias=False)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        (data_cali, x) = x
        batch_size = x.size(0)
        if data_cali[0]:
            x_hat = self.dae(x)  # 使用自编码器重建输入图像
            self.ae_loss = F.mse_loss(x, x_hat)  # 计算重建损失
        else:
            x_hat = x

        out = F.relu(self.bn1(self.conv1(x_hat)))  # 64通道特征图
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(out, 2)  # 平均池化，缩小空间尺寸
        out = out.view(batch_size, -1)  # 展平为 (batch_size, 256)

        pos = self.fc_pos(out)  # 位置预测
        ori1 = self.fc_ori1(out)
        ori1 = F.normalize(ori1, p=2, dim=1)  # 归一化方向向量
        ori2 = self.fc_ori2(out)
        ori2 = F.normalize(ori2, p=2, dim=1)
        ori3 = self.fc_ori3(out)
        ori3 = F.normalize(ori3, p=2, dim=1)
        ori = torch.cat((ori1, ori2, ori3), 1)
        bt = self.fc_bt(out)  # 额外的 bt 输出
        return pos, ori, bt

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_bn:
            self.bn1.eval()  # 如果冻结 BN，则保持第一层 BN 为评估状态
            for m in self.layer1.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
            for m in self.layer2.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
            for m in self.layer3.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()


class BasicBlock3(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock3, self).__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet3(nn.Module):
    def __init__(self, block, num_blocks, freeze_bn=False):
        super(ResNet3, self).__init__()
        self.in_planes = 64
        self.feat_out = 256
        self.freeze_bn = freeze_bn

        # data calibration: 另一种自编码器结构，输入和输出尺寸相同
        self.dae = torch.nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(32, 3, kernel_size=3, padding=1, bias=False),
        )
        self.ae_out = 0  # 存储自编码器输出结果

        # backbone: 3 层残差网络，用于提取特征
        self.conv1 = nn.Conv2d(3, 64, kernel_size=1,
                               stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)      # 32*5*5 特征图
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)     # 下采样到 64*3*3
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)     # 下采样到 128*2*2

        # head: 输出层，返回位置、方向和 bt 值
        self.fc_pos = torch.nn.Linear(self.feat_out, 3, bias=True)
        self.fc_ori1 = torch.nn.Linear(self.feat_out, 2, bias=True)
        self.fc_ori2 = torch.nn.Linear(self.feat_out, 2, bias=True)
        self.fc_ori3 = torch.nn.Linear(self.feat_out, 2, bias=True)
        self.fc_bt = torch.nn.Linear(self.feat_out, 1, bias=True)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        (data_cali, x) = x
        batch_size = x.size(0)
        if data_cali[0]:
            x_hat = self.dae(x)  # 通过自编码器得到校准后的图像
            self.ae_out = x_hat  # 保存重建结果
        else:
            x_hat = x

        out = F.relu(self.bn1(self.conv1(x_hat)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(out, 2)  # 池化到 1x1 空间尺寸
        out = out.view(batch_size, -1)  # 展平为 (batch_size, 256)

        pos = self.fc_pos(out)
        ori1 = self.fc_ori1(out)
        ori1 = F.normalize(ori1, p=2, dim=1)
        ori2 = self.fc_ori2(out)
        ori2 = F.normalize(ori2, p=2, dim=1)
        ori3 = self.fc_ori3(out)
        ori3 = F.normalize(ori3, p=2, dim=1)
        ori = torch.cat((ori1, ori2, ori3), 1)
        bt = self.fc_bt(out)
        return pos, ori, bt

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_bn:
            self.bn1.eval()  # 冻结第一层 BN
            for m in self.layer1.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()  # 冻结 layer1 中的所有 BN
            for m in self.layer2.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
            for m in self.layer3.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()


class MagneticLSTMTracker(nn.Module):
    def __init__(self, block=BasicBlock3, num_blocks=[2, 2, 2], freeze_bn=False, seq_len=5):
        """
        基于 ResNet 特征提取和 LSTM 时序记忆的对置磁体追踪网络
        seq_len: 滑动窗口的长度，决定网络往回看的帧数
        """
        super(MagneticLSTMTracker, self).__init__()
        self.in_planes = 64
        self.feat_out = 256  # 空间特征向量维度
        self.hidden_dim = 128  # LSTM 隐状态维度
        self.freeze_bn = freeze_bn

        # 1. 空间特征提取器，使用与 ResNet3 类似的卷积结构
        self.dae = torch.nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(32, 3, kernel_size=3, padding=1, bias=False),
        )

        self.conv1 = nn.Conv2d(3, 64, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)

        # 2. 时序记忆处理器，使用双层 LSTM 来融合连续帧的特征
        self.lstm = nn.LSTM(input_size=self.feat_out, hidden_size=self.hidden_dim,
                            num_layers=2, batch_first=True)

        # 3. 最终的回归头，仅用 LSTM 最后一帧的输出做预测
        self.fc_pos = torch.nn.Linear(self.hidden_dim, 3, bias=True)
        self.fc_ori1 = torch.nn.Linear(self.hidden_dim, 2, bias=True)
        self.fc_ori2 = torch.nn.Linear(self.hidden_dim, 2, bias=True)
        self.fc_ori3 = torch.nn.Linear(self.hidden_dim, 2, bias=True)
        self.fc_bt = torch.nn.Linear(self.hidden_dim, 1, bias=True)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        # 输入 x 可能是包含校准标记的元组，也可能只是图像张量
        if isinstance(x, tuple):
            data_cali, x = x
        else:
            data_cali = [False]

        batch_size, seq_len, c, h, w = x.size()  # 形状为 (batch, seq_len, 3, H, W)

        # 将批次和时间两个维度合并，用卷积网络逐帧提取特征
        x_flat = x.view(batch_size * seq_len, c, h, w)

        if data_cali[0]:
            x_hat = self.dae(x_flat)  # 校准自编码器
        else:
            x_hat = x_flat

        out = F.relu(self.bn1(self.conv1(x_hat)))  # ResNet 第一层
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.avg_pool2d(out, 2)  # 256 x 1 x 1
        out = out.view(batch_size * seq_len, -1)  # 形状为 (batch*seq, 256)

        lstm_in = out.view(batch_size, seq_len, -1)  # 重构为 (batch, seq, 256)
        lstm_out, (h_n, c_n) = self.lstm(lstm_in)  # LSTM 处理时间序列

        last_step_out = lstm_out[:, -1, :]  # 取最后一个时间步的输出

        pos = self.fc_pos(last_step_out)  # 位置预测
        ori1 = self.fc_ori1(last_step_out)
        ori1 = F.normalize(ori1, p=2, dim=1)  # 归一化方向向量
        ori2 = self.fc_ori2(last_step_out)
        ori2 = F.normalize(ori2, p=2, dim=1)
        ori3 = self.fc_ori3(last_step_out)
        ori3 = F.normalize(ori3, p=2, dim=1)
        ori = torch.cat((ori1, ori2, ori3), 1)
        bt = self.fc_bt(last_step_out)  # 额外产生一个 bt 值

        return pos, ori, bt

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_bn:
            self.bn1.eval()
            for m in self.layer1.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
            for m in self.layer2.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
            for m in self.layer3.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()


def ResNet18():
    return ResNet(BasicBlock, [2, 2, 2, 2])  # 生成一个类似于 ResNet-18 的模型结构


def ResNet12(freeze_bn=False):
    return ResNet2(BasicBlock2, [2, 2, 2], freeze_bn)  # 生成一个较小的 ResNet2 模型


def ResNet10(freeze_bn=False):
    return ResNet3(BasicBlock3, [2, 2, 2], freeze_bn)  # 生成一个更小的 ResNet3 模型


if __name__ == "__main__":  # 只有直接运行该文件时才会执行下面内容
    model = ResNet10()  # 创建一个 ResNet10 实例
    print(model)  # 打印模型结构

    input = torch.ones((1, 3, 5, 5))  # 创建一个全1的测试输入
    cali = torch.tensor([True])  # 表示需要校准
    model2 = CNNModel6D()  # 创建 CNNModel6D 实例
    model2((cali, input))  # 用模型处理测试输入
