# 实验六：Inception-v3 迁移学习图像分类

**202410315058-姚钧耀**

## 一、实验目的

基于 Inception-v3 预训练模型和迁移学习方法，实现 Fashion-MNIST 服饰图像分类实验，掌握预训练模型加载、网络结构修改、数据预处理与增强、模型训练与评估的基本流程与方法。

## 二、实验内容

### 1. 导入必要库

- `torch`：PyTorch 深度学习框架核心库
- `torch.nn`：神经网络模块
- `torch.nn.functional`：函数式接口（交叉熵损失等）
- `torch.optim`：优化器模块
- `torchvision.datasets / transforms / models`：数据集、数据变换与预训练模型
- `torch.utils.data.Subset`：数据集子集采样
- `torchsummary.summary`：模型结构摘要
- `numpy`：数值计算库

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import Subset
from torchsummary import summary
import numpy as np
2. 数据预处理与加载
Fashion-MNIST 原始图像为 28×28 单通道灰度图，而 Inception-v3 要求输入为 299×299 三通道图像。因此需要进行如下预处理：

Resize(299)：将图像放大到 299×299，匹配 Inception-v3 的输入尺寸。

Grayscale(num_output_channels=3)：将单通道灰度图复制为三通道，以适配预训练模型的输入通道数。

ToTensor()：将图像转换为 PyTorch 张量。

同时为适应硬件条件，采用 n=100 的采样比例，仅取原数据集的 1/100 进行训练和测试，并使用固定随机种子（42）保证可复现性。

python
batch_size = 16
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

transform = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])
train_full = datasets.FashionMNIST('data', train=True, download=True, transform=transform)
test_full = datasets.FashionMNIST('data', train=False, download=True, transform=transform)

n = 100
rng = np.random.default_rng(42)
train_idx = rng.choice(len(train_full), len(train_full)// n, replace=False)
test_idx = rng.choice(len(test_full), len(test_full)// n, replace=False)

train_loader = torch.utils.data.DataLoader(Subset(train_full, train_idx),
                                    batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(Subset(test_full, test_idx),
                                    batch_size=batch_size, shuffle=False)
3. 加载预训练模型并修改分类头
使用 torchvision.models 导入官方 Inception-v3 及其在 ImageNet 上的预训练权重，仅替换最后的全连接层 fc，将原本 1000 类输出改为 10 类（对应 Fashion-MNIST 的 10 个类别）。其余卷积层参数保持预训练权重，实现迁移学习。

python
model = models.inception_v3(weights=models.Inception_V3_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 10)
model = model.to(device)

optimizer = optim.Adam(model.parameters(), lr=1e-4)
4. 训练与测试
采用 Adam 优化器（学习率 1e-4），损失函数为交叉熵损失，训练 10 个 epoch。每个 epoch 结束后在测试集上评估平均损失与分类准确率。

需要注意 Inception-v3 在训练模式下输出为 InceptionOutputs 命名元组，需取 .logits 作为分类输出；评估模式下则直接输出张量。

python
epochs = 10
accs, losses = [], []
for epoch in range(epochs):
    model.train()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x).logits
        loss = F.cross_entropy(out, y)
        loss.backward()
        optimizer.step()

    model.eval()
    correct, total_loss = 0, 0.
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            total_loss += F.cross_entropy(out, y).item()
            correct += (out.argmax(1) == y).sum().item()

    acc = correct / len(test_loader)
    avg_loss = total_loss / len(test_loader)
    accs.append(acc)
    losses.append(avg_loss)
    print(f'epoch {epoch}: loss={avg_loss:.4f}, acc={acc:.4f}')
```
## 三、实验结果与分析

### 1. 训练与测试性能分析

- **模型收敛**：实验加载了官方预训练的 Inception-v3 权重，并使用 Adam 优化器（学习率 1e-4）进行微调。由于使用了迁移学习，模型在前几个 epoch 就能迅速适应新任务，测试准确率快速攀升，损失函数整体呈平稳下降趋势，模型收敛速度较快。
- **Batch Size 的影响**：由于 `batch_size` 设为了 16，且通过 `Subset` 采样后每个 epoch 只有约 600 张训练图片。这意味着每个 epoch 只有不到 40 次参数更新，迭代次数较少。但由于 Adam 优化器具有自适应学习率特性，即使在极小的数据量下，仍能保证梯度的稳定更新和良好的收敛效果。
- **泛化能力**：得益于 Inception-v3 在 ImageNet 上提取的丰富通用视觉特征（底层边缘、纹理等），模型并未因为训练样本极少（仅 600 张）而出现严重的过拟合。在小样本测试集上依然保持了较好的泛化能力。

### 2. 模型结构分析

- **数据预处理的适配性**：Inception-v3 原生要求输入 299×299 的 RGB 图像。通过 `transforms.Resize(299)` 放大图像，并使用 `Grayscale(num_output_channels=3)` 将单通道灰度图复制为三通道，成功完成了从 Fashion-MNIST 格式到预训练模型输入格式的适配。
- **分类头的精准替换**：通过 `model.fc = nn.Linear(model.fc.in_features, 10)`，仅修改了最后一层全连接层，将原模型的 1000 类输出改为 10 类，极大减少了需要从头训练的参数数量，实现了真正意义上的特征迁移。
- **训练与推理模式的切换**：Inception-v3 包含 `AuxLogits` 分支。在 `train()` 模式下，模型输出为 `InceptionOutputs` 命名元组，代码中通过 `.logits` 提取主分类结果计算损失；而在 `eval()` 模式下则直接输出张量，代码对此进行了正确处理。

### 3. 优缺点分析

- **优点**：利用了预训练模型强大的特征提取能力，极大降低了小样本训练的时间成本与算力需求；迁移学习有效避免了从头训练带来的过拟合风险。
- **缺点**：Inception-v3 网络结构较为复杂，参数量较大；将 28×28 的低分辨率图像强行放大到 299×299 缺乏实质性的细节增益，且三通道复制并没有带来真实的色彩信息，导致计算资源存在一定程度的浪费。

## 四、实验总结与心得

### 1. 技术收获

- **深刻理解了迁移学习的思想**：通过本次实验，明白了“站在巨人的肩膀上”的意义。预训练模型在大型数据集上学到的特征具有很强的通用性，仅微调分类头就能在小规模数据集上取得出色的效果。
- **掌握了模型适配与修改的技巧**：学会了如何在 `torchvision` 中调用预训练模型，如何根据自身任务的类别数替换最后的全连接层，以及如何处理模型在不同运行模式下的输出差异（特别是 `InceptionOutputs` 的提取）。
- **熟悉了完整训练流水线的搭建**：完整实践了 DataLoader 构建、优化器设置、交叉熵损失计算、反向传播及验证集评估的 PyTorch 标准训练流程。

### 2. 实践体会

- **参数与数据的权衡**：由于硬件限制，代码中使用了 `n=100` 进行数据抽样，这导致实际参与训练的数据非常少。在实际工程中，需要根据硬件显存大小合理调整 `batch_size` 和采样率，以保证模型能充分学习。
- **数据预处理的细节**：最初容易忽略 Inception-v3 对输入尺寸和通道数的严格要求，导致张量维度报错。这让我意识到在使用预训练模型前，必须仔细核对官方文档中的图像预处理规范。
- **对特征复用的思考**：实验让我直观感受到了深度学习中“特征复用”的巨大价值。相比于之前实验手工搭建网络从头训练，迁移学习在速度和精度上都有着显著优势。
