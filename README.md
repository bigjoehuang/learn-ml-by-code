# AI 学习路径 - 从零开始

## 为什么从机器学习开始？

### 推荐路径：机器学习 → 深度学习 → 神经网络

**原因：**
1. **基础概念理解**：机器学习帮你理解数据、特征、模型、训练等核心概念
2. **数学基础**：线性代数、概率统计、微积分等数学知识会逐步应用
3. **循序渐进**：从简单到复杂，避免一开始就被复杂的神经网络架构困扰
4. **实际应用**：很多实际问题用传统机器学习就能解决，不需要深度学习

## 学习路径规划

### 第一阶段：机器学习基础（2-4周）
- 线性回归
- 逻辑回归
- 决策树
- K-近邻算法
- 支持向量机
- 模型评估与验证

### 第二阶段：进阶机器学习（2-3周）
- 集成学习（随机森林、梯度提升）
- 无监督学习（聚类、降维）
- 特征工程
- 模型调优

### 第三阶段：深度学习入门（3-4周）
- 神经网络基础
- 反向传播算法
- 卷积神经网络（CNN）
- 循环神经网络（RNN）

### 第四阶段：现代深度学习（持续学习）
- Transformer
- 生成模型（GAN、VAE）
- 大语言模型基础

## 环境设置

### 激活虚拟环境

项目已经创建了虚拟环境，你使用的是 **fish shell**，激活命令：

```bash
# 进入项目目录
cd /Users/hjoe/ai-creation/learn-ml

# 激活虚拟环境（fish shell）
source venv/bin/activate.fish
```

激活成功后，命令行前面会显示 `(venv)` 标识。

### 如果还没有虚拟环境

```bash
# 创建虚拟环境
python3 -m venv venv

# 激活虚拟环境（fish shell）
source venv/bin/activate.fish

# 安装依赖
pip install -r requirements.txt
```

### 退出虚拟环境

```bash
deactivate
```

## 学习工具

- **Python**：主要编程语言
- **NumPy**：数值计算
- **Pandas**：数据处理
- **Scikit-learn**：机器学习库
- **Matplotlib/Seaborn**：数据可视化
- **TensorFlow/PyTorch**：深度学习框架（后期）

## 项目结构

```
learn-ml/
├── 01-basics/          # 基础概念和工具
├── 02-supervised/      # 监督学习
├── 03-unsupervised/    # 无监督学习
├── 04-deep-learning/   # 深度学习
├── datasets/           # 数据集
└── utils/             # 工具函数
```

## 快速开始

```bash
# 1. 激活虚拟环境
source venv/bin/activate.fish

# 2. 确认已安装依赖（如果还没安装）
pip install -r requirements.txt

# 3. 运行第一个程序
python 01-basics/01_hello_ml.py
```

## 学习建议

1. **动手实践**：每学一个算法，都要写代码实现
2. **理解原理**：不要只调库，要理解算法背后的数学原理
3. **做项目**：用真实数据集做项目，巩固知识
4. **循序渐进**：不要急于求成，扎实掌握每个阶段

