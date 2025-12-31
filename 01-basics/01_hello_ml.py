"""
机器学习入门：第一个程序
从最简单的线性回归开始，理解机器学习的基本流程
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 设置中文字体（macOS）
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

def generate_sample_data():
    """
    生成示例数据：y = 2x + 1 + 噪声
    这是最简单的线性关系
    """
    np.random.seed(42)
    X = np.random.rand(100, 1) * 10  # 0-10之间的随机数
    y = 2 * X.flatten() + 1 + np.random.randn(100) * 2  # 线性关系 + 噪声
    return X, y

def train_linear_model(X, y):
    """
    训练线性回归模型
    """
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # 创建并训练模型
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    # 预测
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    # 评估
    train_mse = mean_squared_error(y_train, y_train_pred)
    test_mse = mean_squared_error(y_test, y_test_pred)
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    print("=" * 50)
    print("线性回归模型训练结果")
    print("=" * 50)
    print(f"模型参数：")
    print(f"  斜率 (权重): {model.coef_[0]:.4f}")
    print(f"  截距 (偏置): {model.intercept_:.4f}")
    print(f"\n训练集评估：")
    print(f"  均方误差 (MSE): {train_mse:.4f}")
    print(f"  决定系数 (R²): {train_r2:.4f}")
    print(f"\n测试集评估：")
    print(f"  均方误差 (MSE): {test_mse:.4f}")
    print(f"  决定系数 (R²): {test_r2:.4f}")
    print("=" * 50)
    
    return model, X_train, X_test, y_train, y_test, y_train_pred, y_test_pred

def visualize_results(X, y, X_train, X_test, y_train, y_test, 
                     y_train_pred, y_test_pred, model):
    """
    可视化结果
    """
    plt.figure(figsize=(12, 5))
    
    # 左图：训练集
    plt.subplot(1, 2, 1)
    plt.scatter(X_train, y_train, alpha=0.6, label='训练数据', color='blue')
    plt.scatter(X_test, y_test, alpha=0.6, label='测试数据', color='green')
    
    # 绘制拟合直线
    X_line = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
    y_line = model.predict(X_line)
    plt.plot(X_line, y_line, 'r-', linewidth=2, label='拟合直线')
    
    plt.xlabel('X (特征)')
    plt.ylabel('y (目标)')
    plt.title('线性回归：数据与拟合')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 右图：预测 vs 真实值
    plt.subplot(1, 2, 2)
    plt.scatter(y_train, y_train_pred, alpha=0.6, label='训练集', color='blue')
    plt.scatter(y_test, y_test_pred, alpha=0.6, label='测试集', color='green')
    
    # 绘制理想线（y=x）
    min_val = min(min(y_train), min(y_test))
    max_val = max(max(y_train), max(y_test))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='理想预测')
    
    plt.xlabel('真实值')
    plt.ylabel('预测值')
    plt.title('预测值 vs 真实值')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 获取脚本所在目录，确保图片保存在正确位置
    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(script_dir, 'linear_regression_result.png')
    
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n图表已保存到: {output_path}")
    plt.show()

def main():
    """
    主函数：演示机器学习的基本流程
    """
    print("=" * 50)
    print("机器学习入门：第一个线性回归程序")
    print("=" * 50)
    print("\n步骤1: 生成示例数据")
    X, y = generate_sample_data()
    print(f"  数据形状: X={X.shape}, y={y.shape}")
    print(f"  X范围: [{X.min():.2f}, {X.max():.2f}]")
    print(f"  y范围: [{y.min():.2f}, {y.max():.2f}]")
    
    print("\n步骤2: 训练模型")
    model, X_train, X_test, y_train, y_test, y_train_pred, y_test_pred = train_linear_model(X, y)
    
    print("\n步骤3: 可视化结果")
    visualize_results(X, y, X_train, X_test, y_train, y_test, 
                     y_train_pred, y_test_pred, model)
    
    print("\n" + "=" * 50)
    print("学习要点：")
    print("1. 机器学习的基本流程：数据 → 训练 → 评估 → 预测")
    print("2. 线性回归是最简单的监督学习算法")
    print("3. 模型学习的是特征(X)和目标(y)之间的关系")
    print("4. 测试集用于评估模型的泛化能力")
    print("=" * 50)

if __name__ == "__main__":
    main()

