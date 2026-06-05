import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import matplotlib

# 设置字体为Arial
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False

# 载入数据
df = pd.read_csv('result2.csv')

# 计算残差误差
df['residual_stumpf'] = df['depth'] - df['stumpf']
df['residual_log-linear'] = df['depth'] - df['log-linear']
df['residual_Random_Forest'] = df['depth'] - df['random_forest']
df['residual_GS-XRF'] = df['depth'] - df['random_forest_depth']

# 定义直方图的bins
bins_range = np.linspace(-10, 10, 100)

# 创建图形
plt.figure(figsize=(8, 6))

# 绘制直方图
plt.hist(df['residual_stumpf'], bins=bins_range, alpha=1, color='#90C2E7', edgecolor='grey', linewidth=0.3, label='Stumpf Model')
plt.hist(df['residual_log-linear'], bins=bins_range, alpha=1, color='#DACC3E', edgecolor='grey', linewidth=0.3, label='Log-Linear Model')
plt.hist(df['residual_Random_Forest'], bins=bins_range, alpha=1, color='#307473', edgecolor='grey', linewidth=0.3, label='Random Forest Model')
plt.hist(df['residual_GS-XRF'], bins=bins_range, alpha=1, color='#DD614A', edgecolor='grey', linewidth=0.3, label='GS-XRF Model')

# 设置坐标轴范围和刻度
plt.xlim(-10, 10)
plt.ylim(0, 300)
plt.xticks(np.arange(-10, 15, 5), fontsize=12)
plt.yticks(np.arange(0, 301, 50), fontsize=12)

# 添加标签
plt.xlabel('Residual error (m)', fontsize=14, fontweight='bold')
plt.ylabel('Pixel count', fontsize=14, fontweight='bold')

# 自定义图例
legend = plt.legend(fontsize=12, loc='upper left', bbox_to_anchor=(0.02, 1), frameon=False)
for text in legend.get_texts():
    text.set_fontweight('bold')

# 移除网格
plt.grid(False)

# 调整布局并保存
plt.tight_layout()
plt.savefig('residual_histogram.png', dpi=600, bbox_inches='tight')

# 显示图形
plt.show()