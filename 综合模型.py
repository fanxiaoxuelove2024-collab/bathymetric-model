import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import seaborn as sns


# 显示中文
plt.rcParams['font.family'] = 'SimHei'
plt.rcParams['axes.unicode_minus'] = False

# 设置英文为新罗马字体
plt.rcParams['font.serif'] = 'Arial'

# 加载数据
train_data = pd.read_csv("xunlian.csv")
test_data = pd.read_csv("yanzheng.csv")

def engineer_features(df):
    # 基本特征
    df['NDWI'] = (df['Band_3'] - df['Band_4']) / (df['Band_3'] + df['Band_4'])
    df['Band_ratio_1_2'] = df['Band_1'] / df['Band_2']
    df['Band_ratio_3_4'] = df['Band_3'] / df['Band_4']
    
    # 地理特征
    df['Lon_Lat_interaction'] = df['Longitude'] * df['Latitude']
    df['Distance_from_origin'] = np.sqrt(df['Longitude']**2 + df['Latitude']**2)
    
    # 波段组合
    df['Band_sum'] = df['Band_1'] + df['Band_2'] + df['Band_3'] + df['Band_4']
    df['Band_mean'] = df['Band_sum'] / 4
    df['Band_std'] = df[['Band_1', 'Band_2', 'Band_3', 'Band_4']].std(axis=1)
    
    # 非线性变换
    for band in ['Band_1', 'Band_2', 'Band_3', 'Band_4']:
        df[f'{band}_log'] = np.log1p(df[band])
        df[f'{band}_squared'] = df[band] ** 2
    
    return df

# 特征工程
X = engineer_features(train_data.drop(['depth'], axis=1))
y = train_data['depth']

# 分割数据
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 标准化特征
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 定义随机森林模型
rf_model = RandomForestRegressor(random_state=42)

# 定义超参数网格
param_grid = {
    'n_estimators': [100, 200, 300, 400, 500],
    'max_depth': [None, 10, 20, 30, 40, 50],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['auto', 'sqrt', 'log2']
}

# 使用随机搜索进行超参数调优
random_search = RandomizedSearchCV(estimator=rf_model, param_distributions=param_grid, 
                                   n_iter=100, cv=5, verbose=2, random_state=42, n_jobs=-1)
random_search.fit(X_train_scaled, y_train)

# 获取最佳模型
best_rf_model = random_search.best_estimator_

# 在测试集上评估模型
y_pred = best_rf_model.predict(X_test_scaled)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("Random Forest Model Performance:")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R2 Score: {r2:.2f}")

# 特征重要性分析
importances = permutation_importance(best_rf_model, X_test_scaled, y_test, n_repeats=10, random_state=42)
feature_imp = pd.DataFrame({'feature': X.columns, 'importance': importances.importances_mean})
feature_imp = feature_imp.sort_values('importance', ascending=False)

custom_top20_labels = [
    'lat',
    'lon',
    '√(lat²+lon²)',
    'lon/lat',
    'Band3/Band4',
    'NDWI',
    'Band3',
    'log(Band3)',
    'Band3²',
    'Band1/Band2',
    'Band4²',
    'Band4',
    'Band2',
    'Std(Band)',
    'log(Band2)',
    'Band2²',
    'log(Band4)',
    'Mean(Band)',
    'Sum(Band)',
    'Band1'
]

top20_feature_imp = feature_imp.head(20).copy()
top20_feature_imp['display_feature'] = custom_top20_labels[:len(top20_feature_imp)]

# 可视化特征重要性
plt.figure(figsize=(12, 8))
ax = sns.barplot(
    x='importance',
    y='display_feature',
    data=top20_feature_imp,
    palette=sns.color_palette('crest', n_colors=min(20, len(top20_feature_imp)))
)

font_cfg = {'family': 'Times New Roman', 'size': 16, 'weight': 'bold'}
ax.set_title('Top 20 Feature Importances', fontdict=font_cfg)
ax.set_xlabel('Importance', fontdict=font_cfg)
ax.set_ylabel('Feature', fontdict=font_cfg)

# 设置刻度字体样式
for tick_label in ax.get_xticklabels() + ax.get_yticklabels():
    tick_label.set_fontname('Times New Roman')
    tick_label.set_fontsize(16)
    tick_label.set_fontweight('bold')

# 设置边框线宽
for spine in ax.spines.values():
    spine.set_linewidth(1.5)

plt.tight_layout()
feature_plot_file = "新模型_特征重要性.jpg"
plt.savefig(feature_plot_file, dpi=600)
print(f"Feature importance figure saved to {feature_plot_file}")
plt.show()

# 在完整测试集上进行预测
X_test_full = engineer_features(test_data.drop(['depth'], axis=1))
X_test_full_scaled = scaler.transform(X_test_full)
y_pred_full = best_rf_model.predict(X_test_full_scaled)

# 读取现有的 result2.csv 文件
result2_data = pd.read_csv('result2.csv')

# 确保 result2.csv 的行数与预测结果的数量相同
if len(result2_data) != len(y_pred_full):
    raise ValueError("预测结果的数量与 result2.csv 中的行数不匹配")

# 将预测结果添加为新列
result2_data['random_forest_depth'] = y_pred_full

# 保存为新的结果文件（不覆盖原始 result2.csv）
result_output_file = 'result2_with_random_forest_depth.csv'
result2_data.to_csv(result_output_file, index=False)
print(f"Predictions added and saved to {result_output_file} as 'random_forest_depth' column")

# 输出最佳参数
print("\nBest Random Forest Parameters:")
for param, value in best_rf_model.get_params().items():
    print(f"{param}: {value}")