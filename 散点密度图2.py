#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Mar 13 15:42:41 2026

@author: wuzhenghan
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors, cm
from sklearn.metrics import mean_squared_error, r2_score
from scipy.stats import gaussian_kde
import pandas as pd

# 1. 设置全局绘图字体与样式
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 20
plt.rcParams['font.weight'] = 'bold'
plt.rcParams['axes.labelweight'] = 'bold'
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.unicode_minus'] = False

def get_regression_line(real, pred, data_range=(0, 25)):
    """计算最小二乘回归拟合线"""
    # 移除 NaN 值防止拟合出错
    mask = ~np.isnan(real) & ~np.isnan(pred)
    k, b = np.polyfit(real[mask], pred[mask], 1)
    x_vals = np.array([data_range[0], data_range[1]])
    y_vals = k * x_vals + b
    return x_vals, y_vals

def resolve_column(dataframe, candidates):
    for col in candidates:
        if col in dataframe.columns:
            return col
    raise KeyError(f"未找到可用列，候选列: {candidates}；当前列: {list(dataframe.columns)}")

def plot_density_scatter_2x2_with_labels(data, models_info, output_filename):
    """绘制 2x2 格式的散点密度图并在右下角添加 (a)(b)(c)(d) 标签"""
    fig, axs = plt.subplots(2, 2, figsize=(12, 11), constrained_layout=True)
    axs = axs.flatten()
    
    small_font_size = 20
    title_font_size = 20
    
    # 子图标签列表
    subplot_labels = ['(a)', '(b)', '(c)', '(d)']
    
    # --- 密度计算 ---
    z_list = []
    for col_name, _, _ in models_info:
        real, pred = data['depth'].values, data[col_name].values
        # 预处理：移除无效值
        mask = ~np.isnan(real) & ~np.isnan(pred)
        real_m, pred_m = real[mask], pred[mask]
        
        xy = np.vstack([real_m, pred_m])
        kde = gaussian_kde(xy)(xy)
        z_list.append((mask, kde))
        
    # 固定色度范围 0-0.1，增强低密度可见性
    density_norm = colors.PowerNorm(gamma=0.4, vmin=0.0, vmax=0.1, clip=True)
    
    # --- 循环绘制四个子图 ---
    for i, (col_name, title, ylabel) in enumerate(models_info):
        real = data['depth'].values
        pred = data[col_name].values
        mask, z = z_list[i]

        # 按密度从低到高排序，避免高密度点被覆盖
        real_valid = real[mask]
        pred_valid = pred[mask]
        sort_idx = np.argsort(z)
        real_plot = real_valid[sort_idx]
        pred_plot = pred_valid[sort_idx]
        z_plot = z[sort_idx]
        
        # 仅绘制有效点
        sc = axs[i].scatter(real_plot, pred_plot, marker='o', c=z_plot,
                    edgecolors='black', linewidths=0.15, alpha=0.95,
                    s=36, cmap='turbo',
                    norm=density_norm)
        
        # 绘制 1:1 参考线
        axs[i].plot([0, 25], [0, 25], 'k--', lw=1.5, label='1:1 line')
        
        # 绘制回归拟合线
        x_reg, y_reg = get_regression_line(real, pred, data_range=(0, 25))
        axs[i].plot(x_reg, y_reg, 'r-', lw=2, label='Regression line')
        
        # 设置坐标轴属性
        axs[i].set_xlabel('In-situ depth (m)', fontsize=small_font_size)
        axs[i].set_ylabel(ylabel, fontsize=small_font_size)
        axs[i].set_title(title, fontsize=title_font_size, fontweight='bold')
        axs[i].set_xlim(0, 25)
        axs[i].set_ylim(0, 25)
        axs[i].set_xticks(np.arange(0, 26, 5))
        axs[i].set_yticks(np.arange(0, 26, 5))
        axs[i].tick_params(axis='both', labelsize=small_font_size)
        for spine in axs[i].spines.values():
            spine.set_linewidth(1.5)
        
        # --- 计算并标注统计指标 ---
        r_real, r_pred = real[mask], pred[mask]
        R2 = r2_score(r_real, r_pred)
        MAE = np.mean(np.abs(r_real - r_pred))
        RMSE = np.sqrt(mean_squared_error(r_real, r_pred))
        
        # 防止 MRE 计算时除以 0
        mre_mask = r_real != 0
        MRE = np.mean(np.abs((r_real[mre_mask] - r_pred[mre_mask]) / r_real[mre_mask]))
        
        stats_text = (f'$R^2$ = {R2:.2f}\n'
                      f'MAE = {MAE:.2f} m\n'
                      f'MRE = {MRE:.2f}\n'
                      f'RMSE = {RMSE:.2f} m')
        
        # 在左上角添加统计信息
        axs[i].text(0.05, 0.95, stats_text, transform=axs[i].transAxes,
                    ha='left', va='top', fontsize=small_font_size, 
                    fontweight='bold',
                    bbox=dict(facecolor='white', alpha=0.7, edgecolor='none'))
        
        # --- 核心：在右下角添加 (a)(b)(c)(d) 标签 ---
        axs[i].text(0.95, 0.05, subplot_labels[i], transform=axs[i].transAxes,
                    fontsize=small_font_size, fontweight='bold', ha='right', va='bottom')

    # 添加侧边统一色标
    cbar = fig.colorbar(cm.ScalarMappable(norm=density_norm, cmap="turbo"),
                        ax=axs, orientation='vertical', aspect=40, pad=0.02)
    cbar.set_label('Point Density', fontsize=small_font_size, fontweight='bold')
    cbar.ax.tick_params(labelsize=small_font_size)
    cbar.set_ticks(np.arange(0.0, 0.1001, 0.02))
    cbar.outline.set_linewidth(1.5)
    
    # 导出 600 DPI 高清图
    plt.savefig(output_filename, dpi=600, bbox_inches='tight')
    plt.show()
    print(f"图像已成功导出至: {output_filename}")

# ================= 脚本执行部分 =================

# 1. 模拟读取数据 (请确保你的目录下有 result2.csv)
try:
    df = pd.read_csv('result2.csv')

    stumpf_col = resolve_column(df, ['stumpf', 'Stumpf'])
    loglinear_col = resolve_column(df, ['log-linear', 'Log-linear'])
    rf_col = resolve_column(df, ['random_forest', 'Random_Forest'])
    rf_depth_col = resolve_column(df, ['random_forest_depth', 'SS_Random_Forest'])
    rf_lonlat_col = resolve_column(df, ['random_forest11', 'Random_Forest11'])
    xgb_col = resolve_column(df, ['xgboost', 'catboost11', 'Catboost'])
    xgb_lonlat_col = resolve_column(df, ['xgboost11', 'catboost_final', 'SS-CatBoost'])
    xgb_depth_col = resolve_column(df, ['xgb_depth', 'SS-CatBoost', 'catboost_final'])
    
    # 2. 定义两组画图配置
    group1_models = [
        (stumpf_col, 'Stumpf', 'Stumpf (m)'),
        (loglinear_col, 'Log-Linear', 'Log-Linear (m)'),
        (rf_col, 'Random Forest', 'Random Forest (m)'),
        (rf_depth_col, 'GS-RF', 'GS-RF (m)')
    ]

    group2_models = [
        (rf_lonlat_col, 'RF_LonLat', 'LonLat (m)'),
        (xgb_col, 'XGboost', 'XGboost (m)'),
        (xgb_lonlat_col, 'XGboost_LonLat', 'XGboost_LonLat (m)'),
        (xgb_depth_col, 'GS-XGboost', 'GS-XGboost (m)')
    ]

    # 3. 执行绘图
    plot_density_scatter_2x2_with_labels(df, group1_models, 'labeled_scatter_density_RF_group.jpg')
    plot_density_scatter_2x2_with_labels(df, group2_models, 'labeled_scatter_density_XGB_group.jpg')

except FileNotFoundError:
    print("错误：未找到 result2.csv 文件，请检查路径。")