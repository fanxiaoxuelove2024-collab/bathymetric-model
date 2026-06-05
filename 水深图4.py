#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar  4 14:46:44 2026

@author: wuzhenghan
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import geopandas as gpd
from matplotlib.colors import LinearSegmentedColormap
from scipy.interpolate import griddata
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from shapely.vectorized import contains
from matplotlib.ticker import MaxNLocator

# 1. 基础配置
plt.rcParams['font.family'] = 'Times New Roman'
BASE_FONT_SIZE = 30 

# 自定义色带 (0-20m)
colors = [(0, 0, 0.4), (0, 0.2, 0.6), (0, 0.8, 1), (1, 1, 0), (1, 0.5, 0), (0.6, 0, 0)]
cmap = LinearSegmentedColormap.from_list('Bathymetry_20m', colors, N=256)

# 加载边界
mask_shp = gpd.read_file('qionghai.shp')
if mask_shp.crs != "EPSG:4326":
    mask_shp = mask_shp.to_crs("EPSG:4326")

def draw_final_panel(ax, data, column, title, label, vmin, vmax):
    # 设定地图范围
    bounds = mask_shp.total_bounds
    ax.set_extent([bounds[0]-0.005, bounds[2]+0.005, bounds[1]-0.005, bounds[3]+0.005], crs=ccrs.PlateCarree())
    
    # 准备数据并插值
    valid_data = data.dropna(subset=[column, 'Longitude', 'Latitude'])
    xi = np.linspace(bounds[0], bounds[2], 700)
    yi = np.linspace(bounds[1], bounds[3], 700)
    xi, yi = np.meshgrid(xi, yi)
    zi = griddata((valid_data['Longitude'], valid_data['Latitude']), 
                  valid_data[column], (xi, yi), method='linear')
    
    # SHP 裁剪
    poly = mask_shp.geometry.unary_union
    mask = contains(poly, xi, yi)
    zi[~mask] = np.nan
    
    # 绘图
    im = ax.pcolormesh(xi, yi, zi, cmap=cmap, vmin=vmin, vmax=vmax, 
                        transform=ccrs.PlateCarree(), shading='gouraud')
    
    # 绘制边界线
    mask_shp.boundary.plot(ax=ax, color='black', linewidth=2.0, transform=ccrs.PlateCarree())
    
    # 刻度设置
    ax.set_xticks(np.linspace(bounds[0], bounds[2], 3), crs=ccrs.PlateCarree())
    ax.set_yticks(np.linspace(bounds[1], bounds[3], 3), crs=ccrs.PlateCarree())
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    
    lon_formatter = LongitudeFormatter(degree_symbol='°')
    lat_formatter = LatitudeFormatter(degree_symbol='°')
    ax.xaxis.set_major_formatter(lon_formatter)
    ax.yaxis.set_major_formatter(lat_formatter)
    
    ax.tick_params(axis='both', which='major', labelsize=BASE_FONT_SIZE, pad=15)
    
    # 强制渲染并旋转 Y 轴
    plt.draw()
    for tick_label in ax.get_yticklabels():
        tick_label.set_rotation(90)
        tick_label.set_va('center')
    
    # 标题与标签：确保这里的 title 是传入的特定字符串
    ax.set_title(title, fontsize=BASE_FONT_SIZE + 4, weight='bold', pad=25)
    ax.text(0.08, 0.08, label, transform=ax.transAxes, fontsize=BASE_FONT_SIZE + 8, 
            fontweight='bold', va='bottom', ha='left',
            bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    
    return im

# --- 核心修改部分：定义与之前散点图完全一致的模型信息 ---
# 每一项为：(CSV列名, 绘图显示标题)
# 如果你需要绘制 RF 组，使用第一组；如果绘制 XGB 组，使用第二组
models_to_plot = [
    ('random_forest11', 'Random_forest_LonLat Model'),
    ('xgboost_result', 'Xgboost Model'),
    ('xgboost11', 'XGboost_LonLat Model'),   # 此处列名根据您的 result31.csv 实际情况调整
    ('xgboost_depth', 'GS-XGboost Model')  # 此处列名根据您的 result31.csv 实际情况调整
]

labels = ['(a)', '(b)', '(c)', '(d)']

try:
    data = pd.read_csv('result31.csv')
    # 清洗数据
    for col_info in models_to_plot:
        col = col_info[0]
        data[col] = pd.to_numeric(data[col].astype(str).str.replace("'", ""), errors='coerce')
    data['Longitude'] = pd.to_numeric(data['Longitude'], errors='coerce')
    data['Latitude'] = pd.to_numeric(data['Latitude'], errors='coerce')

    v_min, v_max = 0, 20

    # 2x2 布局
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(28, 24), 
                             subplot_kw={'projection': ccrs.PlateCarree()})
    axes = axes.flatten()

    # 循环时直接调用定义的标题
    for i, (col_name, display_title) in enumerate(models_to_plot):
        im = draw_final_panel(axes[i], data, col_name, display_title, labels[i], v_min, v_max)

    # 布局调整
    fig.subplots_adjust(right=0.86, left=0.12, top=0.92, bottom=0.08, wspace=0.45, hspace=0.35)
    
    # 色条
    cbar_ax = fig.add_axes([0.9, 0.25, 0.02, 0.5])
    cbar = fig.colorbar(im, cax=cbar_ax, extend='both')
    cbar.ax.tick_params(labelsize=BASE_FONT_SIZE) 
    cbar.set_label('Depth (m)', weight='bold', fontsize=BASE_FONT_SIZE + 4, labelpad=25)

    # 保存图片
    plt.savefig('bathymetry_comparison-xgboost.jpg', dpi=300, bbox_inches='tight')
    plt.show()

except Exception as e:
    print(f"Error: {e}")
    
    plt.savefig("xgboost-shuishen.jpg", dpi=600)