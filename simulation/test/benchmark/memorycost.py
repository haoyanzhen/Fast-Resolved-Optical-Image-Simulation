import numpy as np
import matplotlib.pyplot as plt
import torch
import sys
sys.path.append('/home/haoyanzhen/work/crowdedfield')
sys.path.append('e:\work\crowdedfield')
from simulation.optics import TelescopeOptics
from simulation.object import Star, Mockobject, StarList, StarBatch
from simulation._utils import Stamp, standard_flux
from detection._utils import totalflux2mag, imshow_residual_matrix
import math
import time
from typing import List, Dict, Tuple



def plot_memory_comparison():
    """绘制每星内存消耗对比图。根据运行时的记录，5000星的taylor-cuda，fft-cuda，erf-cuda的内存占用分别为大概2228MB，67234MB，532MB"""
    # 内存消耗数据（单位：MB）
    memory_data = {'taylor-cuda': 2228, 'fft-cuda': 67234, 'erf-cuda': 532}
    n_stars = 5000
    
    # 计算每星内存消耗（MB/star）
    memory_per_star = {k: v/n_stars for k, v in memory_data.items()}
    
    # 按每星内存排序
    sorted_items = sorted(memory_per_star.items(), key=lambda x: x[1], reverse=True)
    labels = [item[0] for item in sorted_items]
    values = [item[1] for item in sorted_items]
    
    # 创建图表
    fig, ax = plt.subplots(figsize=(10, 6))
    # colors = ['red', 'orange', 'green']
    bars = ax.barh(labels, values, alpha=0.8, height=0.6)
    
    # 设置图表属性
    ax.set_xlabel('Memory per Star (MB/star)')
    ax.set_title(f'Memory Consumption per Star')
    ax.grid(True, alpha=0.3, axis='x')
    
    # 添加数值标签
    max_val = max(values)
    for bar, value in zip(bars, values):
        width = bar.get_width()
        if width > max_val * 0.7:
            ax.text(width*0.98, bar.get_y()+bar.get_height()/2.,
                   f'{value:.3f} MB/star', va='center', ha='right', fontsize=10,)
        else:
            ax.text(width*1.02, bar.get_y()+bar.get_height()/2.,
                   f'{value:.3f} MB/star', va='center', fontsize=10)
    
    plt.tight_layout()
    plt.show()
    
    # 打印简要分析
    print(f"\n每星内存消耗对比 ({n_stars:,} stars):")
    for method, mem in memory_per_star.items():
        print(f"  {method}: {mem:.3f} MB/star")

if __name__ == '__main__':
    # 运行内存对比
    plot_memory_comparison()
