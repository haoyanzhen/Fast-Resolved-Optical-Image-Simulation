import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import sys
from frois.optics import TelescopeOptics
from frois.object import Star, Mockobject, StarList, StarBatch
from frois._utils import Stamp, standard_flux
import math
import time
from typing import List, Dict, Tuple


def benchmark_batchsize_performance():
    # 测试配置
    test_configs = [
        ('taylor', 'cpu'),
        ('fft', 'cpu'),
        ('erf', 'cpu'),
        ('taylor', 'cuda'),
        ('fft', 'cuda'),
        ('erf', 'cuda'),
    ]
    
    # 过滤掉不可用的设备
    available_configs = []
    for method, device in test_configs:
        if device == 'cuda' and not torch.cuda.is_available():
            print(f"跳过 {method}-{device}，CUDA不可用")
            continue
        available_configs.append((method, device))
    
    # 测试不同的星数
    n_list_values = [1, 10, 100, 1000, 5000]
    n_runs = 100  # 每个配置运行次数
    
    # 存储结果
    scaling_results = {}
    
    print("开始测试不同星数下的性能...")
    
    for n_list in n_list_values:
        print(f"\n测试星数: {n_list}")
        
        # 创建测试对象
        stamp = Stamp((16, 16))
        starlist = StarList(torch.rand(n_list, 3) * torch.tensor([*stamp.shape, 8]) + torch.tensor([0, 0, 18]))
        toptic = TelescopeOptics()
        toptic.initial_psf(opts_file=os.environ.get("FROIS_PSF_FIT"))
        
        for method, device in available_configs:
            config_name = f"{method}-{device}"
            
            if config_name not in scaling_results:
                scaling_results[config_name] = {'n_list': [], 'times': []}
            
            # 设置设备
            torch.cuda.empty_cache()  # 清空缓存
            torch.set_default_device(device)
            starlist.to(device)
            stamp.to(device)
            toptic.device = device
            toptic.goptsT = toptic.goptsT.to(device)
            is_cuda = (device == 'cuda')
            
            # 预热运行
            for _ in range(20):
                _ = toptic.pixel_integrator_trible(starlist, stamp, method=method)
            
            if is_cuda:
                torch.cuda.synchronize()  # 确保预热任务全部完成

            # 执行测试
            times = []
            for i in range(n_runs):
                if is_cuda:
                    # GPU 计时
                    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    starter.record()
                    _ = toptic.pixel_integrator_trible(starlist, stamp, method=method, output_value=True)
                    ender.record()
                    torch.cuda.synchronize()  # 强制同步
                    elapsed = starter.elapsed_time(ender)
                    times.append(elapsed / n_list)  # 每星平均时间

                else:
                    # CPU 计时
                    start_time = time.perf_counter()
                    _ = toptic.pixel_integrator_trible(starlist, stamp, method=method, output_value=True)
                    elapsed = (time.perf_counter() - start_time) * 1000   # 转化为ms
                    times.append(elapsed / n_list)
            
            # 计算平均时间
            avg_time = np.mean(times)
            scaling_results[config_name]['n_list'].append(n_list)
            scaling_results[config_name]['times'].append(avg_time)
            
            print(f"  {config_name}: {avg_time:.4f} ms/star")
    return scaling_results
    
def plot_scaling_performance(scaling_results):
    # 绘制趋势图
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 颜色和线型
    colors = {
        'taylor': 'blue',
        'fft': 'green', 
        'erf': 'red'
    }
    
    markers = {
        'cpu': 'o',
        'cuda': 's'
    }
    
    linestyles = {
        'cpu': '--',
        'cuda': '-'
    }
    
    # 绘制每条曲线
    for config_name in sorted(scaling_results.keys()):
        method = config_name.split('-')[0]
        device = config_name.split('-')[1]
        
        n_list = scaling_results[config_name]['n_list']
        times = scaling_results[config_name]['times']
        
        # 排序
        sorted_indices = np.argsort(n_list)
        n_list_sorted = [n_list[i] for i in sorted_indices]
        times_sorted = [times[i] for i in sorted_indices]
        
        # 绘制曲线
        ax.plot(n_list_sorted, times_sorted, 
                color=colors[method], 
                marker=markers[device],
                linestyle=linestyles[device],
                linewidth=2,
                markersize=8,
                label=config_name)
        
        # 添加数据点标签
        for i, (x, y) in enumerate(zip(n_list_sorted, times_sorted)):
            ax.text(x, y, f'{y:.4f}',
                    fontsize=12, ha='center', va='bottom')
    
    # 设置图表属性
    ax.set_xlabel('Number of Stars (n_list)')
    ax.set_ylabel('Time per Star (ms/star)')
    ax.set_title('Performance with different Batchsize')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3, which='major')
    ax.legend(loc='best')
    
    plt.tight_layout()
    plt.show()
    
    # 打印分析结果
    print("\n" + "="*80)
    print("性能缩放分析")
    print("="*80)
    
    for config_name in sorted(scaling_results.keys()):
        n_list = scaling_results[config_name]['n_list']
        times = scaling_results[config_name]['times']
        
        if len(n_list) > 1:
            # 计算从最小到最大的缩放因子
            min_time = min(times)
            max_time = max(times)
            scaling_factor = max_time / min_time if min_time > 0 else 0
            
            print(f"\n{config_name}:")
            print(f"  最小时间: {min_time:.4f} ms/star (n={min(n_list)})")
            print(f"  最大时间: {max_time:.4f} ms/star (n={max(n_list)})")
            print(f"  缩放因子: {scaling_factor:.2f}x")
            
            # 判断缩放特性
            if scaling_factor < 1.5:
                print(f"  特性: 良好的缩放性 (接近恒定时间)")
            elif scaling_factor < 3:
                print(f"  特性: 中等缩放性")
            else:
                print(f"  特性: 较差的缩放性 (时间随星数增加明显)")

    return fig


if __name__ == '__main__':
    # 运行缩放性能测试
    results = benchmark_batchsize_performance()
    fig = plot_scaling_performance(results)
    fig.savefig('benchmark_batchsize_performance.png', dpi=300)
