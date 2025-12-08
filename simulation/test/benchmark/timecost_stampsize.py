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
import pickle

def benchmark_stampsize_performance():
    """测试不同stamp尺寸下的性能"""
    # 测试配置
    test_configs = [
        ('scipy', 'cpu'),
        ('taylor', 'cpu'),
        ('taylor', 'cuda'),
        ('fft', 'cpu'),
        ('fft', 'cuda'),
        ('erf', 'cpu'),
        ('erf', 'cuda'),
        ('galsim', 'cpu')
    ]
    
    # 过滤掉不可用的设备
    available_configs = []
    for method, device in test_configs:
        if device == 'cuda' and not torch.cuda.is_available():
            print(f"跳过 {method}-{device}，CUDA不可用")
            continue
        if method == 'galsim':
            try:
                import galsim
            except:
                continue
        available_configs.append((method, device))
    
    # 测试不同的stamp尺寸
    stamp_size_values = [16, 32, 64, 128]
    n_runs = 100  # 每个配置运行次数
    n_list = 1000
    
    # 存储结果
    scaling_results = {}
    
    print("开始测试不同stamp尺寸下的性能...")
    
    for stamp_size in stamp_size_values:
        print(f"\n测试stamp尺寸: {stamp_size}x{stamp_size}")
        
        # 创建测试对象
        stamp = Stamp((stamp_size, stamp_size))
        starlist = StarList(torch.rand(n_list, 3) * torch.tensor([*stamp.shape, 8]) + torch.tensor([0, 0, 18]))
        toptic = TelescopeOptics()
        toptic.initial_psf()
        
        # 创建单星实例用于scipy和galsim测试
        obj = Star(starlist.params[0][:2], starlist.params[0][2])
        
        for method, device in available_configs:
            config_name = f"{method}-{device}"
            
            # 检查是否跳过fft-cuda的大尺寸测试
            if method == 'fft' and device == 'cuda' and stamp_size in [64, 128]:
                print(f"  跳过 {config_name} (stamp_size={stamp_size}，显存不足)")
                continue
            
            if config_name not in scaling_results:
                scaling_results[config_name] = {'stamp_sizes': [], 'times': []}
            
            # 设置设备
            torch.set_default_device(device)
            starlist.to(device)
            stamp.to(device)
            toptic.device = device
            toptic.goptsT = toptic.goptsT.to(device)
            
            # 预热运行
            for _ in range(5):
                if method == 'scipy':
                    _ = toptic.pixel_integrator_trible(obj, stamp, method='scipy')
                elif method == 'galsim':
                    import galsim
                    image = galsim.ImageF(stamp_size, stamp_size, scale=1)
                    psf = galsim.Gaussian(sigma=1.)
                    flux = 10**(-0.4 * (obj.mag - 30.0)) * (65535/9250.302)
                    star = galsim.DeltaFunction(flux=flux)
                    final = galsim.Convolve(star, psf)
                    final.drawImage(image, method='fft', offset=[0.5,0.5])
                else:
                    _ = toptic.pixel_integrator_trible(starlist, stamp, method=method)
            
            # 执行测试
            times = []
            for i in range(n_runs):
                start_time = time.perf_counter()
                
                if method == 'scipy':
                    _ = toptic.pixel_integrator_trible(obj, stamp, method='scipy', output_value=True)
                    elapsed = (time.perf_counter() - start_time) * 1000  # 单星时间
                elif method == 'galsim':
                    import galsim
                    image = galsim.ImageF(stamp_size, stamp_size, scale=1)
                    psf = galsim.Gaussian(sigma=1.)
                    flux = 10**(-0.4 * (obj.mag - 30.0)) * (65535/9250.302)
                    star = galsim.DeltaFunction(flux=flux)
                    final = galsim.Convolve(star, psf)
                    final.drawImage(image, method='fft', offset=[0.5,0.5])
                    elapsed = (time.perf_counter() - start_time) * 1000  # 单星时间
                else:
                    _ = toptic.pixel_integrator_trible(starlist, stamp, method=method, output_value=True)
                    elapsed = (time.perf_counter() - start_time) * 1000 / n_list  # 每星平均时间
                
                times.append(elapsed)
            
            # 计算平均时间
            avg_time = np.mean(times)
            scaling_results[config_name]['stamp_sizes'].append(stamp_size)
            scaling_results[config_name]['times'].append(avg_time)
            
            time_unit = "ms/star" if method not in ['scipy', 'galsim'] else "ms"
            print(f"  {config_name}: {avg_time:.4f} {time_unit}")
    
    return scaling_results

def plot_stampsize_performance(scaling_results):
    """绘制stamp尺寸性能趋势图"""
    # 绘制趋势图
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # 颜色和线型
    colors = {
        'scipy': 'purple',
        'taylor': 'blue',
        'fft': 'green', 
        'erf': 'red',
        'galsim': 'orange'
    }
    
    markers = {
        'cpu': 'o',
        'cuda': 's'
    }
    
    linestyles = {
        'cpu': '--',
        'cuda': '-'
    }
    
    for config_name in sorted(scaling_results.keys()):
        method = config_name.split('-')[0]
        device = config_name.split('-')[1]
            
        stamp_sizes = scaling_results[config_name]['stamp_sizes']
        times = scaling_results[config_name]['times']
        
        # 检查是否有数据
        if not stamp_sizes or not times:
            print(f"警告: {config_name} 没有有效数据，跳过绘图")
            continue
        
        # 排序
        sorted_indices = np.argsort(stamp_sizes)
        sizes_sorted = [stamp_sizes[i] for i in sorted_indices]
        times_sorted = [times[i] for i in sorted_indices]
        
        # 绘制曲线
        ax.plot(sizes_sorted, times_sorted, 
                color=colors[method], 
                marker=markers[device],
                linestyle=linestyles[device],
                linewidth=2,
                markersize=8,
                label=config_name)
    
    ax.set_xlabel('Stamp Size (pixels)')
    ax.set_ylabel('Time per Star (ms/star)')
    ax.set_title('Performance with different Stamp Size')
    ax.set_xscale('log', base=2)
    ax.set_yscale('log')
    ax.grid(True, alpha=0.3, which='major')
    ax.legend(loc='best')
    
    plt.tight_layout()
    plt.show()
    
    # 打印分析结果
    print("\n" + "="*80)
    print("Stamp尺寸性能分析")
    print("="*80)
    
    # 分析每个配置的性能变化
    for config_name in sorted(scaling_results.keys()):
        method = config_name.split('-')[0]
        stamp_sizes = scaling_results[config_name]['stamp_sizes']
        times = scaling_results[config_name]['times']
        
        # 检查是否有足够数据
        if len(stamp_sizes) < 2:
            print(f"\n{config_name}: 数据不足，无法分析缩放特性")
            continue
        
        # 计算从最小到最大的缩放因子
        min_time = min(times)
        max_time = max(times)
        min_size = stamp_sizes[times.index(min_time)]
        max_size = stamp_sizes[times.index(max_time)]
        scaling_factor = max_time / min_time if min_time > 0 else 0
        
        time_unit = "ms/star" if method not in ['scipy', 'galsim'] else "ms"
        
        print(f"\n{config_name}:")
        print(f"  最小时间: {min_time:.4f} {time_unit} (size={min_size})")
        print(f"  最大时间: {max_time:.4f} {time_unit} (size={max_size})")
        print(f"  缩放因子: {scaling_factor:.2f}x")
        
        # 计算复杂度趋势
        if scaling_factor < 4:  # 小于尺寸增长的平方
            print(f"  复杂度: 亚线性增长")
        elif scaling_factor < 16:  # 接近尺寸增长的平方
            print(f"  复杂度: 接近平方增长")
        else:  # 大于尺寸增长的平方
            print(f"  复杂度: 超平方增长")
    
    return fig

if __name__ == '__main__':
    # 运行stamp尺寸性能测试
    results = benchmark_stampsize_performance()
    
    # 打印测试完成信息
    print("\n" + "="*80)
    print("测试完成")
    print("="*80)
    
    # 显示实际测试的配置和尺寸
    print("实际测试的配置:")
    for config_name in sorted(results.keys()):
        sizes = results[config_name]['stamp_sizes']
        print(f"  {config_name}: stamp_sizes={sizes}")
    
    # 绘制图表
    fig = plot_stampsize_performance(results)
    
    # 保存结果
    pickle_filename = f"./stamp_size_results.pkl"
    with open(pickle_filename, 'wb') as f:
        pickle.dump(results, f)
    print(f"\n完整结果已保存至pickle文件: {pickle_filename}")
    
    # 保存图像
    plot_filename = f"./stamp_size_performance_figure.png"
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"图表已保存至: {plot_filename}")