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


def benchmark_functions(starlist, stamp, toptic, n_runs=100, n_list=1000):
    """
    对像素积分函数在不同设备上进行基准测试
    
    Args:
        starlist: StarList对象
        stamp: Stamp对象
        toptic: TelescopeOptics对象
        n_runs: 运行次数
        n_list: 星表大小
    """
    # 获取PSF参数
    toptic.initial_psf()
    
    # 创建单星实例用于scipy测试
    obj = Star(starlist.params[0][:2], starlist.params[0][2])
    
    # 存储所有测试结果
    all_results = {}
    
    # 定义要测试的方法和设备组合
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
            except Exception as e:
                continue
        available_configs.append((method, device))
    
    print(f"可用测试配置: {[f'{m}-{d}' for m, d in available_configs]}")
    
    # 对每个配置进行测试
    for method, device in available_configs:
        config_name = f"{method}-{device}"
        print(f"\n{'='*60}")
        print(f"测试 {config_name} ({n_runs}次运行)")
        print(f"{'='*60}")
        
        # 设置设备
        torch.set_default_device(device)
        starlist.to(device)
        stamp.to(device)
        toptic.device = device
        toptic.goptsT = toptic.goptsT.to(device)

        # 预热运行
        print("预热运行...")
        for _ in range(5):
            if method == 'scipy':
                _ = toptic.pixel_integrator_trible(obj, stamp, method='scipy')
            elif method == 'galsim':
                image = galsim.ImageF(*stamp.shape, scale=1)
                psf = galsim.Gaussian(sigma=1.)
                flux = 10**(-0.4 * (obj.mag - 30.0)) * (65535/9250.302)
                star = galsim.DeltaFunction(flux=flux)
                final = galsim.Convolve(star, psf)
                final.drawImage(image, method='fft', offset=[0.5,0.5])
            else:
                _ = toptic.pixel_integrator_trible(starlist, stamp, method=method)
        
        # 执行测试
        times = []
        results_list = []
        
        for i in range(n_runs):
            start_time = time.perf_counter()
            
            if method == 'scipy':
                result = toptic.pixel_integrator_trible(obj, stamp, method='scipy', output_value=True)
                elapsed = (time.perf_counter() - start_time) * 1000  # 单星时间
            elif method == 'galsim':
                image = galsim.ImageF(*stamp.shape, scale=1)
                psf = galsim.Gaussian(sigma=1.)
                flux = 10**(-0.4 * (obj.mag - 30.0)) * (65535/9250.302)
                star = galsim.DeltaFunction(flux=flux)
                final = galsim.Convolve(star, psf)
                final.drawImage(image, method='fft', offset=[0.5,0.5])
                result = torch.tensor(image.array, dtype=torch.float32)
                elapsed = (time.perf_counter() - start_time) * 1000  # 单星时间
            else:
                result = toptic.pixel_integrator_trible(starlist, stamp, method=method, output_value=True)
                elapsed = (time.perf_counter() - start_time) * 1000 / n_list  # 每星平均时间
            
            times.append(elapsed)
            if result is not None:
                results_list.append(result.cpu())
            
            if (i + 1) % max(1, n_runs//10) == 0:
                if method in ['scipy', 'galsim']:
                    print(f"  已完成 {i + 1}/{n_runs} 次运行")
                else:
                    print(f"  已完成 {i + 1}/{n_runs} x {n_list} 次运行")
        
        # 计算统计信息
        def calculate_stats(times_list: List[float]) -> Dict:
            times_tensor = torch.tensor(times_list)
            return {
                'mean': torch.mean(times_tensor).item(),
                'std': torch.std(times_tensor).item(),
                'min': torch.min(times_tensor).item(),
                'max': torch.max(times_tensor).item(),
                'median': torch.median(times_tensor).item(),
                'total': torch.sum(times_tensor).item(),
                'p95': torch.quantile(times_tensor, 0.95).item(),
                'p99': torch.quantile(times_tensor, 0.99).item()
            }
        
        stats = calculate_stats(times)
        
        # 存储结果
        all_results[config_name] = {
            'times': times,
            'stats': stats,
            'results': results_list,
            'method': method,
            'device': device
        }
        
        # 打印当前配置结果
        print(f"\n{config_name} 结果:")
        print(f"  平均时间: {stats['mean']:.4f} ms")
        if method not in ['scipy', 'galsim']:
            print(f"  (每星平均时间: {stats['mean']:.4f} ms)")
        print(f"  标准差: {stats['std']:.4f} ms")
        print(f"  总时间: {stats['total']:.2f} ms")
    
    # 打印汇总结果
    print("\n" + "="*80)
    print("基准测试结果汇总")
    print("="*80)
    
    print(f"\n{'配置':<20} {'平均时间(ms)':<15} {'中位数(ms)':<15} {'标准差(ms)':<15} {'总时间(ms)':<15}")
    print("-"*80)
    
    for config_name in sorted(all_results.keys()):
        stats = all_results[config_name]['stats']
        method = all_results[config_name]['method']
        
        time_unit = "ms/star" if method not in ['scipy', 'galsim'] else "ms"
        avg_time = f"{stats['mean']:.4f} {time_unit}"
        
        print(f"{config_name:<20} {avg_time:<15} {stats['median']:<15.4f} {stats['std']:<15.4f} {stats['total']:<15.2f}")
    
    return all_results

def plot_speedup_comparison(results: Dict):
    """绘制加速比对比图 - 所有配置一起对比"""
    # 提取所有配置
    configs = sorted(results.keys())
    if not configs:
        print("没有可用的测试结果")
        return
    
    # 创建单个图表
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # 提取时间和标签
    times = [results[c]['stats']['mean'] for c in configs]
    labels = configs
    
    # 按时间排序
    sorted_indices = np.argsort(times)[::-1]
    sorted_times = [times[i] for i in sorted_indices]
    sorted_labels = [labels[i] for i in sorted_indices]
    
    # 创建颜色映射：CPU用冷色调，GPU用暖色调
    colors = []
    for label in sorted_labels:
        if label.endswith('-cpu'):
            colors.append(plt.cm.Blues(0.7))
        elif label.endswith('-cuda'):
            colors.append(plt.cm.Reds(0.7))
        else:
            colors.append(plt.cm.Greys(0.5))
    
    # 绘制水平条形图
    bars = ax.barh(range(len(sorted_labels)), sorted_times, color=colors, alpha=0.8, height=0.6)
    ax.set_yticks(range(len(sorted_labels)))
    ax.set_yticklabels(sorted_labels)
    ax.set_xlabel('time cost (ms)')
    ax.set_title('time cost test')
    ax.grid(True, alpha=0.3, axis='x')
    
    # # 在柱子上添加数值标签
    # for i, (bar, time_val) in enumerate(zip(bars, sorted_times)):
    #     width = bar.get_width()
    #     method = sorted_labels[i].split('-')[0]
    #     time_unit = "ms/star"
        
    #     # 在柱子右侧显示时间
    #     ax.text(width * 1.02, bar.get_y() + bar.get_height()/2.,
    #             f'{time_val:.2f} {time_unit}', va='center', fontsize=10)
        
    #     # 在柱子内部左侧显示排名
    #     ax.text(width * 0.01, bar.get_y() + bar.get_height()/2.,
    #             f'#{i+1}', va='center', ha='left', fontsize=9, fontweight='bold',
    #             color='white')

    for i, (bar, time_val) in enumerate(zip(bars, sorted_times)):
        width = bar.get_width()
        method = sorted_labels[i].split('-')[0]
        time_unit = "ms/star"

        x_min, x_max = ax.get_xlim()
        # 方法1：如果文字可能超出边界，放在柱子内部
        if width * 1.02 > x_max * 0.95:  # 如果会超出右边界
            # 放在柱子内部右侧
            ax.text(width * 0.95, bar.get_y() + bar.get_height()/2.,
                    f'{time_val:.4f} {time_unit}', 
                    va='center', ha='right', fontsize=10,
                    # bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8)
                    )
        else:
            # 放在柱子右侧
            ax.text(width * 1.02, bar.get_y() + bar.get_height()/2.,
                    f'{time_val:.4f} {time_unit}', 
                    va='center', fontsize=10)
    
    # 添加图例说明
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=plt.cm.Blues(0.7), alpha=0.8, label='CPU'),
        Patch(facecolor=plt.cm.Reds(0.7), alpha=0.8, label='GPU'),
    ]
    ax.legend(handles=legend_elements, loc='upper right')
    
    # 设置x轴为对数坐标（可选）
    ax.set_xscale('log')
    # ax.set_xlim(0,2e5)
    
    plt.tight_layout()
    plt.show()

def plot_error_comparison(results: Dict):
    """绘制所有有效配置的误差对比图"""
    # 收集所有有效配置的结果
    valid_configs = []
    valid_results = []
    for config_name in results.keys():
        if config_name != 'scipy-cpu':
            valid_configs.append(config_name)
            if config_name == 'galsim-cpu':
                valid_results.append(results[config_name]['results'][0])
            else:
                valid_results.append(results[config_name]['results'][0][0])
    
    # 使用scipy-cpu作为基准
    baseline_result = results['scipy-cpu']['results'][0]
    
    # 调用残差矩阵显示函数
    imshow_residual_matrix(
        baseline_result.unsqueeze(0), 
        torch.stack(valid_results), 
        coltitles=['scipy-cpu'], 
        rowtitles=valid_configs, 
        iferror=True
    )

    plt.imshow()

def run_comprehensive_benchmark(n_runs=100, n_list=1000):
    """运行全面的基准测试"""
    print("开始基准测试...")
    print(f"PyTorch版本: {torch.__version__}")
    print(f"NumPy版本: {np.__version__}")
    print(f"CUDA可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA设备: {torch.cuda.get_device_name(0)}")
    
    # 创建测试对象
    stamp = Stamp((16, 16))
    starlist = StarList(torch.rand(n_list, 3) * torch.tensor([*stamp.shape, 8]) + torch.tensor([0, 0, 18]))
    toptic = TelescopeOptics()
    
    # 运行基准测试
    results = benchmark_functions(starlist, stamp, toptic, n_runs, n_list)
    
    # 绘制加速比对比图
    plot_speedup_comparison(results)

    # 绘制图像误差对比图
    plot_error_comparison(results)
    
    return results


if __name__ == "__main__":
    # 运行基准测试
    results = run_comprehensive_benchmark(n_runs=100, n_list=5000)
