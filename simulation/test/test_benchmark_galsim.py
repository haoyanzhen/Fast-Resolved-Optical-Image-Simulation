from memory_profiler import profile
import galsim
import numpy as np
import time
import sys
import os
sys.path.append('/home/haoyanzhen/work/crowdedfield')
sys.path.append(r'e:\work\crowdedfield')
from detection.config import DATAOPTIONS
from simulation._utils import Stamp
from simulation.object import Star, StarList, StarBatch
from simulation.optics import TelescopeOptics
import torch
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

# @profile
def benchmark_galsim(device='cpu', repetitions=300, starnum=100):
    # Warm-up
    for _ in range(100):
        psf = galsim.Gaussian(sigma=1)
        mag = 18
        flux = 10**(-0.4 * (mag - 30.0)) * (65535/9250.302)
        star = galsim.DeltaFunction(flux=flux)
        psf = galsim.Convolve(star, psf)
        image = galsim.ImageF(16, 16, scale=1)
        img_fft = psf.drawImage(image, method='fft', offset=[0.5,0.5]).array
        # img_rs  = psf.drawImage(image, method='real_space', offset=[0.5,0.5]).array
    
    # 正式测试
    timings = []
    
    for _ in range(repetitions):
        start_time = time.perf_counter()
        for i in range(starnum):
            psf = galsim.Gaussian(sigma=1)
            mag = np.random.rand()*8+18
            flux = 10**(-0.4 * (mag - 30.0)) * (65535/9250.302)
            star = galsim.DeltaFunction(flux=flux)
            psf = galsim.Convolve(star, psf)
            image = galsim.ImageF(16, 16, scale=1)
            img_fft = psf.drawImage(image, method='fft', offset=np.random.rand(2)*16-8).array
        end_time = time.perf_counter()
        timings.append((end_time - start_time) * 1000)  # 转换为毫秒

    return timings

def benchmark_batch(device='cuda', repetitions=300, starnum=100, batchsize=100, method='taylor'):
    torch.set_default_device(device)
    torch.set_default_dtype(torch.float32)
    tO = TelescopeOptics(device=device)
    tO.initial_psf(psfinfo = DATAOPTIONS['psf'])

    # Warm-up
    test_stamp = Stamp((16,16))
    for _ in range(100):
        starp = torch.rand(3*starnum*batchsize) * torch.tensor([16,16,8]*starnum*batchsize) + torch.tensor([0,0,18]*starnum*batchsize)
        test_obj = StarBatch(starp.reshape(batchsize, starnum, 3))
        _ = tO.pixel_integrator_trible(test_obj, test_stamp, withmag=True, obj_load_stamp=True, method=method)
        test_obj.cal_images()
    
    # 正式测试
    starter, ender = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    timings = []
    
    test_stamp = Stamp((16,16))
    for _ in range(repetitions):
        starter.record()
        starp = torch.rand(3*starnum*batchsize) * torch.tensor([16,16,8]*starnum*batchsize) + torch.tensor([0,0,18]*starnum*batchsize)
        test_obj = StarBatch(starp.reshape(batchsize, starnum, 3))
        _ = tO.pixel_integrator_trible(test_obj, test_stamp, withmag=True, obj_load_stamp=True)
        test_obj.cal_images()
        ender.record()
        torch.cuda.synchronize()
        timings.append(starter.elapsed_time(ender))

    return timings

def run_comprehensive_benchmark():
    """运行全面的性能测试"""
    results = []
    
    # 测试galsim在不同starnum下的性能
    print("测试GalSim性能...")
    galsim_starnums = [10, 100, 1000, 10000]
    for starnum in galsim_starnums:
        print(f"  测试starnum={starnum}...")
        timings = benchmark_galsim(device='cpu', repetitions=50, starnum=starnum)
        avg_time = np.mean(timings)
        results.append({
            'method': 'galsim',
            'starnum': starnum,
            'batchsize': 1,
            'integration_method': 'fft',
            'device': 'cpu',
            'avg_time_ms': avg_time,
            'stars_per_second': starnum / (avg_time / 1000)
        })
        print(f"    starnum={starnum}: 平均时间 {avg_time:.2f}ms, {starnum/(avg_time/1000):.2f} stars/s")
    
    # 测试batch方法在不同参数下的性能
    print("\n测试Batch方法性能...")
    batch_starnums = [10, 100, 1000, 10000]
    batch_sizes = [1, 10, 100, 1000]
    methods = ['taylor', 'scipy']
    devices = ['cpu', 'cuda']
    
    for starnum in batch_starnums:
        for batchsize in batch_sizes:
            if starnum * batchsize > 10000:  # 限制总星数不超过1万
                continue
            for method in methods:
                for device in devices:
                    print(f"  测试starnum={starnum}, batchsize={batchsize}, method={method}...")
                    try:
                        timings = benchmark_batch(
                            device=device, 
                            repetitions=50, 
                            starnum=starnum, 
                            batchsize=batchsize, 
                            method=method
                        )
                        avg_time = np.mean(timings)
                        total_stars = starnum * batchsize
                        results.append({
                            'method': 'batch',
                            'starnum': starnum,
                            'batchsize': batchsize,
                            'integration_method': method,
                            'device': device,
                            'avg_time_ms': avg_time,
                            'stars_per_second': total_stars / (avg_time / 1000)
                        })
                        print(f"    starnum={starnum}, batchsize={batchsize}, method={method}: "
                            f"平均时间 {avg_time:.2f}ms, {total_stars/(avg_time/1000):.2f} stars/s")
                    except Exception as e:
                        print(f"    错误: {e}")
                        continue
    
    # 保存结果到DataFrame
    df_results = pd.DataFrame(results)
    
    # 打印汇总结果
    print("\n" + "="*80)
    print("性能测试汇总结果:")
    print("="*80)
    
    print("\nGalSim 性能:")
    galsim_results = df_results[df_results['method'] == 'galsim']
    for _, row in galsim_results.iterrows():
        print(f"  starnum={row['starnum']:5d}: {row['avg_time_ms']:8.2f} ms, {row['stars_per_second']:10.2f} stars/s")
    
    print("\nBatch 方法性能 (按方法分组):")
    batch_results = df_results[df_results['method'] == 'batch']
    for method in methods:
        method_results = batch_results[batch_results['integration_method'] == method]
        print(f"\n  {method} 方法:")
        for _, row in method_results.iterrows():
            print(f"    starnum={row['starnum']:5d}, batchsize={row['batchsize']:4d}: "
                  f"{row['avg_time_ms']:8.2f} ms, {row['stars_per_second']:10.2f} stars/s")
    
    # 保存到CSV文件
    df_results.to_csv('benchmark_results.csv', index=False)
    print(f"\n详细结果已保存到 benchmark_results.csv")
    
    return df_results

def plot_comparison_benchmark(results_df):
    """
    简化的性能对比柱状图
    """
    # 设置中文字体
    # plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'WenQuanYi Micro Hei']
    # plt.rcParams['axes.unicode_minus'] = False
    
    # 准备数据
    df = results_df.copy()
    
    # 创建方法标签
    def get_method_label(row):
        if row['method'] == 'taylor':
            tail = row['device']
        else:
            tail = ''
        return row['method'] + '-' + row['integration_method'] + '-' + tail
    
    df['method_label'] = df.apply(get_method_label, axis=1)
    df['total_stars'] = df['starnum'] * df['batchsize']
    
    # 选择目标总星数
    target_totals = [10, 100, 1000, 10000]
    
    # 收集数据
    plot_data = []
    for total in target_totals:
        for method in df['method_label'].unique():
            method_data = df[df['method_label'] == method]
            # 找到最接近目标总星数的数据
            if len(method_data) > 0:
                closest_idx = (method_data['total_stars'] - total).abs().idxmin()
                closest_data = method_data.loc[closest_idx]
                plot_data.append({
                    'total_stars': total,
                    'method': method,
                    'speed': closest_data['stars_per_second'],
                    'time_ms': closest_data['avg_time_ms']
                })
    
    plot_df = pd.DataFrame(plot_data)
    
    # 创建柱状图
    fig = plt.figure(figsize=(12, 8))
    
    # 设置柱状图位置
    x_pos = np.arange(len(target_totals))
    bar_width = 0.25
    methods = sorted(plot_df['method'].unique())
    
    # 绘制柱状图
    for i, method in enumerate(methods):
        method_speeds = []
        for total in target_totals:
            data_point = plot_df[(plot_df['method'] == method) & (plot_df['total_stars'] == total)]
            if len(data_point) > 0:
                method_speeds.append(data_point['speed'].iloc[0])
            else:
                method_speeds.append(0)
        
        positions = x_pos + i * bar_width
        bars = plt.bar(positions, method_speeds, bar_width, label=method, alpha=0.8)
        
        # 添加数值标签
        for bar, speed in zip(bars, method_speeds):
            if speed > 0:
                plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + bar.get_height()*0.01,
                        f'{speed:.0f}', ha='center', va='bottom', fontsize=9)
    
    # 设置图表属性
    # plt.yscale('log')
    plt.xlabel('仿真星像数量')
    plt.ylabel('仿真速度 (stars/s)')
    plt.title('星像仿真性能对比')
    plt.xticks(x_pos + bar_width * (len(methods)-1)/2, 
               [f'{total:,}' for total in target_totals])
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 如果数据范围大，使用对数坐标
    if plot_df['speed'].max() / plot_df['speed'].min() > 100:
        plt.yscale('log')
    
    plt.tight_layout()
    plt.show()
    
    # 打印简单统计
    print("\n性能对比结果:")
    print("="*40)
    for method in methods:
        method_data = plot_df[plot_df['method'] == method]
        avg_speed = method_data['speed'].mean()
        print(f"{method:15} 平均速度: {avg_speed:8.0f} stars/s")
    return fig


if __name__ == "__main__":
    result_df = run_comprehensive_benchmark()
    fig = plot_comparison_benchmark(result_df)
    plt.show()
    fig.savefig('../data/test_results/benchmark_comparison.png', dpi=300)