# 使用手册

Author: haoyanzhen
Date:   2025-01-03

## 分轴像素积分

对轴对齐的三高斯 PSF，可在 `TelescopeOptics.pixel_integrator_trible` 中选择以下方法。

| `method` | 像素积分方式 |
|---|---|
| `fft_separable` | 按原 FFT 的离散积分规则，每轴对 64 个子像素中点求和，再做外积 |
| `taylor_separable` | 每轴使用 5 个子像素，沿轴累加函数值和二阶导数 |

```python
image = optics.pixel_integrator_trible(stars, stamp, method="fft_separable", output_value=True)
```

星坐标与 stamp 原点使用同一坐标系。两种方法均支持非方形 stamp，输出末两维为 `(高, 宽)`。旧名称 `separable` 和 `midpoint_separable` 都是 `fft_separable` 的兼容别名。

## 仿真参数设置

1. `EFF_OPTIONS`： 在`CHIP_SIM['chip_single_size']`过小时，建议取消其中的`badpixel`, `badline`, `hotpixel`选项，因为仿真时会根据单底片的尺寸自动选择适应的参考图像仿真数，当底片过小时参考图像会十分多，而校准时会对每张参考图像的不可用像素进行探测并合并，因此这些选项会导致底片中存在大量不可用像素，导致校准失效。
