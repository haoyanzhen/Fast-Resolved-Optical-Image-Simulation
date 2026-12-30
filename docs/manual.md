# 使用手册

Author: haoyanzhen
## FROIS 3.1.0 快速上手

在源码根目录执行 `python -m pip install .`，也可以安装 `frois-3.1.0-py3-none-any.whl`。示例随源码发布。单高斯示例输入为局部坐标和总流量，分组示例输入为全局坐标和星等。

```sh
python src/examples/batch_integrals.py --device cpu
python src/examples/batch_integrals.py --device cuda --backend torch
python src/examples/batch_integrals.py --backend cuda --method fft_2d
python src/examples/grouped_stamps.py --backend cuda
```

`device` 选择硬件，`backend` 选择实现。原调用保持 PyTorch 默认行为。使用专用 CUDA 核需要 Linux、A100、支持 CUDA 的 PyTorch 和含 nvcc 的 CUDA Toolkit。将 `CUDA_HOME` 指向工具包根目录，或将 nvcc 放入 PATH。首次准备时在用户缓存目录编译，计时时先预热。

```python
import torch
from frois import GaussianPSF, prepare

psf = GaussianPSF([(1., 0., 0., .9, .8)])
render = prepare("erf", psf, (16, 16), device="cuda", backend="cuda")
stars = torch.tensor([[8.25, 8.1, 1000.]], dtype=torch.float32, device="cuda")
images = render(stars)  # [星数, 高, 宽]
```

高斯参数依次为相对积分权重、中心偏移 dx 和 dy、标准差 σx 和 σy。带拟合峰值的参数用 `GaussianPSF.from_fit` 或 `TelescopeOptics.prepare_batch`。局部像素边界从 0 开始，先扣除图像原点再转换为 FP32。输出保留在 GPU，传入 `out=` 可以复用主机接收缓冲。分组输出为 [图像数, 每图星数, 高, 宽]，沿第二维求和得到每张图像。

| CUDA 方法 | 参数 |
|---|---|
| `erf` | 解析积分，可作精度核对 |
| `taylor_xy`、`taylor_2d` | 每轴 8 格，二阶 |
| `midpoint_xy`、`midpoint_2d` | 默认每轴 128 格，验证中的窄椭圆高斯需指定 `subdivisions=160` |
| `fft_xy`、`fft_2d` | 带宽 3，周期为边长加 24 |

CUDA 支持 1 至 3 个轴对齐高斯分量、16×16 或 32×32、FP32 前向计算。其他尺寸、FP64 和非高斯模型请按 [PyTorch 方法表](../README.md#pixel-integrals) 选用支持的组合。无效 CUDA 参数会报错。详见[评估报告](cuda-validation.md)与[版本记录](../CHANGELOG.md)。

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
