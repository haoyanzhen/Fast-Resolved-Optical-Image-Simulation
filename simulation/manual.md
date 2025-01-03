# 使用手册

Author: haoyanzhen
Date:   2025-01-03

## 仿真参数设置

1. `EFF_OPTIONS`： 在`CHIP_SIM['chip_single_size']`过小时，建议取消其中的`badpixel`, `badline`, `hotpixel`选项，因为仿真时会根据单底片的尺寸自动选择适应的参考图像仿真数，当底片过小时参考图像会十分多，而校准时会对每张参考图像的不可用像素进行探测并合并，因此这些选项会导致底片中存在大量不可用像素，导致校准失效。
