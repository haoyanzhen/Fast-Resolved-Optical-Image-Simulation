# 实验说明

Author: haoyanzhen
Date:   2024-04-11

---

## 多高斯拟合 {#fitting_gaussian_trible}

由于PSF的形状无法通过单高斯函数进行妥善的拟合，因此考虑多高斯函数拟合，目的是使基础函数数据损失降低，且保留计算便捷性。

### 单高斯拟合残差实验

根据实验，单高斯拟合后的残差图呈现甜甜圈状：
![single_gaussian_fitting_residual](../media/single_gaussian_fitting_residual.png)

而双高斯和三高斯可以拟合这个残差：
双高斯拟合残差后剩余残差：
![two_gaussian_fitting_res_residual](../media/two_gaussian_fitting_res_residual.png)
三高斯拟合残差后剩余残差：
![three_gaussian_fitting_res_residual](../media/three_gaussian_fitting_res_residual.png)

多高斯拟合残差可以很好地消除甜甜圈状的圆形特征，剩下残余的非圆形特征。因此判断多高斯拟合psf可行。

### 多高斯拟合实验

三高斯拟合psf，带有初值和边界的结果：
![three_gaussian_fitting_residual1](../media/three_gaussian_fitting_residual1.png)

三高斯拟合psf，去掉边界的结果：
![three_gaussian_fitting_residual2](../media/three_gaussian_fitting_residual2.png)

三高斯拟合psf，初值随机撒点的最优选：
![three_gaussian_fitting_residual3](../media/three_gaussian_fitting_residual3.png)

结论：

1. 边界会影响三高斯拟合的最优值
2. 初值对三高斯拟合的结果影响最大
3. 三高斯拟合的最好结果下，残差比单高斯拟合小五倍

---

## 泰勒展开积分

高斯函数没有解析形式的母函数，而常规的二元数值积分较为复杂。由于高斯函数二元积分是仿真图像中时间占比最大的因素，所以这里考虑通过高斯函数的泰勒展开形式，得到高斯函数母函数，进而将高斯函数积分转化为简单的线性函数加减法。考虑精度损失，为了降低所需的泰勒展开级数，此处将每个像素分为数个子像素，将高斯函数在每个子像素上进行泰勒展开并求积分。

### 参数设计和原理公式

以高斯函数的中心为中心点，以0.2pix为网格格点，以46pix为边长，生成一系列网格上的高斯函数值与各级导数值，通过在0.2pix长宽的方块上进行2阶泰勒展开后积分，可将高斯函数的积分方式转化为简单的多项式。参数选取的考虑：

1. 边长设置：半径为子底片最长线条的，即边长为子底片尺寸的$2\sqrt2$倍。
2. 网格格点间隔和展开级次，主要考虑展开后位置带来的误差远小于0.001pix，0.2pix间隔下任意位置与最近点位的距离不超过0.1pix，二次展开下，积分误差量级为x，y的四次项，即0.0001pix量级，小于千分之一像素。此时每像素内参数有 $25 \times 7 = 125$ 个。（坐标2，f1，偏导4）

对高斯函数进行泰勒展开：
$$\begin{array}{ll}
f(x,y) &= f(x_0, y_0) \\
&+ (x-x_0)\frac{\partial f(x_0,y_0)}{\partial x_0} + (y-y_0)\frac{\partial f(x_0,y_0)}{\partial y_0} \\
&+ \frac{(x-x_0)^2}{2}\frac{\partial^2 f(x_0,y_0)}{\partial x_0^2} + \frac{(y-y_0)^2}{2}\frac{\partial^2 f(x_0,y_0)}{\partial y_0^2} \\
&+ \frac{(x-x_0)^3}{6}\frac{\partial^3 f(x_0,y_0)}{\partial x_0^3} + \frac{(y-y_0)^3}{6}\frac{\partial^3 f(x_0,y_0)}{\partial y_0^3} \\
&+ o[(x-x_0)^4] + o[(y-y_0)^4]
\end{array}$$

对高斯函数进行泰勒展开后积分：
$$\begin{array}{ll}
F(x,y) = \int f(x,y) dxdy &= f(x_0, y_0)xy \\
&+ \frac{(x-x_0)^2}{2}y\frac{\partial f(x_0,y_0)}{\partial x_0} + \frac{(y-y_0)^2}{2}x\frac{\partial f(x_0,y_0)}{\partial y_0} \\
&+ \frac{(x-x_0)^3}{6}y\frac{\partial^2 f(x_0,y_0)}{\partial x_0^2} + \frac{(y-y_0)^3}{6}x\frac{\partial^2 f(x_0,y_0)}{\partial y_0^2} \\
&+ \frac{(x-x_0)^4}{24}y\frac{\partial^3 f(x_0,y_0)}{\partial x_0^3} + \frac{(y-y_0)^4}{24}x\frac{\partial^3 f(x_0,y_0)}{\partial y_0^3} \\
&+ o[(x-x_0)^5y] + o[(y-y_0)^5x]
\end{array}$$

各级导数的形式：
$$\begin{array}{lll}
& f(x_0, y_0) &= A\cdot exp[-\frac{(x_0-\mu_1)^2}{2\sigma_1^2}-\frac{(y_0-\mu_2)^2}{2\sigma_2^2}] = A\cdot exp(-) \\
& \frac{\partial f(x_0,y_0)}{\partial x_0} &= A\cdot exp(-) \cdot (-\frac{x_0-\mu_1}{\sigma_1^2}) \\
& \frac{\partial^2 f(x_0,y_0)}{\partial x_0^2} &= A\cdot exp(-) \cdot [(-\frac{x_0-\mu_1}{\sigma_1^2})^2 + (-\frac{1}{\sigma_1^2})] \\
& &= A\cdot exp(-) \cdot [(\frac{x_0-\mu_1}{\sigma_1^2})^2 - \frac{1}{\sigma_1^2}] \\
& \frac{\partial^3 f(x_0,y_0)}{\partial x_0^3} &= A\cdot exp(-) \cdot [(-\frac{x_0-\mu_1}{\sigma_1^2})^3 + 2\cdot(-\frac{x_0-\mu_1}{\sigma_1^2})\cdot (-\frac{1}{\sigma_1^2}) + (-\frac{x_0-\mu_1}{\sigma_1^2})\cdot (-\frac{1}{\sigma_1^2})] \\
& &= A\cdot exp(-) \cdot [-(\frac{x_0-\mu_1}{\sigma_1^2})^3 + 3\cdot(\frac{x_0-\mu_1}{\sigma_1^2})\cdot (\frac{1}{\sigma_1^2})]\\
\end{array}$$

多元函数定积分公式：
$$\int_{x_{start}}^{x_{end}}\int_{y_{start}}^{y_{end}}f(x,y)dxdy = F(x_{start}, y_{start}) - F(x_{start},y_{end}) - F(x_{end},y_{start}) + F(x_{end},y_{end})$$

对于同一个psf拟合的高斯函数，这些参数是固定的。在确定目标在底片坐标系的位置之后，将其除以0.2取四舍五入值，即可得到0.1为起点的格点索引；如将其除以0.2取整数部分，即可得到以0.0为起点的格点索引。然后修正索引的起算点到所有网格的零点，即左下角的点，即可以确定中心位置所在网格的左下角格点坐标，通过相减可得此网格的 $x_{start}, x_{end}, y_{start}, y_{end}$ ，并以此扩展到每个网格，通过上式计算出每个网格的总概率值。单像素等于像素内25个网格的叠加。

### ==泰勒展开积分中心点选取==

两种积分中心选取方法如下：黑色框为像素网格，绿色框为与像素同大小的，以目标为中心的网格。黑色点为像素中心，绿色点为目标网格中心。
![fast_integral_center_point1](../media/fast_integral_center_point1.png)
![fast_integral_center_point2](../media/fast_integral_center_point2.png)
如图示，若以目标网格中心为积分中心点，则只要高斯函数不变，展开中心的各项参数即固定，每次求像素值时需选取四块不同的积分界限进行叠加。
若以像素中心为积分中心点，每次展开中心的参数需要重新求，而积分界限固定，每次求像素值只需一次积分，操作较为简单。
根据计算成本，若为二阶展开，第一种方法的额外计算成本为6次 $(x-x_0)^n\cdot y$ 计算，第二种方法的额外计算成本为新积分中心点的原函数、一阶偏导、二阶偏导，远远高于第一种方法。另外，第二种方法的可扩展性也更低。

#### 像素中心作为泰勒展开基准

##### 精度检验

将其与scipy的二元数值积分进行精度对比，其残差在 $10^{-6}$ 量级，完全满足光学底片的精度要求。
![gaussian_taylor_integrator_residual](../media/gaussian_taylor_integrator_residual.png)

##### 耗时对比

如图为100次高斯仿真的耗时，其耗时比scipy的积分函数低两个量级。
![gaussian_taylor_integrator_timecost](../media/gaussian_taylor_integrator_timecost.png)

#### ==目标中心作为泰勒展开基准==

因此，在第二种方法已实现的基础上，进行第一种方法的进一步研究。第一种方法下无需计算每个像素网格的子像素，而可以用目标网格的子像素直接积分。如图所示。
![fast_integral_center_point3](../media/fast_integral_center_point3.png)

##### 程序设计

1. 以目标像素为中心，求出像素网格格点上的高斯函数值、高斯函数各阶导数
2. 求出每个像素内子分块的积分中心和积分边界，并进行积分

```text
o = object
p = pixel
g = grid
c = center
b = border
fb = full block
pb = part block
t = Taylor
e = integral edge
```

$\begin{array}{lll}
    & t_c   & = (pb_c, fb_c, fb_c, fb_c, fb_c, pb_c, fb_c, fb_c, ...) \\
    & t_c^* & = (pb_c, pb_c, fb_c, fb_c, fb_c, fb_c, pb_c, pb_c, fb_c, fb_c, ...) \\
    & e     & = (pb_l, pb_r=fb_l, fb_r=fb_l, fb_r=fb_l, fb_r=fb_l, fb_r=fb_l, ...) \\
    & e     & = (pb_l, pb_r, fb_r, fb_r, fb_r, fb_r, pb_r, fb_r, fb_r, ...) \\
    & e^*   & = (pb_l, g_p, pb_r, fb_r, fb_r, fb_r, fb_r, g_p, pb_r, fb_r, fb_r, ...) \\
    & I_p   & = (I_{pb1}, I_{pb2}, I_{fb}, I_{fb}, I_{fb}, I_{fb}, I_{pb1}, I_{pb2}, I_{fb}, I_{fb}, ...).reshape(6*n_p, 6*n_p).reduceat(6, 6)
\end{array}$
对每个原始泰勒网格块（目标网格块） $t_c$ 中的 $pb_c$, 将其复制一遍得到用于积分的 $t_c^*$。 对每个原始泰勒网格边界 e ，将像素网格边界插入得到用于积分的 $e^*$。对每一个 $t_c^*$ ，都有每两个  $e^*$ 与之对应而生成一个积分 $I_p$ 。如果目标网格边界没有与像素网格边界重合，则一个像素的边界占据6个积分；若重合，则一个像素的边界占据5个积分。但是由于复制中心和插入边界具有普适性，即如果存在 $g_p = pb_r$ 的情况，不影响计算正确性，所以可以忽略是否重合的条件，直接使用该方法。

##### 精度检验


##### 耗时对比

### 变步长/阶数的泰勒展开快速积分

由于泰勒展开的限制，在中心点处的高阶特征较多，在边缘的低阶特征为主，因此同样步长阶数的泰勒展开下，高斯函数中心的残差更明显。为了均衡积分的残差与时间消耗，可以考虑变步长/阶数的泰勒展开。
