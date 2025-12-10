# 实验说明

Author: haoyanzhen
Date:   2024-04-11

---

## 多高斯拟合 {#fitting_gaussian_trible}

由于PSF的形状无法通过单高斯函数进行妥善的拟合，因此考虑多高斯函数拟合，目的是使基础函数数据损失降低，且保留计算便捷性。

### 单高斯拟合残差实验

根据实验，单高斯拟合后的残差图呈现甜甜圈状：
![single_gaussian_fitting_residual](../../media/single_gaussian_fitting_residual.png)

而双高斯和三高斯可以拟合这个残差：
双高斯拟合残差后剩余残差：
![two_gaussian_fitting_res_residual](../../media/two_gaussian_fitting_res_residual.png)
三高斯拟合残差后剩余残差：
![three_gaussian_fitting_res_residual](../../media/three_gaussian_fitting_res_residual.png)

多高斯拟合残差可以很好地消除甜甜圈状的圆形特征，剩下残余的非圆形特征。因此判断多高斯拟合psf可行。

### 多高斯拟合实验

三高斯拟合psf，带有初值和边界的结果：
![three_gaussian_fitting_residual1](../../media/three_gaussian_fitting_residual1.png)

三高斯拟合psf，去掉边界的结果：
![three_gaussian_fitting_residual2](../../media/three_gaussian_fitting_residual2.png)

三高斯拟合psf，初值随机撒点的最优选：
![three_gaussian_fitting_residual3](../../media/three_gaussian_fitting_residual3.png)

结论：

1. 边界会影响三高斯拟合的最优值
2. 初值对三高斯拟合的结果影响最大
3. 三高斯拟合的最好结果下，残差比单高斯拟合小五倍

---

## 泰勒展开积分

高斯函数没有解析形式的母函数，而常规的二元数值积分较为复杂。由于高斯函数二元积分是仿真图像中时间占比最大的因素，所以这里考虑通过高斯函数的泰勒展开形式，得到高斯函数母函数，进而将高斯函数积分转化为简单的线性函数加减法。考虑精度损失，为了降低所需的泰勒展开级数，此处将每个像素分为数个子像素，将高斯函数在每个子像素上进行泰勒展开并求积分。

### 参数设计和原理公式

以高斯函数的中心为中心点，以0.2pix为网格格点，以32pix为边长，生成一系列网格上的高斯函数值与各级导数值，通过在0.2pix长宽的方块上进行2阶泰勒展开后积分，可将高斯函数的积分方式转化为简单的多项式。参数选取的考虑：

1. 边长设置：保守考虑，让星象出现在底片上即能够体现其对每个像素的影响，即星像的积分边长为子底片尺寸的2倍。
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

### 泰勒展开积分中心点选取

两种积分中心选取方法如下：黑色框为像素网格，绿色框为与像素同大小的，以目标为中心的网格。黑色点为像素中心，绿色点为目标网格中心。
![fast_integral_center_point1](../../media/fast_integral_center_point1.png)
![fast_integral_center_point2](../../media/fast_integral_center_point2.png)
如图示，若以目标网格中心为积分中心点，则只要高斯函数不变，展开中心的各项参数即固定，每次求像素值时需选取四块不同的积分界限进行叠加。
若以像素中心为积分中心点，每次展开中心的参数需要重新求，而积分界限固定，每次求像素值只需一次积分，操作较为简单。
根据计算成本，若为二阶展开，第一种方法的额外计算成本为6次 $(x-x_0)^n\cdot y$ 计算，第二种方法的额外计算成本为新积分中心点的原函数、一阶偏导、二阶偏导，远远高于第一种方法。另外，第二种方法的可扩展性也更低。

#### 像素中心作为泰勒展开基准

##### 像素中心展开-程序设计

通过函数来封装积分器：
1. 函数输入为目标中心的像素坐标、表示底片大小和位置的Stamp类，以及高斯拟合参数
2. 函数内容
   1. 做出以Stamp左下角基点+0.1为起点，以Stamp右上角-0.1为终点，步长为0.2的像素网格
   2. 计算这些网格上的高斯函数值和1、2阶导数值
   3. 对每个像素网格，以x-0.1作为x的积分下限，x+0.1作为积分上限
   4. 使用上述像素网格、网格的函数值、导数值、积分上下限，通过二元定积分公式进行积分
   5. 将像素网格积分进行重整叠加，得到Stamp尺寸的积分，即所求的图像值

##### 像素中心展开-精度检验

将其与scipy的二元数值积分进行精度对比，其残差在 $10^{-6}$ 量级，完全满足光学底片的精度要求。
![gaussian_taylor_integrator_residual](../../media/gaussian_taylor_integrator_residual.png)

##### 像素中心展开-耗时对比

如图为100次高斯仿真的耗时，其耗时比scipy的积分函数低两个量级。
![gaussian_taylor_integrator_timecost](../../media/gaussian_taylor_integrator_timecost.png)

#### 目标中心作为泰勒展开基准

因此，在第二种方法已实现的基础上，进行第一种方法的进一步研究。第一种方法下无需计算每个像素网格的子像素，而可以用目标网格的子像素直接积分。如图所示。
![fast_integral_center_point3](../../media/fast_integral_center_point3.png)

##### 目标中心展开-程序设计

由于程序分为几个相对独立的功能，又需要共用数据，因此用类来封装积分器
1. `__init__`: 定义积分器的总体参数，包括每个像素分为亚像素尺度的数量，计算偏导的最大边长，以及自动调用一次偏导计算。
2. `partial_calculate`: 以目标为中心，以最大边长为界限，得出以目标为中心的亚像素网格，求出目标网格格点上的高斯函数值、高斯函数各阶导数，存为类属性。此数据可以在每次积分中一直复用，在高斯函数不变的情况下不需要重复计算。
3. `_partial_insert`: 由于被分割为两部分的目标网格需要做两次积分，因此需要两个积分中心和两组函数导数。该函数的功能即为提供复制像素网格边界处的目标网格的函数导数值。将函数或导数重整为网格形状，根据像素网格的插入索引，先对y列进行复制，再对x列进行复制，得到积分所用的函数导数。
4. `center_edge`:
   1. 该函数的目标是得到用于积分的积分中心数组和边界数组。
   2. 做出以目标为中心，0.2为步长，最大边长为界限的目标一维中心数组。对目标网格-0.1，并在末尾追加一个最大值+0.1，得到目标网格的完整一维边界数组。
   3. 做出以Stamp左下角为起点，右上角为终点，步长为1的像素一维边界数组。将像素数组插入到目标数组中，并进行排序，得到顺序的组合数组。查询此时Stamp左下角在组合数组中的序号，截选从此序号开始，6\*Stamp尺寸+1长度的数组，即为在Stamp区域内的组合边界数组。
   4. 根据上一步中的序号选取目标网格中心数组的对应值，若其大于亚像素边长/2，则中心数组的起算序号为此序号-1；若小于，则为此序号。以中心数组的起算序号为始，单像素边长内亚像素边长的数量为步长，即为中心数组中，被像素边界分割的目标网格的中心的索引序列。根据此索引序列，将被分割的网格中心复制并插入到像素网格中，截断起算序号到6\*Stamp尺寸的数组，即为在Stamp区域内，用于积分的中心数组。
   5. 根据边界数组的起算序号和中心数组的起算序号，调用`_partial_insert`来得到新的用于积分的函数导数数组。新数组需要存为新的类属性，以防与`partial_calculate`中计算的类属性发生矛盾。
   6. 将用于积分的一维中心数组网格化，存为类属性
5. `undefinite_integral`: 不定积分的形式
6. `pixel_integral`: 通过混合边界数组计算出用于积分的上下限网格，与上面得到的中心网格、函数导数网格一同通过二元积分公式调用`undefinite_integral`得到积分网格，将其重整为Stamp尺寸\*6的二维数组，并对每一个6\*6的小块求和，得到最后的积分像素值
7. `run`: 封装了`center_edge`和`pixel_integral`，方便调用。

（关于复制被分割的网格中心的更多说明：）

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

##### 目标中心展开-精度检验

以目标为中心的泰勒中心网格所形成的拟合残差，具有中心对称的特征。其图案与目标中心所在亚像素中的位置有关，量级与像素中心方法相似。
![gaussian_taylor_integrator_residual2](../../media/gaussian_taylor_integrator_residual2.png)

##### 目标中心展开-耗时对比

左图为目标中心展开的10000次仿真，中图为像素中心展开的10000次仿真，右图为scipy二元积分的100次仿真。参数相同。
![gaussian_taylor_integrator_timecost2](../../media/gaussian_taylor_integrator_timecost2.png)

其耗时高于预估的原因解析：新的加速虽然每次都节省了高斯函数的运算，但是每次都多了变量查询复制和插入切片的操作，这些操作的成本超过了计算高斯函数的成本，因此耗时反而高于像素中心。

### 变步长/阶数的泰勒展开快速积分

由于泰勒展开的限制，在中心点处的高阶特征较多，在边缘的低阶特征为主，因此同样步长阶数的泰勒展开下，高斯函数中心的残差更明显。为了均衡积分的残差与时间消耗，可以考虑变步长/阶数的泰勒展开。
由于泰勒展开的精度限制，目前考虑对其步长不做更改，而是对目标边缘部分的泰勒展开进行降阶，即超过目标中心大于2个像素的部分，只使用一阶泰勒展开。验证其残差和时间损耗。

#### 变阶数展开-程序设计

在以像素中心作为泰勒展开基准的函数中，对求二阶导的部分进行一些修改。

1. 求完一阶导后，创建全零的形同一阶导的数组，作为二阶导的基底
2. 求出距离目标中心小于两个像素的索引列表（用目标中心到左下边界的距离除以0.2求整后加1，即为目标中心所处子像素的左下角坐标，或者用距离处于0.2四舍五入求整后除以0.2，即为目标中心距离最近的子像素网格点的坐标）
3. `2`中的索引即为`1`中的数组需要替换的部分，用该索引求出目标中心2像素以内的二阶导即可。

先创建空数组，在通过简单的代数计算求出索引列表，对空数组的对应部分进行替换，是附加计算代价相对很小的办法。

> 注意对比残差时，对拟合中心的校正需要在两种方法间同步。

#### 变阶数展开-精度检验

其残差为类似中心mask掉的样子。残差大小和mask尺寸与变阶数的尺寸相关。
![gaussian_taylor_integrator_residual3](../../media/gaussian_taylor_integrator_residual3.png)

#### 变阶数展开-耗时对比

根据实验，该方法比不变阶数的方法耗时略长，分析原因可能是由于该方法中求索引列表的计算量大于求二阶导的计算量。图中左边四列为10000次，右边一列为100次。
![gaussian_taylor_integrator_timecost3](../../media/gaussian_taylor_integrator_timecost3.png)

## 积分采样转脉冲采样

由于CCD焦面的像素值为积分采样，而拟合为psf时期望数据序列为连续函数在像素中心处的脉冲采样，因此需要将积分采样修正回脉冲采样。

### 采用Shannon插值公式重构

#### Shannon重构-公式推导

根据Shannon插值公式，满足Nyquist-Shannon采样定理的信号采样序列，可以通过采样序列对原信号进行完美重建，其公式为
$$x(t)=\sum_{n=-\infty}^{\infty}x_n \frac{sin(\pi(2Bt-n))}{\pi(2Bt-n)}=\sum_{x=-\infty}^{\infty}x_n sinc(2Bt-n)$$
其中$f_s=\frac{1}{2B}$为采样频率，因此上式可写为
$$x(t)=\sum_{n=-\infty}^{\infty}x_n sinc(t/f_s-n)$$
在星像处理中，采样频率$f_s=1\ pixel^{-1}$，且作假设PSF在x和y方向独立，即PSF为没有旋转角的椭圆形轮廓，此时根据星像脉冲采样对星像在像素平面的连续函数分布重建公式为：
$$f(x,y)=\sum_{n=-\infty}^{\infty}\sum_{m=-\infty}^{\infty}p_{mn}sinc(x-m)sinc(y-n)$$
其中 m 为 x 方向上的序列（列）， n 为 y 方向上的序列（行），$p_{mn}$ 为 m 和 n 像素处（m列n行）的中心脉冲采样。
对 ij 像素进行积分，可以得到 ij 像素的积分采样值，即：
$$F_{ij} = \int_j\int_i f(x,y) dxdy = \int_j\int_i \sum_{n=-\infty}^{\infty}\sum_{m=-\infty}^{\infty}p_{mn}sinc(x-m)sinc(y-n) dxdy$$
对积分和求和进行互换，且因为$p_{mn}$与 ij 无关，故$F_{mn}$即为
$$\begin{array}{lll}
   & F_{ij} & = \sum_{n=-\infty}^{\infty}\sum_{m=-\infty}^{\infty} \int_j\int_i p_{mn}sinc(x-m)sinc(y-n) dxdy \\
   & & = \sum_{n=-\infty}^{\infty}\sum_{m=-\infty}^{\infty} p_{mn} \int_i sinc(x-m) dx \int_j sinc(y-n) dy \\
   & & = \sum_{n=-\infty}^{\infty}\sum_{m=-\infty}^{\infty} p_{mn} s_{im} s_{jn} \\
   & & = S_i(m) \cdot P \cdot S_j^T(n)
\end{array}$$
其中$s_{im}=\int_i sinc(x-m) dx$，由于x的积分区间为只根据i确定的长度为1单位像素的区间，因此该积分只与i,m有关，故记为$s_{im}$，同理，$s_{jn}=\int_j sinc(y-n) dy$。$S_i, S_j$分别为$s_{im}, s_{jn}$在mn从负无穷到无穷的行向量，$P$为$p_{mn}$在mn从负无穷到无穷的矩阵。
若将ij从小到大的范围排列，$F_{ij}$组合为矩阵，定义为$\mathbf{F}$，以$S_i$为列元素的列向量定义为$\mathbf{S}$，则
$$\mathbf{F} = \mathbf{S}(m,i) \cdot P \cdot \mathbf{S}^T(n,j)$$
于是可以从$\mathbf{F}$，即底片像素值矩阵中，反推P，即底片像素中心脉冲采样矩阵：
$$P = \mathbf{S}(m,i)^{-1} \cdot \mathbf{F} \cdot \mathbf{S}^T(n,j)^{-1}$$
$$\mathbf{S}(m,i) =
\begin{bmatrix}
   & \int_i sinc(x-m) dx \; for \; m \in [-\infty, \infty] & \cdots\\
   & \; for \; i \in [pixel_{min}, pixel_{max}] & \\
   & \vdots &  \cdots
\end{bmatrix}$$

#### Shannon重构-程序设计

对于一块最大为 $M\times N$ 的底片，从第1行第1列起算，起算中心点坐标为(0.5,0.5)，最终中心点坐标为(M-0.5,N-0.5)，不考虑这之外的离散脉冲采样序列 m ，也不考虑这之外的积分，上述公式可写为：
$$\begin{array}{lll}
   & \mathbf{S}(m,i) = \mathbf{S}(M)& =
   \begin{bmatrix}
      & \int_i^{i+1} sinc(x-m) dx \; for \; m \in [1, M]-0.5 & \cdots\\
      & \; for \; i \in [0, M-1] & \\
      & \vdots &  \cdots
   \end{bmatrix} \\
   & & =
   \begin{bmatrix}
      & \int_{-0.5}^{0.5} sinc(x) dx & \int_{-1.5}^{-0.5} sinc(x) dx  & \cdots & \int_{-M+0.5}^{-M+1.5} sinc(x) dx \\
      & \int_{0.5}^{1.5} sinc(x) dx & \int_{-0.5}^{0.5} sinc(x) dx & \cdots & \int_{-M+1.5}^{-M+2.5} sinc(x) dx \\
      & \vdots &  \vdots & \ddots & \vdots \\
      & \int_{M-1.5}^{M-0.5} sinc(x) dx & \int_{M-2.5}^{M-1.5} sinc(x) dx & \cdots & \int_{-0.5}^{0.5} sinc(x) dx
   \end{bmatrix} \\
   & & =
   \begin{bmatrix}
      & \int_{-0.5}^{0.5} sinc(x) dx & \int_{0.5}^{1.5} sinc(x) dx  & \cdots & \int_{M-1.5}^{M-0.5} sinc(x) dx \\
      & \int_{0.5}^{1.5} sinc(x) dx & \int_{-0.5}^{0.5} sinc(x) dx & \cdots & \int_{M-2.5}^{M-1.5} sinc(x) dx \\
      & \vdots &  \vdots & \ddots & \vdots \\
      & \int_{M-1.5}^{M-0.5} sinc(x) dx & \int_{M-2.5}^{M-1.5} sinc(x) dx & \cdots & \int_{-0.5}^{0.5} sinc(x) dx
   \end{bmatrix}
\end{array}$$
由此可知，该函数为对称矩阵，且仅与M相关，如当M=4时：

```python
[[quad(np.sinc, -0.5+i-n, 0.5+i-n)[0] for i in range(4)] for n in range(4)]
[[quad(np.sinc, -0.5-i+n, 0.5-i+n)[0] for i in range(4)] for n in range(4)]
```

$$\mathbf{S}(4) = \begin{bmatrix}
   &0.8726542994606028 &0.07563379852190978 &-0.01672456379185432 &0.007282368975686031 \\
   &0.07563379852190978 &0.8726542994606028 &0.07563379852190978 &-0.01672456379185432 \\
   &-0.01672456379185432 &0.07563379852190978 &0.8726542994606028 &0.07563379852190978 \\
   &0.007282368975686031 &-0.01672456379185432 &0.07563379852190978 &0.8726542994606028
\end{bmatrix}$$

#### Shannon重构-结果显示

##### Shannon重构-对理想高斯型函数进行重构，计算各种残差

此条件下，设定PSF为理想高斯函数，PSF函数序列为每像素中心的脉冲采样值，PSF积分序列为每像素的高斯函数积分，PSF香农重构序列为PSF积分序列经过香农插值原理重构后的序列。对这三种PSF分别进行拟合，并对拟合后得到的高斯函数进行函数序列采样和积分序列采样，其残差一览图如下：
![shannon-rebuild-residual](../../media/shannon-rebuild-residual.png)
由图可得出以下结论：

1. 积分采样与脉冲采样的残差约为2%，且两次积分采样与脉冲采样的残差约为4%，大概为线性叠加。其残差形状为中凹缘凸，也就是积分采样比脉冲采样更矮更胖。
2. 对高斯函数的拟合误差小于 $10^{-14}$ 量级，分别积分后有所扩大，达到 $10^{-13}$ 量级。
3. 对PSF积分序列的高斯函数的拟合误差远大于对PSF脉冲序列的拟合误差，达到 $2.5\times 10^{-3}$ 量级。原因大概为由积分序列的形状偏离高斯形状，其残差呈现一个复杂的圆形凹坑上四个高台的形状。
4. 根据香农插值原理得到的反推函数序列与原函数序列的残差为 $1.7\times 10^{-5}$ 量级，且为格栅状。经过高斯函数拟合后，拟合反推函数序列与反推函数序列的残差为 $1.6\times 10^{-5}$ 量级，且同为格栅状，而拟合反推函数序列与原函数序列的残差仅有 $2.5\times 10^{-6}$ ，可见这种由于香农插值导致的格栅状误差大部分被拟合滤掉了，但依然有一部分影响传递到了形状上，使得拟合反推函数序列比原函数序列更矮更胖。且经过积分没有放大，拟合反推积分序列与原积分序列的残差依然在 $2.5\times 10^{-6}$ 量级。

##### Shannon重构-对PSF数据文件进行单高斯拟合重构，计算各种残差

残差一览图如下：
![shannon-rebuild-CSST-single-gaussian-residual](../../media/shannon-rebuild-CSST-single-gaussian-residual.png)
由图可得出结论：

1. 重构的误差主要来自三部分：原PSF非高斯型的偏差、积分值拟合与函数值拟合的偏差、将积分值拟合当作函数值拟合后再次积分的偏差，这其中第三个最大，第一个次之，第二个最小。以下将一一说明。
2. 从图13中可以看出，原PSF非高斯型的偏差有0.0026左右，其中包含了香农重构时PSF非高斯型的微小误差
3. 由图5，积分拟合与psf的偏差有0.0030左右，包含了图15中所揭示的积分拟合与函数值拟合的偏差，也就是Shannon重构能够起效的地方，大概为0.0004。如果对积分拟合后的函数进行插值，也可得到像素位置变化时的PSF，但考虑到积分拟合的拟合效果在数据点上最好，经插值后会引入新的误差，最终由于积分拟合和函数拟合的差别所导致的PSF偏差一定大于0.0004。
4. 由图7，将积分值拟合当作函数值拟合，后续再次积分得到不同像素位置时的PSF时，总误差为0.0063，扣掉前两个影响，可得积分值当作函数值拟合后积分的偏差大概为0.003以上。

##### Shannon重构-对PSF数据进行三高斯拟合重构，计算各种残差

残差一览图如下：
![shannon-rebuild-CSST-trible-gaussian-residual](../../media/shannon-rebuild-CSST-trible-gaussian-residual.png)
由图可得出结论：

1. 图13中看出原PSF非高斯型的偏差有0.00076
2. 图5中看出积分拟合与psf偏差0.00081，积分拟合与函数拟合的偏差大概0.00005
3. 图7中看出误将积分拟合再次积分的偏差有0.0042

### 采用迭代法重构

#### 迭代法重构-理论设计

Assume a gaussian function $g_0$, integral it and get a $psf_0$, fit the psf and get a fitting function $fit$, then integral and get a rebuild psf $re$.
理论上，若某次迭代中
$$g_0=fit_n$$
那么，
$$psf_0=re_n$$
Because, from $g$ to $psf$ and from $fit$ to $re$, the operation is similar, as integral. So, it's natural to use the difference between $re$ and $fit$ to reveal the difference between $g$ and $psf$, by this way:
$$psf_0-g_0 \approx re_0-fit_0$$
Assume the intrgral process as positive, and consider rebuild the disperse sample as $disp_i$, as a sample directly from $g_0$, so:
$$disp_0 \approx psf_0 - re_0 + fit_0 \approx 2\times psf_0 - re_0$$
And for the next steps, a new fitting $fit_i$ is generated based on $disp_{i-1}$, and a new rebuild psf $psf_i$ is generate by integrate $fit_i$. So $disp$ updates as the following:
$$disp_i - disp_{i-1} = PSF_0 - re_i$$
When $disp_n - disp_{n-1}$ restain itself to a minimum approx to 0, it means $PSF_0 - re_n$.

#### 迭代法重构-程序设计

route:
![PSF积分采样转脉冲采样的迭代法重构](../../media/PSF积分采样转脉冲采样的迭代法重构.png)

Assume a gaussian function g, integral it to psf.
Fitting to psf and get a fit0, integral to re0, then disp0 = 2*psf - re0.
When disp(i) - disp(i-1) > threshold, repeat disp(i) -> fit(i+1) -> re(i+1) -> disp(i+1), in where disp(i+1) = disp(i) + psf - re(i).

#### 迭代法重构-结果展示

##### 理想高斯函数实验

此条件下，设定PSF为理想高斯函数，PSF函数序列为每像素中心的脉冲采样值，PSF积分序列为每像素的高斯函数积分，PSF重构序列为PSF积分序列经过迭代重构后的序列。对这三种PSF分别进行拟合，并对拟合后得到的高斯函数进行函数序列采样和积分序列采样，其残差一览图如下：
![iteration-rebuild-residual](../../media/iteration-rebuild-residual.png)

从图中可以得出如下结论：
1. 对高斯函数的离散值进行拟合并积分的残差最小，到1e-15至1e-14的量级。
2. 对高斯函数的积分值（PSF）进行拟合的残差次小，有2e-4的量级，且为中心对称的四高台状。
3. 迭代重构的结果残差也很小。disp离散序列的重构和高斯函数离散值的残差有0.0011，而对disp序列的拟合与高斯函数离散值的残差只有4e-10量级，积分和高斯函数积分值的残差也为4e-10量级。

迭代diff下降曲线：
![iteration-rebuild-lossDecline](../../media/iteration-rebuild-lossDecline.png)

因此选取threshold为1e-9

##### 单高斯拟合实验

迭代diff曲线:
![](../../media/iteration-rebuild-lossDecline-singleFitting.png)

由于偏离高斯形状的部分，会导致混淆。

##### 三高斯拟合实验

迭代diff曲线:
![](../../media/iteration-rebuild-lossDecline-tribleFitting.png)

如图所示，由于三高斯拟合的自由度过高，此迭代无法收敛。

#### 迭代法重构-理论设计二

由于上述方法中，尽管通过上述迭代逻辑可以实现1e-10次的精度，但是只有re和psf重合了，fun与disp却存在很大的偏差，这导致在实际应用中，很容易出现偏离高斯函数的PSF使得迭代过程产生混淆，进而迭代不收敛。
因此，需要考虑如何让disp尽可能接近fun，才能达到一个理想状态的收敛。尽管在实际应用中fun是未知的，但基于假设，应该为一个高斯函数，因此，disp的产生可以不仅仅基于psf和re，而是增加一个从fit到fit_disp的过程，用高斯函数作为disp的限制来进行迭代，防止偏差累加导致disp越来越非高斯。

## 基于泊松噪声的原图像先验泊松重建贝叶斯拟合

由于每个像素都是光子概率的泊松噪声，因此对原图像进行PSF拟合，得到星像中心和流量值之后，作为先验值，用随即行走对每个像素进行重建，重建后再进行PSF拟合，最终得到拟合结果的贝叶斯统计分布。取其最概然值为拟合结果。
