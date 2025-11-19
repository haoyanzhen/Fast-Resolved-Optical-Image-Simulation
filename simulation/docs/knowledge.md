# knowledge in image simulation

Author: hyz
Date:   2024-04-26

## choose of FWHM

According Nyquist-Shannon sample theorem, a well sample frequecy should more than 2 times of the bandwidth of the signal.
The bandwidth of Gaussian function could be calculated as follow:

$$\begin{array}{lll}
    & f(x) &= A\cdot e^{-\frac{(x-\mu)^2}{2\sigma^2}} \\
    & F(\xi) &= \int_{-\infty}^{\infty} f(x) e^{-i2\pi\xi x}dx \\
    &        &= \int_{-\infty}^{\infty} A\cdot e^{-\frac{(x-\mu)^2}{2\sigma^2}} \cdot e^{-i2\pi\xi x}dx \\
    &        &= \int_{-\infty}^{\infty} A\cdot e^{-\frac{(x-\mu)^2}{2\sigma^2}-i2\pi\xi x}dx
\end{array} $$
Set $a = \frac{1}{2\sigma^2}$, then,
$$\begin{array}{lll}
    & F(\xi) &= \int_{-\infty}^{\infty} A\cdot e^{-ax^2+2a\mu x-a\mu^2-i2\pi\xi x}dx \\
    &        &= \int_{-\infty}^{\infty} A\cdot e^{-ax^2+(2a\mu-2i\pi\xi)x- a\mu^2}dx \\
    &        &= \int_{-\infty}^{\infty} A\cdot e^{-ax^2+(2a\mu-2i\pi\xi)x -(a\mu^2-2i\pi\xi\mu-\frac{\pi^2\xi^2}{a})-2i\pi\xi\mu-\frac{\pi^2\xi^2}{a}}dx \\
    &        &= \int_{-\infty}^{\infty} A\cdot e^{-(\sqrt{a}x-\sqrt{a} \mu+\frac{i\pi\xi}{\sqrt{a}})^2-2i\pi\xi\mu-\frac{\pi^2\xi^2}{a}}dx \\
    &        &= A\cdot e^{-2i\pi\xi\mu-\frac{\pi^2\xi^2}{a}}\int_{-\infty}^{\infty} e^{-a(x-\mu+\frac{i\pi\xi}{a})^2}dx
\end{array}$$
Because every Gaussian definite integral could be calculated as $\int_{-\infty}^{\infty} e^{-a(x+b)^2}dx=\sqrt{\frac{\pi}{a}}$, so the formula above could be writen as:
$$\begin{array}{lll}
    & F(\xi) &= A\cdot e^{-2i\pi\xi\mu-\frac{\pi^2\xi^2}{a}}\int_{-\infty}^{\infty} e^{-a(x-\mu+\frac{i\pi\xi}{a})^2}dx \\
    &        &= A\cdot e^{-2i\pi\xi\mu-\frac{\pi^2\xi^2}{a}} \cdot \sqrt{\frac{\pi}{a}} \\
    &        &= A\cdot \sqrt{2\pi}\cdot\sigma\cdot e^{-2i\pi\mu\xi-2\pi^2\sigma^2\xi^2} \\
    &        &= A\cdot \sqrt{2\pi}\cdot\sigma\cdot e^{-2\pi^2\sigma^2(\xi^2+\frac{i\mu}{\pi\sigma^2}\xi-\frac{\mu^2}{4\pi^2\sigma^4})-\frac{\mu^2}{2\sigma^2}} \\
    &        &= A\cdot \sqrt{2\pi}\cdot\sigma\cdot e^{-2\pi^2\sigma^2(\xi+\frac{i\mu}{2\pi\sigma^2})^2-\frac{\mu^2}{2\sigma^2}} \\
    &        &= A\cdot \sqrt{2\pi}\cdot\sigma\cdot e^{-\frac{\mu^2}{2\sigma^2}}\cdot e^{-2\pi^2\sigma^2(\xi+\frac{i\mu}{2\pi\sigma^2})^2} \\
\end{array}$$
相当于新的均值为 $-\frac{i\mu}{2\pi\sigma^2}$，新的方差为 $\frac{1}{2\pi\sigma}$，新的强度值为 $A\cdot \sqrt{2\pi}\cdot\sigma\cdot e^{-\frac{\mu^2}{2\sigma^2}}$ 的高斯分布。
According Nyquist-Shannon sample theorem, sample frequency should bigger than 2 times of bandwidth. 此处假设傅里叶变换后的高斯函数的宽度为 $\pm 3\sigma$，采样频率为像素尺寸的倒数 $\frac{1}{l}$ ，即：
$$\frac{1}{l}>\frac{1}{2\pi\sigma}\cdot 6\cdot 2 \\
\frac{\sigma}{l} > \frac{6}{\pi}$$
由于高斯函数的半高全宽和方差之间存在如下关系：$FWHM = 2\sqrt{2\ln2}\cdot\sigma$，故：
$$\frac{FWHM}{l}=2\sqrt{2\ln2}\cdot\frac{\sigma}{l} > 2\sqrt{2\ln2}\cdot\frac{6}{\pi} \approx 4.497$$
若将高斯函数的宽度当作 $\pm 1\sigma$，则半高全宽与像素尺寸的比例关系为：
$$\frac{FWHM}{l} > 2\sqrt{2\ln2}\cdot\frac{2}{\pi} \approx 1.499$$
这是符合大多数照相底片设计的情况。

## FFT for integral in pixel

早期推导：

$F\{c\} = -\frac{exp(-i\omega_xm-i\omega_yn)}{\omega_x\omega_y}(e^{-i\omega_x}-1)(e^{-i\omega_y}-1)$

$F\{g\} = A2\pi\sigma_x\sigma_y exp(-i\omega_x\mu_x-\frac{1}{2}\sigma_x^2\omega_x^2-i\omega_y\mu_y-\frac{1}{2}\sigma_y^2\omega_y^2)$

$F\{I\} = F\{c\}F\{g\} = -\frac{A2\pi\sigma_x\sigma_y e^{-i\omega_xm-i\omega_yn}}{\omega_x\omega_y}(e^{-i\omega_x}-1)(e^{-i\omega_y}-1)exp(-i\omega_x\mu_x-\frac{1}{2}\sigma_x^2\omega_x^2-i\omega_y\mu_y-\frac{1}{2}\sigma_y^2\omega_y^2)$

---

在光学CCD成像中，或许可以将理想光学成像过程视为PSF函数与像素二元矩形函数的卷积。
其中矩形函数$c_{mn}(x,y)$表示第m行第n列个像素随xy分布的强度：

$$c_{mn}(x,y) = \begin{cases}
& 1, x\in[m, m+1], y\in[n,n+1]; m,n\in[0,N-1]\\
& 0, otherwise
\end{cases}$$

像素矩形函数在CCD上构成一个阵列：

$$\mathbb{C}=\begin{bmatrix}
&c_{00}, &c_{10}, &\cdots, &c_{m0}\\
&c_{01}, &c_{11}, &\cdots, &c_{m1}\\
&\vdots &\ddots&&\vdots\\
&c_{0n}, &c_{1n}, &\cdots, &c_{mn}
\end{bmatrix}$$

其中对于每个$c_{mn}$，其傅里叶变换为：
$$F_c(\omega_x,\omega_y)=\cal{F\{c_{mn}\}} = \int_{-\infty}^{\infty}\int_{-\infty}^{\infty}c_{mn}(x,y)e^{-i\omega_x x}e^{-i\omega_y y}dxdy$$

由于卷积定理$$h=f*g=\cal{F^{-1}}\{\cal{F}\{f\}\cdot\cal{F}\{g\}\}=\cal{F^{-1}}\{\rm F\cdot G\}=\cal{F^{-1}} \{\rm H\}$$
其中$$h(t)=\int f(\tau)\cdot g(t-\tau)d\tau$$
$$F(w)=\cal{F}\{f\}=\int_{-\infty}^{\infty}f(t)e^{-iwt}dt$$
$$G(w)=\cal{F}\{g\}=\int_{-\infty}^{\infty}g(t)e^{-iwt}dt$$
$$H(w)=F(w)\cdot G(w)=\int_{-\infty}^{\infty}f(t)e^{-iwt}dt \int_{-\infty}^{\infty}g(t)e^{-iwt}dt$$

对于像素矩形函数$c(m,n)$和高斯函数$g(x,y)$，其最终的像素分布可写为

$$h_{mn}=\int_{-\infty}^{\infty}\int_{-\infty}^{\infty} c_{mn}(x,y)\cdot g(x,y)dxdy = \int_n^{n+1}\int_m^{m+1} g(x,y) dxdy$$
$$\mathbb{H}=\begin{bmatrix}
    &h_{00}, &h_{10}, &\cdots, &h_{m0}\\
    &h_{01}, &h_{11}, &\cdots, &h_{m1}\\
    &\vdots, &\ddots, &&\vdots\\
    &h_{0n}, &\cdots, &&h_{mn}
\end{bmatrix}$$

问题记录：
1. 对每个$h_{mn}$，可否写成卷积形式，以利用卷积定理？假设令$$h_{mn}^*(\xi,\eta)=g*c=\int_{-\infty}^{\infty}\int_{-\infty}^{\infty} g(x,y) \cdot c_{mn}(\xi-x,\eta-y) dxdy$$此时:$$h_{mn}=h_{mn}^*(2m+1, 2n+1)=\int_{-\infty}^{\infty}\int_{-\infty}^{\infty} g(x,y) \cdot c_{mn}(2m+1-x,2n+1-y) dxdy=\int_n^{n+1}\int_m^{m+1} g(x,y) dxdy$$
2. 可否同时对$h_{mn}$做计算以得到$\mathbb{H}$？

## sample of linearly probability function

Use CDF method:

1. 求概率分布函数PDF
2. 求累积分布函数CDF
3. 对CDF的y值从0~1进行随机选取，其对应的x值即为随机选取的符合PDF的随机数。即：求CDF的逆函数。

Following is the function progress:

For PSF, assume a line is started from $x_{min}$, the function can be express as:
$$P(x) = kx+b (kx_{min}+b>=0, kx+b>=0)$$

For CDF:
$$\begin{aligned}
C(x) &= \int_{x_{min}}^{x} P(x)dx \\
&=(\frac{1}{2}kx^2+bx)|_{x_{min}}^x \\
&=\frac{1}{2}kx^2+bx+c
\end{aligned}$$

For anti-CDF:
$$x = \frac{-b\pm \sqrt{b^2-2k(c-C(x))}}{k}$$

If $k>0$, the center line is $x=-\frac{b}{k}$, at the center P(x)>=0, and because $kx+b>0$, so $x < -\frac{b}{k}$, CDF is the left part of the quadratic function, $$x = \frac{-b - \sqrt{b^2-2k(c-C(x))}}{k}$$
In the other case, if $k<0$, also because $kx+b>0$, so $x > -\frac{b}{k}$, CDF is the right part of the quadratic function, $$x = \frac{-b + \sqrt{b^2-2k(c-C(x))}}{k}$$

Then choose C(x) in [0,1] by a uniformly random way, the x will be a random sample following a distribution described by the raw linear function.

另外，在已知k,$x_{min}$,$x_{max}$的情况下，有：
$$\begin{cases}
    \int_{x_{min}}^{x_{max}}P(x)dx = \frac{1}{2}kx_{max}^2 + bx_{max}-\frac{1}{2}kx_{min}^2-bx_{min}=1 \\
    k x_{max} + b = 0
\end{cases}$$
此时
$$\begin{cases}
    b = \frac{1-(\frac{1}{2}kx_{max}^2-\frac{1}{2}kx_{min}^2)}{x_{max}-x_{min}} \\
    k = -\frac{b}{x_{max}}
\end{cases}$$
可得
$$\begin{cases}
    k = -\frac{2}{(x_{max}-x_{min})^2}\\
    b = \frac{2x_{max}}{(x_{max}-x_{min})^2}
\end{cases}$$

## dark current distribution

As distribution map in [astropy guide](https://www.astropy.org/ccd-reduction-and-photometry-guide/v/dev/notebooks/03-02-Real-dark-current-noise-and-other-artifacts.html), a typical distribution could be shown as ![dark current distribution](../media/03-02-Real-dark-current-noise-and-other-artifacts_12_0.png). It's reasonable to assume that dark current follows:
$$log(PDF(dc)) = k\cdot log(dc) + b$$
so, there is $$10^{PDF(dc)} = 10^{k\cdot log(dc) + b}$$
$$PDF(dc) = dc^k \cdot 10^b$$

Sample from the above PDF:
$$CDF(x)=\int_{x_{min}}^x b^* x^k dx = \frac{b^*}{k+1}\cdot(x^{k+1}-x_{min}^{k+1})$$
And, k is the slope in the above graph, which can be evaluated as $k\approx \frac{1.25-5.7}{1}=-4.45$, and $CDF(x_{max})=\frac{b^*}{k+1}\cdot(x_{max}^{k+1}-x_{min}^{k+1})=1$, so:
$$b^*=\frac{k+1}{x_{max}^{k+1}-x_{min}^{k+1}}$$
So:
$$x = (\frac{k+1}{b^*}CDF+x_{min}^{k+1})^{\frac{1}{k+1}}=((x_{max}^{k+1}-x_{min}^{k+1}) \cdot CDF+x_{min}^{k+1})^{\frac{1}{k+1}}$$
In which CDF is randomly choosed from $[0,1]$.\
Assume $k=-4.45, x_{min}=0.01, x_{max}=100$, we have:
$$x\approx(-7.94\times10^6\cdot CDF+7.94\times 10^6)^{-0.3}$$
Assume $k=-4.45, x_{min}=0.001, x_{max}=1000$, we have:
$$x\approx(-2.24\times 10^{10}\cdot CDF+2.24\times 10^{10})^{-0.3}$$

## poisson noise analyse

Poisson noise is caused by sampling process. Because of the stacial time recieving samples, an expected sample count will be more or less for the time cut. So it always happens with the stable uniform samplers, and it happens with each sampler. Mention if the sampler is not uniform or stable, the sample acount could also be more of less because of not only poisson noise but also the un-uniform feature.

Normally, the $\sigma$ of poisson noise is closed related by the expected sample count, with: $$\sigma_{i}=\sqrt{N_i}$$
What is interesting is that even if there are multiple samplers which are completely uncorrelated, the $\sigma$ of poisson noise also obeys the same rule: $$\sigma_{total}=\sqrt{N_{total}}$$
because: $$\sigma_{total}=\sqrt{\sum_i \sigma_i^2}=\sqrt{\sum_i N_i}=\sqrt{N_{total}}$$

## dynamic range of mag

For a telescope, the flux and ADU(Analog-to-Digital Unit, means the value of pixel) follows relationship as $ADU = flux // gain$. So when ignore the number behind point, there is $flux = ADU \cdot gain$.
So, a dynamic range of mag can be expressed as: $$\Delta mag = mag_{max}-mag_{min} = -2.5\cdot \log{flux_{min}} - (-2.5\cdot \log{flux_{max}}) = 2.5\cdot\log{\frac{ADU_{max}}{ADU_{min}}}$$.
Therefore, any two parameters known will definitely determine the third parameter. For an example: if $\Delta mag = 8, ADU_{max} = 65535$, then $ADU_{min}$ should be around 40.

## Normalization of functional psf with 2D gaussian

Frist derive 2D gaussian function inifinite integral, according to knowledge in [wiki](https://zh.wikipedia.org/wiki/%E9%AB%98%E6%96%AF%E7%A7%AF%E5%88%86):
$$\int e^{-\frac{1}{2}\sum_{i,j=1}^n A_{ij}x_i x_j + \sum_{i=1}^n B_i x_i}d^n x = \sqrt{\frac{(2\pi)^n}{det A}} e^{\frac{1}{2}B^TA^{-1}B}$$
and 2D gaussian function used in functional psf build can change form to this:
$$I = \int A e^{-\frac{(x-\mu_x)^2}{2\sigma_x^2}-\frac{(y-\mu_y)^2}{2\sigma_y^2}}dx = A\cdot \int e^{-\frac{x^2}{2\sigma_x^2}-\frac{y^2}{2\sigma_y^2}+\frac{\mu_x x}{\sigma_x^2}+\frac{\mu_y y}{\sigma_y^2}-\frac{\mu_x^2}{2\sigma_x^2}-\frac{\mu_y^2}{2\sigma_y^2}}dx=A\cdot e^{-\frac{\mu_x^2}{2\sigma_x^2}-\frac{\mu_y^2}{2\sigma_y^2}}\cdot \sqrt{\frac{(2\pi)^2}{det A_1}}\cdot e^{\frac{1}{2}A_2^TA_1^{-1}A_2}$$
in which, $A_1=\begin{bmatrix}
\frac{1}{\sigma_x^2} &, &0 \\
0 &, & \frac{1}{\sigma_y^2}
\end{bmatrix}$, $A_2=\begin{bmatrix}
    \frac{\mu_x}{\sigma_x^2} \\
    \frac{\mu_y}{\sigma_y^2}
\end{bmatrix}$, and we can get $A_1^{-1}=\begin{bmatrix}
    \sigma_x^2 &, &0 \\
    0 &, &\sigma_y^2
\end{bmatrix}$ and $det A_1 = \frac{1}{\sigma_x^2 \sigma_y^2}$ so the above **integral** is:
$$\begin{aligned}
    I &= A\cdot e^{-\frac{\mu_x^2}{2\sigma_x^2}-\frac{\mu_y^2}{2\sigma_y^2}}\cdot \sqrt{(2\pi)^2\cdot \sigma_x^2 \sigma_y^2} \cdot e^{\frac{1}{2}
    \begin{bmatrix}
        \frac{\mu_x}{\sigma_x^2} &\frac{\mu_y}{\sigma_y^2}
    \end{bmatrix} \cdot
    \begin{bmatrix}
        \sigma_x^2 &, &0 \\
        0 &, &\sigma_y^2
    \end{bmatrix} \cdot
    \begin{bmatrix}
        \frac{\mu_x}{\sigma_x^2} \\
        \frac{\mu_y}{\sigma_y^2}
    \end{bmatrix}} \\
    &= A \cdot e^{-\frac{\mu_x^2}{2\sigma_x^2}-\frac{\mu_y^2}{2\sigma_y^2}} \cdot 2\pi\sigma_x\sigma_y \cdot e^{\frac{1}{2}(\frac{\mu_x^2}{\sigma_x^2}+\frac{\mu_y^2}{\sigma_y^2})} \\
    &= A\cdot 2\pi\sigma_x\sigma_y
\end{aligned}$$

If for 2D gaussian with an angle in coordination:
$$\begin{aligned}
    I
    &= \int A e^{-\frac{(x-\mu_x)^2}{2\sigma_x^2} - \frac{\rho(x-\mu_x)(y-\mu_y)}{2\sigma_x\sigma_y}-\frac{(y-\mu_y)^2}{2\sigma_y^2}}dx \\
    &= A\cdot \int e^{-\frac{1}{2}(\frac{x^2}{\sigma_x^2}+\frac{y^2}{\sigma_y^2}+\frac{\rho x y}{\sigma_x\sigma_y})+(\frac{\mu_x}{\sigma_x^2}+\frac{\rho \mu_y}{2\sigma_x \sigma_y})x + (\frac{\mu_y}{\sigma_y^2}+\frac{\rho\mu_x}{2\sigma_x\sigma_y})-\frac{\mu_x^2}{2\sigma_x^2}-\frac{\mu_y^2}{2\sigma_y^2}-\frac{\rho \mu_x \mu_y}{2 \sigma_x \sigma_y}}dx \\
    &=A\cdot e^{-\frac{\mu_x^2}{2\sigma_x^2}-\frac{\mu_y^2}{2\sigma_y^2}-\frac{\rho \mu_x \mu_y}{2 \sigma_x \sigma_y}}\cdot \sqrt{\frac{(2\pi)^2}{det A_1}}\cdot e^{\frac{1}{2}A_2^TA_1^{-1}A_2}
\end{aligned}$$
In which, $A_1=\begin{bmatrix}
\frac{1}{\sigma_x^2} &, &\frac{\rho}{2\sigma_x\sigma_y} \\
\frac{\rho}{2\sigma_x\sigma_y} &, & \frac{1}{\sigma_y^2}
\end{bmatrix}$, $A_2=\begin{bmatrix}
    \frac{\mu_x}{\sigma_x^2}+\frac{\rho \mu_y}{2\sigma_x \sigma_y} \\
    \frac{\mu_y}{\sigma_y^2}+\frac{\rho\mu_x}{2\sigma_x\sigma_y}
\end{bmatrix}$, and we can get $A_1^{-1}=\frac{4\sigma_x^2 \sigma_y^2}{4-\rho^2}\begin{bmatrix}
    \frac{1}{\sigma_y^2} &, &-\frac{\rho}{2\sigma_x\sigma_y} \\
    -\frac{\rho}{2\sigma_x\sigma_y} &, &\frac{1}{\sigma_x^2}
\end{bmatrix}$ and $det A_1 = \frac{4-\rho^2}{4 \sigma_x^2 \sigma_y^2}$ so the **integral** is:
$$\begin{aligned}
    &=A\cdot e^{-\frac{\mu_x^2}{2\sigma_x^2}-\frac{\mu_y^2}{2\sigma_y^2}-\frac{\rho \mu_x \mu_y}{2 \sigma_x \sigma_y}}\cdot \sqrt{\frac{(2\pi)^2}{\frac{4-\rho^2}{4 \sigma_x^2 \sigma_y^2}}} \cdot e^{\frac{1}{2}
    \begin{bmatrix}
        \frac{\mu_x}{\sigma_x^2}+\frac{\rho \mu_y}{2\sigma_x \sigma_y}, &\frac{\mu_y}{\sigma_y^2}+\frac{\rho\mu_x}{2\sigma_x\sigma_y}
    \end{bmatrix} \cdot
    \frac{4\sigma_x^2 \sigma_y^2}{4-\rho^2}
    \begin{bmatrix}
        \frac{1}{\sigma_y^2} &, &-\frac{\rho}{2\sigma_x\sigma_y} \\
        -\frac{\rho}{2\sigma_x\sigma_y} &, &\frac{1}{\sigma_x^2}
    \end{bmatrix} \cdot
    \begin{bmatrix}
        \frac{\mu_x}{\sigma_x^2}+\frac{\rho \mu_y}{2\sigma_x \sigma_y} \\
        \frac{\mu_y}{\sigma_y^2}+\frac{\rho\mu_x}{2\sigma_x\sigma_y}
    \end{bmatrix}} \\
    &= A \cdot e^{-\frac{\mu_x^2}{2\sigma_x^2}-\frac{\mu_y^2}{2\sigma_y^2}-\frac{\rho \mu_x \mu_y}{2 \sigma_x \sigma_y}} \cdot \frac{4\pi\sigma_x\sigma_y}{\sqrt{4-\rho^2}} \cdot e^{\frac{1}{2}\frac{4\sigma_x^2 \sigma_y^2}{4-\rho^2}\cdot
        [(\frac{\mu_x}{\sigma_x^2}+\frac{\rho \mu_y}{2\sigma_x \sigma_y})^2\frac{1}{\sigma_y^2} - (\frac{\mu_x}{\sigma_x^2}+\frac{\rho \mu_y}{2\sigma_x \sigma_y})(\frac{\mu_y}{\sigma_y^2}+\frac{\rho\mu_x}{2\sigma_x\sigma_y})\frac{\rho}{\sigma_x\sigma_y}+(\frac{\mu_y}{\sigma_y^2}+\frac{\rho\mu_x}{2\sigma_x\sigma_y})^2\frac{1}{\sigma_x^2}] }\\
    &= A \cdot e^{-\frac{\mu_x^2}{2\sigma_x^2}-\frac{\mu_y^2}{2\sigma_y^2}-\frac{\rho \mu_x \mu_y}{2 \sigma_x \sigma_y}} \cdot \frac{4\pi\sigma_x\sigma_y}{\sqrt{4-\rho^2}} \cdot e^{\frac{1}{2}\frac{4\sigma_x^2 \sigma_y^2}{4-\rho^2}\cdot
        [\frac{\mu_x^2}{\sigma_x^4\sigma_y^2}+\frac{\rho\mu_x\mu_y}{\sigma_x^3\sigma_y^3}+\frac{\rho^2\mu_y^2}{4\sigma_x^2\sigma_y^4 }-\frac{\rho\mu_x\mu_y}{\sigma_x^3\sigma_y^3}-\frac{\rho^2\mu_x^2}{2\sigma_x^4\sigma_y^2}-\frac{\rho^2\mu_y^2}{2\sigma_x^2\sigma_y^4}-\frac{\rho^3\mu_x\mu_y}{4\sigma_x^3\sigma_y^3}+\frac{\mu_y^2}{\sigma_x^2\sigma_y^4}+\frac{\rho\mu_x\mu_y}{\sigma_x^3\sigma_y^3}+\frac{\rho^2\mu_x^2}{4\sigma_x^4\sigma_y^2}]}\\
    &= A \cdot e^{-\frac{\mu_x^2}{2\sigma_x^2}-\frac{\mu_y^2}{2\sigma_y^2}-\frac{\rho \mu_x \mu_y}{2 \sigma_x \sigma_y}} \cdot \frac{4\pi\sigma_x\sigma_y}{\sqrt{4-\rho^2}} \cdot e^{\frac{1}{2}\frac{4\sigma_x^2 \sigma_y^2}{4-\rho^2}\cdot
        [\frac{4-\rho^2}{4\sigma_x^2\sigma_y^2}\cdot (\frac{\mu_x^2}{\sigma_x^2}+\frac{\mu_y^2}{\sigma_y^2}+\frac{\rho\mu_x\mu_y}{\sigma_x\sigma_y})]}\\
    &= A \cdot \frac{4\pi\sigma_x\sigma_y}{\sqrt{4-\rho^2}}
\end{aligned}$$







