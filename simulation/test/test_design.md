# 测试设计

Author: haoyanzhen
Date:   2024-05-28

该文稿用于设计测试样例，以测试仿真代码的**功能可靠性**和**科学性**。

## 一览表

<style>
table {
  width: 100%;
  border-collapse: collapse;
}
 
table, th, td {
  border: 1px solid black;
}
 
/* 使得表格内容自动换行 */
td {
  max-width: 150px; /* 设置一个最大宽度，防止内容过宽 */
}
</style>

<table border='1'>
  <thead>
    <caption>
      <font size=6>功能可靠性</font>
    </caption>
  </thead>
  <tbody>
  <tr>
    <th>模块</th>
    <th>功能</th>
    <th>需求</th>
    <th>设计</th>
    <th>测试样例</th>
    <th>测试结果</th>
    <th>备注</th>
    <th>版本更新
  </tr>
  <tr>
    <th rowspan=1>object</td>
    <td rowspan=1>目标属性设计</td>
    <td>属性包含所需的内容</td>
    <td>若光学和底片部分顺利则自动通过
    <td>-
    <td>auto
    <td>-
    <td>-
  </tr>
  <tr>
    <th rowspan=6>optics</th>
    <td rowspan=1>香农重构</td>
    <td bgcolor='#3cb3e6'>添加PSF非正方矩阵的容错率</td>
    <td>添加相应的扩展算法
    <td>test_shannon_nocubic
    <td>pause
    <td>-
    <td>-
  </tr>
  <tr>
    <td rowspan=2>三高斯拟合</td>
    <td>稳定输出一个最优结果</td>
    <td>加入时间限定，且在固定初值数量里选择最优结果
    <td>test_three_gaussian_return_best_result
    <td>P
    <td>-
    <td>-
  </tr>
  <tr>
    <td>拟合结果与PSF残差小于1e-2</td>
    <td>按照底片位置选取3*3的9个方块进行拟合结果与香农重构后的离散序列的残差测试
    <td>test_three_gaussian_res
    <td>P
    <td>-
    <td>-
  </tr>
  <tr>
    <td rowspan=3>泰勒展开积分</td>
    <td rowspan=2>与psf残差低于1e-3</td>
    <td>残差过大的debug</td>
    <td>test_taylor_integrator_res_debug
    <td>P
    <td>详细记录见<a href='#泰勒展开积分与psf残差过大的问题debug'>下文链接</a>
    <td>-
  </tr>
  <tr>
    <td>按照底片位置选取3*3的9个方块进行重积分与香农重构前PSF的残差测试</td>
    <td>test_taylor_integrator_res
    <td>P
    <td>详细记录见<a href='#高斯拟合中sigma过小导致的拟合问题'>下文链接</a>
    <td>-
  </tr>
  <tr>
    <td>与传统数值积分残差低于1e-5</td>
    <td>改变像素相位测试两种积分的残差</td>
    <td>test_integrators_diff
    <td>P
    <td>-
    <td>-
  </tr>
  <tr>
    <th rowspan=3>chip</th>
    <td rowspan=1>天光背景</td>
    <td>不因数学问题报错，且输出值合理</td>
    <td>随机跑一万次图像，做数值分布</td>
    <td>test_chip_bg_pass</td>
    <td>P</td>
    <td>基本满足中间凸出，低值偏大的分布。新版本chip的bg加了至少为2个像素的辉光。
    <td>更新版本后背景的生成以g波段26星等为基底，添加了随机斜率和背景波动。
  </tr>
  <tr>
    <td rowspan=1>qe</td>
    <td>有无光谱时都可正常跑通，兼容不同光谱数据</td>
    <td>给定不同输入，测试输出结果</td>
    <td>test_qe_pass
    <td>pause
    <td>-
    <td>-
  </tr>
  <tr>
    <td rowspan=1>cti trail</td>
    <td>给出有效的cti trail map</td>
    <td>检查cti trail map是否合理，输出是否通过
    <td>test_cti_trail_pass
    <td>pause
    <td>-
    <td>-
  </tr>
  <tr>
    <th rowspan=4>main</th>
    <td rowspan=2>迭代器</td>
    <td rowspan=2>稳定输出所有可能的情况</td>
    <td>二元新旧方法比较</td>
    <td>test_iterator_two</td>
    <td>cancel</td>
    <td>由于迭代器版本更新，老方法失效，此测试作废</td>
    <td>-
  </tr>
  <tr>
    <td>多元方法与理论数量和排序比较</td>
    <td>test_iterator_more</td>
    <td>P</td>
    <td>通过，但由于数量无法准确预测，对比尚待改进</td>
    <td>改进了数量预测，实验与计算符合很好</td>
  </tr>
  <tr>
    <td>图像记录存档器</td>
    <td>所有目标都能在存档器中快速找到正确对应的图像
    <td>在目标参数空间随机采样1000次，将重新仿真和存档器调取结果相减，检查其残差
    <td>test_image_archiver_correct
    <td>P
    <td>速度很快
    <td>-
  </tr>
  <tr>
    <td>随机生成器</td>
    <td>检测随机生成器的参数分布
    <td>随机采样5000颗星，测试其分布
    <td>test_randgenerator_params_distribution
    <td>P
    <td>mag分布需要根据Gaia重新拟合一版
    <td>-
  </tr>
  </tbody>
</table>

<table border='1'>
  <thead>
    <caption>
      <font size=6>科学性</font>
    </caption>
  </thead>
  <tbody>
  <tr>
    <th>模块
    <th>功能
    <th>需求
    <th>当前状态
  </tr>
  <tr>
    <td rowspan=2>目标
    <td rowspan=2>目标光谱
    <td>光谱曲线是否符合实际
    <td>暂不考虑
  </tr>
  <tr>
    <td>光谱类型分布是否符合实际
    <td>暂不考虑
  </tr>
  <tr>
    <td rowspan=5>光学
    <td rowspan=2>PSF
    <td>PSF是否符合实际
    <td>可以考虑更新PSF
  </tr>
  <tr>
    <td>是否考虑出现故障的PSF情况，如脏点和失焦
    <td>在特定需求下，可以考虑做一定程度的仿真
  </tr>
  <tr>
    <td rowspan=3>PSF拟合
    <td>PSF拟合是否符合PSF性质
    <td>可以考虑
  </tr>
  <tr>
    <td>是否需要插值
    <td>暂不考虑
  </tr>
  <tr>
    <td>密集场的PSF变化是否较大
    <td>暂不考虑
  </tr>
  <tr>
    <td rowspan=9>底片
    <td rowspan=2>天光背景
    <td>天光背景亮度是否符合实际
    <td>可以调研
  </tr>
  <tr>
    <td>特殊的天光背景
    <td>可以考虑星团的特殊天光背景
  </tr>
  <tr>
    <td>qe
    <td>qe是否符合实际
    <td>暂不考虑
  </tr>
  <tr>
    <td>flat
    <td>flat是否符合实际
    <td>可以调研
  </tr>
  <tr>
    <td rowspan=2>dark
    <td>dark随温度的变化
    <td>可以调研
  </tr>
  <tr>
    <td>dark是否需要泊松采样
    <td>可以调研
  </tr>
  <tr>
    <td rowspan=2>cti trial
    <td>形状是否符合实际
    <td>暂不考虑
  </tr>
  <tr>
    <td>分布强度是否符合实际
    <td>暂不考虑
  </tr>
  <tr>
    <td>readout
    <td>readout是否符合实际
    <td>暂不考虑
  </tr>
  <tr>
    <td rowspan=3>遍历
    <td rowspan=3>仿真目标参数设计
    <td>参数是否满足实际
    <td>可以优化
  </tr>
  <tr>
    <td>参数是否符合CSST的观测能力
    <td>可以调研
  </tr>
  <tr>
    <td>遍历的参数设计是否能覆盖大多数情况
    <td>可以调研
  </tr>
  </tbody>
</table>

## 功能可靠性

功能是否能正常运行，以及是否有效。包含非预期计算导致的报错中止，以及未考虑到的因素导致的计算偏差。

### 目标模块可靠性

1. 需求： 能够包含仿真中所需的目标属性的表征
2. 设计： 如果光学和底片部分能顺利生成Stamp，则目标的属性是足够全的。

### 光学模块可靠性

#### 香农重构可靠性

1. 需求： 目前的香农重构只有在输入psf矩阵满足方形时成立，其他形状会报错
2. 设计： 添加相应的扩展算法，提高容错率

#### ==三高斯拟合可靠性==

1. 需求： 拟合能够稳定输出一个最优结果；最终的拟合结果与PSF残差较小
2. 设计： 更改拟合方式，或者加入时间限定，或者在固定数量里择取最优结果；按照底片位置选择3*3的9个PSF方块，测试其拟合残差

```python
def test_three_gaussian_fitting_res():
    psfid = []
    mse_list = list()
    for id in psfid:
        psf = load(id)
        fit = optics.three_gaussian_fitting(psf)
        mse = (np.sum((psf-fit)**2)/len(psf))**0.5
        mse_list.append(mse)
    plt.scatter(mse_list,'x')
```

加入时间限制的三高斯拟合结果：
![test_three_gaussian_return_best_result](../../media/test_three_gaussian_return_best_result.png)

对三高斯拟合进行限制，限制其精度必须达到一定精度后方可输出与保存。

三高斯拟合残差结果：
![test_three_gaussian_res](../../media/test_three_gaussian_res.png)

#### ==泰勒展开积分可靠性==

1. 需求： 泰勒展开积分与传统的数值积分残差足够小，小于1e-5量级。
2. 设计： 改变不同的像素相位，测试泰勒展开积分与传统数值积分的残差。

Taylor展开积分残差：
![test_taylor_integrator_res](../../media/test_taylor_integrator_res.png)

Taylor与scipy积分残差：
![test_integrators_diff](../../media/test_integrators_diff.png)

##### 泰勒展开积分与PSF残差过大的问题debug

测试中发现泰勒展开积分结果与PSF残差过大，其表现有如下几种：

- 部分残差较小，符合预期
- 部分积分约为PSF的两倍
- 部分积分非常小，且有明显的奇怪结构

粗略判断原因，是由于三高斯的积分中部分积分重复，而部分积分消失所导致的。于是用debug窗口拉取stamp的值一行一行检查，发现问题如下：

由于原本光学部分的`TelescopeOptics.pixel_integrator_trible`，其传入参数为一个`Stamp`类，并且该变量将传入三高斯的积分中。在积分函数中，计算得到的积分将会用以更改该变量，并将其重新作为输出。因此在`pixel_integrator_trible`中，所有的积分都是对该变量进行处理，后续的处理会覆盖前面的处理，并且在`pixel_integrator_trible`中叠加。

解决方案可以是简单的对传入的`Stamp`类进行一个复制，建立不同内存地址的stamp示例。但考虑到这类内存继承在积分函数中不是很有必要，因此将其改为选择性继承：
在该函数中加入`replace`参数，并默认其等于`False`，即返回一个新的内存地址的复制对象。在恒星团仿真中，可以将其设置为`True`，即直接返回输入后更改的stamp，且调用目标的`load_stamp`方法，将该stamp载入恒星属性中。
同时对main中迭代器的`painting`函数和图像记录存档器的`read_image`函数做了对应修改。

##### 高斯拟合中sigma过小导致的拟合问题

测试发现拟合与重积分存在部分明显差异，见图.
![gaussian_fit_problem_in_plot_array](../../media/gaussian_fit_problem_in_plot_array.png)

此差异是由于高斯拟合的散点采样造成的。当高斯拟合的 $\sigma$ 值足够小时，如小于0.5，那么当对应的 $\mu$ 值偏离整数格点时，高斯函数值会急速下降。而由于高斯拟合是基于整数格点进行的，所以所有的格点值都会远比该狭窄的高斯要小。但是重积分是对整个格子内进行积分，当然会将其偏离格点上的峰值也计入积分，因此高斯拟合的散点函数值要和积分值发生很大的偏离。

解决这个问题的办法可以有如下几种：

1. 在三高斯拟合中加入积分残差判断，如果其重积分与psf的残差要明显大于正常值，就令其重新进行拟合。
2. 在拟合时加入参数限制，限制其 $sigma$ 值不得低于0.5

```python
def test_taylor_integrator_res():
    optics = TelescopeOptics()
    res_list = list()
    mse_list = list()
    x, y = np.meshgrid(np.linspace(0, 1, 11), np.linspace(0, 1, 11))
    x = x.reshape(-1) + 10
    y = y.reshape(-1) + 10
    optics.load_psf()
    optics.fitting_gaussian_trible()
    for i,_ in enumerate(x):
        obj = Star((x[i],y[i]), 19, 0, 0)
        stamp_taylor = optics.pixel_integrator_trible(obj, Stamp(np.empty(20,20),0,0),method='taylor')
        stamp_scipy  = optics.pixel_integrator_trible(obj, Stamp(np.empty(20,20),0,0),method='scipy')
        res_list.append(stamp_taylor.value-stamp_scipy.value)
        mse = (np.sum((stamp_taylor.value-stamp_scipy.value)**2)/len(stamp_taylor))**0.5
        mse_list.append(mse)
    plt.scatter(mse_list)
    plt.show()
    fig, ((p1,p2,p3,p4,p5),(p6,p7,p8,p9,p10)) = plt.subplots(2,5)
    subps = ((p1,p2,p3,p4,p5),(p6,p7,p8,p9,p10))
    for i,subi in enumerate(subps):
        imi = subi.imshow(res_list[i])
        plt.colorbar(imi, ax=subi)
    fig.show()
```

### 底片可靠性

#### 天光背景可靠性

1. 需求： 确保天光背景的生成不因数学原因报错，其值都是正值，且在一定范围内
2. 设计： 在算法的基础上随机跑出一万幅天光背景，统计其总的分布规律，观察是否会报错，或出现非正常值。

```python
def test_chip_bk_pass():
    bk_all = []
    for i in range(10000):
        bk = chip.bk().reshape(-1)
        bk_all.append(bk)
    bk_all = np.concatenate(bk_all)
```

测试结果：天光背景的像素值按照下图分布
![background_value_distribution](../../media/background_value_distribution.png)

==修改：将天光背景的基值设置为由深空的25mag按照150s曝光时间得到的流量值。==
测试结果：天光背景的像素值按照下图分布
![background_value_distribution2](../../media/test_background_value_distribution2.png)

#### qe可靠性

1. 需求
   1. 在有无目标光谱时都能正常运转
   2. 在不同光谱数据（可能有缺失）可以自动处理差异（如补齐）并给出结果以及状态（如警告）
2. 设计：
   1. 对有无目标光谱的情况进行通过测试
   2. 设计不同光谱数据，进行结果可靠性测试

#### cti trail可靠性

1. 需求： 能给出有效的cti trail map（仅包含trail曲线的参数），并可以直接与未trail前的图像做卷积（会根据trail曲线在不同像素格点上的值形成一系列trail后图组，然后相加），不出数值错误
2. 设计： 检查cti trail map的数值是否合理，检查trail后叠图是否合理

### 遍历模块可靠性

#### 迭代器准确性和完备性

1. 需求： 确保迭代器能够稳定输出所有可能的情况
2. 设计： 根据已有的二元手动遍历代码，与多元自动迭代器的二元输出结果进行比较，测试其二元完备性；根据多元的遍历参数，得到多元密集星场组合的总数，与多元自动迭代器的输出数量进行比较，测试其多元完备性。

```python
def test_iterator_two():
    objlist_old = iterator_old()
    objlist_new = iterator_new()
    if objlist_old == objlist_new:
        print('pass')
    else:
        print('error')

def test_iterator_more():
    stats = [0,0,0,0]
    for id, i in enumerate([3,4,5,6]):
        objnum = loc*ma*mb*mc...
        objlist = iterator_new()
        with open('objlist_name') as f:
            f.write(objlist)
        if objnum != len(objlist):
            stats[id] = 1
    print(f'state: {stats}')
```

结果：理论与测试符合得很好，见图![num_objs-comparison-in-log10](../../media/num_objs-comparison-in-log10.png)

#### 图像记录存档器可靠性

1. 需求： 所有产生的目标都能在该存档器中找到准确对应的图像
2. 设计： 在目标参数空间随机采样1000次，并重新仿真，与存档器调取结果相减，检查其残差量级

结果：图像记录存档器的调取精度非常高，只有重复计算的数值误差，小于1e-11。调取结果与重新仿真的差异见图。
![test_image_archiver_correct](../../media/test_image_archiver_correct.png)

#### 随机生成器可靠性

检测随机生成器的参数分布

![test_randgenerator_params_distribution](../../media/test_randgenerator_params_distribution.png)

### utils工具模块可靠性

## 科学性

主要指代码设计与实际观测情况的偏差。

### 目标模块科学性

#### 目标光谱科学性

目标光谱是否符合实际；光谱类型分布是否符合实际；

### 光学模块科学性

#### PSF科学性

PSF是否符合实际；是否考虑出现故障的PSF情况，如脏点和失焦等

#### PSF拟合科学性

PSF拟合是否符合PSF性质；是否需要因地制宜进行插值；对密集场的PSF是否会变化较大

### 底片模块科学性

#### 天光背景科学性

天光背景的亮度是否符合实际拍摄的普遍情况；特殊的天光背景

#### qe科学性

qe是否符合实际

#### flat科学性

flat是否符合实际

#### dark科学性

dark随温度变化的情况； dark是否需要泊松采样

#### cti trial科学性

cti trial的形状是否符合实际； cti trial的分布是否符合实际

#### readout科学性

readout是否符合实际

### 遍历模块科学性

#### 仿真目标参数设计科学性

遍历的目标的参数设计能够满足天文CCD观测的客观规律； 尽量贴合CSST的观测能力； 确保遍历的目标组合的参数设计能够覆盖密集场的大多数情况
