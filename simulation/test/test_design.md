# 测试设计

Author: haoyanzhen
Date:   2024-05-28

该文稿用于设计测试样例，以测试仿真代码的**功能可靠性**和**科学性**。

## 一览表

<table border='1'>
  <thead>
    <caption>功能可靠性</caption>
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
    <td>W
    <td>-
    <td>-
  </tr>
  <tr>
    <td>与传统数值积分残差低于1e-5</td>
    <td>改变像素相位测试两种积分的残差</td>
    <td>test_integrators_diff
    <td>W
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
    <td>基本满足中间凸出，低值偏大的分布
    <td>新版本chip的bg加了至少为2个像素的辉光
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
    <th rowspan=3>main</th>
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
    <th rowspan=1></th>
    <td rowspan=1></td>
    <td ></td>
    <td></td>
    <td></td>
    <td></td>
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

#### 三高斯拟合可靠性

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

#### 泰勒展开积分可靠性

1. 需求： 泰勒展开积分与传统的数值积分残差足够小，小于1e-5量级。
2. 设计： 改变不同的像素相位，测试泰勒展开积分与传统数值积分的残差。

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

修改：将天光背景的基值设置为由深空的25mag按照150s曝光时间得到的流量值。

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

### utils工具模块可靠性

## 科学性

主要指代码设计与实际观测情况的偏差。

### 目标模块科学性

### 光学模块科学性

### 底片模块科学性

#### 天光背景科学性

1. 需求
   1. 测试天光背景的亮度是否符合实际拍摄的普遍情况
   2. 测试特殊的天光背景是否能够产生
2. 设计
   1. 查询实际拍摄情况的范围，与代码产生的值进行对比
   2. 调研特殊的天光背景环境，设计更详细的天光背景仿真思路。

#### shot noise科学性

#### cti trial科学性

### 遍历模块科学性

#### 仿真目标参数设计科学性

1. 需求
   1. 确保遍历的目标的参数设计能够满足天文CCD观测的客观规律，并尽量贴合CSST的观测能力
   2. 确保遍历的目标组合的参数设计能够覆盖密集场的大多数情况
2. 设计：
   1. 仔细推敲各种参数，调研CSST的各项参数
   2. 考虑不同的设计，评估其覆盖情况和计算代价

#### 迭代器科学性

#### 目标图像记录存档器科学性
