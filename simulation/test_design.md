# 测试设计

Author: haoyanzhen
Date:   2024-05-28

该文稿用于设计测试样例，以测试仿真代码的**功能可靠性**和**科学性**。

## 一览表

功能可靠性：
| list | 需求 | 设计 | 测试样例 | 通过 |
| --- | --- | --- | --- | --- |
| 迭代器 | 确保能稳定输出所有可能的情况 |
<table border='1'>
  <thead>
    <caption>功能可靠性</caption>
  </thead>
  <tbody>
  <tr>
    <th>模块</th>
    <th>需求</th>
    <th>设计</th>
    <th>测试样例</th>
    <th>测试结果</th>
  </tr>
  <tr>
    <td rowspan=2>迭代器</td>
    <td rowspan=2>稳定输出所有可能的情况</td>
    <td>二元新旧方法比较</td>
    <td>test_iterator_two</td>
    <td>K</td>
  </tr>
  <tr>
    <td>多元方法与理论数量和排序比较</td>
    <td>test_iterator_more</td>
    <td>K</td>
  </tr>
  <tr>
    <td rowspan=2>天光背景</td>
    <td rowspan=2>不因数学问题报错，且输出值合理</td>
    <td>随机跑一万次图像，做数值分布</td>
    <td>test_chip_bk_pass</td>
    <td>K</td>
  </tr>
  </tbody>
</table>

## 功能可靠性

### 目标模块可靠性

### 光学模块可靠性

#### 香农重构可靠性

1. 需求： 目前的香农重构只有在输入psf矩阵满足方形时成立，其他形状会报错
2. 设计： 添加相应的扩展算法，提高容错率

#### 三高斯拟合可靠性

1. 需求： 拟合能够稳定输出一个最优结果；最终的拟合结果与PSF残差较小
2. 设计： 更改拟合方式，或者加入时间限定，或者在固定数量里择取最优结果；按照底片位置选择3*3的9个PSF方块，测试其拟合残差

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

#### 图像记录存档器可靠性

1. 需求： 所有产生的目标都能在该存档器中找到准确对应的图像
2. 设计： 在目标参数空间随机采样1000次，并重新仿真，与存档器调取结果相减，检查其残差量级

## 科学性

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
