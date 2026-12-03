# 概述

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 定义

`Tiler`用于描述从`Tensor`中切分数据块时各维的块长，单位为元素个数。例如，`(16, 32)`表示两个维度的块长分别为16和32。

```python
Shape = Union[int, _ScalarValue, Tuple["Shape", ...]]
Tile = Union[int, _ScalarValue, Tuple["Tile", ...]]
Tiler = Union[Shape, Tile]
```

`Tiler`接受`Shape`或`Tile`。两者都可以用一个整数表示单维长度，或用元组组合多个维度。`_ScalarValue`表示DSL中的标量值。

## 基本用法

| **写法** | **含义** |
| --- | --- |
| `16` | 一维块长为16。 |
| `(16, 32)` | 两个维度的块长分别为16和32。 |
| `((16, 32), 8)` | 三个维度的块长分别为16、32和8，其中前两个维度组成一组。 |
| `(m, 32)` | 第一维块长`m`在运行时确定，第二维块长固定为32。 |

接口也接受列表，例如`[16, 32]`与`(16, 32)`等价。[**tile_slice**](../tensor-compute/tile-slice.md)根据块长和块坐标返回对应的`Tensor`视图。

## 约束说明

- 各维块长须为正整数。运行时块长须为64位整数。
- 需要为块长声明对齐要求时，使用[make_tiler](./make_tiler.md)。动态切片支持的布局和尾块规则见[tile_slice](../tensor-compute/tile-slice.md)。
