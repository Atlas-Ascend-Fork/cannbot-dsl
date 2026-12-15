# TensorSpec

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`TensorSpec`用于描述Tensor参数的形状、数据类型、步长、存储格式和只读属性，供`cannbotdsl.compile(...)` 提前编译使用。

## 函数原型

```python
TensorSpec(
    shape,
    dtype: DType,
    *,
    stride=None,
    storage_format: str = "nd",
    readonly: bool = False,
) -> TensorSpec
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `shape` | 输入 | Tensor各维的长度，使用元组或列表按顺序指定，例如`(16, 32)`。每一项支持整数、[Dim](./dim.md) 或维度表达式。静态长度的取值范围为 $[0,2^{63}-1]$。 |
| `dtype` | 输入 | Tensor的元素类型，支持的取值见 [dtype支持类型](#dtype支持类型)。 类型见[DType](../../../simd/data-structures/data-types.md)。 |
| `stride` | 输入 | 可选，沿各维移动一个位置时跨过的元素数，使用元组或列表指定，例如二维行主序Tensor的`(32, 1)`。项数须与`shape`一致。支持整数、`Dim`或维度表达式；静态值的取值范围为 $[0,2^{63}-1]$。默认值为`None`，根据`shape`自动推导紧凑行主序步长。 |
| `storage_format` | 输入 | 可选，Tensor的存储格式，可选 `"nd"`、`"nz"`，分别表示ND格式和NZ分形格式。默认值为 `"nd"`。 |
| `readonly` | 输入 | 可选，指定Tensor是否只读，类型为`bool`。`True`表示只读，`False`表示允许写入。默认值为`False`。 |

### dtype支持类型

| 存储格式 | 支持的数据类型 |
| --- | --- |
| `"nd"` | 浮点类型：`dtypes.float16`、`dtypes.float32`、`dtypes.float64`、`dtypes.bfloat16`、`dtypes.float8_e4m3fn`、`dtypes.float8_e5m2`、`dtypes.float8_e8m0`、`dtypes.hifloat8`、`dtypes.float8_e6m2`、`dtypes.fp4x2_e2m1`、`dtypes.fp4x2_e1m2`、`dtypes.hif4x2`、`dtypes.hif4_scale`<br>有符号整数：`dtypes.int4x2`、`dtypes.int8`、`dtypes.int16`、`dtypes.int32`、`dtypes.int64`<br>无符号整数：`dtypes.uint8`、`dtypes.uint16`、`dtypes.uint32`、`dtypes.uint64`<br>布尔类型：`dtypes.bool` |
| `"nz"` | 浮点类型：`dtypes.float16`、`dtypes.bfloat16`、`dtypes.float32`、`dtypes.float8_e4m3fn`、`dtypes.float8_e5m2`、`dtypes.fp4x2_e2m1`、`dtypes.hif4x2`<br>有符号整数：`dtypes.int8`<br>无符号整数：`dtypes.uint8` |

## 返回值说明

返回一个描述Tensor参数的`TensorSpec`对象。

## 约束说明

当`storage_format="nz"` 时，还须满足以下要求：

| 项目 | 要求 |
| --- | --- |
| 形状 | 维数必须为2或3；静态长度必须大于0，直接使用的`Dim`必须满足$\mathrm{min}\ge 1$。 |
| 步长 | 必须为根据`shape`推导出的紧凑行主序步长；显式指定时也须与推导结果一致。 |
| 打包4位浮点类型 | 当`dtype`为`dtypes.fp4x2_e2m1`或`dtypes.hif4x2`时，所有维度必须是静态整数，且最后一维必须为偶数。 |

## 调用示例

以下示例使用TensorSpec提前编译长度为8的Tensor复制函数，并校验输出与输入一致。

```python
import cannbotdsl as cbd
import torch
import torch_npu


@cbd.kernel
def copy_kernel(x, y):
    for i in range(x.shape[0]):
        y[i] = x[i]


@cbd.host
def copy(x, y):
    copy_kernel[1](x, y)


def main():
    spec = cbd.TensorSpec((8,), cbd.dtypes.float32)
    program = cbd.compile(copy, spec, spec)
    x = torch.arange(8, dtype=torch.float32, device="npu")
    y = torch.zeros_like(x)
    program(x, y)
    torch.npu.synchronize()
    torch.testing.assert_close(y.cpu(), x.cpu())
    print("output:", y.cpu().tolist())
    program.close()


if __name__ == "__main__":
    main()
```

预期结果：

```text
output: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
```
