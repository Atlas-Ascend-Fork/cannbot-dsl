# simt.vdiv

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将两个短向量的对应分量相除。各分量的计算结果遵循`CAST_RINT`模式舍入。

在实数定义域内，数学关系为：

$$
r_i=\frac{x_i}{y_i},\qquad i\in\{0,1\}
$$

## 函数原型

```python
simt.vdiv(x: ShortVector, y: ShortVector) -> dtypes.float16x2 | dtypes.bfloat16x2
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| x | 输入 | 被除短向量，类型为`float16x2`（包含两个`float16`分量）或`bfloat16x2`（包含两个`bfloat16`分量）。 |
| y | 输入 | 除数短向量，数据类型必须与`x`相同。 |

## 返回值说明

返回计算得到的双分量短向量，可通过`.x`、`.y`分别访问，数据类型与`x`相同；不修改输入。

下表按对应分量分别说明结果。

| 输入分量情况 | 返回分量 |
| --- | --- |
| 零除以零，或无穷值除以无穷值 | `NaN` |
| 非零有限值除以零 | 无穷值 |
| 无穷值除以有限值 | 无穷值 |
| 有限值除以无穷值 | 零 |
| 零除以非零有限值 | 零 |
| 任一输入为`NaN` | `NaN` |

非`NaN`结果的符号由两个输入的符号决定：同号为正，异号为负。

## 约束说明

无

## 调用示例

使用一组固定输入调用`simt.vdiv`，校验并打印结果。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(src, dst):
    with cbd.vf(mode='simt'):
        x = cbd.simt.make_short_vector(src[0], src[1])
        y = cbd.simt.make_short_vector(src[2], src[3])
        result = cbd.simt.vdiv(x, y)
        dst[0] = result.x
        dst[1] = result.y


@cbd.host
def run(src, dst):
    example_kernel[cbd.dim3(1), cbd.dim3(1)](src, dst)


def main():
    src = torch.tensor([6, 4, 2, 2], dtype=torch.float16, device='npu')
    dst = torch.empty((2,), dtype=torch.float16, device='npu')
    run(src, dst)
    torch.npu.synchronize()
    expected = torch.tensor([3, 2], dtype=torch.float16)
    torch.testing.assert_close(dst.cpu(), expected, rtol=0.003, atol=0.003)
    print(dst.cpu().tolist())


if __name__ == "__main__":
    main()
```

预期结果：

```text
[3.0, 2.0]
```
