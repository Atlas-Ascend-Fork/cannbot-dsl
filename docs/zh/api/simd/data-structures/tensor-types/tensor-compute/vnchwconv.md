# vnchwconv

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在UB中按位模式重排数据块，可用于矩阵转置和卷积权重预处理。先用`mem_copy`或计算接口准备UB源数据，调用本接口后再读取目标中的结果。本接口实际写入目标存储，不做数值转换；`Tensor.permute`仅改变视图的轴顺序，不搬动数据。

令$\mathrm{src}_{r,i,j}$、$\mathrm{dst}_{r,i,j}$ 表示第r次重复、第i块、第j个元素，每块32字节，i为0～15。16位类型完成$16\times16$转置：

$$
\mathrm{dst}_{r,j,i}=\mathrm{src}_{r,i,j}.
$$

32位类型每块8个元素，j为0～7：

$$
\mathrm{dst}_{r,2j+\lfloor i/8\rfloor,i\bmod8}=\mathrm{src}_{r,i,j}.
$$

8位类型令s、d分别为`src_high_half`、`dst_high_half`的0/1值，i、j为0～15：

$$
\mathrm{dst}_{r,j,16d+i}=\mathrm{src}_{r,i,16s+j}.
$$

8位目标块未选中的另一半保留原值。

## 函数原型

```python
vnchwconv(
    dst: Tensor, src: Tensor, *,
    dst_high_half: bool = False, src_high_half: bool = False,
) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| dst | 输出 | UB目标视图，与src类型相同。形状为 `(R,16,B)` 或单次的 `(16,B)`；$B=32/\text{元素字节数}$，R为0～255。8位模式只覆盖选中的半块。每块内部连续、起点32字节对齐，存储窗口覆盖完整块。 类型见[Tensor](../tensor/overview.md)。 |
| src | 输入 | UB源视图，支持框架的8/16/32位整数及浮点类型。R与dst一致；16块可由嵌套轴表达且块起点不必等距。重复步长在layout中以元素为单位，换算为字节后须为非负32的倍数，最多65535个块。目标重复步长遵守同样要求。 类型见[Tensor](../tensor/overview.md)。 |
| dst_high_half | 输入 | 可选，8位类型：False写低16字节，True写高16字节，支持运行时DSL布尔值。16/32位必须使用常量False。默认值为`False`。 |
| src_high_half | 输入 | 可选，8位类型：False读低16字节，True读高16字节，支持运行时DSL布尔值。16/32位必须使用常量False。默认值为`False`。 |

## 返回值说明

无返回值。结果写入`dst`，不会分配新的存储；$R=0$不访问源或目标。

## 约束说明

- 在kernel内、VF区域外调用，不能放入`with vf(...)` 或VF函数。
- 源与目标的有效访问区域不能重叠，不能当作原地转置使用。
- 运行时视图也须满足不越界、不重叠和参数表中的对齐条件。默认自动同步处理与前后搬运的依赖；手动同步模式须由调用方保证生产者写完再读。

## 调用示例

以下完整示例使用三次16×16块转置实现16×48矩阵的转置，并按fp16位模式验证结果。

<!-- example: vnchwconv_example.py -->

```python
import torch
import torch_npu
import cannbotdsl as cbd

@cbd.kernel
def transpose(x, y):
    src = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, cbd.make_layout((16, 48)))
    dst = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float16, cbd.make_layout((48, 16)))
    cbd.mem_copy(src, x)
    s = cbd.from_tensor(src, layout=cbd.make_layout((3, 16, 16), stride=(16, 48, 1)))
    d = cbd.from_tensor(dst, layout=cbd.make_layout((3, 16, 16), stride=(256, 16, 1)))
    cbd.vnchwconv(d, s)
    # Each Vector sub-core has its own UB; only one writes the shared GM output.
    if cbd.get_subblock_id() == 0:
        cbd.mem_copy(y, dst)

@cbd.host
def run(x, y):
    transpose[1](x, y)

def main():
    assert torch.npu.is_available(), "NPU is required"
    x = torch.arange(16 * 48).reshape(16, 48).half()
    y = torch.empty((48, 16), dtype=torch.float16, device="npu")
    run(x.npu(), y)
    torch.npu.synchronize()
    assert torch.equal(y.cpu().contiguous().view(torch.int16), x.T.contiguous().view(torch.int16))
    print("vnchwconv example passed")

if __name__ == "__main__":
    main()
```
<!-- end-example -->

预期结果：

```text
vnchwconv example passed
```
