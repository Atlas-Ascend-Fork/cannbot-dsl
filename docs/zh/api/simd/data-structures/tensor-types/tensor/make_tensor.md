# make_tensor

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

将已有指针和逻辑布局绑定为Tensor。新Tensor与指针指向的区域共享存储，创建时不搬运数据。

## 函数原型

```python
make_tensor(
    pointer, layout: Layout, *, physical_layout: Layout | None = None,
    data_format: str | None = None,
) -> Tensor
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| pointer | 输入 | 起始元素指针，可通过[ptr](./ptr.md)取得，决定元素类型和存储位置。 |
| layout | 输入 | 逻辑形状和步长，可使用[make_layout](./make_layout.md)构造。 |
| physical_layout | 输入 | 可选的物理布局。默认根据指针、逻辑布局和存储格式推导。 |
| data_format | 输入 | 存储格式，可选`"nd"`或`"nz"`。默认在L1、L0A、L0B、L0C使用NZ，其他位置使用ND。 |

## 返回值说明

返回绑定到指定地址和布局的[Tensor](./overview.md)。

## 约束说明

指针后的有效存储须覆盖布局的实际访问范围。传入明确声明的逻辑布局；由多个视图变换复合得到的布局不能直接用于重新绑定。

## 调用示例

从GM张量的第17个元素取得指针，绑定长度为16的视图，并校验搬出的数据。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def example_kernel(src, out):
    layout = cbd.make_layout((16,))
    tail = cbd.make_tensor(src.ptr(16), layout, data_format="nd")
    buf = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.float32, layout)
    cbd.mem_copy(buf, tail)
    cbd.mem_copy(out, buf)


@cbd.host
def run(src, out):
    example_kernel[1](src, out)


def main():
    src = torch.arange(32, dtype=torch.float32)
    out = torch.empty(16, dtype=torch.float32, device="npu")
    run(src.npu(), out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), src[16:])
    print("make_tensor example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
make_tensor example passed
```
