# make_pointer

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

用指定存储空间中的字节地址构造指针。已有Tensor并且只需要取得某个元素的指针时，可直接使用[Tensor.ptr](./ptr.md)。

## 函数原型

```python
cbd.tensor.make_pointer(dtype: DType, addr: int | ScalarValue, mem_loc: MemLoc) -> Pointer
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `dtype` | 输入 | 指针指向的元素类型，见[dtypes](../../data-types.md)。 |
| `addr` | 输入 | 存储空间中的绝对字节地址。编译期地址取值为0～2⁶³ − 1。运行时地址须为64位整数，仅适用于GM。 |
| `mem_loc` | 输入 | 地址所属的存储位置。例如，GM地址使用`cbd.MemLoc.GM`。 |

## 返回值说明

返回指定元素类型的指针，可传入[make_tensor](./make_tensor.md)构造Tensor。

## 约束说明

该接口不会分配内存。调用方须保证地址有效、满足后续操作的对齐要求，且访问范围不超出实际分配的空间。

## 调用示例

输入为GM地址表和输出Tensor。核函数从地址表中取出首个地址，读取该地址指向的8个整数。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def read_data(addresses: cbd.Tensor, out: cbd.Tensor):
    ptr = cbd.tensor.make_pointer(cbd.dtypes.int32, addresses[0], cbd.MemLoc.GM)
    layout = cbd.make_layout((8,))
    src = cbd.make_tensor(ptr, layout)
    buf = cbd.Buffer(cbd.MemLoc.UB, src.dtype, layout)
    cbd.mem_copy(buf, src)
    cbd.mem_copy(out, buf)


@cbd.host
def run(addresses, out):
    read_data[1](addresses, out)


x = torch.arange(8, dtype=torch.int32, device="npu")
# 保留 x，直到核函数读完地址所指向的数据。
addresses = torch.tensor([x.data_ptr()], dtype=torch.int64, device="npu")
out = torch.empty_like(x)
run(addresses, out)
torch.testing.assert_close(out.cpu(), x.cpu())
```
