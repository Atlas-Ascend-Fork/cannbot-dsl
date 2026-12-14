# data_barrier

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在当前核上插入内存访问屏障，等待标量单元（Scalar）完成此前对指定存储空间的访问。

## 函数原型

```python
cbd.data_barrier(*, scope: str = "all") -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `scope` | 输入 | 指定需要等待哪些标量访存操作完成。`"gm"` 表示 GM，`"ub"` 表示 UB，`"all"`（默认值）表示 GM 和 UB。 |

## 返回值说明

无返回值。

## 约束说明

- 在核函数的 VF 区域外调用。在 Mix 算子中，执行到该语句的 AIC 和 AIV 分别等待本核的内存访问完成。
- `scope="all"` 包括 GM 和 UB，不包括 L1、L0C。该接口不等待 DMA 搬运或矢量计算完成，也不会使数据缓存失效。涉及共享 GM 的缓存维护，见[标量 GM 访问与缓存控制](../../../../guide/programming/advanced/synchronization.md#标量gm访问与缓存控制)。

## 调用示例

Scalar 先将 GM 中的计数值设为 0，再更新为 4。在两次写入之间调用 `data_barrier(scope="gm")`，等待第一次写入完成。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def update_count(counts: cbd.Tensor):
    cbd.scalar.vec_store_bypass(counts.ptr(0), cbd.dtypes.int32(0))
    # 等待本核 Scalar 完成对 GM 的写入。
    cbd.data_barrier(scope="gm")
    cbd.scalar.vec_store_bypass(counts.ptr(0), cbd.dtypes.int32(4))


@cbd.host
def run(counts):
    update_count[1](counts)


def main():
    counts = torch.full((1,), -1, dtype=torch.int32, device="npu")
    run(counts)
    torch.npu.synchronize()
    assert counts.cpu().item() == 4
    print("data_barrier example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
data_barrier example passed
```
