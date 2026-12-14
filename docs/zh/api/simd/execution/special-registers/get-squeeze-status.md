# get_squeeze_status

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

查询筛选出的有效元素累计占用的字节数。

执行 [vsqueeze_and_storeunalign](../../compute/vector/permute-select/vsqueeze-and-storeunalign.md) 时，硬件将本次选中元素的字节数累加到一个特殊的地址寄存器（AR）中。连续写入时，硬件根据这个累计值确定下一次写入的位置。`get_squeeze_status()` 读取 AR 中的累计值。

## 函数原型

```python
get_squeeze_status() -> Int64
```

## 参数说明

无

## 返回值说明

返回有效元素的累计字节数，类型为 `Int64`。

## 约束说明

- 统计一组数据的字节数时，先调用 [vsqueeze_and_storeunalign_init](../../compute/vector/permute-select/vsqueeze-and-storeunalign-init.md) 将 AR 清零，再调用一次或多次 [vsqueeze_and_storeunalign](../../compute/vector/permute-select/vsqueeze-and-storeunalign.md) 筛选并存储元素。
- Scalar 读取 AR 前，需使用 [vec_sync_notify](../synchronization/vec-sync-notify.md) 和 [vec_sync_wait](../synchronization/vec-sync-wait.md) 等待 Vector 更新 AR。框架无法根据 UB 的读写判断 AR 何时更新完成。

## 调用示例

矢量函数（VF）筛选出 4 个 `uint32` 元素并写入 UB。每个元素占 4 字节，因此 `get_squeeze_status()` 返回 16。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.jit
def compact_store(ub_output):
    with cbd.vf(mode="simd"):
        mask = cbd.reg.create_mask(pattern="vl4", elem_bits=32)
        source = cbd.reg.vdups(7, cbd.dtypes.uint32, mask=mask)
        cursor = cbd.reg.vsqueeze_and_storeunalign_init(ub_output)

        cbd.reg.vsqueeze_and_storeunalign(ub_output, 0, source, cursor, mask=mask)
        cbd.reg.vsqueeze_and_storeunalign_finalize(ub_output, 0, cursor)

@cbd.kernel
def _kernel(status):
    ub_output = cbd.Buffer(cbd.MemLoc.UB, cbd.dtypes.uint32, cbd.make_layout((64,)))
    compact_store(ub_output)
    # Scalar 读取 AR 前，先等待 Vector 完成更新。
    cbd.ops.sync.vec_sync_notify(cbd.PIPE.V, cbd.PIPE.S, event_id=0)
    cbd.ops.sync.vec_sync_wait(cbd.PIPE.V, cbd.PIPE.S, event_id=0)
    status[0] = cbd.get_squeeze_status()

@cbd.host
def run(status):
    _kernel[1](status)

def main():
    status = torch.empty(1, dtype=torch.int64, device="npu")
    run(status)
    torch.npu.synchronize()
    valid_bytes = int(status.cpu()[0])
    assert valid_bytes == 16, valid_bytes
    print(f"squeeze_valid_bytes: {valid_bytes}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
squeeze_valid_bytes: 16
```
