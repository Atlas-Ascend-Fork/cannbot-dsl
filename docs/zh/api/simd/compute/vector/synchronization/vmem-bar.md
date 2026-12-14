# vmem_bar

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在同一个矢量函数（VF）中，加载和存储指令可以并行执行。两条指令访问的 UB 区域有重叠且存在先后依赖时，可以用 `cbd.reg.vmem_bar` 指定哪一类指令需要等待。例如，先向 UB 写入数据，再从同一地址加载到另一个寄存器，需要保证写入完成后才能加载。

![vf作用域内流水线等待示意图](../../../../figures/vf_pipeline_wait_diagram.svg)

图中的 `VEC_LOAD` 表示从 UB 加载到寄存器，例如 [vload](../load/vload.md)。`VEC_STORE` 表示从寄存器写入 UB，例如 [vstore](../store/vstore.md)。

下表列出了各同步模式下两类访存指令的执行顺序。

| `mode` | 先执行的指令 | 需要等待的指令 | 用途 |
| --- | --- | --- | --- |
| `"vst_vld"`（默认） | `VEC_STORE` | `VEC_LOAD` | 写入完成后再读取新数据 |
| `"vld_vst"` | `VEC_LOAD` | `VEC_STORE` | 读完原数据后再覆盖 |
| `"vst_vst"` | `VEC_STORE` | `VEC_STORE` | 保留后一次写入的数据 |

## 函数原型

```python
cbd.reg.vmem_bar(mode: str = "vst_vld") -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `mode` | 输入 | 指定访存指令的同步模式，默认为 `"vst_vld"`（先写后读）。各模式的执行顺序见[功能说明](#功能说明)。 |

## 返回值说明

无返回值。

## 约束说明

- 在 `with cbd.vf(mode="simd")` 内调用。VF 与外部搬运之间的缓冲区依赖见[自动同步与手动同步](../../../execution/synchronization/system-sync-overview.md#自动同步与手动同步)。
- 若两次访存不重叠，或寄存器依赖已保证指令顺序，无需调用 `cbd.reg.vmem_bar`。判断访问范围时应考虑实际的加载和存储方式。
- [vgather](../ub-gather/vgather.md)、[vscatter](../scatter/vscatter.md) 和 [vgather_datablock](../ub-gather/vgather-datablock.md) 的访问范围由索引决定。[vload_broadcast](../load/vload-broadcast.md) 的读取量取决于广播模式。

## 调用示例

先把 64 个 `float32` 元素写入 UB 缓冲区 `tmp`，再从 `tmp` 读回并写入 `out`。两次访问之间使用 `"vst_vld"`，确保 `vload` 读到刚写入的值。

```python
import torch
import torch_npu

import cannbotdsl as cbd

@cbd.kernel
def _vmem_bar_kernel(src0, dst):
    buf = cbd.Buffer(cbd.MemLoc.UB, src0.dtype, cbd.make_layout((64,)))
    tmp = cbd.Buffer(cbd.MemLoc.UB, src0.dtype, cbd.make_layout((64,)))
    out = cbd.Buffer(cbd.MemLoc.UB, dst.dtype, cbd.make_layout((64,)))

    cbd.mem_copy(buf, src0)

    with cbd.vf(mode="simd"):
        mask = cbd.reg.full_mask()
        original = cbd.reg.vload(buf, 0)
        cbd.reg.vstore(tmp, 0, original, mask)
        # 等待对 tmp 的写入完成，再从相同地址加载。
        cbd.reg.vmem_bar("vst_vld")
        reloaded = cbd.reg.vload(tmp, 0)
        cbd.reg.vstore(out, 0, reloaded, mask)

    cbd.mem_copy(dst, out)

@cbd.host
def run(src0, dst):
    _vmem_bar_kernel[1](src0, dst)

def main():
    src0 = torch.arange(64, dtype=torch.float32, device="npu")
    dst = torch.empty_like(src0)

    run(src0, dst)
    torch.npu.synchronize()

    torch.testing.assert_close(dst.cpu(), src0.cpu())
    print("vmem_bar example passed")
    print(f"first={float(dst.cpu()[0]):.4f}, last={float(dst.cpu()[-1]):.4f}")

if __name__ == "__main__":
    main()
```

预期结果：

```text
vmem_bar example passed
first=0.0000, last=63.0000
```
