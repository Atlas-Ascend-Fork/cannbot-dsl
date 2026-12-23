# UnitFlag

**特性说明：**

unitFlag的核心功能体现为：`matmul`和L0C Buffer搬出接口引入了单元标志（UnitFlag）机制，通过以内存块为粒度实现精细化的数据同步，从而有效降低同步延迟，提升系统整体性能。当UnitFlag开关打开后，对于L0C Buffer中的内存块，硬件提供单元标志位指示该块是否可读或可写，内存块的具体大小由硬件行为控制，用户无需感知。

[matmul](../mmad/matmul.md#参数说明)通过`unit_flag`设置计算端的模式，`mem_copy`通过[copy_options](../../../data-movement/basic/copy-options.md#参数说明)的`unit_flag`设置搬出端的模式。两端均可使用`cbd.UnitFlagMode.ENABLE_KEEP`或`cbd.UnitFlagMode.ENABLE_UPDATE`启用单元标志。

当`unit_flag=cbd.UnitFlagMode.ENABLE_KEEP`时，开启unitFlag功能，在硬件执行完指令后，不改变单元标志位；

- 对于写操作（`matmul`接口），如果单元标志位0，则硬件直接写入L0C Buffer；否则，如果单元标志位为1，则写操作会等待直到单元标志变为0；执行完成后将单元标志位保持为0；
- 对于读操作（L0C Buffer搬出接口），如果单元标志位1，则硬件直接读取L0C Buffer；否则，如果单元标志位为0，则读操作会等待直到单元标志变为1；执行完成后将单元标志位保持为1；

当`unit_flag=cbd.UnitFlagMode.ENABLE_UPDATE`时，开启unitFlag功能，在硬件执行完指令后，改变单元标志位；

- 对于写操作（`matmul`接口），如果单元标志位0，则硬件直接写入L0C Buffer；否则，如果单元标志位为1，则写操作会等待直到单元标志变为0；执行完成后将单元标志位设置成1；
- 对于读操作（L0C Buffer搬出接口），如果单元标志位1，则硬件直接读取L0C Buffer；否则，如果单元标志位为0，则读操作会等待直到单元标志变为1；执行完成后将单元标志位设置成0；

根据上述特性，如果用户在进行A矩阵\[128, 1024\]、B矩阵\[1024, 128\]的矩阵乘计算时，需要沿着K轴进行迭代循环，假设每次迭代K长度为128，则需要迭代8次，此时8次`matmul`对应1次搬出操作；

- 前7次`matmul`都设置成`unit_flag=cbd.UnitFlagMode.ENABLE_KEEP`，写入后将单元标志位始终为0，保证后续`matmul`可以写入L0C Buffer；
- 最后1次`matmul`设置成`unit_flag=cbd.UnitFlagMode.ENABLE_UPDATE`，写入后将单元标志位设置成1，保证Fixpipe可以读取L0C Buffer；
- 搬出接口设置为`unit_flag=cbd.UnitFlagMode.ENABLE_UPDATE`，读取后将单元标志位设置为0，保证后续`matmul`接口可以顺利写入L0C Buffer数据；

如果用户需要单次`matmul`的结果分多次搬出时，譬如`matmul`计算结果的L0C Buffer为M\(128\) x N\(256\)，沿N轴分两次搬出；这样一次`matmul`会对应两次搬出操作；

- `matmul`的时候需要设置`unit_flag=cbd.UnitFlagMode.ENABLE_UPDATE`，保证搬出时可以读取L0C Buffer数据；
- 每一次搬出接口都设置为`unit_flag=cbd.UnitFlagMode.ENABLE_UPDATE`，读取后将单元标志位设置为0，保证后续其他`matmul`接口在复用这块L0C Buffer地址时可以顺利写入数据；

当开启unitFlag后，`matmul`和L0C Buffer搬出接口会对同一块分形的L0C Buffer进行读写操作，因此`matmul`计算和L0C Buffer搬出接口保持一致的读写顺序，有助于获得更优的性能表现。

调用`matmul`前，使用`cbd.cube.set_mmad_direction('m')`或`cbd.cube.set_mmad_direction('n')`设置计算方向。各方向的适用场景见[set_mmad_direction](../mmad-configuration/set-mmad-direction.md)。

![mmad unitflag示意图](../../../../figures/mmad_unitflag.svg)

**特性约束：**

- `matmul`和L0C Buffer搬出接口均提供了UnitFlag控制参数来控制该功能的启用，需确保两者同步开启，才能正常生效。
- 当希望控制同一块L0C Buffer内存空间能持续只被多条`matmul`或多条搬出指令操作时，需将对应的前n-1条指令的`unit_flag`设置为`cbd.UnitFlagMode.ENABLE_KEEP`，维持被操作内存空间的持续占用状态，最后一条指令设置为`cbd.UnitFlagMode.ENABLE_UPDATE`，解除被占用状态。
- 当启用unitFlag功能后，建议`matmul`的计算数据量与搬出的数据量保持一致。若`matmul`计算了大块数据（M × N = 128 × 128），但只搬出了其中一部分数据（M × N = 64 × 64），则可能会导致执行异常。

## 调用示例

沿K轴把一次矩阵乘法拆成两次乘加。第一次乘加保留L0C中的部分和，第二次累加完成后再搬出结果。两个输入矩阵的元素均为1，每个输出元素的值应为32。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def accumulate(a, b, out):
    shape = (16, 16)
    layout = cbd.make_layout(shape)
    a_l1 = cbd.Buffer(cbd.MemLoc.L1, a.dtype, layout)
    b_l1 = cbd.Buffer(cbd.MemLoc.L1, b.dtype, layout)
    a_l0 = cbd.Buffer(cbd.MemLoc.L0A, a.dtype, layout)
    b_l0 = cbd.Buffer(cbd.MemLoc.L0B, b.dtype, layout)
    acc = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, layout)
    cbd.cube.set_mmad_direction("n")

    # 第一次乘加使用前 16 列和前 16 行，保留部分和。
    cbd.mem_copy(a_l1, cbd.tile_slice(a, shape, (0, 0)))
    cbd.mem_copy(b_l1, cbd.tile_slice(b, shape, (0, 0)))
    cbd.mem_copy(a_l0, a_l1)
    cbd.mem_copy(b_l0, b_l1.permute(1, 0))
    acc = cbd.matmul(acc, a_l0, b_l0, init=True, unit_flag=cbd.UnitFlagMode.ENABLE_KEEP)

    # 第二次乘加使用后 16 列和后 16 行，累加后更新单元标志位。
    cbd.mem_copy(a_l1, cbd.tile_slice(a, shape, (0, 1)))
    cbd.mem_copy(b_l1, cbd.tile_slice(b, shape, (1, 0)))
    cbd.mem_copy(a_l0, a_l1)
    cbd.mem_copy(b_l0, b_l1.permute(1, 0))
    acc = cbd.matmul(acc, a_l0, b_l0, init=False, unit_flag=cbd.UnitFlagMode.ENABLE_UPDATE)
    cbd.mem_copy(out, acc, options=cbd.copy_options(unit_flag=cbd.UnitFlagMode.ENABLE_UPDATE))


@cbd.host
def run(a, b, out):
    accumulate[1](a, b, out)


def main():
    a = torch.ones((16, 32), dtype=torch.float16, device="npu")
    b = torch.ones((32, 16), dtype=torch.float16, device="npu")
    out = torch.empty((16, 16), dtype=torch.float32, device="npu")
    run(a, b, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), a.cpu().float() @ b.cpu().float())
    print("UnitFlag example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
UnitFlag example passed
```
