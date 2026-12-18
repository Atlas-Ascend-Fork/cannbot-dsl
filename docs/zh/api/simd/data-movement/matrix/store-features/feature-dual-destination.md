# L0C Buffer到UB双目标模式

## 特性说明

一次L0C Buffer→UB搬运可将矩阵的两个分区分别送到AIV0和AIV1。对源调用`partition(dim=...)`，`dim=0`沿行（M）拆分，`dim=1`沿列（N）拆分。AIV0接收前一分区，AIV1接收后一分区。每个AIV的目标UB按该分区所需的容量声明。分区参数见[Tensor.partition](../../../data-structures/tensor-types/tensor/partition.md)。

### NZ→NZ切分示意

图中的源NZ矩阵有效形状为`(48, 32)`。沿N切分时，AIV0和AIV1各接收`(48, 16)`。沿M切分时，两者各接收`(24, 32)`。

![L0C Buffer→UB的NZ→NZ双目标搬运，分别沿N和M切分](../../../../figures/nz2nz_l0c2ub_dual_dst.svg)

图中的`C0`为16。`src_stride=64`表示L0C Buffer内相邻N分形的起点间距为`64×C0`个元素。`dst_stride`表示每个AIV的UB内相邻N分形的起点间距，沿N切分时为`64×C0`个元素，沿M切分时为`40×C0`个元素。

图中的M切分展示底层搬运行为。这48行对应3个M分形块，当前框架要求沿切分方向均分完整分形块，因此该形状的NZ矩阵只能沿N切分后写入NZ目标。

### NZ→ND切分示意

图中有两块有效形状均为`(48, 32)`的NZ源矩阵。每块矩阵都可以沿N或M切分，两个AIV各接收一半，并按ND排布存放。

![L0C Buffer→UB的NZ→ND双目标搬运，源端包含两块矩阵](../../../../figures/nz2nd_l0c2ub_dual_dst.svg)

图中`nd_num=2`，两块源矩阵的起点相距`240×C0`个元素。每个AIV的ND目标行步长为64个元素，两块目标矩阵的起点相距4096个元素。当前框架的L0C Buffer→UB搬运每次只配置一块源矩阵。

## 特性约束

| 模式 | 调用条件 |
| --- | --- |
| 单目标 | 用`dst_subblock`选择一个AIV，默认写入AIV0。L1 Buffer→UB也支持选择单个AIV。 |
| 双目标 | 使用L0C Buffer源，省略`part_id`和`dst_subblock`。源、目标类型须相同，不能叠加随路量化、ReLU或显式通道拆分。NZ目标限FP32原值搬运，目标须保留C0=16的分形宽度，DN目标不支持双目标。 |

NZ→NZ双目标搬运要求切分轴上的分形块数为偶数。沿N切分时，M须为16的整数倍，N须为32的整数倍。每个AIV接收形状为`(M, N // 2)`的分区，目标物理形状为`(N // 32, M // 16, 16, 16)`。

## 使用示例

<a id="单目标与双目标搬运示例"></a>

以下脚本将一块有效形状为`(48, 32)`的FP32矩阵沿N切分，以NZ排布写入AIV0和AIV1的UB。L0C Buffer按64行分配并计算，搬运时取前48行。源、目标中相邻N分形的起点间距均为`64×C0`个元素。

脚本先将有效结果完整搬到AIV0作为单目标对照，再使用`valid.partition(dim=1)`执行双目标搬运。两个AIV将各自的分区按原有NZ排布写回GM，Host还原后校验单目标和双目标的结果。

```python
import cannbotdsl as cbd
import torch
import torch_npu


M, N, K = 48, 32, 64
C0 = 16
M_STORAGE = 64
PITCH = M_STORAGE * C0


@cbd.kernel
def subblock_copy_kernel(a, b,
                         single, dual):
    l1a = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.float16,
                        cbd.make_layout((M_STORAGE, K)), depth=1).next_write()
    l1b = cbd.RingBuffer(cbd.MemLoc.L1, cbd.dtypes.float16,
                        cbd.make_layout((N, K)), depth=1).next_write()
    l0a = cbd.RingBuffer(cbd.MemLoc.L0A, cbd.dtypes.float16,
                        cbd.make_layout((M_STORAGE, K)), depth=1).next_write()
    l0b = cbd.RingBuffer(cbd.MemLoc.L0B, cbd.dtypes.float16,
                        cbd.make_layout((N, K)), depth=1).next_write()
    l0c = cbd.RingBuffer(
        cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((M_STORAGE, N)),
        depth=1, data_format="nz",
    ).next_write()
    single_ub = cbd.RingBuffer(cbd.MemLoc.UB, cbd.dtypes.float32,
                              cbd.make_layout((M, N)), depth=1).next_write()
    dual_ub = cbd.Buffer(
        cbd.MemLoc.UB, cbd.dtypes.float32,
        layout=cbd.make_layout((M, N // 2)), data_format="nz",
        physical_layout=cbd.make_layout(
            (1, M // C0, C0, C0), stride=(PITCH, C0 * C0, C0, 1)
        ),
    )

    cbd.mem_copy(l1a, a)
    cbd.mem_copy(l1b, b)
    cbd.mem_copy(l0a, l1a)
    cbd.mem_copy(l0b, l1b)
    result = cbd.matmul(l0c, l0a, l0b, init=True)
    valid = cbd.tile_slice(result, (M, N), (0, 0))

    cbd.mem_copy(single_ub, valid, options=cbd.copy_options(dst_subblock=0))
    if cbd.get_subblock_id() == 0:
        cbd.mem_copy(single, single_ub)

    cbd.mem_copy(dual_ub, valid.partition(dim=1))
    raw_half = cbd.from_tensor(
        dual_ub, dtype=cbd.dtypes.float32,
        layout=cbd.make_layout((1, M * (N // 2))), data_format="nd"
    )
    cbd.mem_copy(dual.partition(dim=0, part_id=cbd.get_subblock_id()), raw_half)


@cbd.host
def subblock_copy(a, b,
                  single, dual):
    subblock_copy_kernel[1](a, b, single, dual)


def main():
    torch.manual_seed(0)
    a_cpu = torch.randn((M, K), dtype=torch.float16)
    b_cpu = torch.eye(N, K, dtype=torch.float16)
    a = torch.nn.functional.pad(a_cpu, (0, 0, 0, M_STORAGE - M)).to("npu:0")
    b = b_cpu.to("npu:0")
    single = torch.empty((M, N), dtype=torch.float32, device="npu:0")
    dual = torch.empty((2, M * (N // 2)), dtype=torch.float32, device="npu:0")
    subblock_copy(a, b, single, dual)
    torch.npu.synchronize()
    expected = a_cpu.float() @ b_cpu.float().t()
    torch.testing.assert_close(single.cpu(), expected, rtol=1e-3, atol=1e-3)
    halves = dual.cpu().reshape(2, M // C0, C0, C0).reshape(2, M, N // 2)
    restored = torch.cat((halves[0], halves[1]), dim=1)
    torch.testing.assert_close(restored, expected, rtol=1e-3, atol=1e-3)
    print("subblock copy example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
subblock copy example passed
```

单目标输出与两个NZ半块还原后的双目标输出均与矩阵乘结果一致。
