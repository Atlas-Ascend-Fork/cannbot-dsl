# BlockSync

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

`BlockSync` 在参与核之间传递硬件通知。源核通过 `arrive` 在指定流水的前序操作完成后发送通知，目的核通过 `wait` 等待通知，再继续执行指定流水的后续操作。框架根据场景将收发操作安排到对应的核。

| 成员方法 | 功能 |
| --- | --- |
| [BlockSync.arrive](./block-sync-arrive.md) | 源核在指定流水上完成前序操作后发送通知。 |
| [BlockSync.wait](./block-sync-wait.md) | 目的核在指定流水上等待通知。 |

## 函数原型

```python
cbd.BlockSync(scenario: str, *, flag_id: int | ScalarValue, depth: int | None = None) -> BlockSync
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `scenario` | 输入 | 同步范围及通知方向，取值见[选择同步场景](#选择同步场景) |
| `flag_id` | 输入 | 收发双方共用的逻辑通知编号，取值范围为 0～15。支持整数常量和设备端整数表达式。指定 `vec0` 或 `vec1` 时，框架自动计算两端的硬件编号 |
| `depth` | 输入 | 可选的编译期整数，取值范围为 1～`2**63 - 1`，用于提示已发送但尚未接收的通知数量。设置该值不会预先发送通知，也不会限制发送次数 |

### 选择同步场景

`scenario` 指定哪些核发送通知、哪些核等待通知。名称中，`_to_` 前为发送方，后为接收方。

- `block_` 表示在同一 Block 内同步，`all_` 表示跨 Block 同步。
- `cube` 表示矩阵计算核（AIC），`vec` 表示同步范围内的全部矢量计算核（AIV）。`vec0` 和 `vec1` 分别指定每个 Block 内的 AIV0 和 AIV1。

例如，AIC 只需等待本 Block 内的两个 AIV 写完数据时，使用 `block_vec_to_cube`。如果 AIC 要读取所有 Block 中全部 AIV 写入的数据，则使用 `all_vec_to_cube`。

下表列出 `scenario` 的全部取值及对应的[硬件同步模式](./key-features.md)。箭头表示模式的执行顺序。

| 同步范围 | 通知方向 | `scenario` | 硬件同步模式 |
| --- | --- | --- | --- |
| 同一 Block 内 | 两个 AIV 互相通知 | `block_vec_to_vec` | 模式 1 |
| 同一 Block 内 | AIC 通知全部 AIV | `block_cube_to_vec` | 模式 2 |
| 同一 Block 内 | 全部 AIV 通知 AIC | `block_vec_to_cube` | 模式 2 |
| 同一 Block 内 | AIC 通知 AIV0 | `block_cube_to_vec0` | 模式 4 |
| 同一 Block 内 | AIC 通知 AIV1 | `block_cube_to_vec1` | 模式 4 |
| 同一 Block 内 | AIV0 通知 AIC | `block_vec0_to_cube` | 模式 4 |
| 同一 Block 内 | AIV1 通知 AIC | `block_vec1_to_cube` | 模式 4 |
| 跨 Block | 所有 AIC 之间的全核同步 | `all_cube_to_cube` | 模式 0 |
| 跨 Block | 所有 AIV 之间的全核同步 | `all_vec_to_vec` | 模式 0 |
| 跨 Block | 所有 AIC 通知所有 AIV | `all_cube_to_vec` | 模式 0 → 模式 2 |
| 跨 Block | 所有 AIV 通知所有 AIC | `all_vec_to_cube` | 模式 0 → 模式 2 |
| 跨 Block | 所有 AIC 通知各 Block 的 AIV0 | `all_cube_to_vec0` | 模式 0 → 模式 4 |
| 跨 Block | 所有 AIC 通知各 Block 的 AIV1 | `all_cube_to_vec1` | 模式 0 → 模式 4 |
| 跨 Block | 各 Block 的 AIV0 通知所有 AIC | `all_vec0_to_cube` | 模式 4 → 模式 0 |
| 跨 Block | 各 Block 的 AIV1 通知所有 AIC | `all_vec1_to_cube` | 模式 4 → 模式 0 |

> [!NOTE]说明
> AIC 与 AIV 跨 Block 同步时，框架根据 `scenario` 自动组合两种硬件同步模式。例如，选择 `all_cube_to_vec` 时，框架先同步所有 AIC（模式 0），再由各 AIC 通知同一 Block 内的全部 AIV（模式 2）。

## 返回值说明

返回 `BlockSync` 对象。

## 约束说明

- 在核函数的 VF 区域外调用。
- `block_vec_to_vec` 和指定 `vec0` 或 `vec1` 的场景仅用于 AIC 与 AIV 配比为 1∶2 的 Mix 算子。
- 收发双方使用相同的 `scenario` 和 `flag_id`。每轮同步中，该场景的每个源核调用一次 `arrive`，每个目的核调用一次 `wait`。不同场景的通知和等待分别配对。
- 跨 Block 同步要求参与核能同时驻留。即使某个参与核没有分到数据，也要执行对应的通知或等待，否则其他核可能一直等待。
- 如果两组同步同时使用同一组接收端计数器，须分配不同的 `flag_id`。使用动态 `flag_id` 时，调用方须保证收发双方取值一致、在有效范围内，并避开同时占用相应计数器的其他通知。

## 调用示例

两个 AIV 各将一行输入写入 GM 工作区，然后读取另一行作为输出。使用 `all_vec_to_vec` 时，两个 AIV 都完成写入后，任一 AIV 才能开始读回。输出的两行数据与输入的顺序相反。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.kernel
def exchange_rows(x, workspace, out):
    row = (1, 128)
    i = cbd.get_block_idx()
    buf = cbd.Buffer(cbd.MemLoc.UB, x.dtype, cbd.make_layout(row))
    ready = cbd.BlockSync("all_vec_to_vec", flag_id=0)

    # 每个 AIV 写入自己负责的一行，MTE3 写完后发出通知。
    cbd.mem_copy(buf, cbd.tile_slice(x, row, (i, 0)))
    cbd.mem_copy(cbd.tile_slice(workspace, row, (i, 0)), buf)
    ready.arrive(cbd.PIPE.MTE3)

    # 等待两个 AIV 都写完，再由 MTE2 读取另一行。
    ready.wait(cbd.PIPE.MTE2)
    cbd.mem_copy(buf, cbd.tile_slice(workspace, row, (1 - i, 0)))
    cbd.mem_copy(cbd.tile_slice(out, row, (i, 0)), buf)


@cbd.host
def run(x, workspace, out):
    exchange_rows[2](x, workspace, out)


def main():
    x = torch.arange(256, dtype=torch.float32).reshape(2, 128).npu()
    workspace = torch.empty_like(x)
    out = torch.empty_like(x)
    run(x, workspace, out)
    torch.npu.synchronize()
    torch.testing.assert_close(out.cpu(), x.cpu().flip(0))
    print("BlockSync example passed")


if __name__ == "__main__":
    main()
```

**预期结果**

```text
BlockSync example passed
```
