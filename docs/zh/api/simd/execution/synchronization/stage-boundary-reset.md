# stage_boundary_reset

## 产品支持情况

- Ascend 950PR&950DT系列产品：支持

## 功能说明

在Mix核函数中，等待本次启动的所有AIC和AIV完成前一阶段的操作。随后声明的缓冲区可以复用前一阶段不再使用的片上存储空间和缓冲区编号。

## 函数原型

```python
cbd.stage_boundary_reset(flag_id: int) -> None
```

## 参数说明

| 参数 | 输入/输出 | 说明 |
| --- | --- | --- |
| `flag_id` | 输入 | 起始同步编号，取值为0～7。框架依次使用`flag_id`、`flag_id + 4`和`flag_id + 8`，三个编号都须在0～15范围内。 |

## 返回值说明

无返回值。

## 约束说明

- 所有参与核须按相同顺序执行到该接口。每个Block内的两个AIV先通知AIC，所有AIC完成核间同步后，再分别通知本Block的两个AIV。
- 三个编号不能与尚未完成的核间同步冲突。例如，`flag_id=0`时须留出0、4、8。
- 完成核间同步后，框架调用`cbd.onchip_rewind(reset_sync_id=False)`。后续同步继续分配新的计数器编号，已有`RingBuffer`的读写位置保持不变。详见[onchip_rewind参数说明](../onchip_rewind.md#参数说明)。
- 通过`cbd.UB.view`等接口手动划分片上存储空间的核函数不能调用`cbd.stage_boundary_reset`。

## 调用示例

两个阶段各自申请L1和UB缓冲区。所有核完成第一阶段后，第二阶段才可以重新使用这部分片上空间。

```python
import torch
import torch_npu
import cannbotdsl as cbd


@cbd.jit
def copy_stage(x, out):
    layout = cbd.make_layout((1, 32))
    l1 = cbd.Buffer(cbd.MemLoc.L1, x.dtype, layout, data_format="nd")
    ub = cbd.Buffer(cbd.MemLoc.UB, x.dtype, layout)
    cbd.mem_copy(l1, x)
    cbd.mem_copy(ub, l1, options=cbd.copy_options(dst_subblock=0))
    if cbd.get_subblock_id() == 0:
        cbd.mem_copy(out, ub)


@cbd.kernel
def two_stages(x, y, out_x, out_y):
    copy_stage(x, out_x)
    # 所有参与核均执行此调用，不能放到仅 AIV0 执行的分支中。
    cbd.stage_boundary_reset(flag_id=0)
    copy_stage(y, out_y)


@cbd.host
def run(x, y, out_x, out_y):
    two_stages[1](x, y, out_x, out_y)


x = torch.arange(32, dtype=torch.float16, device="npu").reshape(1, 32)
y = x + 1
out_x, out_y = torch.empty_like(x), torch.empty_like(y)
run(x, y, out_x, out_y)
torch.testing.assert_close(out_x.cpu(), x.cpu())
torch.testing.assert_close(out_y.cpu(), y.cpu())
```
