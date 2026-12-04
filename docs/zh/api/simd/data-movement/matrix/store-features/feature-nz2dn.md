# NZ2DN

## 特性说明

矩阵搬出时，将L0C Buffer中的NZ矩阵按列连续的顺序写入目标。对行连续的二维目标，可用交换两个轴的视图表示这种布局。卷积结果按通道写回NCHW的应用见[conv2d_store_output](../../convolution/conv2d/conv2d-store-output.md)。

## 特性约束

交换轴后，源、目标参与搬运的视图形状须匹配。写入UB时只支持单目标，目标起点、M方向连续长度及目标步长均须按32字节对齐。写入L1 Buffer的对齐要求见[L0C Buffer→L1 Buffer](../store/l0c-to-l1.md)。

## 使用示例

以下示例从L0C Buffer中取一个17行19列的窗口，将其写入GM中19行17列的子视图。Host校验写入窗口中的行列对应关系，以及窗口外的数据是否保持原值。

```python
import cannbotdsl as cbd
import torch
import torch_npu


@cbd.kernel
def store_kernel(a, b, out):
    operand_layout = cbd.make_layout((64, 16))
    l1_a = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, operand_layout)
    l1_b = cbd.Buffer(cbd.MemLoc.L1, cbd.dtypes.float16, operand_layout)
    l0a = cbd.Buffer(cbd.MemLoc.L0A, cbd.dtypes.float16, operand_layout)
    l0b = cbd.Buffer(cbd.MemLoc.L0B, cbd.dtypes.float16, operand_layout)
    acc = cbd.Buffer(cbd.MemLoc.L0C, cbd.dtypes.float32, cbd.make_layout((64, 64)))
    cbd.mem_copy(l1_a, a)
    cbd.mem_copy(l1_b, b)
    cbd.mem_copy(l0a, l1_a)
    cbd.mem_copy(l0b, l1_b)
    cbd.matmul(acc, l0a, l0b, init=True)

    src = acc[3:20, 16:35]
    dst = out[2:21, 4:21]
    cbd.mem_copy(dst.permute(1, 0), src)


@cbd.host
def run(a, b, out):
    store_kernel[1](a, b, out)


def main():
    a = (torch.arange(64 * 16).reshape(64, 16) % 29 - 14).half() / 16
    b = (torch.arange(64 * 16).reshape(64, 16) % 31 - 15).half() / 16
    out = torch.full((23, 25), -11, dtype=torch.float32, device="npu:0")
    run(a.to("npu:0"), b.to("npu:0"), out)
    torch.npu.synchronize()

    expected = torch.full((23, 25), -11, dtype=torch.float32)
    matrix = a.float() @ b.float().t()
    expected[2:21, 4:21] = matrix[3:20, 16:35].t()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    print("NZ2DN example passed")


if __name__ == "__main__":
    main()
```

预期结果：

```text
NZ2DN example passed
```
