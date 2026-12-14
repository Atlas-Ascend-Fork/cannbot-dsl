# 运行与测试算子样例

## 环境准备

请先按[环境准备](../guide/getting-started/environment.md)完成环境配置，确认当前 Python 环境可以导入 CANNBot-DSL 并访问 NPU。

## 获取源码

```bash
git clone -b master https://gitcode.com/cann/cannbot-dsl.git
cd cannbot-dsl
```

## 运行算子

以[Add样例](../../../samples/vector/add/README.md)为例，在仓库根目录将样例目录加入模块搜索路径：

```bash
export PYTHONPATH="$PWD/samples/vector/add:$PYTHONPATH"
```

以下示例计算两个Tensor的逐元素加法，并与PyTorch结果比较：

```python
import torch
import torch_npu

from add import add


x = torch.arange(16, dtype=torch.float32, device="npu")
y = torch.ones_like(x)
out = add(x, y)

torch.testing.assert_close(out.cpu(), (x + y).cpu())
print("Add校验通过")
```

将上述代码保存为`run_add.py`，在同一终端运行：

```bash
python run_add.py
```

预期输出：

```text
Add校验通过
```

## 精度测试

在当前 Python 环境中安装测试依赖，然后在仓库根目录运行 Add 的精度测试。

```bash
python -m pip install numpy ml_dtypes pytest pytest-xdist==3.8.0 PyYAML
python -m pytest test/vector/add/test_add.py -v
```

其他算子的源码、参数和测试方法见[样例导航](../../../samples/README.md)。

如需将算子打包为 wheel，参见[构建预编译算子包](../../../packaging/README.md)。
