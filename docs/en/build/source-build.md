# Run and Test an Operator Sample

## Prepare the Environment

Follow [Environment Setup](../../zh/guide/getting-started/environment.md) to configure your environment. Confirm that your Python environment can import CANNBot-DSL and access the NPU.

## Get the Source Code

```bash
git clone -b master https://gitcode.com/cann/cannbot-dsl.git
cd cannbot-dsl
```

## Run an Operator

This procedure uses the [Add sample](../../../samples/vector/add/README.md). From the repository root, add the sample directory to the module search path:

```bash
export PYTHONPATH="$PWD/samples/vector/add:$PYTHONPATH"
```

The following sample adds two tensors element by element and compares the result with PyTorch:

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

Save the code as `run_add.py` and run it in the same terminal:

```bash
python run_add.py
```

Expected output:

```text
Add校验通过
```

## Test Accuracy

Install the test dependencies in your current Python environment and run the Add accuracy test from the repository root.

```bash
python -m pip install numpy ml_dtypes pytest pytest-xdist==3.8.0 PyYAML
python -m pytest test/vector/add/test_add.py -v
```

For other operators' source code, parameters, and tests, see the [sample catalog](../../../samples/README.md).

To distribute precompiled operators as a wheel, see the [packaging instructions](../../../packaging/README.md).
