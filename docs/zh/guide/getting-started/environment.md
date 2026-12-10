# 环境准备

请在配有昇腾 NPU 的 Linux 环境中安装 CANNBot-DSL，并按以下步骤验证快速入门环境。

## 环境安装

### 安装驱动和固件

首次安装或需要更新驱动和固件时，请在[固件与驱动下载页](https://www.hiascend.com/hardware/firmware-drivers/communi)按设备型号和目标 CANN 版本选包，并按对应的安装指南操作。已有驱动和固件与目标 CANN 版本配套时，可以继续安装 CANN 软件包。

### 安装 CANN 软件包

在[CANN 快速安装](https://www.hiascend.com/cann/download)选择 Ascend 950PR&950DT 系列产品、所需的 CANN 版本和 CPU 架构，下载 Toolkit 和同版本的算子包。可用 `uname -m` 查询 CPU 架构。

| 软件包 | 用途 |
| --- | --- |
| CANN Toolkit | 提供编译工具和开发所需的运行库 |
| CANN 算子包（Ops） | 提供与设备型号配套的算子库 |

使用 `.run` 安装包时，先安装 Toolkit，再安装同版本的算子包。下面以 `/usr/local/Ascend` 为安装路径示例。请把两个变量的值替换为下载的完整文件名，包含 `.run` 后缀。

```bash
toolkit_run='实际的 Toolkit 安装包文件名'
ops_run='实际的算子包文件名'
install_path=/usr/local/Ascend

bash "./${toolkit_run}" --install --install-path="${install_path}"
bash "./${ops_run}" --install --install-path="${install_path}"
```

### CANNBot-DSL 依赖

- **使用 Toolkit 随附的版本。** 自 CANN 9.3.0 起，Toolkit 随附 CANNBot-DSL。
- **从 PyPI 安装。** Toolkit 未随附 CANNBot-DSL，或需要更换版本时，可从 PyPI 安装。将命令中的 `<版本号>` 替换为所需版本。

  ```bash
  python -m pip install "cannbot-dsl==<版本号>"
  ```

**快速入门样例的依赖**

装好 CANN Toolkit 后，在运行样例所用的 Python 环境中安装 PyTorch 和 TorchNPU。版本和安装命令见[TorchNPU 安装指南](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download)。

## 环境验证

先按[环境变量配置](#环境变量配置)加载 CANN 环境变量，再在同一个终端中执行以下检查。

1. **检查 CANNBot-DSL。** 打印版本号和 Python 实际加载的文件路径。

   ```bash
   python -c 'import cannbotdsl as cbd; print(cbd.__version__); print(cbd.__file__)'
   ```

   例如，从 PyPI 安装到虚拟环境中的 0.8.5 可能输出如下内容。

   ```text
   0.8.5
   /opt/venvs/cannbot/lib/python3.11/site-packages/cannbotdsl/__init__.py
   ```

   如果通过 PyPI 更换版本后，路径仍指向 Toolkit 的安装目录，说明当前 Python 加载的是 Toolkit 随附版本。此时可检查 `PYTHONPATH` 中的包搜索路径。若导入报错提示缺少构建依赖，参见[导入时报缺少编译依赖](#导入时报缺少编译依赖)。

2. **检查样例运行环境。** 安装 PyTorch 和 TorchNPU 后，确认 PyTorch 可以访问 NPU。

   ```bash
   python -c 'import torch, torch_npu; print(torch.npu.is_available())'
   ```

   预期输出如下。

   ```text
   True
   ```

检查通过后，可运行[矢量加法快速入门（SIMD）](./add-simd.md)或[Gather 算子快速入门（SIMT）](./gather-simt.md)。

### 导入时报缺少编译依赖

使用 Toolkit 随附的 CANNBot-DSL 时，导入报错若提到以下软件，请补装相应项目，再重试 `import cannbotdsl`。

| 报错提到 | 怎么处理 |
| --- | --- |
| CMake | 安装 CMake 3.20 或更高版本 |
| C++ 编译器 | 安装支持 C++17 的编译器 |
| `pybind11` | 安装 `>=2.9.2,<=3.0.1` 版本 |

如果缺少 `pybind11`，运行以下命令。

```bash
python -m pip install 'pybind11>=2.9.2,<=3.0.1'
```

## 环境变量配置

安装 Toolkit 后，在运行算子的终端中执行安装程序提示的 `source` 命令。下面以 `set_env.sh` 位于 `/usr/local/Ascend/cann` 为例。请按实际安装路径替换。

```bash
source /usr/local/Ascend/cann/set_env.sh
```

每次打开新终端运行算子前，都需要执行该命令。
