# 环境准备

## 软硬件配套

下表列出CANNBot-DSL的软硬件要求。

| 项目 | 要求 |
| --- | --- |
| 昇腾产品 | Ascend 950PR&950DT系列产品（NPU ARCH 3510） |
| CPU架构 | `x86_64`、`aarch64` |
| 操作系统 | CANN支持的Linux发行版，见[硬件兼容性查询](https://www.hiascend.com/hardware/compatibility) |
| CANN | 9.2.0及以后版本 |
| Python | CPython 3.9～3.14（启用全局解释器锁GIL的标准版本） |
| PyTorch和TorchNPU | 快速入门样例依赖这两个软件包，版本须与CANN和Python配套 |

## 环境安装

### 安装驱动和固件

首次安装或需要更新驱动和固件时，请在[固件与驱动下载页](https://www.hiascend.com/hardware/firmware-drivers/communi)按设备型号和目标CANN版本选包，并按对应的安装指南操作。已有驱动和固件与目标CANN版本配套时，可以继续安装CANN软件包。

### 安装CANN软件包

在[CANN快速安装](https://www.hiascend.com/cann/download)页面选择产品型号、CANN版本和CPU架构，下载Toolkit和同版本的算子包。可用`uname -m`查询CPU架构。

| 软件包 | 用途 |
| --- | --- |
| CANN Toolkit | 提供编译工具和开发所需的运行库 |
| CANN算子包（Ops） | 提供与设备型号配套的算子库 |

使用`.run`安装包时，先安装Toolkit，再安装同版本的算子包。下面以`/usr/local/Ascend`为安装路径示例。请把两个变量的值替换为下载的完整文件名，包含`.run`后缀。

```bash
toolkit_run='实际的 Toolkit 安装包文件名'
ops_run='实际的算子包文件名'
install_path=/usr/local/Ascend

bash "./${toolkit_run}" --install --install-path="${install_path}"
bash "./${ops_run}" --install --install-path="${install_path}"
```

### 安装CANNBot-DSL

如果CANN Toolkit已包含CANNBot-DSL，可直接使用。否则，执行以下命令从PyPI安装。

```bash
python -m pip install cannbot-dsl
```

### 安装PyTorch和TorchNPU

安装CANN Toolkit后，在[TorchNPU安装指南](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download)中选择配套版本，按页面提供的命令安装PyTorch和TorchNPU。

## 环境验证

先按[环境变量配置](#环境变量配置)加载CANN环境变量，再在同一个终端中执行以下检查。

1. **检查CANNBot-DSL。**打印版本号和Python实际加载的文件路径。

   ```bash
   python -c 'import cannbotdsl as cbd; print(cbd.__version__); print(cbd.__file__)'
   ```

   在虚拟环境中通过PyPI安装CANNBot-DSL后，输出示例如下。

   ```text
   <版本号>
   /opt/venvs/cannbot/lib/python3.11/site-packages/cannbotdsl/__init__.py
   ```

   如果通过PyPI更换版本后，路径仍指向Toolkit的安装目录，说明当前Python加载的是Toolkit随附版本。此时可检查`PYTHONPATH`中的包搜索路径。若导入报错提示缺少构建依赖，参见[导入时报缺少编译依赖](#导入时报缺少编译依赖)。

2. **检查样例运行环境。**安装PyTorch和TorchNPU后，确认PyTorch可以访问NPU。

   ```bash
   python -c 'import torch, torch_npu; print(torch.npu.is_available())'
   ```

   预期输出如下。

   ```text
   True
   ```

检查通过后，可运行[矢量加法快速入门（SIMD）](./add-simd.md)或[Gather算子快速入门（SIMT）](./gather-simt.md)。

### 导入时报缺少编译依赖

使用Toolkit随附的CANNBot-DSL时，导入报错若提到以下软件，请补装相应项目，再重试`import cannbotdsl`。

| 报错提到 | 怎么处理 |
| --- | --- |
| CMake | 安装CMake 3.20或更高版本 |
| C++ 编译器 | 安装支持C++17的编译器 |
| `pybind11` | 安装`>=2.9.2,<=3.0.1`版本 |

如果缺少`pybind11`，运行以下命令。

```bash
python -m pip install 'pybind11>=2.9.2,<=3.0.1'
```

## 环境变量配置

安装Toolkit后，在运行算子的终端中执行安装程序提示的`source`命令。下面以`set_env.sh`位于`/usr/local/Ascend/cann`为例。请按实际安装路径替换。

```bash
source /usr/local/Ascend/cann/set_env.sh
```

每次打开新终端运行算子前，都需要执行该命令。
