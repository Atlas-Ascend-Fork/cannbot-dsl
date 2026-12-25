# 环境准备

使用CANNBot-DSL进行算子开发前，需要完成以下环境准备。

- **安装驱动、固件和CANN软件包**

  1. 安装驱动和固件，请参见[固件与驱动下载](https://www.hiascend.com/hardware/firmware-drivers/communi)。
  2. 安装CANN软件包，请参见[快速安装CANN](https://www.hiascend.com/cann/download)。

  > [!NOTE]说明
  > 安装CANN软件后，使用CANN运行用户进行编译、运行时，需要以CANN运行用户登录环境，执行`source ${INSTALL_DIR}/set_env.sh`命令设置环境变量。`${INSTALL_DIR}`请替换为CANN软件的实际安装目录。

- **安装Python**

  CANNBot-DSL支持Python 3.9～3.14版本。可执行`python3 --version`命令查看当前环境的Python版本。如果未安装Python或版本不满足要求，请参见[Python官网](https://www.python.org/downloads/)下载安装对应版本的Python。

- **安装编译依赖**

  使用CANN Toolkit随附的CANNBot-DSL时，如果导入`cannbotdsl`提示缺少编译依赖，请安装相应的软件。

  - CMake >= 3.20
  - C++编译器（如g++，需支持C++17标准）
  - pybind11 >= 2.9.2且<= 3.0.1（pip包，可通过`python3 -m pip install 'pybind11>=2.9.2,<=3.0.1'`安装）

- **安装PyTorch和TorchNPU**

  运行快速入门样例需要安装`PyTorch`和`TorchNPU`。

  请务必先完成CANN Toolkit包安装后，再安装`TorchNPU`。请根据实际环境的Python版本选择配套的安装包，详细指导请参考《[TorchNPU软件安装](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download)》。需确保`PyTorch`、`TorchNPU`与`CANNBot-DSL`使用同一Python环境。
