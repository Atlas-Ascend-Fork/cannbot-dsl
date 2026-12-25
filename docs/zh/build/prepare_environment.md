# 环境部署

在使用CANNBot-DSL开发或运行算子之前，请您先参考下面步骤完成基础环境搭建，确保已安装NPU驱动、固件和CANN软件包等。

## 环境安装

### 安装软件

- **场景1：体验master版本能力或基于master版本进行开发**

    1. **安装驱动与固件**

        使用`npu-smi info`检查是否有NPU相关信息，若没有，请参考《[CANN快速安装](https://www.hiascend.com/cann/download)》完成驱动与固件安装。

    2. **安装CANN包**

        请单击[下载链接](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/master/)，选择最新时间版本，并根据产品型号和环境架构下载对应包。安装命令如下，更多指导参考《[CANN快速安装](https://www.hiascend.com/cann/download)》。

        - 安装CANN toolkit包

            ```bash
            bash ./Ascend-cann-toolkit_${cann_version}_linux-${arch}.run --install --quiet --install-path=${install_path}
            ```

            > **重要**：上述命令使用`--quiet`进行静默安装，适用于无交互终端的场景。执行该命令即表示您已阅读并同意软件许可协议（EULA）的全部内容；如需在安装前查看EULA，请去掉`--quiet`参数使用交互式安装，按提示确认后继续。

        变量含义说明：

        - \$\{cann\_version\}：表示CANN包版本号。
        - \$\{arch\}：表示CPU架构，可通过`uname -m`查询，例如aarch64、x86_64。
        - \$\{install\_path\}：表示指定安装路径，root用户默认安装在`/usr/local/Ascend`目录。

- **场景2：体验CANNBot-DSL已发布版本能力或基于已发布版本进行开发**

    请访问[CANN下载中心](https://www.hiascend.com/cann/download)，选择与CANNBot-DSL版本配套的CANN发布版本（具体支持版本见对应版本的发布说明），并根据产品型号和环境架构下载CANN Toolkit包，最后参考网页提供的命令完成安装。自CANN 9.3.0起，Toolkit随附CANNBot-DSL。

### CANNBot-DSL依赖

1. **安装Python依赖**

    - Python：版本3.9～3.14。
    - 安装PyTorch和TorchNPU。
        - **顺序说明**：请先安装CANN Toolkit包，再安装`TorchNPU`。
        - 请根据实际环境的Python版本选择配套的安装包，详细指导请参考《[TorchNPU软件安装](https://www.hiascend.com/developer/software/ai-frameworks/pytorch/download)》。
        - **重要**：需确保`PyTorch`、`TorchNPU`与`CANNBot-DSL`三者的Python版本一致。

2. **安装其它依赖**

    - CMake >= 3.20
    - C++编译器（如g++，需支持C++17标准）
    - pybind11 >= 2.9.2且<= 3.0.1（pip包，可通过`python3 -m pip install 'pybind11>=2.9.2,<=3.0.1'`安装）

## 环境验证

安装完CANN包后，需验证环境和驱动是否正常。

- **检查NPU设备**

    执行`npu-smi info`，确认能正常显示NPU设备信息。

- **检查CANN版本**

    以root用户默认安装路径为例，执行以下命令查看CANN Toolkit包的版本信息。若指定了安装路径，请将`/usr/local/Ascend`替换为实际安装路径。

    ```bash
    arch=$(uname -m)
    grep -H '^version=' /usr/local/Ascend/cann/${arch}-linux/ascend_toolkit_install.info
    ```

## 可选安装

### 算子精度测试依赖

如需运行算子精度测试，请执行以下命令安装相关依赖。

```bash
python3 -m pip install numpy ml_dtypes pytest pytest-xdist==3.8.0 PyYAML
```

## 环境变量配置

根据安装路径选择以下一条命令加载CANN环境变量。配置仅在当前终端生效，打开新终端后需重新执行。也可将对应命令写入`.bashrc`等配置文件。

```bash
# 默认路径安装，以root用户为例（非root用户将/usr/local替换为${HOME}）
source /usr/local/Ascend/cann/set_env.sh

# 指定路径安装，将${install_path}替换为实际安装路径
source ${install_path}/cann/set_env.sh
```

## 安装CANNBot-DSL

若所用CANN Toolkit未随附CANNBot-DSL，或需要更换版本，可通过PyPI安装。以下以0.8.5版本为例。

```bash
python3 -m pip install cannbot-dsl==0.8.5
```

## 安装验证

安装包名为`cannbot-dsl`，在Python中使用`cannbotdsl`导入。执行以下命令，确认实际加载的版本和路径符合预期。

```bash
python3 -c 'import cannbotdsl as cbd; print(cbd.__version__); print(cbd.__file__)'
```

在同一终端中执行以下命令，输出`True`表示PyTorch可以访问NPU。

```bash
python3 -c "import torch, torch_npu; print(torch.npu.is_available())"
```

验证通过后，即可参考[矢量加法快速入门（SIMD）](../guide/getting-started/add-simd.md)和[Gather算子快速入门（SIMT）](../guide/getting-started/gather-simt.md)运行算子。
