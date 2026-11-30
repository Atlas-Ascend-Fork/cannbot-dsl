# 环境准备

<span id="overview-s3"></span>

开发和运行CANNBot-DSL算子，需要准备配有昇腾NPU的Linux环境，并完成以下安装和检查。

<span id="overview-s4"></span>

- <span id="安装cann"></span>**安装CANN。** 根据设备型号和主机架构，参考[《CANN快速安装》](https://www.hiascend.com/cann/download)安装驱动、固件和CANN软件包。

  ::: info 说明
  安装完成后，使用运行算子的用户登录环境，执行`source ${INSTALL_DIR}/set_env.sh`设置环境变量。`${INSTALL_DIR}`为CANN的实际安装目录，例如`/usr/local/Ascend/cann`。
  :::

- <span id="安装python依赖"></span>**准备Python环境。** 自CANN 9.3.0起，Toolkit随附CANNBot-DSL。使用随附版本时，使用安装Toolkit时选用的Python环境即可。

  如果所用Toolkit未随附CANNBot-DSL，或需要更换版本，可从[PyPI](https://pypi.org/project/cannbot-dsl/)安装。

  ```bash
  python -m pip install "cannbot-dsl==<版本号>"
  ```

  将`<版本号>`替换为所需的配套版本，安装信息见[发布说明](../../release-notes.md)。

  ::: info 说明
  运行快速入门示例还需安装与CANN配套的PyTorch和`torch_npu`，用于准备输入数据和验证结果。请安装到运行示例所用的Python环境中，具体方法见[TorchNPU安装文档](https://www.hiascend.com/cn/developer/software/ai-frameworks/pytorch/develop)。
  :::

- <span id="验证环境"></span>**检查环境。** 执行以下命令，检查设备状态、CANNBot-DSL版本以及NPU是否可用。

  ```bash
  npu-smi info
  python -c 'import cannbotdsl; print(cannbotdsl.__version__, cannbotdsl.__file__)'
  python -c 'import torch, torch_npu; print(torch.npu.is_available())'
  ```

  确认设备状态正常、导入的CANNBot-DSL版本符合预期，且最后一条命令输出`True`。

  ::: info 说明
  通过PyPI更换版本后，如果仍导入Toolkit随附的版本，可根据第二条命令输出的包路径检查`PYTHONPATH`，确认当前Python环境的包目录位于Toolkit包目录之前。
  :::

检查通过后，可运行[矢量加法快速入门（SIMD）](./add-simd.md)或[Gather算子快速入门（SIMT）](./gather-simt.md)。
