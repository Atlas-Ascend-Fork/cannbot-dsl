# Environment Setup

Before developing or running operators with CANNBot-DSL, follow these steps to set up your environment. Make sure you have installed the NPU drivers, firmware, and CANN software packages.

## Environment Installation

### Installing the Software

- **Scenario 1: Trying out features or developing on the master branch**

    1. **Install the drivers and firmware**

        Run `npu-smi info` to check whether it displays NPU information. If it does not, follow the [CANN installation guide](https://www.hiascend.com/en-sg/cann/download) to install the drivers and firmware.

    2. **Install CANN packages**

        Visit the [download page](https://ascend.devcloud.huaweicloud.com/artifactory/cann-run-mirror/software/master/), select the latest build by date, and download the package for your product model and system architecture. For more information, see the [CANN installation guide](https://www.hiascend.com/en-sg/cann/download).

        - Install the CANN Toolkit package.

            ```bash
            bash ./Ascend-cann-toolkit_${cann_version}_linux-${arch}.run --install --quiet --install-path=${install_path}
            ```

            > **Important**: The command uses `--quiet` for silent installation in non-interactive terminals. By running this command, you acknowledge that you have read and agree to all terms of the End User License Agreement (EULA). To review the EULA before installation, remove `--quiet` and follow the interactive installation prompts.

        Replace the variables in the command with the following values.

        - `${cann_version}`: CANN package version.
        - `${arch}`: CPU architecture, such as `aarch64` or `x86_64`. Run `uname -m` to check the architecture.
        - `${install_path}`: Installation directory. The default directory for the root user is `/usr/local/Ascend`.

- **Scenario 2: Trying out or developing with a released version of CANNBot-DSL**

    Visit the [CANN download center](https://www.hiascend.com/en-sg/cann/download) and select a CANN release compatible with your CANNBot-DSL version. See the corresponding release notes for supported versions. Download the CANN Toolkit package for your product model and system architecture, then follow the installation instructions on the page. Starting with CANN 9.3.0, CANN Toolkit includes CANNBot-DSL.

### CANNBot-DSL Dependencies

1. **Install Python dependencies**

    - Python versions 3.9 through 3.14.
    - Install PyTorch and TorchNPU.
        - **Installation order**: Install CANN Toolkit before `TorchNPU`.
        - Select packages compatible with your Python version. See the [TorchNPU installation guide](https://www.hiascend.com/en-sg/developer/software/ai-frameworks/pytorch/download) for details.
        - **Important**: Make sure `PyTorch`, `TorchNPU`, and `CANNBot-DSL` all use the same Python version.

2. **Install other dependencies**

    - CMake 3.20 or later
    - A C++ compiler that supports C++17, such as g++
    - pybind11 2.9.2 through 3.0.1, inclusive. To install it, run `python3 -m pip install 'pybind11>=2.9.2,<=3.0.1'`.

## Verifying the Environment

After installing CANN, check the NPU drivers and the CANN Toolkit version.

- **Check the NPU devices**

    Run `npu-smi info` and confirm that it displays your NPU device information.

- **Check the CANN version**

    The following commands display the CANN Toolkit version for the default root installation. If you specified a different installation directory, replace `/usr/local/Ascend` with that directory.

    ```bash
    arch=$(uname -m)
    grep -H '^version=' /usr/local/Ascend/cann/${arch}-linux/ascend_toolkit_install.info
    ```

## Optional Installation

### Dependencies for Operator Accuracy Tests

To run operator accuracy tests, install the following dependencies.

```bash
python3 -m pip install numpy ml_dtypes pytest pytest-xdist==3.8.0 PyYAML
```

## Configuring Environment Variables

Choose one of the following commands based on your installation directory. The settings apply only to the current terminal. Run the command again in each new terminal or add it to your shell configuration file, such as `.bashrc`.

```bash
# Default installation as root. For a non-root installation, replace /usr/local with ${HOME}.
source /usr/local/Ascend/cann/set_env.sh

# Custom installation. Replace ${install_path} with your installation directory.
source ${install_path}/cann/set_env.sh
```

## Installing CANNBot-DSL

If your CANN Toolkit does not include CANNBot-DSL or you need a different version, install it from PyPI. The following example installs version 0.8.5.

```bash
python3 -m pip install cannbot-dsl==0.8.5
```

## Verifying the Installation

The package name is `cannbot-dsl`. In Python, import it as `cannbotdsl`. Run the following command and check that Python loads the expected version from the correct location.

```bash
python3 -c 'import cannbotdsl as cbd; print(cbd.__version__); print(cbd.__file__)'
```

Run the following command in the same terminal. If it prints `True`, PyTorch can access the NPU.

```bash
python3 -c "import torch, torch_npu; print(torch.npu.is_available())"
```

After verification, follow the instructions in [Vector Addition (SIMD)](../../zh/guide/getting-started/add-simd.md) and [Gather (SIMT)](../../zh/guide/getting-started/gather-simt.md) to run the examples.
