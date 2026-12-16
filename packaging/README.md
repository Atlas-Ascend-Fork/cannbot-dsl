# 构建预编译算子包

简体中文 | [English](./README_en.md)

## 构建

### 环境准备

按[环境准备](../docs/zh/guide/getting-started/environment.md)安装依赖并加载 CANN 环境变量，再安装构建 wheel 所需的工具。

```bash
python3 -m pip install 'setuptools>=70.1' wheel
```

### 编译命令

在仓库根目录运行下面的命令，编译全部已登记的算子。

```bash
python3 packaging/native/build.py
```

`--group` 与 `--ops` 互斥。

| 参数 | 用途 | 示例或默认值 |
| --- | --- | --- |
| `--group` | 构建指定[网络算子组](net/README.md) | `--group=xxx` |
| `--ops` | 按导出名构建指定算子，多个导出名用逗号分隔 | 单个 `--ops=xxx`，多个 `--ops=xxx,xxx2,xxx3` |
| `--list` | 列出算子导出名和组名 | `--list` |
| `--soc` | 指定目标 SoC | `--soc=ascend950`（默认） |
| `-j`、`--jobs` | 设置编译并发上限 | `--jobs=32`（默认） |
| `-v`、`--verbose` | 输出详细编译日志 | `--verbose` |
| `--output-dir` | 指定 wheel 发布目录 | `--output-dir=packaging/native/output/`（默认） |
| `--work-dir` | 指定缓存和临时文件目录 | `--work-dir=packaging/native/.build/`（默认） |
| `-h`、`--help` | 查看帮助 | `--help` |

在仓库根目录运行以下命令查看可用名称。

```bash
python3 packaging/native/build.py --list
```

用 `--ops` 选择单个或多个算子时，填写 `Operators:` 下每行冒号前的导出名。用 `--group` 构建一组算子时，填写 `Groups:` 下的组名。

[算子清单](native/operators.json)中，`operators` 对象的键是登记 ID，条目的 `export` 字段是导出名。[网络算子组配置](net/network.json)使用登记 ID 引用组内成员。如果一个算子的登记 ID 和导出名不同，使用 `--ops` 时以 `export` 字段为准。

### 获取编译日志

在 Bash 中可用以下命令构建指定算子组并保存详细编译日志。

```bash
set -o pipefail
python3 packaging/native/build.py --group=xxx --verbose 2>&1 | tee xxx-build.log
```

## 产物

### 默认目录布局

```text
packaging/native/
├── output/                    # 已发布的 wheel
└── .build/
    ├── cache/                 # 可跨构建复用的编译缓存
    └── staging/build-*/       # 本次构建的暂存目录
        ├── aicore-*/artifacts/ # 按算子暂存的预编译产物（如有）
        ├── wheel-project/     # 包含源码和预编译产物的 wheel 工程
        └── wheel-output/      # 待发布的 wheel
```

暂存目录在构建退出时清理。成功发布会替换输出目录中的同名 wheel。
安装后的 `ops/` 包含算子 Python 源码、`_native/` 下的 AICore 二进制与清单，以及按需生成的 `_aicpu/` 资源。

### wheel 命名与安装

| 构建结果 | wheel 文件名示例（CPython 3.12，Linux x86_64） |
| --- | --- |
| 全量或指定算子 | `cannbot_dsl_ops-0.3.0-cp312-cp312-linux_x86_64.whl` |
| 指定组 `xxx` | `cannbot_dsl_ops_xxx-0.3.0-cp312-cp312-linux_x86_64.whl` |

所有选中算子编译成功后发布 wheel。任一算子编译失败时，命令返回非零，本次构建不发布 wheel，也不生成带 `partial` 标记的包。

在仓库根目录安装默认输出目录中的 wheel。以下以 Python 3.12、Linux x86_64 的 `xxx` 组为例。实际文件路径以本次构建输出的 `Wheel:` 为准。

```bash
python3 -m pip install --force-reinstall --no-deps packaging/native/output/cannbot_dsl_ops_xxx-0.3.0-cp312-cp312-linux_x86_64.whl
```

各预编译算子包都提供 `ops` 模块。切换完整包、组包或从旧版迁移时，先卸载已安装的算子包。

## 源码与导出

`native/operators.json` 登记导出名、相对于 `samples/` 的源码路径和 AICPU kernel 映射，[网络清单](net/network.json)定义组成员。支持覆盖编译规格的算子可通过 `CANNBOTDSL_DS41_PROFILES` 指定 JSON 文件，配置示例见 [`attn_epilogue` 的打包说明](../samples/attention/attn_epilogue/README.md#native-安装包)。

多文件算子在 `sources` 中列出公共根目录和子包的 `__init__.py`，根目录名须与导出名相同。构建工具会在 wheel 中保留该包的目录结构，例如 `ops/attn_prologue/impl/`。其余算子沿用平铺布局。
