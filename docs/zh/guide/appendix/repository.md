# 仓库结构

<span id="repository-s0"></span>

CANNBot-DSL样例仓中的 `samples/` 提供算子实现，`test/` 提供相应的验证用例。

项目源码按样例、测试和工程脚本组织：

| 路径 | 内容 |
| --- | --- |
| `docs/zh/`、`docs/en/` | 中文与英文文档；`docs/zh/api/figures/`保存API公共图片 |
| `docs/project/` | 文档站构建工程 |
| `samples/` | 算子实现、导航和README |
| `test/` | 与样例对应的测试代码 |
| `catalog/` | CI 算子源码、测试与路由清单 |
| `packaging/native/` | Native算子包构建工程 |
| `packaging/net/` | 网络算子分组 |
| `figures/` | 仓库根README使用的图片 |
| `build.sh` | CI环境校验和测试调度入口 |
| `requirements.txt` | Python依赖 |

## `samples/`

<span id="repository-s1"></span>

一级目录按 `attention`、`matmul`、`vector`、`mc2` 分类，二级目录对应一个算子或一组紧密相关的实现。KDA归入 `attention`；`mc2` 包含通信及通算融合样例。阅读样例时，应从该目录的README开始；样例性能图片统一放在根目录 `figures/samples/<算子>/` 下。分类规则和完整算子导航见 [samples/](https://gitcode.com/cann/cannbot-dsl/tree/master/samples)。

## `test/`

<span id="repository-s2"></span>

测试使用 `test/<类别>/<算子>/`，与 `samples/<类别>/<算子>/` 对应，用于验证实现的功能和精度。共享配置、加载器和测试路由位于 `test/` 根目录。修改样例后，应运行对应的测试文件。

## `docs/`

<span id="repository-s3"></span>

文档正文位于 `zh/` 和 `en/`，文档站构建配置、主题、静态资源和Node.js依赖位于 `project/`。本地构建请进入 `docs/project/` 执行npm脚本。
