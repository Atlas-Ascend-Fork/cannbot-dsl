# 编译与发布概述

[参数与数据描述](./specs/index.md)介绍如何声明 Host 入口的参数规格。编译时使用规格描述输入，执行时传入实际数据。

## Host入口编译

[aot.compile](./opkit/compile.md)按指定规格编译Host入口，返回可复用的调用对象。也可通过`cannbotdsl.compile`调用该接口。缓存编译结果见[@aot.compile_cache](../decorators/cache.md)。

## 工程构建

| 使用场景 | 构建接口 | 说明 |
| --- | --- | --- |
| 随Python包分发 | [aot.build](./opkit/publication.md) | 收集[@aot.export](../decorators/export.md)任务，生成预编译二进制产物及清单 |
| 接入ACLNN工程 | [opkit.build](./opkit/aclnn-build.md) | 收集[@opkit.aclnn](../decorators/aclnn.md)入口，按构建模式生成设备产物或Host C++源码，供C++/CMake工程使用 |
| 链接Host静态库 | [opkit.build](./opkit/aclnn-build.md) | 使用`native=True`和`all`或`host`模式，生成可重定位的Host静态库 |

## 二进制产物部署

[aot.register_directory](./opkit/runtime-registration.md)将产物目录加入当前进程的查找路径，供Host调用复用。构建和部署流程见[离线编译与部署](../../../guide/programming/compilation/aot-packaging.md)。
