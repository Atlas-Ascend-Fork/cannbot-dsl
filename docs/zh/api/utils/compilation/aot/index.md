# AOT编译与二进制产物发布 {#aot-编译与-native-发布}

`cannbotdsl.aot`提供两类能力：用规格描述提前编译Host入口，以及把编译结果发布为可在运行时注册的预编译二进制产物。算子开发时可以先使用JIT快速迭代；需要独立发布时再使用AOT产物。

## 目录

| 入口 | 内容 |
| --- | --- |
| [AOT编译](../opkit/compile.md) | `cannbotdsl.compile`和`cannbotdsl.aot.compile`指向同一个函数，两种写法等价 |
| [@aot.compile_cache](../../decorators/cache.md) | `compile_cache`将一个调用编译接口的普通Python函数包装为可复用的缓存调用 |
| [@aot.export](../../decorators/export.md) | `@aot.export(name)` 为编译任务指定发布名称 |
| [aot.build](../opkit/publication.md) | 从发布入口构建可随Python包分发的预编译二进制产物 |
| [运行时注册](../opkit/runtime-registration.md) | 注册已发布的预编译二进制产物供Host调用复用 |

以Python包发布的预编译二进制产物供CANNBot-DSL的Python入口调用；ACLNN发布面向ACLNN工程。两者是不同的发布方式，请根据算子的调用入口选择。
