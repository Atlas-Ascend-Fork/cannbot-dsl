# Native与ACLNN的选择 {#native-与-aclnn-的选择}

根据算子的调用入口选择发布方式：只需要通过CANNBot-DSL的Python入口调用时，使用AOT Native发布；需要接入ACLNN工程时，使用OpKit / ACLNN发布。

| 需求 | 选择 |
| --- | --- |
| 复用已编译的Host/Kernel程序 | [`aot.compile`](./compile.md) |
| 生成可随Python包发布的Native资源 | [`@aot.export`](../../decorators/export.md) / [`aot.build`](./publication.md) |
| 在运行时加载Native资源 | [`aot.register_directory`](./runtime-registration.md) |
| 声明ACLNN入口并生成源码包 | [`@opkit.aclnn`](../../decorators/aclnn.md) / [`opkit.build`](./aclnn-build.md) |

Native目录的注册不会替代ACLNN的安装和CMake构建；两者的产物格式和运行时入口不同。
