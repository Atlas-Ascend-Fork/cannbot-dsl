# Python与ACLNN发布方式的选择 {#native-与-aclnn-的选择}

如果应用通过CANNBot-DSL的Python接口调用算子，可以将预编译的二进制产物随Python包一起发布。如果应用通过ACLNN接口调用算子，使用OpKit生成ACLNN工程所需的产物。

| 需求 | 选择 |
| --- | --- |
| 复用已编译的Host/Kernel程序 | [`aot.compile`](./compile.md) |
| 生成可随Python包发布的预编译二进制产物 | [`@aot.export`](../../decorators/export.md) / [`aot.build`](./publication.md) |
| 在运行时注册预编译二进制产物所在目录 | [`aot.register_directory`](./runtime-registration.md) |
| 声明ACLNN入口并生成源码包 | [`@opkit.aclnn`](../../decorators/aclnn.md) / [`opkit.build`](./aclnn-build.md) |

接入ACLNN时，还需按工程要求构建并安装相应产物。
