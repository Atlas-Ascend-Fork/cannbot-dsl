# OpKit/ACLNN编译配置 {#opkit-aclnn-发布}

OpKit用于将CANNBot-DSL算子接入ACLNN工程。OpKit提供[@opkit.aclnn](../../decorators/aclnn.md)声明和`opkit.build`构建接口，生成ACLNN工程继续使用的设备二进制和C++ 源码。

OpKit生成的是ACLNN工程输入，不是已经安装到系统中的最终库文件。算子工程需要使用自己的C++/CMake流程继续完成编译和部署。

| 名称 | 说明 |
| --- | --- |
| [aot.compile](./compile.md) | `cannbotdsl.compile`和`cannbotdsl.aot.compile`指向同一个函数，两种写法等价 |
| [aot.build](./publication.md) | 从发布入口构建可随Python包分发的预编译二进制产物 |
| [aot.register_directory](./runtime-registration.md) | 注册已发布的预编译二进制产物供Host调用复用 |
| [opkit.build](./aclnn-build.md) | 按构建模式生成设备产物、ACLNN Host源码或可重定位的Host静态库 |
| [Python与ACLNN发布方式的选择](./native-or-aclnn.md) | 根据算子的调用入口选择发布方式 |
