# 函数声明与装饰器

用于声明DSL函数、结构体和编译产物的发布方式。

| 入口 | 内容 |
| --- | --- |
| [@kernel](./kernel.md) | `@kernel`用于声明在NPU AI Core上执行的核函数，也可以装饰类，以组织多个核函数方法和共享配置 |
| [@aicpu_kernel](./aicpu-kernel.md) | `@aicpu_kernel`用于声明一个AI CPU函数 |
| [@jit](./jit.md) | `@jit`用于声明可复用的DSL辅助函数 |
| [@host](./host.md) | `@host`用于声明Host函数，组织核函数调用，并作为Python调用入口 |
| [@datastruct](./datastruct.md) | `@datastruct`用于声明与C结构体兼容的数据类型 |
| [@aot.compile_cache](./cache.md) | `compile_cache`将一个调用编译接口的普通Python函数包装为可复用的缓存调用 |
| [@aot.export](./export.md) | `@aot.export(name)` 为编译任务指定发布名称 |
| [@opkit.aclnn](./aclnn.md) | `@opkit.aclnn(name)` 根据函数的参数注解和显式返回值声明ACLNN Host入口 |
