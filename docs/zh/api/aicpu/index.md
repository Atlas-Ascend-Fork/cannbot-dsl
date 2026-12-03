# AI CPU API

| 分类 | 内容 |
| --- | --- |
| [概述](./overview.md) | AI CPU核函数的参数类、GM字段和标量类型 |
| [compile_aicpu_kernel](./build/compile.md) | 将AI CPU核函数编译为可在NPU上启动的算子 |
| [Kernel.run_host](./validation/run-host.md) | 在Host侧运行核函数并验证结果 |
| [current_raw_stream](./current-raw-stream.md) | 获取当前NPU stream的整数句柄 |
| [CompiledAicpuKernel.launch](./launch.md) | 在指定NPU stream上启动已编译的AI CPU核函数 |
