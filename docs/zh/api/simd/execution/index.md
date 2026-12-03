# 设备执行

用于查阅设备状态、特殊寄存器、同步、缓存和片上资源复用接口。

| 入口 | 内容 |
| --- | --- |
| [系统变量](./system-variables/index.md) | 查询核编号、子核范围、状态和周期 |
| [特殊寄存器访问](./special-registers/index.md) | 读写控制寄存器及饱和配置 |
| [同步控制](./synchronization/index.md) | 协调设备上的操作顺序和数据依赖 |
| [缓存控制](./cache/index.md) | 设备缓存的写回和失效操作 |
| [onchip_rewind](./onchip_rewind.md) | 在当前Kernel中按编译期声明顺序划分片上资源的分配阶段 |
| [Kernel启动配置](./launch.md) | 配置Kernel启动的Block数量及相关参数 |
