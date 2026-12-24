# 缓冲区互斥（废弃）

以下四个接口已废弃，当前仍可调用。同一进程首次调用每个接口时，框架会提示迁移方法。

| 执行核 | 获取缓冲区 | 释放缓冲区 |
| --- | --- | --- |
| AIV | `cbd.vec_get_buf` | `cbd.vec_release_buf` |
| AIC | `cbd.cube_get_buf` | `cbd.cube_release_buf` |

## 迁移说明

读写双方使用同一块由[Buffer](../simd/data-structures/tensor-types/buffer/Buffer.md)或[RingBuffer](../simd/data-structures/tensor-types/ring-buffer/RingBuffer.md)管理的片上缓冲区时，框架会自动保证写完后再读、读完后再覆盖。详见[缓冲区自动同步](../../guide/programming/model/memory-model.md#自动同步原理)。

如果还需要限制多个执行单元同时访问其他共享资源，须另行保证互斥，不能直接删除原有的获取和释放操作。
