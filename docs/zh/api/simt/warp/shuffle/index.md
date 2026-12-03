# Warp Shfl类函数

| 入口 | 内容 |
| --- | --- |
| [simt.shfl](./shfl.md) | Warp Shfl类接口主要实现Warp级数据交换，能够实现直接读取某个线程的数据，而不需要通过共享内存 |
| [simt.shfl_up](./shfl-up.md) | 获取Warp内当前线程向前偏移delta（当前线程LaneId-delta）的线程输入的用于交换的value值 |
| [simt.shfl_down](./shfl-down.md) | 读取Warp内向后偏移的线程持有的值 |
| [simt.shfl_xor](./shfl-xor.md) | 读取Lane编号由当前编号与掩码异或得到的线程值 |
