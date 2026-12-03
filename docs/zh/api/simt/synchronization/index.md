# 同步与内存栅栏

| 入口 | 内容 |
| --- | --- |
| [simt.syncthreads](./syncthreads.md) | 在当前逻辑块内建立同步点，等待该逻辑块中的所有线程到达后再继续执行，并保证同步前的内存操作对块内线程可见 |
| [simt.threadfence](./threadfence.md) | 为当前线程的内存访问建立顺序，保证栅栏前的数据写入先于栅栏后的完成通知被其他线程观察到 |
| [simt.threadfence_block](./threadfence-block.md) | 在当前逻辑块范围内，为调用线程的内存读写建立可见性顺序 |
