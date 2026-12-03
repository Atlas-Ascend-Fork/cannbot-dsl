# RingBuffer

| 入口 | 内容 |
| --- | --- |
| [RingBuffer](./RingBuffer.md) | 创建具有多个槽位的片上环形缓冲区 |
| [make_ring_buffer](./make_ring_buffer.md) | 用传入的多个静态片上Tensor建立循环槽位，复用这些Tensor的底层存储 |
| [next_read](./next_read.md) | 返回当前读游标对应槽位的Tensor，再将读游标推进一个位置 |
| [next_write](./next_write.md) | 返回当前写游标对应槽位的Tensor，再将写游标推进一个位置 |
