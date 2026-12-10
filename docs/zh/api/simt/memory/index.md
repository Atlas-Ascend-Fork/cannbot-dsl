# 访存与缓存控制

| 名称 | 说明 |
| --- | --- |
| [simt.l2cache_load](./l2cache-load.md) | 经L2 Cache读取ptr指向的数据 |
| [simt.l2cache_store](./l2cache-store.md) | 将value写入ptr指向的GM地址，并缓存到L2 Cache，不填入Data Cache |
| [simt.l2cache_vload](./l2cache-vload.md) | 经L2 Cache读取ptr指向的数据 |
| [simt.l2cache_vstore](./l2cache-vstore.md) | 将value写入ptr指向的GM地址，并缓存到L2 Cache，不填入Data Cache |
| [simt.dcci_single](./dcci-single.md) | 维护point所在的一条Data Cache缓存行，使后续读取能够获取GM中被外部更新的数据 |
| [simt.dcci_entire_out](./dcci-entire-out.md) | 维护当前核中面向全局内存（GM）的整个Data Cache缓存范围，使后续读取能够获取已更新的数据 |
| [simt.nop](./nop.md) | 插入一次空操作，不计算也不读写用户数据 |
