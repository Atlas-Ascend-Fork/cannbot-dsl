# 线程信息

| 名称 | 说明 |
| --- | --- |
| [simt.thread_idx](./thread-idx.md) | 获取当前线程在所属逻辑块中的三维坐标`(x, y, z)`，各维编号从0开始 |
| [simt.thread_dim](./thread-dim.md) | 获取当前逻辑块在x、y、z三个方向上的线程数量 |
| [simt.block_idx](./block-idx.md) | 获取当前逻辑块在本次Kernel启动中的三维坐标`(x, y, z)`，各维编号从0开始 |
| [simt.grid_dim](./grid-dim.md) | 获取本次Kernel启动在x、y、z三个方向上的逻辑块数量 |
