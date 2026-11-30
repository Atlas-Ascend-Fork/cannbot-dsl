<span id="appendix-s0"></span>
<span id="附录-概念对照、命名速查与术语表"></span>
<span id="从ascend-c接口定位dsl写法"></span>
<span id="appendix-s1"></span>
<span id="一、ascend-c概念对照"></span>
<span id="appendix-s5"></span>

# Ascend C概念对照

本节供熟悉Ascend C的开发者查找相应DSL写法。概念相近不表示接口可逐项替换，尤其需要区分存储分配、缓冲区选择和实际数据依赖。

<span id="跨代变更速查-npu-arch-2201-→-3510"></span>
<span id="芯片、加速卡与编译目标"></span>
<span id="下一步"></span>

## 编程方式对照

| Ascend C中的关注点 | CANNBot-DSL中的表达 |
| --- | --- |
| Host调用与Device核函数 | Python调用代码、@host入口及@kernel核函数 |
| SIMD或SIMT VF | vf(mode="simd")或vf(mode="simt")计算区域 |
| 本地临时存储 | Buffer声明或绑定受管理存储并取得Tensor |
| 多块缓冲区轮转 | RingBuffer按读写位置选择Tensor |
| 阶段间数据依赖 | 框架根据受支持的实际Tensor访问生成同步，特殊场景显式建立依赖 |
| DataCopy、LoadData等数据路径 | mem_copy配合源、目的Tensor的形状、类型和布局 |
| 矩阵乘加 | matmul，按输入布局表达矩阵坐标，init区分初始计算和累加 |
| Fixpipe随路转换与ReLU | 以Tensor.convert、Tensor.relu描述处理，再配合mem_copy |
| 矢量寄存器接口 | Reg接口，在SIMD VF中传递寄存器值 |
| 多核任务分配 | get_block_idx、get_block_num等核索引接口 |
| 核间通知与缓存维护 | 按参与核和数据路径使用显式同步、缓存控制或绕过缓存的访问 |
| SuperKernel适配 | 在Host入口配置产物能力，图后端决定实际融合 |
| EarlyStart等待位置 | 配置EarlyStart，由框架分析并为安全的入口生成等待 |

::: info 缓冲区操作
RingBuffer的next_write、next_read选择并推进读写位置，不与TQue的申请、入队、出队、释放形成一一对应关系。理解DSL程序应跟踪实际访问的Tensor，而不是按接口名称机械替换。
:::

<span id="二、样例命名速查"></span>

## 样例中的命名

[Matmul样例](../../../../samples/matmul/matmul/matmul.py)和[Add样例](../../../../samples/vector/add/add.py)使用下列变量描述切分。阅读其他算子时，可在其分块配置中确认同名变量的含义。

| 变量 | 在对应样例中的含义 |
| --- | --- |
| `base_m`、`base_n`、`base_k` | Matmul一次矩阵乘加在M、N、K三个方向的分块长度，按元素计 |
| `tile_elements` | Add为一个数据块预留的元素数，用于确定UB缓冲区大小 |
| `valid_element_count` | Add当前数据块中需要搬运和计算的实际元素数 |
| `core_element_offset` | Add为当前核分配的数据段在输入中的起始元素下标 |

辅助函数可能与框架接口同名。例如，样例可以在本文件中封装Buffer或数据搬运函数；其参数顺序应阅读该封装定义，不能直接作为框架接口原型使用。

基础缩写与定义集中维护在[术语表](./glossary.md)。

<span id="appendix-s2"></span>

### 常见命名约定

以下名称用于辅助阅读样例，不属于框架强制的命名规范。

#### 存储层级前缀

| 前缀 | 含义 | 例子 |
| --- | --- | --- |
| `gm_` | GM上的张量（通常是Kernel形参） | `gm_a`、`gm_x`、`gm_out` |
| `l1_` | L1上的RingBuffer或其缓冲区 | `l1_a`、`l1_b`、`l1_a_tensor` |
| `l0a` / `l0b` / `l0c` | 对应L0 Buffer | `l0c_acc` |
| `ub_` | UB上的资源 | `ub_out` |
| 无前缀 | 多为编译期常量或循环变量 | `base_m`、`k_l1_idx` |

#### 后缀

| 后缀 | 含义 | 例子 |
| --- | --- | --- |
| `_rb` | 一个 `RingBuffer` 对象（通过next_write或next_read取得Tensor） | `x_rb`、`qk_rb` |
| `_buf` | 一个 `Buffer`（直接就是Tensor） | `gamma_buf`、`softmax_max_buf` |
| `_t` / `_tensor` | 从RingBuffer取出的缓冲区Tensor | `l1_a_tensor` |
| `_tile` | 一个tile视图（`tile_slice` 的结果） | `gm_a_tile` |
| `_slice` | 第二级tile视图 | `l1_a_slice` |
| `_acc` | 累加器（整个循环共用一块） | `l0c_acc` |
| `_idx` | tile序号（以对应样例定义为准） | `m_idx`、`k_l1_idx`、`tile_idx` |
| `_num` / `_tiles` | 数量 | `used_core_num`、`n_tiles` |
| `_options` | `copy_options(...)` 创建的不可变搬运配置 | `load_options`、`store_options` |

#### tiling参数

| 名字 | 含义 |
| --- | --- |
| `base_m` / `base_n` / `base_k` | 最内层（L0级）tile尺寸 |
| `m_l1` / `n_l1` / `k_l1` | L1级tile尺寸 |
| `k_l0_per_l1` | 一个L1块里有几个L0块 |
| `l1_buffer_num` | L1 RingBuffer的depth（通常2或4） |
| `l0c_db` | L0C是否双缓冲（2或1） |
| `used_core_num` | 实际启动的核数 |
| `row_factor` / `col_factor` | 一次处理多少行 / 列（Vector侧） |
| `VL` | 矢量lane数（fp32下64），见[矢量寄存器](../programming/model/vector/compute.md#vector-registers-s0) |

#### 常见缩写

| 缩写 | 全称 |
| --- | --- |
| `SFA` | Sparse Flash Attention |
| `MLA` | Multi-head Latent Attention |
| `MQSMLA` | Mixed Quant Sparse Flash MLA |
| `QLI` / `QSLI` | Quant (Sparse) Lightning Indexer |
| `KDA` | Kimi Delta Attention |
| `DP` / `SK` | Data Parallel / Split-K（Stream-K的两类tile） |
| `FD` | FlashDecode |
| `GQA` | Grouped Query Attention |
| `PA` | Page Attention（分页KV Cache） |
| `TND` / `BSND` / `BNSD` | 张量轴顺序（Token-N-D等） |



硬件规格和架构对照集中在[设备规格与架构对照](./hardware-specifications.md)，基础术语集中在[术语表](./glossary.md)。
