# GEMV

**特性说明：**

当M=1时，左矩阵是长度为K的行向量。调用`matmul`时，可通过`disable_gemv`选择是否启用GEMV。

| `disable_gemv` | M=1时的计算方式 |
| --- | --- |
| `False` | 启用GEMV，左操作数按ND格式读取。 |
| `True`（默认值） | 关闭GEMV，按普通矩阵乘法计算。 |

**特性约束：**

- `disable_gemv`设置为`False`且M=1时，不支持传给`matmul`的L0A Buffer左操作数采用NZ布局。

1. 1×K矩阵A需满足512B地址对齐，K个元素连续存储。使用`mem_copy`将左操作数从L1 Buffer搬至L0A Buffer时，源和目标Tensor均须采用ND布局，逻辑形状均为`(1, K)`。

2. C矩阵是一个（1\*N）的向量，当1×N向量被划分为多个1×16子向量时，每个子向量在L0C Buffer中占用1024B，但实际有效数据仅占最低64B。例如，当N=50时，共划分4个1\*16子向量，占用4\*1024B = 4096B，其中每个子向量可容纳64B，四块可容纳256B；N=50时逻辑有效数据为50×4B=200B。

![mmad gemv示意图](../../../../figures/mmad_gemv.svg)

**使用优势：**

开启GEMV模式，则矩阵乘法将M方向作为非对齐场景进行处理。GEMV模式相较于非对齐处理方式，搬运数据量更少，可减少搬运开销。下面以M=1，K=256，N=32，左右矩阵数据类型为`dtypes.float16`的矩阵乘示例说明。

- GEMV模式

    A矩阵的256个元素共占512B，恰好为一个16×16分形的大小，调用一次`mem_copy`即可完成从L1 Buffer到L0A Buffer的搬运。B矩阵的搬运以及矩阵乘计算与基础场景相同，如下图所示。

    ![mmad gemv compare示意图](../../../../figures/mmad_gemv_compare.svg)

- 非GEMV模式

    将A矩阵从L1 Buffer搬运到L0A Buffer时，1\*256的向量被当作非对齐矩阵数据进行处理，将M方向对齐到32字节后进行搬运。图中需要覆盖K/16=16个输入分形，搬运的数据量相应增加。分形个数不等于接口调用次数，需结合所选搬运接口的步长与重复参数确定调用次数，如下图所示。

    ![mmad nongemv compare示意图](../../../../figures/mmad_nongemv_compare.svg)

**配置片段：**

| 矩阵 | 维度大小 | 数据类型 |
| --- | --- | --- |
| A | 1 *4096 | `dtypes.float16` |
| B | 4096 *256 | `dtypes.float16` |
| C | 1 *256 | `dtypes.float32` |

A矩阵为1\*4096的向量，通过`mem_copy`搬运到L0A Buffer上；C矩阵为1\*256的向量，共可以划分为16个1 \*16的子向量，占用16 \*1024B = 16384B\(f162f32\)，其中有效数据仅仅为16 \*64B = 1024B。

![mmad gemv demo示意图](../../../../figures/mmad_gemv_demo.svg)

详见[普通矩阵乘法调用示例](../mmad/matmul.md#调用示例)。
