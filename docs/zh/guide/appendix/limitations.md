<span id="当前限制、迁移与常见问题"></span>

# 使用限制与常见问题

本节按开发场景汇总常见问题及处理方法。每个接口的类型、布局和产品支持范围，以对应API文档为准。

<span id="入口与装饰器"></span>
<span id="构图与设备执行"></span>
<span id="jit参数"></span>
<span id="控制流中的变量与资源"></span>
<span id="控制流"></span>
<span id="存储与搬运"></span>
<span id="矩阵乘"></span>
<span id="核间同步的两个静默陷阱"></span>
<span id="报错了先查什么"></span>
<span id="软件配套与部署"></span>
<span id="_950新特性的覆盖边界"></span>
<span id="已知的破坏性变更"></span>
<span id="文档本身的缺口"></span>
<span id="下一步"></span>

## Kernel启动位置

核函数启动语句直接写在`@host`函数体中。Python调用代码通过Host入口启动，核函数内部不再次启动另一个核函数。复用设备计算时使用`@jit`辅助函数。

遇到入口类型或启动上下文错误时，先检查调用链，再检查装饰器。`cbd.compile`接收Host入口，不能将普通Python函数或设备辅助函数作为同一种入口使用。

## 编译期配置依赖运行时数据

需要在编译时选择实现或展开循环时，条件与范围必须已经确定。Tensor元素、动态长度等运行时数据应使用相应的运行时控制流处理。

例如，按输入长度循环使用`cbd.range`，固定的小循环可使用`range_constexpr`。具体写法和作用域要求在[控制流](../programming/compilation/staging.md)中介绍。

<span id="双缓冲加法只在最后一块出错"></span>

## 动态输入与缓冲区容量

`Dim`声明输入规格，Buffer或RingBuffer的物理布局决定预留容量。允许输入变化不表示框架会在设备执行过程中扩大已分配的片上存储。

按块处理时，保存当前块的有效范围，并让搬入、计算及写回分别满足所用接口的要求。动态长度必须位于规格允许的范围内。

## 尾块与缓冲区轮转

例如，128个元素一块，最后一块只有104个有效元素。写端选择缓冲区后只搬入104个元素；读端取得的Tensor仍按声明的128个元素描述，后续操作需要使用相同有效范围。

::: warning 注意
计算掩码不缩短普通寄存器加载的物理读取范围，也不自动限制GM写回长度。先确认读取位于已分配存储内，再用掩码控制有效计算，并按实际范围写回。
:::

连续使用同一数据块时，保存已经取得的Tensor。再次调用`next_read()`或`next_write()`会推进相应读写位置，不能将其当作重复取得当前块的接口。

<span id="limitations-s0"></span>
<span id="limitations-s2"></span>
<span id="limitations-s3"></span>
<span id="limitations-s8"></span>
<span id="limitations-s4"></span>
<span id="视图与存储别名"></span>
<span id="limitations-s5"></span>
<span id="对齐与尾块"></span>
<span id="limitations-s7"></span>
<span id="limitations-s6"></span>
<span id="limitations-s9"></span>
<span id="limitations-s10"></span>
<span id="limitations-s1"></span>
<span id="limitations-s11"></span>
<span id="limitations-s12"></span>
<span id="limitations-s13"></span>

## 访问对齐与Tensor视图

Buffer负责按存储要求安排分配基址；切片起点、元素偏移和布局仍会影响实际访问地址。普通`vload`、`vstore`等接口的对齐要求应按最终地址检查。

视图与原Tensor共享数据。修改形状、轴序或元素解释不等于复制数据，也不自动创建额外容量；支持的变换和属性读取限制见相应Tensor接口。

<span id="多核结果只在部分输入上出错"></span>
<span id="mix-多核"></span>

## 多核结果偶发错误

先检查不同Block是否写入重叠区域。通过工作空间传递数据时，确认写入完成后才开始读取，读取完成后才复用存储。多个核通过标量指令访问共享 GM 时，还需检查缓存可见性。

核间同步模式、标记编号及参与核须匹配。不能用Host设备级同步替代同一个Kernel内部缺失的核间依赖，具体方法见[核间同步与数据共享](../programming/advanced/synchronization.md)。

## 输出或计时不符合预期

异步调用返回不表示设备已经执行完成。Host读取结果或测量完整调用时间时，按相应接口等待完成；同流后续设备计算可以利用流内顺序。

测量前排除首次编译和初始化，并关闭调试打印、转储。设备Kernel时间与包含Python封装、工作空间分配的端到端时间分别统计。

<span id="superkernel未生效或早启回退"></span>

## SuperKernel未生效或EarlyStart回退

算子请求SuperKernel只声明相应产物能力，还需要配套图后端实际完成融合。先确认图配置与实际任务，再检查生成产物。

EarlyStart无法通过框架安全检查时，会保留SuperKernel入口并回退EarlyStart能力。不要仅凭精度通过或配置值为True判断已经生效，验证方法见[SuperKernel与EarlyStart](../programming/advanced/superkernel.md)。
