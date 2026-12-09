# AIC/AIV异常诊断与Python源码定位

DSL在NPU执行时默认启用AIC/AIV异常监测。发生异常后保存Kernel、Host参数、PC和寄存器，并生成JSON/LOG文件报告。异常回调还会尝试保存当次输入Tensor，供排查和准备单算子复现数据。当前不采集运行时Python调用栈。

DSL诊断不向标准输出或标准错误（stdout/stderr）打印报告、回调维测或应急现场；CANN、驱动及上层框架自身的日志和异常输出不受影响。

## 使用前准备

安装包需包含AIC/AIV诊断、异常输入保存及Python来源映射能力。Python定位需要带行号和来源映射的编译产物；旧产物需重新编译。异常输入保存还要求产物包含Tensor参数布局。

本文的目录和输出说明适用于包含“诊断仅异常时落盘、报告仅写文件”更新的框架包。旧包可能在正常路径归档材料或打印诊断日志；仅设置环境变量不能补充这些更新，使用前需确认安装包包含对应实现。

## 配置方法

监测无需额外开关。若需要在报告中查看生成的Ascend C代码行及对应的Python DSL语句，应在编译算子包或JIT在线编译前设置：

```bash
export CANNBOTDSL_AIC_ERROR_DEBUG=1
export CANNBOTDSL_AIC_ERROR_DEBUG_DIR="$PWD/aic-reports"
python your_compile_or_jit_script.py
```

`CANNBOTDSL_AIC_ERROR_DEBUG`统一控制设备行号、Ascend C源码快照，以及可用的Python DSL来源映射和源码快照。默认关闭，配置值使用`0`或`1`：

| 编译产物中的信息 | 未设置或设为`0` | 设为`1` |
| --- | --- | --- |
| kernel标识和参数布局 | 保留 | 保留 |
| 设备行号信息 | 不添加`-lineinfo` | 添加`-lineinfo` |
| Ascend C全文 | 不嵌入诊断源码快照 | 嵌入诊断源码快照 |
| Python DSL映射及源码快照 | 不嵌入 | 来源可用时嵌入 |

该配置在生成算子`.o`、`.so`时生效。默认模式保留异常关联所需的描述，发生异常后仍可保存匹配的二进制、host参数和寄存器，并尝试读取输入Tensor；不会因省略源码快照而关闭异常监测。默认产物不提供被省略的源码上下文或Python来源映射，离线恢复也无法补回这些信息。

旧的`CANNBOTDSL_AIC_ERROR_SOURCE`已不再参与配置。仅设置它不会保留源码；需要源码定位时，改为在编译前设置`CANNBOTDSL_AIC_ERROR_DEBUG=1`。已有算子包缺少行号或源码快照时，需要开启该选项后重新编译；只在运行时设置不能补充已有产物。

此开关不控制手动ASC归档、输入Tensor导出或tiling导出，这些功能仍由`CANNBOTDSL_DUMP_ASCENDC`控制。诊断描述中的`kernel_tiling`也仅在编译时开启该dump开关后保留。省略诊断源码快照不删除kernel机器码、参数布局或用户代码中的日志字符串。

`CANNBOTDSL_AIC_ERROR_DEBUG_DIR`控制诊断产物和异常报告目录，默认是当前目录下的`.dump/aic_error`，不随`CANNBOTDSL_DUMP_DIR`改变。建议使用可写、运行期间不会被清理的绝对路径；配置后再启动进程。该目录只在收到异常后创建。正常编译、加载、调用和退出不创建AIC诊断目录，也不预先写出诊断源码或二进制。若其他dump开关也未开启，正常运行不会因为这些诊断功能创建`.dump`。

在异常回调时自动尝试读取输入Tensor，见[异常输入Tensor保存](#异常输入tensor保存)；若需要执行前的原始输入，见[输入Tensor导出](input-tensor-dump.md)。

## 输出文件

```text
aic-reports/
  process-<PID>-<唯一后缀>/
    artifact-<编译产物ID>/     # 异常涉及的编译产物
      kernel.asc              # DEBUG=1编译且源码恢复成功时生成
      artifact.so             # 与本次kernel匹配的二进制
      manifest.json           # 源码、参数布局、校验值等描述
    events.jsonl               # 原始异常事件
    events.jsonl.registers.jsonl
    snapshot-<sequence>.json    # 回调现场及恢复报告所需信息
    error-*.native.log         # 基础现场、回调维测及同一事件的后续更新
    error-*.json               # 结构化诊断报告
    error-*.log                # 可读诊断报告
    diagnostic.log            # Python诊断状态信息，有记录时生成
    inputs-<sequence>.json     # 异常时的逐参数复制结果
    inputs-<sequence>-arg-<index>.bin
    inputs-<sequence>-arg-<index>.pt
    inputs-<sequence>.metadata.json
```

上图列出异常后可能生成的材料；关联或保存失败时，部分文件可能缺失，应结合报告中的状态判断。`process-<PID>-<唯一后缀>`区分异常进程及进程实例；`artifact-<编译产物ID>`区分该进程涉及的编译产物，不是算子名称。同一事件通过`sequence`对应。不再创建正常路径的`build-*`、`loaded-*`或`artifact-index`诊断归档；旧目录不会自动删除。

编译或首次加载时，匹配二进制先保留在内存中；以`CANNBOTDSL_AIC_ERROR_DEBUG=1`编译的产物还保留源码快照。异常快照包含恢复所需的二进制副本，报告进程校验SHA256摘要后才写出`artifact-*`内容。因此，原算子文件被删除、移动，或者提交进程已退出，仍可从完整快照恢复其中已保存的信息。为此会增加与已登记编译产物大小有关的进程内存占用，重复调用不会重复读取或编码二进制。搬迁时保留整个`process-*`目录；旧版快照仍需保留它引用的二进制。默认轻量产物未嵌入源码，异常后不生成对应的`kernel.asc`，报告会说明源码快照在编译时被省略。

手动归档的源码和执行前导出的输入Tensor分别保存到`CANNBOTDSL_DUMP_DIR`下的`asc/`和`inputs/`，默认不写到`aic_error/`。两类目录及名称含义见[源码归档的目录说明](ascendc-dump.md#查看本次输入与分块)。

## 阅读报告

先看标准`error-*.log`，再按需要查看JSON：

| 字段 | 阅读方法 |
| --- | --- |
| PID、进程信息、Callback time | 确认哪个进程、何时收到异常；多进程任务结合rank判断先后 |
| Task binding | `matched`表示关联到精确提交记录；`pending`表示尚未匹配；`ambiguous`表示存在歧义 |
| Kernel / Runtime kernel | 前者来自关联的DSL提交，后者来自CANN异常接口；只有函数名不能证明已关联到当次参数 |
| Arguments | 查看当次Host参数及可解析的Tensor地址、shape、dtype等描述 |
| Cores / Core | 查看异常核、原始寄存器、startPC/currentPC及换算后的ELF地址 |
| Source | 查看PC对应的生成Ascend C文件、行号和上下文；内联调用位置见Source inline chain |
| Python DSL source | 查看对应的Python DSL位置和编译时源码快照；内联调用位置见DSL inlined from |
| Unavailable | 说明该项信息缺失的具体原因，例如缺少lineinfo、无法唯一选择入口或符号化工具不可用 |

`Source`展示生成的Ascend C代码，不是原始Python DSL行号，也不直接判定算法错误根因。只有产物在编译时保留了源码快照，报告才能展示其上下文。源码来自二进制中嵌入的manifest，因此构建机上的`source_path`在运行机上不存在，不妨碍读取已保存的源码。行号解析还需要匹配的设备二进制和CANN符号化工具；开启编译开关不替代这些条件。

`Python DSL source`在有效映射存在时补充原始Python位置；字段含义、缓存与AOT用法见下文的[Python源码定位](#python源码定位)。

混合AIC / AIV Kernel按异常核类型选择对应入口。入口或PC归属不能唯一确定时，报告说明原因，不把候选代码当作确定的报错行。

## 只有基础日志或报告缺失时

在对应事件的`error-*.native.log`中查看`[CANNBotDSL][exceptionCallback]`维测记录，无需打开lineinfo开关。提交映射先保留在有界内存中，异常后随回调记录写出；超过容量时记录丢弃计数。按同一PID和`sequence`检查：

1. `stage=captured`：确认回调已收到异常，并查看`binding`、参数数量和寄存器数量。
2. `stage=checkpoint`：检查`snapshot`、`native_log`和`notify`。`notify=no_snapshot`表示快照保存失败，不是没有捕获异常。
3. `checkpoint_write` / `checkpoint_directory`：检查失败操作、路径和errno。目录首次使用或被删除时会创建或重建；指定目录不可用时尝试进程专属的系统临时目录。实际路径记录在落盘日志中，两处均失败时无法保证报告完整，不回退终端输出。
4. `binding_lookup` / `binding_registration`：关联失败时检查接口状态及提交身份。`binding_candidate`只供排查，不能作为已匹配的Kernel或参数。

回调维测位于`Exception callback diagnostics`段。正常提交阶段保留的映射信息位于`Recent submission diagnostics`段，仅作为上下文。同一事件由`pending`更新为`matched`时追加`Updated native checkpoint for the same event`段，保留前面的现场与维测；标准`error-*.json/log`仍表示最新解码结果。不再生成独立`callback.log`。

输入流与实际任务流不同时，`launch_identity` / `binding_identity`会记录两者及查询状态。匹配仍要求Device、实际stream、task和提交线程一致，不通过忽略stream来猜测。

回调先保存快照，独立CPU报告进程再解码；提交进程退出后仍可生成标准报告。若报告进程也被结束，可用现有快照恢复，无需重跑算子：

```bash
python -m cannbotdsl.core.diag.aic_error_recovery /path/to/process-PID-directory
```

离线恢复同样只写文件，不打印报告正文。恢复失败时查看`snapshot-*.recovery-error`。只有`events.jsonl`不能说明标准报告已经生成；只有`.native.log`时应检查快照和恢复状态。

## 诊断范围与限制

- 诊断不会为正常调用额外同步stream或Device，也不读取plog；报告解码在异常路径执行。
- task记录、参数和事件队列有容量上限，截断或缺失会显式标记。不要用其他提交的参数补齐未匹配事件。
- Graph中保留的是捕获提交时的参数；外部更新节点或replay不会重新执行Python侧记录。关联依赖运行时提供的任务身份接口。
- 进程内Device是逻辑编号；多进程分析应结合PID/rank和时间，不把后续通信超时自动判为首发故障。
- 快照完成前进程被强制终止、目录不可写或存储故障时，无法保证报告完整。分析前保留日志、快照和对应二进制。

## 异常输入Tensor保存

该功能在收到AIC / AIV异常回调后，读取精确关联Kernel的输入Tensor，保存原始字节，再由独立CPU报告进程生成`.pt`和参数说明。正常执行不复制Tensor、不写输入文件；不采集Python调用栈。

### 保存配置

异常输入保存始终启用，无需配置开关。启动运行进程前可配置日志目录：

```bash
export CANNBOTDSL_AIC_ERROR_DEBUG_DIR=/absolute/path/aic-reports
python run_operator.py
```

异常输入保存不要求打开`CANNBOTDSL_DUMP_ASCENDC`，也不改变后者的行为。若需要Ascend C行号和源码上下文，在编译算子包或在线编译前另设`CANNBOTDSL_AIC_ERROR_DEBUG=1`；Tensor读取本身不依赖行号或源码快照。

算子二进制必须带有Tensor参数布局manifest；已有此布局的包无需为异常输入保存重新编译。旧产物缺少布局时会记录`tensor_schema_unavailable`，不会猜测设备地址和长度。

### 输出与读取

文件放在同一异常的`process-<PID>-*`目录中，用`sequence`对应`snapshot-<sequence>.json`和`error-*.json/log`：

| 文件 | 内容 |
| --- | --- |
| `inputs-<sequence>.json` | 原生回调的逐参数复制结果、地址、字节数和错误码 |
| `inputs-<sequence>-arg-<index>.bin` | 回调中已读出的设备存储字节；即使原进程立即退出仍可保留 |
| `inputs-<sequence>-arg-<index>.pt` | 报告进程生成的CPU Tensor |
| `inputs-<sequence>.metadata.json` | 参数顺序、标量原始字节/可解码值、shape、strides、dtype、format、保存状态和文件名 |

复制和转换状态保存在报告及上述元数据中，回调阶段的诊断写入同一事件的`error-*.native.log`，不向终端打印。

例如读取第一个输入：

```python
import json
from pathlib import Path
import torch

process = Path("/absolute/path/aic-reports/process-12345-example")
metadata = json.loads((process / "inputs-1.metadata.json").read_text())
for arg in metadata["arguments"]:
    if arg.get("status") == "saved_pt":
        tensor = torch.load(
            process / arg["pt_file"], map_location="cpu", weights_only=True
        )
        print(
            arg["index"],
            arg["shape"],
            arg["dtype"],
            arg["format"],
            arg["pt_representation"],
        )
        print(tensor)
    elif arg.get("kind") != "tensor":
        print(
            "scalar or pointer:",
            arg["index"],
            arg.get("value"),
            arg.get("host_bytes_hex"),
        )
```

`pt_representation=logical_tensor`表示ND逻辑Tensor，保存shape和非负strides，可用于准备单算子输入。`physical_tensor`表示私有格式的物理布局，不能直接当成逻辑ND输入；需结合原算子的格式要求重建。低位宽或未映射到PyTorch dtype的数据保存为`raw_storage_bytes`（uint8），原始dtype/format仍在metadata中，不伪装成已还原的逻辑Tensor。

读取后仍需使用原算子的代码、编译配置及调用约定。动态标量按原参数顺序传入；别名关系可依据原地址判断，但不会自动将分别保存的`.pt`恢复为共享存储。

### 数据含义与限制

保存的是**异常回调时仍能读取的值**，不保证是执行前的原始输入。仅保存指针不会延长Tensor生命周期；原地修改、其他stream写入、释放或内存池复用，都可能使数值不同于原始输入。metadata固定标记`original_inputs_guaranteed=false`，不能仅凭文件存在认定一定可复现。若必须保证原始输入，应使用调用前的[输入Tensor导出](input-tensor-dump.md)。

此实现读取编译器标记为`input`、`out`或`unknown`的Tensor参数；纯`output`/`unused`参数仅保留描述。标量保留Host ABI字节并尽可能解码。无类型指针、workspace以及kernel内部UB/L1数据不会当作Tensor猜测读取。

只有`Task binding=matched`才读取当次参数。`pending`、`ambiguous`、参数截断、布局缺失、负stride、跨度越界和设备复制失败都会保留具体状态。地址范围检查仅能确认仍处于某个可查询的设备分配范围，不能证明仍属于原Tensor。设备错误后的复制能力取决于运行时和设备状态。

回调先保存基础快照和原生日志，再进行D2H复制；复制失败不丢弃原诊断。原进程退出后，报告进程只能转换已保存的字节，不能重新读取原进程设备内存。若进程在复制结束前被强杀，或存储不可写，仍可能缺少数据。报告环境没有PyTorch或发生非存储类转换失败时，保留`.bin`与原因，可修复环境后离线恢复报告。

异常输入采集没有人为的总字节数或单Tensor大小限额。原生D2H使用1MiB分块缓冲，报告进程通过内存映射读取`.bin`，避免先把大文件整体复制到多份CPU缓冲。仍保留地址范围、shape/stride和整数溢出校验。此功能不额外执行stream/device synchronize，不重置设备；D2H本身是阻塞调用。

原始字节、`.pt`或metadata的写入、关闭、发布失败时（包括空间不足`ENOSPC`和配额用尽`EDQUOT`），清理**当次异常**已经保存的输入`.bin`、`.pt`、临时文件及过期metadata，并停止把该次输入标为可用。基础快照、诊断日志及其它异常的数据保留。释放空间后尽力写入`storage_failed`、错误码和`cleanup_complete`；无法删除的文件会记录清理失败原因。设备读取失败等非存储错误不会删除其它已成功读取的参数。

## Python源码定位

先查看异常报告中的`Source`，确认生成的Ascend C位置，再查看`Python DSL source`。例如：

```text
  Python DSL source (compile-time statement origin; mapped):
    kernel.py:12:12 in read_value
    >    12 |     return x[0]
    DSL inlined from kernel.py:20:45 in copy_kernel
```

示例中的Python位置指向`read_value`内的访问表达式，`DSL inlined from`表示编译时记录的内联调用位置。具体文件和行列随用户程序变化；来源位置用于追溯操作，不直接判定错误根因。

同一信息保存在`error-*.log`和`error-*.json`中。JSON的`kernels[].python_source`包含以下字段：

| 字段 | 含义 |
| --- | --- |
| `status` | 映射结果，见下表 |
| `reason` | 来源不可用或不完整时的原因 |
| `locations` | 已确认或候选的来源位置 |
| `filename`、`function`、`line`、`column` | 编译时的文件、函数和行列；行列从1开始 |
| `context` | 编译时保存的源码上下文 |
| `callers` | 已记录的内联调用位置，可包含嵌套调用 |
| `source_sha256` | 源码快照摘要，用于区分不同版本 |

除前三项外，其余字段位于`locations`的每个位置对象中。

| `status` | 阅读方法 |
| --- | --- |
| `mapped` | 存在一个完整且已确认的来源 |
| `partial` | 已保留有效来源，但部分来源或调用关系缺失 |
| `ambiguous` | 存在多个候选，不能确定唯一位置 |
| `unavailable` | 未取得有效映射，结合`reason`查看原因 |

报告目录由`CANNBOTDSL_AIC_ERROR_DEBUG_DIR`指定，默认`.dump/aic_error`，不随`CANNBOTDSL_DUMP_DIR`改变。Python定位信息随现有报告保存，不单独生成一套报告目录。

### 缓存与AOT

新的编译请求按`CANNBOTDSL_AIC_ERROR_DEBUG`区分JIT内存缓存、磁盘缓存及Native/AOT产物的匹配标识。先用默认模式编译，再设为`1`重新发起编译时，不会将缺少源码快照的缓存当作完整诊断产物；若已有匹配的调试缓存则可以复用。

修改环境变量不会改写已经创建的程序对象、已捕获的设备图或保存好的`.o`、`.so`。建议在启动编译进程前设置开关，再重新编译并创建或加载新产物。直接加载旧AOT产物时，报告仍使用该产物原有的信息。

带有来源映射的产物通过缓存或AOT保存加载后，仍保留对应的编译时快照。源码文件后续变化不会改写快照。旧产物缺少映射时，报告保留其已有的Ascend C信息并说明Python来源不可用；默认轻量产物连同Ascend C全文也未保存，需要重新编译才能补充。

- Python定位需要先取得可靠的PC → Ascend C位置；纯SIMT等场景也受这一条件约束。
- 来源丢失、快照损坏或候选不唯一时，报告保留可确认的信息，不根据相邻代码猜测位置。
- 内联调用关系来自编译过程，不是运行时Python提交栈；报告中的提交栈状态仍为`disabled by design`。

## 与其他dump功能的关系

| 功能 | 触发方式 | 产物与目录 |
| --- | --- | --- |
| 本文的DSL异常输入保存 | AIC / AIV异常回调，默认启用 | `.bin`、`.pt`和metadata，使用`CANNBOTDSL_AIC_ERROR_DEBUG_DIR`。 |
| [输入Tensor导出](input-tensor-dump.md) | `CANNBOTDSL_DUMP_ASCENDC=1`，Host调用前 | CPU `.pt`和metadata，使用`CANNBOTDSL_DUMP_DIR/inputs/`。 |
| [CANN异常Tensor导出](./exception-diagnostics/exception-dump.md) | 支持该能力的版本配置CANN异常dump场景 | `.custom.<timestamp>`，使用CANN返回目录，交给配套工具解析。 |

三者的保存时机、格式和目录各自独立。需要原始输入时提前开启输入Tensor导出；异常回调保存的数据不保证仍为执行前原值。编译配置见[编译配置参考](../compilation/compiler-options.md)。
