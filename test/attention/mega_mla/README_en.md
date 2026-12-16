# mega_mla Testing

The native cache cases reuse the CPU/NPU reference and `_exercise_attention` of this file, covering independent page strides,
64/128 rows per page on the compressed side, non-zero storage offsets, padding sentinels, full/indexed decoding,
multi-request page tables, packed/empty requests, in-place sequence length updates, register/UB/segmented page table routing,
and reusing old compilation artifacts after the same launcher switches strides.

```bash
python3 -m pytest -q test/attention/mega_mla/test_mega_mla.py -k native_cache -m 'not npu and not ascendc_toolchain'
ASCEND_RT_VISIBLE_DEVICES=0 python3 -m pytest -q test/attention/mega_mla/test_mega_mla.py -k native_cache_device -m npu
```

For the operator API and input constraints, see the [sample description](../../../samples/attention/mega_mla/README_en.md).
Tests, the independent PyTorch reference, and performance collection are unified in
[`test_mega_mla.py`](test_mega_mla.py). The following commands are all run from the repository root directory.

## Environment Requirements

Host-side tests require CANNBotDSL, pytest, and PyTorch 2.7 or later (with both `float8_e4m3fn` and `float8_e8m0fnu`). AOT compilation requires the Layout resource APIs of CANN and
CANNBotDSL (`Buffer/RingBuffer(mem_loc, dtype, layout, ...)`).
Device tests also require the matching torch_npu and an Ascend 950 NPU. Distribution packages are obtained from the
[PyPI release page](https://pypi.org/project/cannbot-dsl/), and installation steps are in
[environment preparation](../../../docs/zh/guide/getting-started/environment.md).
Device tests use the available paired Cube/Vector core count of the current stream by default. The `selected_grid` cases explicitly cover few cores, odd core counts, and non-divisible core counts,
and device cases exceeding the physical core count of the device are skipped. AOT and NPU groups are recommended to run in independent processes.

## Accuracy Testing

```bash
# View all cases.
python3 -m pytest --collect-only -q test/attention/mega_mla

# Host-side inputs, lengths, scheduling, and workspace contracts.
python3 -m pytest -q test/attention/mega_mla -m 'not npu and not ascendc_toolchain'

# CANN AOT compilation.
python3 -m pytest -q test/attention/mega_mla -m ascendc_toolchain

# Device accuracy and repeated calls.
ASCEND_RT_VISIBLE_DEVICES=0 python3 -m pytest -q test/attention/mega_mla -m npu
```

| Group | Main Coverage |
| :--- | :--- |
| Input and resource contracts | shape/dtype, weight layouts, index and length metadata, workspace ownership, core partitioning, and buffer capacity |
| Projection and cache | MX scales, E4M3 NZ weights and bit pattern preparation, INT8/UINT8 carrier migration, projection tail blocks, FP8/FP4 records, and RoPE and cache write boundaries |
| Attention | H8/H16/H64, small tokens and non-divisible core partitioning, predecode/indexed paths, and repeated calls |
| Paging and variable-length requests | Multi-request page tables, packed Queries, empty requests, invalid indexes, valid lengths, and wide page tables |
| Query metadata | Export/cross-layer reuse, in-place input updates, snapshot validity, and bit-wise consistency |
| Function entries | Automatic shape inference, independent outputs, thread/device/stream cache isolation, and graph capture and repeated calls |

Device tests check output accuracy, cache/gather bytes, and input read-only properties against an independent CPU mathematical reference.
The specific numeric tolerances and parameter combinations follow the test code. Skipping due to missing dependencies or devices does not mean that device accuracy passes.

Select existing cases by scenario:

```bash
python3 -m pytest -q test/attention/mega_mla -k cache_record_layout -m npu
python3 -m pytest -q test/attention/mega_mla -k 'packed_query or general_page_table' -m npu
python3 -m pytest -q test/attention/mega_mla -k cross_layer_query_metadata -m npu
python3 -m pytest -q test/attention/mega_mla -k function_entry_device -m npu
python3 -m pytest -q test/attention/mega_mla -k selected_grid -m npu
```

## Performance Testing

`benchmark` supports normal execution and graph replay. Before each target call (including warmups), an independent FP32 buffer is
read/written and synchronized, with the default cache pressure of 256 MiB. Pressure operations and host synchronization are not counted in the target kernel device time.
First compilation and weight preparation are outside the measurement loop, and performance results should record both the input specifications and the software environment.

```bash
msprof --output=log/mega_mla --aic-metrics=PipeUtilization \
  --task-time=on --ai-core=on \
  --application="python3 test/attention/mega_mla/test_mega_mla.py benchmark --tokens 8 --heads 16 --k 640 --warmup 10 --repeat 50 --pressure-mib 256 --graph"
python3 test/attention/mega_mla/test_mega_mla.py analyze-profile \
  log/mega_mla --last 50
```

The summary script selects the `MIX_AIC` tasks of the mega kernel and outputs device times and pipeline metrics. When comparing different implementations,
use the same inputs, warmups, and cache pressure, and exclude warmup tasks from the statistics.
`benchmark` measures the basic Attention entry. When the APIs with length or metadata reuse need to be measured, collect them separately,
and do not use the basic entry time as a substitute.

The `--source` of `benchmark` and `benchmark-paged` points to the operator package directory to measure, which contains `__init__.py` and `impl/`.
When comparing historical flat directories, use the benchmark script shipped with that historical commit and keep the measurement parameters consistent.

Paged scenarios can use `benchmark-paged`. `--logical` selects in-kernel page table lookup, and when omitted, pre-computed physical indexes are used.
All parameters can be viewed through the `--help` of the same entry:

```bash
python3 test/attention/mega_mla/test_mega_mla.py benchmark-paged \
  --source samples/attention/mega_mla --output log/mega-paged --logical
```

Review regression reuses the same test file, covering the AIC/AIV upper limit and query failure of the current stream, public NZ storage validation,
invalid L2 threshold fallback, T100 tail block AOT/NPU, in-kernel zero row initialization, and test thread count restoration.
Cases requiring devices or toolchains follow the corresponding test groups, and skips are not counted as passes.
