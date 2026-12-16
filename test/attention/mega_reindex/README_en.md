# mega_reindex Test

Tests, invocation examples, migration verification, and performance analysis are unified in [`test_mega_reindex.py`](test_mega_reindex.py),
following the single-file organization of mega_mla. For API constraints, see [Operator Description](../../../samples/attention/mega_reindex/README_en.md).
All of the following commands run from the repository root.

## Testing

```bash
# View cases and the unified entry.
python3 test/attention/mega_reindex/test_mega_reindex.py --help
python3 -m pytest --collect-only -q test/attention/mega_reindex

# Host-side contracts, Native export, and query tiling.
python3 test/attention/mega_reindex/test_mega_reindex.py test -m 'not npu' -q

# Full device precision, PA, multi-batch, core quota, and Graph regression.
python3 test/attention/mega_reindex/test_mega_reindex.py test -m npu -q -s

# Run device scenarios separately.
python3 test/attention/mega_reindex/test_mega_reindex.py smoke
python3 test/attention/mega_reindex/test_mega_reindex.py verify-pa
python3 test/attention/mega_reindex/test_mega_reindex.py verify-pa-batch
```

| Test Group       | Coverage                                                                     |
| ------------ | ---------------------------------------------------------------------------- |
| Host contracts     | Public signatures, support layers, dependencies, device and stream resource checks, and re-checks after cache hits         |
| Native export  | Default configurations, JSON overrides, illegal inputs, TensorSpec signatures, source dependencies, and ds41 registration         |
| Query tiling | 2/8/16/28/32/64 core quotas and illegal quotas                                             |
| RMSNorm tail | 31/64/65/1279/1280 dimensions, padding sentinels, and the CPU reference                               |
| smoke        | Non-identity RoPE, E8M0/UINT8 scale, repeated calls, empty candidates, large batches, and Graph           |
| PA           | PA128/64/16/1024, independent page strides, out-of-order page tables, short KV, invalid queries, and exact TND comparison |
| PA workspace | Short capacities and million-level logical capacities, compact allocation, explicit or automatic workspace, and capacity and metadata validation     |
| Multi-batch PA  | B=2/S=6, independent batch page tables, 28/8/2/32 cores, and Graph                               |

Pure host contract and Native export checks require only pytest; query tiling additionally requires CANNBotDSL,
PyTorch, and torch_npu, and is skipped when dependencies are missing. Device tests require an Ascend 950 with the CANN environment loaded,
and are skipped when no NPU or stream quota API is available. The three device scenarios execute in independent subprocesses and report results separately,
with a 900-second timeout retained for each scenario, and the full subprocess log is output on failure or timeout.

`_make_case()` shares deterministic input and workspace preparation; PA and smoke call this function directly,
no longer extracting source code from other test scripts. `run_example(tensors, ...)` retains the input dictionary invocation example.

## Migration and Performance

```bash
# First generate the reference snapshot in the original implementation environment; setup only prepares inputs and program/args/workspace.
python3 test/attention/mega_reindex/test_mega_reindex.py capture /path/to/reference_setup.py /path/to/baseline.pt

# The environment under test uses the built-in deterministic input preparation function.
python3 test/attention/mega_reindex/test_mega_reindex.py capture test/attention/mega_reindex/test_mega_reindex.py /path/to/candidate.pt
python3 test/attention/mega_reindex/test_mega_reindex.py compare /path/to/baseline.pt /path/to/candidate.pt
python3 test/attention/mega_reindex/test_mega_reindex.py benchmark test/attention/mega_reindex/test_mega_reindex.py /path/to/profile_output --reference /path/to/baseline.pt --samples 30

# Analyze the profiler directories of the four independent processes a1/b1/b2/a2.
python3 test/attention/mega_reindex/test_mega_reindex.py analyze-profile /path/to/abba /path/to/summary.json
```

The source of `capture` and `benchmark` can be this test file or a standalone setup script.
This file prepares inputs through `_make_case()`; an external setup executes completely as an ordinary Python script and should define only
inputs and workspaces such as `program`, `args`, `candidate_block_length`, `num_blocks`, `front_workspace`, and
`tail_workspace`, without additional tests or performance collection.
Reference snapshots must be generated independently by the original implementation; results under test cannot replace the reference. Check that score and
indices are exactly identical before and after profiling, and execute the existing cold cache eviction workload before each measurement.
