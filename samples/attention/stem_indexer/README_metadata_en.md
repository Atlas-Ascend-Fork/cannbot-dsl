# Stem Indexer Metadata

Executes SectionStreamK core partitioning through the AICPU of the NPU and generates the int32 metadata used by StemIndexer.
Tasks are allocated by M64/N256 blocks, and the computation along S2 is not split.

## API

```python
from stem_indexer_metadata import stem_indexer_metadata

metadata = stem_indexer_metadata(
    q_seq_lens, kv_seq_lens, 32, 8,
    causal=True, stem_block_size=128, window_size=4, dim_qkflat=2048,
)
```

- The two length inputs are contiguous one-dimensional int32 tensors on the current NPU, in tokens. The batch counts are the same, in the range 1 to 65536, and length values must be non-negative.
- `q_heads` is a positive integer multiple of `kv_heads`. The fixed tile is M64/N256, and the feature dimension and stem parameters are used for SI core partitioning cost computation.
- By default, the valid core count of the current device/stream is queried. You can pass `block_dim` to limit the number of AICs participating in core partitioning so that it matches the main Kernel, and it must not exceed the valid core count. The physical metadata capacity upper limit is 36 AIC slots and 72 AIV reserved slots.
- The output capacity is `align_up((1+B*Nkv*(36+72))*16,4096)` int32 values. Item 0 of the header is the section count. The other header fields are zero, and the first 6 items of each AIC slot are the start/end BN/M/S2 coordinates. S2 start/end are zero, and the reserved area and padding are cleared to zero.
- Each section is divided by a 96MiB L2 budget. The causal range deducts the fixed tail window, and only complete M tasks are allocated, with no split-KV.
- The first call compiles the AICPU artifacts, and subsequent calls reuse the in-process cache. It starts asynchronously on the current stream. The function does not copy lengths back to the CPU and does not compute core partitioning on the Host.
- Call this operator first, and then execute the main operator through `stem_indexer(..., metadata=metadata)` to obtain indexes and valid lengths. The main operator must receive metadata explicitly. The length, head, causal, window, and core count configurations of the two calls should be consistent.

## Testing

```bash
pytest test/attention/stem_indexer/test_stem_indexer_metadata.py -v
```

Runs on the AICPU and compares with the expected metadata element by element, covering causal/non-causal, empty lengths, decode, cross-head tail blocks, variable-length batches, multiple sections, and non-default streams. The SI main operator is not executed.
