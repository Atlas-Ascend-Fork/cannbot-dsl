# QSA Indexer Metadata

The AICPU on the NPU performs whole-K core splitting and generates the INT32 metadata used by the QSA Indexer main operator.
Every 32 Queries form one task, a single task covers its complete K, and no cross-core splitting along the Key direction is performed.

## API

```python
from qsa_indexer_metadata import qsa_indexer_metadata

metadata = qsa_indexer_metadata(
    actual_seq,
    query_positions,
    block_table,
    compressed_page_count=compressed_k.shape[0],
)
```

- `actual_seq` is a contiguous 1D INT32 Tensor on the current NPU, with the shape `[B+1]`,
  storing the batch boundaries of the packed Query and including a leading 0.
- `query_positions` is a contiguous 1D INT32 Tensor on the current NPU, with the shape `[T]`,
  storing the zero-based position within the batch of each Query.
- `block_table` is a contiguous 2D INT32 Tensor on the current NPU, with the shape `[B,max_pages]`,
  storing the mapping from logical pages to physical pages; each page table entry covers 256 compressed Keys.
- `compressed_page_count` must be a non-negative Python `int`, usually `compressed_k.shape[0]`,
  used to check physical page numbers.
- `block_dim` is optional; by default, the number of effective Cube cores of the current device and stream is queried. The explicit value must be within
  `[1,number of effective Cube cores]` and must not exceed the 36 AIC slots supported by the Metadata physical layout.
- The batch range is 1~65536; the three Tensors must reside on the same current NPU, be contiguous, and have the correct dtype.
- The output capacity is `align_up((1+B*36)*16,4096)` INT32 values. Item 0 of the header stores the section count,
  and other header fields are zeroed; each section reserves 36 core slots, with 16 items per slot.
- The first 6 items of each valid core slot are
  `[start_request, start_m, 0, end_request, end_m, 0]`, with ranges using left-closed and right-open coordinates;
  `m` is the Q32 task number within the batch. An inactive core writes the exclusive end point of that section,
  and reserved fields and alignment padding are zeroed.
- The splitting cost includes M128/N256 scoring, the TopK4096 trunk, up to 512 history candidates,
  score read-back, and tail zero-padding. Each section allocates consecutive Q32 tasks to participating cores by total cost,
  without splitting the K of a single task.
- Sections are divided at batch boundaries under a fixed 96 MiB working set budget; based on the Metadata ranges and the device-side
  `actual_seq` and `query_positions`, the main operator restores Query start positions, actual row counts, and visible compressed block counts.
- The first call compiles the AICPU artifact, and subsequent calls reuse the in-process cache. The operator starts asynchronously on the current NPU stream,
  does not copy inputs back to the CPU, and does not compute the splitting on the Host or execute `torch.npu.synchronize()`.
- Call this operator first, and then execute the main operator through `qsa_indexer(..., metadata=metadata)`.
  The two calls should use the same `block_dim` and be submitted in sequence on the same NPU stream; the caller establishes dependencies for cross-stream calls.

## Testing

```bash
pytest test/attention/qsa_indexer/test_qsa_indexer_metadata.py -v
```

The test runs on the AICPU and covers single/multiple sections, zero-length batches, different `block_dim` values,
non-default streams, continuous coverage of Metadata ranges, and input validation; the QSA Indexer main operator is not executed.
