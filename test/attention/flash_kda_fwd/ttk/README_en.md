# flash_kda_fwd TTK Tests

This uses the native E2E CSV and TestSpec of [ops-test-kit](https://gitcode.com/cann/ops-test-kit) to verify the real `flash_kda_fwd`. The software organization references the [QuantBlockSparseAttn tests](https://gitcode.com/cann/ops-transformer/tree/master/experimental/attention/quant_block_sparse_attn/tests) of ops-transformer, with CSVs organized by test design sections.

CPU reference computation reuses the chunking, low-precision rounding, and three-stage recurrence functions from the [native forward tests](../test_flash_kda_fwd.py) in this repository. `golden.py` adapts these computations to the public API and provides expected outputs to TTK through `FlashKdaFwdTestSpec`. Copyright notices are kept in the source code, and the license is at [the repository root](../../../../LICENSE).

The benchmark definition follows `_stage1_npu()` and `_saved_golden()` of the native forward tests in `1fb3670`: the qg of `cpu_chunk` uses FP32-normalized Q and FP32 multiplication; the qg of `npu_chunk` uses normalized Q offloaded to BF16, multiplies the FP32 decay factor, and then offloads to BF16. This is the definition of the existing CPU low-precision simulation, not a TTK requirement to replicate the internal casts of the implementation under test; rounding cannot be added arbitrarily based on failure results. The API requires qg to output BF16, and the FP32 mathematical reference is not modified with the simulation reference. The current L2 conclusion only indicates error checks relative to this CPU simulation benchmark and cannot be called independent GPU benchmark acceptance.

The low-precision reference of the bounded gate (`use_gate_in_kernel=True` with `lower_bound` not None) follows the per-16-row common reference points of the native `_reference_lower_matmul()`, including diagonal blocks; the valid lower bound `[-5, 0)` limits positive exponents within a block to 75. The unbounded gate and preprocessed g keep per-row causal differences, avoiding NaNs caused by multiplying zero after unused upper-triangular exponent overflow. The two paths are equivalent under real-number arithmetic, but the rounding of BF16 multiplication operands differs, so the safe per-row path cannot unconditionally replace the original bounded gate benchmark. The FP32 mathematical reference continues to use the original safe computation.

## File Organization

| File | Responsibility |
|---|---|
| `../assets/golden.py` | Two sets of CPU mathematical references and `FlashKdaFwdTestSpec` registration |
| `../assets/inputs.py` | Input generation, explicit parameter changes, and independent ABI 4 test data |
| `../assets/compare.py` | Numerical comparison, the fixed 16-item return protocol, and valid region extraction |
| `../kda_ttk_ops.py` | Real operator calls, metadata preparation, training and inference contexts, and exception boundary checks |

| CSV | Design Section | Entry Count |
|---|---|---:|
| `ttk_cases_stc.csv` | Functional, including the Meta output protocol and the NPU/Meta stride comparison of F31 | 154 |
| `ttk_cases_invalid.csv` | Exception interception, valid counterexamples, and recovery | 267 |
| `ttk_cases_generalized.csv` | Generalization | 70 |
| `ttk_cases_profiling.csv` | Performance | 25 |

There are 516 entries in total. The 10 length-content cases check both metadata production and forward consumption; regular regression is 491 entries, and performance runs separately. When the valid core count equals all 32 core slots of the ABI, the two "tasks exist beyond the valid core count" scenarios do not apply, and core counts cannot be faked for execution. The 24 error cases confirmed as deleted previously are not in this list. The metadata call of this round uses the scalar API according to the detailed design: `cu_seqlens, seqused, *, batch_size, nheads_qk, nheads_v, seqlens, headdim_qk, headdim_v, enable_grad, layout`. TND must provide cu_seqlens, and seqlens must be provided explicitly under all three layouts.

## Parameters and Checks

The tensor order stays consistent with the function under test: `q, k, v, g, beta, metadata, initial_state, A_log, dt_bias, cu_seqlens, seqused`. The public attributes keep `layout`, `lower_bound`, and `return_intermediate_states`. The three fusion switches default to True, inputs are raw q/k, g, and beta logits, and A_log is required. lower_bound defaults to None, using softplus, and the valid numerical lower bound uses the bounded sigmoid. The input plugin generates INT32 metadata in the training or inference context specified by the case and fills the sixth item of the CSV; the real forward consumes this item directly, with the mode determined by `torch.is_inference_mode_enabled()`, and `no_grad()` is verified separately.

The shapes, dtypes, and operator attributes of the CSV go directly into TTK. Attributes such as `valid_lengths`, `initial_state_mode`, `dt_bias_mode`, and `seed` control inputs; `omitted_attributes` specifies optional parameters to omit from the real call. `test_config` only describes additional checks and is a JSON string attribute, containing the change object, method, value, error information, or comparison operation. Regular precision cases do not need this attribute. Case names are used only for results and logs, not for selecting test behaviors; the runtime does not read back the CSV or look up tables by number.

For example, an illegal q type is described through `{"kind":"negative","mutation":["dtype","q","float32"]}`, and a corrupted metadata header is described through `{"kind":"metadata","schedule":"single_round","change":"header","field":"magic","value":0,"error_patterns":["magic"]}`. Internal buffer checks intercept real `validate_buffer` calls by name, and illegal buffers must be rejected before obtaining the compiled function. Strides and valid views directly modify the actual tensors; valid views additionally verify the named parameters and storage_offset passed to the kernel through the `FlashKDAFwd.run` signature, without fixing positional parameter indexes. Fault injection is used only for white-box scenarios in the design, and you must verify that the injection point is actually executed, the exception reason matches, and the state is restored after the injection is undone.

- GQA: `1 <= Nqk <= Nv <= 96` and `Nv % Nqk == 0`. 96/97 is the implementation upper-limit check; the `workspace_slots=861` of the ABI is not a valid head upper limit.
- `TestSpec.tolerance` declares the official `cross_check` and `level="L2"`; `golden` returns `cpu_chunk`, and `third_party["torch"]` returns the `npu_chunk` CPU simulation benchmark. The main output keeps the actual BF16/FP32 dtypes, with TTK selecting the corresponding thresholds and recording `precision_metrics`, without using a custom `compare` hook to override framework results. The MARE/MERE/RMSE ratio upper limits are 2.0/1.2/1.2, and the small value range rules are also parsed by the framework. Both references execute on the CPU, and no independent GPU benchmark is connected.
- The main call enters the TTK native L2 comparison directly; additional calls in functional comparison, segmented state transition, and exception recovery use the same official comparator, with per-slot metrics, dtypes, benchmarks, and failure reasons recorded as `l2_reference_check`. The main output, final state, and chunk states no longer use `5e-3 allclose` acceptance. Finite values and detailed-design specific tolerances are recorded independently as `numerical_contract_check`: q/k norm uses `atol=rtol=1e-3`, and rstd/Beta activation uses `1e-6`. Empty return slots are marked `NOT_APPLICABLE` and are not counted as numerical acceptance.
- Positive cases pass the six required tensors by position, with the sixth item as `metadata`. The original fixed 16-item return checks Tensor/None, shapes, and dtypes; the five training token caches follow the input layouts, validated as `[B,Nv,S,D]` for BNSD, `[B,S,Nv,D]` for BSND, and `[T,Nv,D]` for TND; only valid tokens, chunks, and defined caches are compared. The training and inference main results and input immutability use exact comparison.
- Exception cases check the exception type, error object, reason, and interception boundary one by one, and then verify recovery with valid inputs. Missing required parameters of the Python signature (such as `q`, `metadata`, or the `seqlens` of the metadata entry) should raise `TypeError`; required tensors explicitly passed as `None`, illegal shapes, or values raise `ValueError` according to the API conventions.
- The real device path blocks reading metadata and the given cu_seqlens/seqused. Illegal lengths must raise ValueError before the main computation buffers are allocated, and numerical values are checked again after valid lengths are restored. Mixed devices are not validated, and cases of CPU/NPU mixing, cross-NPU, or inconsistent buffer devices are not included; the full-CPU execution restriction check is retained.

Precision cases return the valid regions of all 16 slots to TTK in the public API order, plus a bool functional contract result. Enabled float slots perform L2 by actual dtype; Aqk/Akk compare only valid rows and valid columns, and the five token caches compare only valid tokens. The seventeenth item is validated by `binary_equal`; numerical and contract metrics are kept separately, and contract failures do not mask the main result L2. The public dtype of slot 10 g_cumsum is FP32, checking the prefix sums of valid tokens sequence by sequence and chunk by chunk. Contract cases such as exceptions/Meta return the bool success flag only after all checks complete; the L2 metrics of recovery calls are viewed in the corresponding event records. A bool pass is not counted as a numerical L2 pass. Operator acceptance after L2 integration needs re-execution, and historical regressions do not serve as L2 conclusions for new versions.

F06-005 explicitly passes `scale=0.0`, and the default scaling takes effect only when scale is None. F01-007 uses two compact sequences of different lengths, omits the layout of the forward entry, and compares with explicit TND.

## Environment and Execution

Linux, matching PyTorch/torch_npu/CANN/cannbotdsl, and an NPU are required. The verified TTK commit is `be8a90e372738a9c785fdcb9d4bfc2c89e6f23a1`. The operator source code should provide the preceding fixed 16-item return, switches, ABI 4, and the scalar metadata API defined by the detailed design.

CPU comparison executes through the TTK native `xpu-server`. The server uses the test directory of the same version and adds `test/attention/flash_kda_fwd` to its `PYTHONPATH`, so that `kda_ttk_ops` and the three asset files can be loaded; `CpuSimulation` explicitly computes on the CPU internally. Put the worker configuration in the feature development directory, for example:

```yaml
remote:
  endpoints:
    - host: 127.0.0.1
      port: 9090
```

Deploy the service package according to the official guide first, start the CPU service with `python -m xpu_server.xpu_server --devices cpu --bind 127.0.0.1 --port 9090`, and then pass this file to TTK through `--config`. An unavailable service or benchmark should be judged as failure, without falling back to `allclose`. The precision standard is declared by TestSpec by dtype, and do not switch to other standards through the CLI at runtime.

```bash
python -m pip install -e /path/to/ops-test-kit
export KDA_SOURCE_ROOT=/path/to/cannbot-dsl
export PYTHONPATH="$KDA_SOURCE_ROOT/test/attention/flash_kda_fwd:${PYTHONPATH:-}"
export KDA_EVIDENCE_DIR=/path/to/feature-work/ttk/evidence
cd "$KDA_SOURCE_ROOT/test/attention/flash_kda_fwd/ttk"

# Official CSV and signature validation; check the status of each case in the results.
python -m ttk e2e -i ttk_cases_stc.csv --plugin ../assets/golden.py --validate

# Single default call.
python -m ttk e2e -i ttk_cases_stc.csv --plugin ../assets/golden.py \
  --config /path/to/feature-work/ttk/cpu_reference.yaml \
  -t F01-001 --pc 1 --device-whitelist 0 --run 1 --warmup false \
  -o /path/to/feature-work/ttk/smoke.csv

# Functional, exception, and generalization run sequentially by section, with no concurrent execution within a single directory.
for cases in ttk_cases_stc.csv ttk_cases_invalid.csv ttk_cases_generalized.csv; do
  python -m ttk e2e -i "$cases" --plugin ../assets/golden.py \
    --config /path/to/feature-work/ttk/cpu_reference.yaml \
    --pc 1 --device-whitelist 0 --run 1 --warmup false \
    --proc-timeout 360 --single-log --task-prof=false \
    -o "/path/to/feature-work/ttk/${cases%.csv}_results.csv"
done

# Performance runs independently, without generating CPU goldens for extra-long sequences.
python -m ttk e2e -i ttk_cases_profiling.csv --plugin ../assets/golden.py \
  --pc 1 --device-whitelist 0 --run 50 --warmup true \
  -o /path/to/feature-work/ttk/performance.csv
```

Performance cases explicitly configure 10 warmups and 50 samples in the CSV. Performance cases fill metadata in the input preparation stage and time one metadata production call separately in the warmup stage excluded by TTK; AICore medians and minimums are summarized from TTK profiler records, and metadata, Host validation, call, and synchronization durations are recorded separately. When `KDA_EVIDENCE_DIR` is not set, check information is written to logs. Results, dumps, verification reports, and development scripts are all saved in the feature development directory and are not committed to the repository.
