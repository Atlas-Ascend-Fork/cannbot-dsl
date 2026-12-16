# flash_kda TTK Test

Uses the native E2E CSV and TestSpec of [ops-test-kit](https://gitcode.com/cann/ops-test-kit), and each precision case calls the real `flash_kda` and `flash_kda_fwd` in the same unified implementation respectively. The software organization references the [QuantBlockSparseAttn test](https://gitcode.com/cann/ops-transformer/tree/master/experimental/attention/quant_block_sparse_attn/tests) of ops-transformer, and the CSV files are organized according to the test design sections.

The CPU reference computation reuses the chunking, low-precision rounding, and three-stage recurrence functions in the [native forward test](../test_flash_kda.py) of this repository. `golden.py` adapts these computations to the public APIs and provides expected outputs to TTK through `FlashKdaTestSpec`. Copyright notices are retained in the source code, and the license is at the [repository root](../../../../LICENSE).

The two CPU references retain the original chunked computation, low-precision rounding, and state recurrence formulas, as well as the complete 16 reference results. `flash_kda` always uses the first three references; `flash_kda_fwd` uses the first three in inference mode and all 16 in training mode. The qg reference of training caches retains the original definition: `cpu_chunk` uses FP32 normalized Q and multiplication; `npu_chunk` uses normalized Q dumped to BF16, multiplies the FP32 decay, and then dumps to BF16 again. The current L2 check is an error check relative to the CPU simulation benchmark, not an independent GPU benchmark acceptance.

The low-precision reference for the bounded gate (`use_gate_in_kernel=True` and `lower_bound` is not None) continues to use the shared reference point every 16 rows of the native `_reference_lower_matmul()`, including diagonal blocks; the effective lower bound `[-5, 0)` limits positive exponents within a block to 75. The unbounded gate and preprocessed g retain row-wise causal differences, avoiding NaN generated when the overflowing exponents of the unused upper triangle are multiplied by zero. The two paths are equivalent under real-number operations, but the rounding of BF16 multiplication operands differs, so the safe row-wise path cannot unconditionally replace the original bounded gate benchmark. The FP32 mathematical reference continues to use the original safe computation.

## File Organization

| File | Responsibility |
|---|---|
| `../assets/golden.py` | The two CPU mathematical references and `FlashKdaTestSpec` registration |
| `../assets/inputs.py` | Input generation, explicit parameter changes, and standalone ABI 4 test data |
| `../assets/compare.py` | The 3/16-item return protocol of the two entries, numerical comparison, and valid region extraction |
| `../kda_ttk_ops.py` | Real operator calls, metadata preparation, training/inference contexts, and exception boundary checks |

| CSV | Design Section | Entry Count |
|---|---|---:|
| `ttk_cases_stc.csv` | Functions, including the Meta output protocol and the NPU/Meta stride comparison of F31 | 154 |
| `ttk_cases_invalid.csv` | Exception interception, valid counterexamples, and recovery | 267 |
| `ttk_cases_generalized.csv` | Generalization | 70 |
| `ttk_cases_profiling.csv` | Performance | 25 |

There are 516 entries in total, retaining the original case parameters and training/inference configurations; the `api_name` of each CSV is uniformly `kda_ttk_ops.flash_kda`. The 10 length-content cases check both metadata production and forward consumption; the regular regression is 491 cases, and performance runs separately. When the effective core count equals all 32 core slots of the ABI, the two 'tasks exist beyond the effective core count' scenarios do not apply, and the core count cannot be faked for execution. The 24 error cases confirmed as deleted previously are not in this list. The metadata call in this round uses the scalar API according to the detailed design: `cu_seqlens, seqused, *, batch_size, nheads_qk, nheads_v, seqlens, headdim_qk, headdim_v, enable_grad, layout`. TND must provide cu_seqlens, and seqlens must be explicitly provided under all three layouts.

## Parameters and Checks

The tensor order is consistent with the function under test: `q, k, v, g, beta, metadata, initial_state, A_log, dt_bias, cu_seqlens, seqused`. The public attributes reuse `layout`, `lower_bound`, and `return_intermediate_states`. The three fusion switches default to True, inputs are raw q/k, g, and beta logits, and A_log must be passed when gate fusion is enabled. lower_bound defaults to None and uses softplus, and the effective numerical lower bound uses a bounded sigmoid. The input plugin generates INT32 metadata in the training/inference context specified by the case and fills it into the sixth item of the CSV; the real forward consumes that item directly, the mode is determined by `torch.is_inference_mode_enabled()`, and `no_grad()` is verified separately.

The shape, dtype, and operator attributes of the CSV go directly into TTK. Attributes such as `valid_lengths`, `initial_state_mode`, `dt_bias_mode`, and `seed` control inputs; `omitted_attributes` specifies optional parameters that need to be omitted from real calls. `test_config` describes only additional checks, is a JSON string attribute, and contains the change object, method, value, error message, or comparison operation. Ordinary precision cases do not need this attribute. Case names are used only for results and logs, not for selecting test behaviors; at runtime, the CSV is not read back or looked up by number.

For example, an illegal q type is described by `{"kind":"negative","mutation":["dtype","q","float32"]}`, and a corrupted metadata header is described by `{"kind":"metadata","schedule":"single_round","change":"header","field":"magic","value":0,"error_patterns":["magic"]}`. Internal buffer checks intercept real `validate_buffer` calls by name, and illegal buffers must be rejected before the compiled function is obtained. Strides and valid views directly modify the actual Tensors; valid views additionally verify the named parameters and storage_offset passed to the kernel through the `FlashKDAFwd.run` signature, without fixing parameter position indexes. Fault injection is used only for white-box scenarios in the design, and you must verify that the injection point is actually executed, the exception cause matches, and the state recovers after withdrawal.

- GQA: `1 <= Nqk <= Nv <= 96` and `Nv % Nqk == 0`. 96/97 is the implementation upper limit check; the `workspace_slots=861` of the ABI is not a legal head upper limit.
- `TestSpec.tolerance` declares the official `cross_check` and `level="L2"`; `golden` returns `cpu_chunk`, and `third_party["torch"]` returns the `npu_chunk` CPU simulation benchmark. The main output retains the actual BF16/FP32 dtype, TTK selects the corresponding threshold and records `precision_metrics`, and no custom `compare` hook is used to override framework results. The MARE/MERE/RMSE ratio upper limits are 2.0/1.2/1.2, and the small value range rule is also parsed by the framework. Both references execute on the CPU, and no independent GPU benchmark is connected.
- The main call directly enters the native TTK L2 comparison; additional calls in function comparison, segmented state connection, and exception recovery use the same official comparator, and per-slot metrics, dtype, benchmark, and failure causes are recorded as `l2_reference_check`. The main output, final state, and chunk states no longer use `5e-3 allclose` acceptance. Shape, finite value, and training cache specific tolerances are recorded independently as `numerical_contract_check`: `atol=rtol=1e-3` for the q/k norm, and `1e-6` for the rstd/Beta activation. Empty return slots are marked `NOT_APPLICABLE` and are not counted as numerical acceptance.
- Positive cases pass the six required Tensors by position, and the sixth item is `metadata`. First strictly check that `flash_kda` returns three items and `flash_kda_fwd` returns sixteen items, and then extract valid regions; slicing first to mask wrong return counts is prohibited. The first three items are `out`, `final_state`, and `chunk_states` in order, checking Tensor/None, shape, and dtype; `out` follows the input layout, `final_state` is controlled by `output_final_state`, `chunk_states` is returned only in inference mode with `return_intermediate_states=True`, and is None during training. In inference, the last thirteen items of the complete forward must be None; during training, all caches are checked according to the switches, and disabled items must be None. Aqk/Akk compare only valid rows and columns, and token caches and the FP32 g_cumsum compare only valid tokens. The first three valid results and input immutability of the two entries use exact comparison.
- Exception cases verify the exception type, error object, cause, and interception boundary one by one, and then verify recovery with valid inputs. Missing required parameters of the Python signature (such as `q`, `metadata`, or the `seqlens` of the metadata entry) should raise `TypeError`; required tensors explicitly passed as `None`, illegal shapes, or values raise `ValueError` according to the API contract.
- The real device path blocks reading metadata and the given cu_seqlens/seqused. Illegal lengths must raise ValueError before the main computation buffers are allocated, and values are checked after valid lengths are restored. Mixed devices are not validated, and cases with CPU/NPU mixing, cross-NPU, or buffer device inconsistency are not included; the full-CPU execution restriction check is retained.

Each precision case calls the two entries with the same inputs, mode, and metadata respectively. When `inference=True`, both compare the first three valid results; when `inference=False`, `flash_kda` compares the first three and `flash_kda_fwd` compares the enabled outputs among all sixteen items. Each call checks that inputs are not modified, and the metadata uses `enable_grad=not inference`.

The two groups of actual results each use the official `cross_check/L2` to compare with the FP32 and low-precision CPU references, and per-entry metrics are recorded as `l2_reference_check`; the first three items must also be exactly identical, recorded as `entry_consistency_checked`. The adapter returns the valid results of `flash_kda_fwd` to TTK (three slots in inference and sixteen slots in training) plus one bool; that bool requires the precision, specific contracts, consistency, and additional relationship checks of both entries to pass. TTK compares both the actual numerical slots and the bool, and a failure of either entry fails the case, without stitching into nineteen numerical slots or duplicating CSV cases. Contract cases such as exceptions/Meta still return an independent bool, and performance still times only the unified entry without merging the two calls. Tests must be re-executed after migration, and historical results are not the acceptance conclusion of the current version.

scale defaults to `128 ** (-0.5)`, and explicitly passing None also uses the default scaling; F06-005 explicitly passes `scale=0.0`, and the zero value should be retained. F01-007 uses two compact sequences with different lengths, omits the layout of the forward entry, and compares with explicit TND.

`test_flash_kda.py` in the same directory verifies training and inference results through the unified entry and retains the 16-item compatible API checks of `flash_kda_fwd` in the shared implementation; these compatible checks do not load the independent old operator directory. Internal buffer white-box checks continue to use the `FlashKDAFwd.run` name of the real implementation.

## Default Values and Cache Checks

`disable_recompute` defaults to False, and the defaults of the TTK adapter entry and `assets/inputs.py` are consistent with the operator. When the CSV explicitly configures True/False, that value is used; when `omitted_attributes` contains this attribute, the real call omits the keyword and verifies the default operator behavior.

During training, the six items `w/u/qg/kg/v_new/g_cumsum` are returned and checked for shape, dtype, and precision only when `disable_recompute=True`; when False (including default calls), they must be None and do not participate in numerical comparison. This switch does not disable the checks of out, the requested final_state, Aqk/Akk, enabled normalization, and beta activation results. During inference, training caches are always None.

Native dynamic precision cases retain default calls with omitted parameters and continue to check the consistency, input immutability, and valid output precision of the two entries; small-size explicit switch cases cover staged/persistent and False/True respectively. Meta cases check the 16-slot return protocol with both default and explicit values, and disabled items retain their original slots and assert None.

The `metadata` annotation of the main operator is `Optional[torch.Tensor]` without a default value: the parameter must still be provided at call time, omission raises TypeError, and explicitly passing None raises ValueError; positive cases continue to pass valid scheduling Tensors.

## Performance Case Configuration

`ttk_cases_profiling.csv` retains 25 cases: 9 inference and 16 training; numbers, shapes, layouts, and warm-up/sampling counts are unchanged. The following parameters are explicitly set in the CSV, `omitted_attributes` is empty, and operator defaults are not relied on.

| Parameter | Inference | Training |
|---|---|---|
| `inference` | True | False |
| `use_qk_l2norm_in_kernel`, `use_gate_in_kernel`, `use_beta_sigmoid_in_kernel` | True | True |
| `output_final_state` | True | False |
| `return_intermediate_states` | False | False |
| `disable_recompute` | True, with the mode disabling training caches | True, saving training caches |
| `allow_neg_eigval` | False | False |
| `lower_bound` | -5.0 | -5.0 |
| `scale` | `128 ** (-0.5)` | `128 ** (-0.5)` |
| `g` and `beta` input dtype | BF16 | FP32 |
| `initial_state_mode` | zero: passing an all-zero FP32 tensor | zero: passing an all-zero FP32 tensor |
| `dt_bias_mode` | normal: a standard normal FP32 tensor | normal: a standard normal FP32 tensor |
| `seed` | 101 | 101 |

`dt_bias_mode="normal"` uses a standalone CPU `torch.Generator` to generate the standard normal `dt_bias` of `[Nv, 128]` with `seed=101`; this non-empty, non-all-zero bias is not affected by the random number consumption order of other inputs. The legacy comparison should reuse the same bias data (or reproduce it with the same PyTorch environment and an independent generator), and do not follow the random generation order of the legacy test itself. The uniform distribution of the original `dt_bias_mode="random"` remains unchanged.

The performance path calls only the new `flash_kda` each time, selects training/inference behavior by inference mode, and does not perform the dual-entry checks of the precision path; `golden_api=disable`. The legacy training benchmark should also set `return_intermediate_state=False` and `output_final_state=False`. The comparison convention accepts write-out differences that still exist after the legacy version disabled final state return, and does not require the beta kernel read width and matrix layout conversion or g_cumsum zeroing/copying to be completely identical; the timing scope of the main kernel and the complete interface is determined separately in formal tests. This configuration does not mean that the performance acceptance of the new and old operators has been completed.

## Environment and Execution

Linux, matching PyTorch/torch_npu/CANN/cannbotdsl, and an NPU are required. The TTK commit recorded by the original test is `be8a90e372738a9c785fdcb9d4bfc2c89e6f23a1`. The operator source code should provide the three-item return of the preceding unified entry, the compatible forward sixteen-item return, switches, ABI 4, and the scalar metadata API defined by the detailed design.

The CPU comparison executes through the native TTK `xpu-server`. The server uses the test directory of the same version, adds `test/attention/flash_kda` to its `PYTHONPATH`, so that `kda_ttk_ops` and the three asset files can be loaded; `CpuSimulation` explicitly computes on the CPU internally. Put the worker configuration in the feature development directory, for example:

```yaml
remote:
  endpoints:
    - host: 127.0.0.1
      port: 9090
```

First deploy the service package according to the official guide, start the CPU service with `python -m xpu_server.xpu_server --devices cpu --bind 127.0.0.1 --port 9090`, and then pass this file to TTK through `--config`. Unavailable services or benchmarks should be judged as failures, without falling back to `allclose`. The precision standard is declared by TestSpec according to dtype, and do not switch to other standards through the CLI at runtime.

```bash
python -m pip install -e /path/to/ops-test-kit
export KDA_SOURCE_ROOT=/path/to/cannbot-dsl
export PYTHONPATH="$KDA_SOURCE_ROOT/test/attention/flash_kda:${PYTHONPATH:-}"
export KDA_EVIDENCE_DIR=/path/to/feature-work/ttk/evidence
cd "$KDA_SOURCE_ROOT/test/attention/flash_kda/ttk"

# Official CSV and signature validation; check the status of each case in the results.
python -m ttk e2e -i ttk_cases_stc.csv --plugin ../assets/golden.py --validate

# A single default call.
python -m ttk e2e -i ttk_cases_stc.csv --plugin ../assets/golden.py \
  --config /path/to/feature-work/ttk/cpu_reference.yaml \
  -t F01-001 --pc 1 --device-whitelist 0 --run 1 --warmup false \
  -o /path/to/feature-work/ttk/smoke.csv

# Functions, exceptions, and generalization run in section order, and a single directory does not execute concurrently.
for cases in ttk_cases_stc.csv ttk_cases_invalid.csv ttk_cases_generalized.csv; do
  python -m ttk e2e -i "$cases" --plugin ../assets/golden.py \
    --config /path/to/feature-work/ttk/cpu_reference.yaml \
    --pc 1 --device-whitelist 0 --run 1 --warmup false \
    --proc-timeout 360 --single-log --task-prof=false \
    -o "/path/to/feature-work/ttk/${cases%.csv}_results.csv"
done

# Performance runs independently and does not generate CPU goldens for ultra-long sequences.
python -m ttk e2e -i ttk_cases_profiling.csv --plugin ../assets/golden.py \
  --pc 1 --device-whitelist 0 --run 50 --warmup true \
  -o /path/to/feature-work/ttk/performance.csv
```

Performance cases explicitly configure 10 warm-ups and 50 samples in the CSV. Performance cases fill in metadata during input preparation and separately time one metadata production call in the warm-up stage excluded by TTK; AICore medians and minimums are summarized from TTK profiler records, and metadata, Host validation, call, and synchronization latencies are recorded separately. When `KDA_EVIDENCE_DIR` is not set, check information is written to logs. Results, dumps, verification reports, and development scripts are saved in the feature development directory and are not committed to the repository.
