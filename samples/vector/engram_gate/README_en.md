# EngramGate

`engram_gate` uses CANNBot-DSL to fuse the dual-path RMS, weighted dot product,
signed-sqrt sigmoid, and residual update of the Engram residual gate.

## API

```python
y = engram_gate(
    x,
    key,
    value,
    weight,
    image_mask=None,
    eps=1e-6,
    clamp_value=1e-6,
)
```

| Parameter | dtype | shape |
| :--- | :--- | :--- |
| `x`, `key` | BF16 | `[..., hc_mult, dim]`, ndim ≥ 2; leading dimensions are folded into tokens, and 2-D means `hc_mult=1` |
| `value` | BF16 | `[..., dim]` (consistent with the leading dimensions of `x`) |
| `weight` | FP32 | `[hc_mult, dim]` |
| `image_mask` | BOOL, optional | `[...]` (consistent with the leading dimensions of `x`), tokens with `True` return `x` as is |
| `y` | BF16 | Same shape as `x` |

`dim` supports any positive integer: tails smaller than 64 are handled by mask; when the single-row resident UB budget is exceeded
(`ceil(dim/64)*64 > 8448`), the column-blocked streaming path is used automatically (two passes and serial row
processing), with no dim upper limit. The default model configuration is `dim=5120, hc_mult=4`.

The computation formulas are as follows:

```text
rstd = rsqrt(mean(x²) + eps) * rsqrt(mean(key²) + eps)
dot  = sum(x * weight * key) * rstd / sqrt(dim)
gate = sigmoid(copysign(sqrt(max(abs(dot), clamp_value)), dot))
y    = bf16(x + gate * value)
```

Run the test:

```bash
pytest -q test/vector/engram_gate/test_engram_gate.py
```

## Installed Package Invocation

The source code example and tests directly load the sample in this repository. To deploy the installed package, use the shared
[Native build project](../../../packaging/README_en.md), with the registration name `engram_gate` and the group
`ds41`:

```bash
python3 packaging/native/build.py --operator engram_gate
python3 -m pip install --no-deps --force-reinstall \
  packaging/native/output/cannbot_dsl_ops-0.3.0-*.whl
```

`T`, the mask ABI, and the core quota participate in compilation (tensor shapes, launch grids, and the host launcher all change accordingly),
and by default there are 4 configurations in total: 56/64 core quota × `T=72` × with/without `image_mask`; `eps`/`clamp_value`
are exported as `1e-6` by default. Unenumerated values fall back to JIT. You can override the default set through
the `engram_gate` key of `CANNBOTDSL_DS41_PROFILES`:

```json
{"engram_gate": [{"max_blocks": 56, "tokens": [72, 256, 1024], "has_mask": [true, false]}]}
```

After installation, you can set `CANNBOTDSL_BINARY_MODE=require` to verify whether the binary coverage is complete, and hit records can be saved.
