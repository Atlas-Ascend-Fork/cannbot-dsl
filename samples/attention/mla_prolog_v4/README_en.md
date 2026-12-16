# MlaPrologV4

## Applicable Products

| Product | Whether Supported |
| --- | :---: |
| <term>Ascend 950PR&950DT products</term> | √ |
| <term>Atlas A3 products</term> | × |
| <term>Atlas A2 products</term> | × |
| <term>Atlas 200I/500 A2 inference products</term> | × |
| <term>Atlas inference products</term> | × |
| <term>Atlas training products</term> | × |
| <term>Kirin X90 processor products</term> | × |
| <term>Kirin 9030 processor products</term> | × |

Uses CANNBot-DSL 0.8.2, with the target architecture `dav-3510`; the verified environment is CANN 9.2.1.

## Description

- Used for Multi-Head Latent Attention (MLA) inference preprocessing: the operator receives BF16 activations and weights, completes projections, root mean square normalization (RMSNorm), rotary position embedding (RoPE), Q output, and in-place KV Cache updates; Q/Cache can be quantized by mode.
- Let `Lkv=512`. The computation dependencies are:

$$
R=\operatorname{RMSNorm}(x\cdot wqa^T,\gamma_{qa})\cdot\texttt{qr\_scale},\qquad
U=\operatorname{reshape}_{T,N,Dn+Dr}(R\cdot wqb^T),
$$
$$
Q_f=\operatorname{Concat}(U_{:Dn}\cdot wkb,\operatorname{RoPE}(U_{Dn:})),
$$
$$
V=x\cdot wkva^T,\qquad
KV=\operatorname{RMSNorm}(V_{:512},\gamma_{kva})\cdot\texttt{kvr\_scale},\qquad
KR=\operatorname{RoPE}(V_{512:}).
$$

Here $\operatorname{RMSNorm}(v,\gamma)=v\gamma/\sqrt{\operatorname{mean}(v^2)+\texttt{norm\_eps}}$.
The formulas express mathematical dependencies, matrix multiplications use FP32 accumulation and keep the BF16 intermediate conversions in the implementation, and RoPE is computed in FP32 and then converted to BF16.
`kvr_scale` applies only to KV, not to KR. The final Q and Cache are encoded by the modes described below; the optional `qr` is the BF16 result of QA normalization and scaling.

## Parameters

The following are the parameters of the public function `mla_prolog_v2`. `T` is the token count, `N` is the head count, `B` and `S` are the Cache page count and page size respectively, and `Dcache` is determined by the output mode.
HiF8 outputs use UINT8 to store raw floating-point encodings and do not represent integer value quantization.

| Parameter | Input/Output/Attribute | Description | Data Type | Data Format |
| --- | --- | --- | --- | --- |
| `x` | Input | Input hidden state, with Shape `(T,dim)`. | BFLOAT16 | ND |
| `wqa` | Input | QA down-projection weight, with ND Shape `(q_lora,dim)`. | BFLOAT16 | ND, FRACTAL_NZ |
| `wqb` | Input | Q up-projection weight, with ND Shape `(N*(Dn+Dr),q_lora)`. | BFLOAT16 | ND, FRACTAL_NZ |
| `wkva` | Input | KVA projection weight, with ND Shape `(512+Dr,dim)`. | BFLOAT16 | ND, FRACTAL_NZ |
| `wkb` | Input | Per-head Q-NoPE absorption weight, with Shape `(N,Dn,512)`, not participating in Cache generation. | BFLOAT16 | ND |
| `norm_weight_qa` | Input | gamma of QA RMSNorm, with Shape `(q_lora,)`. | FLOAT | ND |
| `norm_weight_kva` | Input | gamma of KV RMSNorm, with Shape `(512,)`. | FLOAT | ND |
| `kv_cache` | Input/Output | In-place updated Cache, with public Shape `(B,S,1,Dcache)`. | BFLOAT16, FLOAT8_E4M3FN, UINT8 (HiF8) | ND carrier |
| `cache_index` | Input | Linear Cache slot of each token, with Shape `(T,)`. Negative values skip the write. | INT64 | ND |
| `quant_scale_kv` | Optional Input | Cache quantization multiplier, with Shape `(1,)`, default `None`; required in modes 2/3, and must be `None` in modes 0/1. | FLOAT | ND |
| `rope_sin` | Optional Input | RoPE sine parameters, with Shape `(T,Dr)`, default `None`; required when RoPE is enabled. | BFLOAT16 | ND |
| `rope_cos` | Optional Input | RoPE cosine parameters, provided in pairs with `rope_sin`, default `None`. | BFLOAT16 | ND |
| `norm_eps` | Optional Attribute | epsilon of RMSNorm, default `1e-5`. | FLOAT | - |
| `qkv_quant_mode` | Required Attribute | Q/Cache output mode, using `QkvQuantMode`, must be passed explicitly, with no default value. | Enum | - |
| `cache_mode` | Optional Attribute | Cache address mapping, using `CacheMode`, default `PA_BSND`. | Enum | - |
| `qr_scale` | Optional Attribute | Multiplier after QA RMSNorm, default `1.0`, affecting both Q and qr. | FLOAT | - |
| `kvr_scale` | Optional Attribute | Multiplier after KV RMSNorm, default `1.0`, does not scale KR. | FLOAT | - |
| `rope_mode` | Optional Attribute | Uses `RopeMode`, default `ROPE_INTERLEAVE_HALF`. | Enum | - |
| `return_qr` | Optional Attribute | Whether to return qr, default `False`. | BOOL | - |
| `q` | Output | Encoded Q, with Shape `(T,N,512+Dr)`. | BFLOAT16, FLOAT8_E4M3FN, UINT8 (HiF8) | ND |
| `descale_q` | Output | Q dequantization multiplier; `(T,N,1)` in mode 2, `(1,)` in non-empty mode 3, and `(0,)` in other modes. | FLOAT | ND |
| `qr` | Output | Result of QA normalization and scaling; `(T,q_lora)` when enabled, and `(0,)` otherwise. | BFLOAT16 | ND |

For the logical weight `W[O,K]`, pass `(O,K)` in ND; pass the transposed `(K,O)` in NZ and convert to the actual format 29, with the physical Shape `(O/16,K/16,16,16)`.
The three projection weights must use a unified format, and a regular four-dimensional ND reshape cannot replace NZ.

### Output and RoPE Modes

The values in the following table illustrate the enum encodings, and public calls use the `QkvQuantMode` members on this function.

| QkvQuantMode Member | Encoding | Q | Cache |
| --- | ---: | --- | --- |
| `A16C16` | 0 | BF16 | `[KV,KR]` of BF16, with `Dcache=512+Dr`. |
| `A16C8_KV_NOPE_FP8_E4M3_PER_TOKEN_GROUP_GROUP_SIZE_128_ROPE_BF16_SCALE_FLOAT_KV_CACHE_LAYOUT_N_NOPE_ROPE_SCALE` | 1 | BF16 | KV is quantized to E4M3FN per 128 values per token, KR is BF16, with 4 FLOAT descales attached, and `Dcache=512+2*Dr+16`. |
| `A8C8_Q_FP8_E4M3_PER_TOKEN_HEAD_KV_FP8_E4M3_PER_TENSOR` | 2 | E4M3FN dynamically quantized per token/head | KV/KR use the same input quantization multiplier, E4M3FN, with `Dcache=512+Dr`. |
| `A8C8_QKV_HIFLOAT8_PER_TENSOR` | 3 | HiF8 sharing one descale across all T and all heads | KV/KR use the same input quantization multiplier, HiF8, with `Dcache=512+Dr`. |

The dynamic descale of Q is `max(abs(Q))/448` (mode 2) or `/32768` (mode 3), and dequantization is `Decode(q)*descale_q`; an all-zero Q outputs the zero encoding and zero descale.
The KV descale of mode 1 is `max(max(abs(KV_group)),1e-4)/448`; the Cache stores the KV encoding, the BF16 bytes of KR, and 4 FLOAT descales in order, carried by an E4M3FN tensor as a whole.
The Cache encoding of modes 2/3 is `Quantize([KV,KR]*quant_scale_kv)`; when the multiplier is greater than 0, dequantization needs to divide by the multiplier.

`RopeMode.NO_ROPE=0` does not rotate; `ROPE_INTERLEAVE_HALF=1` pairs by even/odd channels; `ROPE_HALF=2` pairs by the first and second halves. The outputs of both rotation modes are arranged by the first and second halves, and sin/cos is broadcast by head.

## Constraints

- `T>=0`; `dim` is a multiple of 256 within 1024 to 8192; `q_lora` is 640, 1024, 1536, or 2048; `N` is 1 to 128; `(Dn,Dr)` is `(128,64)`, `(192,64)`, or `(256,0)`.
- `B>0`; `S` is a multiple of 16 within 16 to 1024. Mode 1 supports only PA_BSND; other modes support PA_BSND and PA_NZ. The Cache physical layout of PA_NZ is `(B,Dcache/C0,S,C0)`, where `C0=32/bytes per element`, which differs from the weight FRACTAL_NZ.
- Inputs reside on the same NPU. All except the Cache must be contiguous; the Cache allows a non-zero storage offset and a non-contiguous first axis, its element stride must be `(stride0,Dcache,Dcache,1)`, `stride0>=S*Dcache`, and inter-page gaps stay unchanged.
- The caller ensures that non-negative `cache_index` values are within `[0,B*S)` and unique; the operator does not read back index values. Negative indexes only skip the Cache write, not the Q/qr computation or global quantization statistics.
- `norm_eps` must be finite and greater than 0 after conversion to FP32; `qr_scale/kvr_scale` must be finite FP32, with 0 and negative numbers allowed; all three attributes reject bool. The `quant_scale_kv` of modes 2/3 must be finite and non-negative; Eager reads it back for checking, and in graph mode the caller ensures its value is valid outside the graph.
- The original Python entry `mla_prolog_v2` accepts the enum members on this function and can also be constructed through `QkvQuantMode(1)` and similar ways, and does not accept bare integers, strings, or bool. `Dr=0` must specify `NO_ROPE`; when RoPE is disabled, sin/cos can be omitted together, and Shape and type are still checked when passed.
- `T=0` returns the corresponding empty outputs, does not launch the Kernel, and does not update the Cache. The return value is fixed to `(q,descale_q,qr)` and does not additionally return the Cache; automatic differentiation and functionalized Cache are not supported.
- Outputs and temporary space are internally allocated on demand, with no external workspace API; temporary space is reused by stage, large T is chunked by capacity, and mode 3 keeps the global Q scale across all T and all heads. Non-empty calls execute with the available MIX core resources of the current Stream.

## Invocation

| Invocation Method | Sample Code | Description |
| --- | --- | --- |
| PyTorch API | [Non-quantized MLA test](../../../test/attention/mla_prolog_v4/test_mla_prolog_v4.py) | Called through [mla_prolog_v2](mla_prolog_v4.py), supporting Eager, ACLGraph, and the `npugraph_ex` backend of `torch.compile`. |

Call after installing the wheel containing this operator:

```python
from ops.mla_prolog_v4 import mla_prolog_v2 as prolog

attrs = dict(
    qkv_quant_mode=prolog.QkvQuantMode.A16C16,
    cache_mode=prolog.CacheMode.PA_BSND,
)
# Prepare inputs according to the parameter table.
q, descale_q, qr = prolog(**inputs, **attrs)
```

When integer mode parameters are needed, use the Torch wrapper entry in the same module:

```python
from ops.mla_prolog_v4 import torch_mla_prolog_v2 as torch_prolog

q, descale_q, qr = torch_prolog(
    **inputs, qkv_quant_mode=0, cache_mode="PA_BSND", rope_mode=1
)
```

`torch_mla_prolog_v2` also accepts its `QkvQuantMode`, `CacheMode`, and `RopeMode` enums;
only the `cache_mode` of this wrapper additionally supports the layout strings `"PA_BSND"` and `"PA_NZ"`.
`qkv_quant_mode` is required in both Python entries, and mode parameters reject bool.
When calling `torch.ops.cann_ops_transformer.mla_prolog_v2` directly, modes use integers or the corresponding integer enums;
layout strings use its `cache_layout` overload. Graph execution uses the Python wrapper entry to complete automatic dispatch.

For source-code runs, add this directory to `PYTHONPATH` and import `mla_prolog_v2` from the `mla_prolog_v4` module.
ACLGraph/NPUGraph-EX use the same public entry; call once outside the graph to complete value checks and compilation preparation, and the preparation call updates the Cache.
Keep Shape, dtype, format, and addresses unchanged during capture and replay; after input contents are updated, ensure that indexes/scales are valid and establish stream dependencies.
NPUGraph-EX uses `fullgraph=True,dynamic=False,options={"force_eager":False,"clone_input":False}`, and graph replay does not re-execute Python value checks.

In an environment with CANN and DSL 0.8.2 activated, build the package from the repository root directory:

```bash
python packaging/native/build.py --operator=mla_prolog_v4 --soc=ascend950
```

The native package must cover the compilation keys of actual calls; when the in-package index matches, binaries are loaded directly without rebuilding IR.
With other compilation conditions identical, different T values such as 8191, 8192, and 8193 reuse the native package; changing the NZ `(dim,q_lora)` may still require different binaries.
The wheel generated by the build resides in `packaging/native/output/`. The K3 group contains this operator and `quant_mla_prolog`,
and you can use `--group=k3` to build the whole group, or use `--operators mla_prolog_v4 quant_mla_prolog` to package only these two operators.
For installation and native mode settings, see [the native packaging instructions](../../../packaging/README_en.md).
