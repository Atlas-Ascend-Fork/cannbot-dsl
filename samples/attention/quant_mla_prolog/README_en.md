# QuantMlaProlog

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

- Used for Multi-Head Latent Attention (MLA) inference preprocessing: the operator receives MXFP8 or HiF8 activations and projection weights, completes projections, root mean square normalization (RMSNorm), rotary position embedding (RoPE), Q output, and in-place KV Cache updates.
- Let `P(A,W)` denote the quantized projection that includes the input and weight descales, and `Lkv=512`. The computation dependencies are:

$$
R=\operatorname{RMSNorm}(P(x,wqa),\gamma_{qa})\cdot\texttt{qr\_scale},\qquad
(QR,s_{QR})=\operatorname{DynamicQuant}(R),
$$
$$
U=\operatorname{reshape}_{T,N,Dn+Dr}(P(QR,wqb)),\qquad
Q_f=\operatorname{Concat}(U_{:Dn}\cdot wkb,\operatorname{RoPE}(U_{Dn:})),
$$
$$
V=P(x,wkva),\qquad
KV=\operatorname{RMSNorm}(V_{:512},\gamma_{kva})\cdot\texttt{kvr\_scale},\qquad
KR=\operatorname{RoPE}(V_{512:}).
$$

Here $\operatorname{RMSNorm}(v,\gamma)=v\gamma/\sqrt{\operatorname{mean}(v^2)+\texttt{norm\_eps}}$.
MXFP8 shares one E8M0 descale per 32 values along the K axis; HiF8 activations use per-tensor and weights use per-channel FLOAT descales.
Projections accumulate in FP32; Q-NoPE is converted to BF16 before and after Wkb, and RoPE is computed in FP32 and then converted to BF16. `kvr_scale` does not apply to KR.
The final Q and Cache are encoded by the modes described below; `return_qr` only controls the public output of QR, and internal QR quantization always executes.

## Parameters

The following are the parameters of the public function `quant_mla_prolog`. `T` is the token count, `N` is the head count, `B` and `S` are the Cache page count and page size respectively, and `Dcache` is determined by the output mode.
HiF8 uses UINT8 to store raw floating-point encodings and does not represent integer value quantization.

| Parameter | Input/Output/Attribute | Description | Data Type | Data Format |
| --- | --- | --- | --- | --- |
| `x` | Input | Input hidden state, with Shape `(T,dim)`. | FLOAT8_E4M3FN, UINT8 (HiF8) | ND |
| `wqa` | Input | QA down-projection weight, with ND Shape `(q_lora,dim)`. | FLOAT8_E4M3FN, UINT8 (HiF8) | ND, FRACTAL_NZ |
| `wqb` | Input | Q up-projection weight, with ND Shape `(N*(Dn+Dr),q_lora)`. | FLOAT8_E4M3FN, UINT8 (HiF8) | ND, FRACTAL_NZ |
| `wkva` | Input | KVA projection weight, with ND Shape `(512+Dr,dim)`. | FLOAT8_E4M3FN, UINT8 (HiF8) | ND, FRACTAL_NZ |
| `wkb` | Input | Per-head Q-NoPE absorption weight, with Shape `(N,Dn,512)`. | BFLOAT16 | ND |
| `descale_x` | Input | Activation dequantization multiplier. MXFP8 Shape is `(T,dim/32)`; HiF8 is `(1,)`. | FLOAT8_E8M0, FLOAT | ND |
| `descale_wqa` | Input | Wqa dequantization multiplier, see the weight descale table for shapes, `O=q_lora,K=dim`. | FLOAT8_E8M0, UINT8 (NZ carrier), FLOAT | ND, FRACTAL_NZ |
| `descale_wqb` | Input | Wqb dequantization multiplier, `O=N*(Dn+Dr),K=q_lora`. | FLOAT8_E8M0, UINT8 (NZ carrier), FLOAT | ND, FRACTAL_NZ |
| `descale_wkva` | Input | Wkva dequantization multiplier, `O=512+Dr,K=dim`. | FLOAT8_E8M0, UINT8 (NZ carrier), FLOAT | ND, FRACTAL_NZ |
| `norm_weight_qa` | Input | gamma of QA RMSNorm, with Shape `(q_lora,)`. | FLOAT | ND |
| `norm_weight_kva` | Input | gamma of KV RMSNorm, with Shape `(512,)`. | FLOAT | ND |
| `kv_cache` | Input/Output | In-place updated Cache, with public Shape `(B,S,1,Dcache)`. | BFLOAT16, FLOAT8_E4M3FN, UINT8 (HiF8) | ND carrier |
| `cache_index` | Input | Linear Cache slot of each token, with Shape `(T,)`. Negative values skip the write. | INT64 | ND |
| `quant_scale_kv` | Optional Input | Cache quantization multiplier, with Shape `(1,)`, default `None`; required in modes 2/3, and must be `None` in modes 0/1. | FLOAT | ND |
| `rope_sin` | Optional Input | RoPE sine parameters, with Shape `(T,Dr)`, default `None`; required when RoPE is enabled. | BFLOAT16 | ND |
| `rope_cos` | Optional Input | RoPE cosine parameters, provided in pairs with `rope_sin`, default `None`. | BFLOAT16 | ND |
| `norm_eps` | Optional Attribute | epsilon of RMSNorm, default `1e-5`. | FLOAT | - |
| `w_qr_quant_mode` | Attribute | Quantization mode of the input, projection weights, and QR, using `WQrQuantMode`. | Enum | - |
| `qkv_quant_mode` | Attribute | Q/Cache output mode, using `QkvQuantMode`. | Enum | - |
| `cache_mode` | Attribute | Cache address mapping, using `CacheMode.PA_BSND` or `PA_NZ`. | Enum | - |
| `qr_scale` | Optional Attribute | Multiplier after QA RMSNorm, default `1.0`. | FLOAT | - |
| `kvr_scale` | Optional Attribute | Multiplier after KV RMSNorm, default `1.0`, does not scale KR. | FLOAT | - |
| `rope_mode` | Optional Attribute | Uses `RopeMode`, default `ROPE_INTERLEAVE_HALF`. | Enum | - |
| `return_qr` | Optional Attribute | Whether to return QR and its descale, default `False`. | BOOL | - |
| `q` | Output | Encoded Q, with Shape `(T,N,512+Dr)`. | BFLOAT16, FLOAT8_E4M3FN, UINT8 (HiF8) | ND |
| `descale_q` | Output | Q dequantization multiplier; `(T,N,1)` in mode 2, `(1,)` in non-empty mode 3, and `(0,)` in other modes. | FLOAT | ND |
| `qr` | Output | Quantized R; `(T,q_lora)` when enabled, and `(0,)` otherwise. | FLOAT8_E4M3FN, UINT8 (HiF8) | ND |
| `descale_qr` | Output | QR dequantization multiplier; MXFP8 `(T,q_lora/32)` when enabled, non-empty HiF8 `(1,)`, and `(0,)` otherwise. | FLOAT8_E8M0, FLOAT | ND |

### Weight and descale Arrangement

For the logical weight `W[O,K]`, pass `(O,K)` in ND; pass the transposed `(K,O)` in NZ and convert to the actual format 29, with the physical Shape `(O/32,K/16,16,32)`.
The three weights must use a unified format, and a regular four-dimensional ND reshape cannot replace NZ. The formats of MXFP8 weights and their corresponding descales must be consistent.

| Mode | Weight Format | descale Logical Shape | descale Physical Shape |
| --- | --- | --- | --- |
| MXFP8 | ND | `(O,K/64,2)` | Same as logical shape |
| MXFP8 | FRACTAL_NZ | `(K/64,O,2)` | `(O/16,K/64,16,2)` |
| HiF8 | ND or FRACTAL_NZ | `(1,O)` | FLOAT ND, independent of the weight format |

NZ weight descales support E8M0 or the UINT8 carrier generated through `npu_format_cast(...,29,input_dtype=torch.float8_e8m0fnu)`, which must be an originally allocated tensor with zero offset and not a view. ND weight descales and activation descales do not support the UINT8 carrier.

### Quantization and RoPE Modes

`WQrQuantMode.A8W8_MXFP8=1` and `A8W8_HIFLOAT8_PER_TENSOR=2`; `A4W4_HIFLOAT4` is not yet implemented.
The valid `(qkv_quant_mode,w_qr_quant_mode)` combinations are `(0,1)`, `(0,2)`, `(1,1)`, `(2,1)`, and `(3,2)`.
The values in the following table illustrate the enum encodings, and public calls use the corresponding enum members.

| QkvQuantMode Member | Encoding | Q | Cache |
| --- | ---: | --- | --- |
| `A16C16` | 0 | BF16 | `[KV,KR]` of BF16, with `Dcache=512+Dr`. |
| `A16C8_KV_NOPE_FP8_E4M3_PER_TOKEN_GROUP_GROUP_SIZE_128_ROPE_BF16_SCALE_FLOAT_KV_CACHE_LAYOUT_N_NOPE_ROPE_SCALE` | 1 | BF16 | KV is quantized to E4M3FN per 128 values per token, KR is BF16, with 4 FLOAT descales attached, and `Dcache=512+2*Dr+16`. |
| `A8C8_Q_FP8_E4M3_PER_TOKEN_HEAD_KV_FP8_E4M3_PER_TENSOR` | 2 | E4M3FN dynamically quantized per token/head | KV/KR use the same input quantization multiplier, E4M3FN, with `Dcache=512+Dr`. |
| `A8C8_QKV_HIFLOAT8_PER_TENSOR` | 3 | HiF8 sharing one descale across all T and all heads | KV/KR use the same input quantization multiplier, HiF8, with `Dcache=512+Dr`. |

The dynamic descale of Q is `max(abs(Q))/448` (mode 2) or `/32768` (mode 3), and dequantization is `Decode(q)*descale_q`.
The KV descale of mode 1 is `max(max(abs(KV_group)),1e-4)/448`; the Cache stores the KV encoding, the BF16 bytes of KR, and 4 FLOAT descales in order, carried by an E4M3FN tensor as a whole.
The Cache encoding of modes 2/3 is `Quantize([KV,KR]*quant_scale_kv)`; when the multiplier is greater than 0, dequantization needs to divide by the multiplier.

`RopeMode.NO_ROPE=0` does not rotate; `ROPE_INTERLEAVE_HALF=1` pairs by even/odd channels; `ROPE_HALF=2` pairs by the first and second halves. The outputs of both rotation modes are arranged by the first and second halves, and sin/cos is broadcast by head.

## Constraints

- `T>=0`; `dim` is a multiple of 256 within 1024 to 8192; `q_lora` is 640, 1024, 1536, or 2048; `N` is 1 to 128; `(Dn,Dr)` is `(128,64)`, `(192,64)`, or `(256,0)`.
- `B>0`; `S` is a multiple of 16 within 16 to 1024. Mode 1 supports only PA_BSND; other modes support PA_BSND and PA_NZ. The Cache physical layout of PA_NZ is `(B,Dcache/C0,S,C0)`, where `C0=32/bytes per element`, which differs from the weight FRACTAL_NZ.
- Inputs reside on the same NPU. All except the Cache must be contiguous; the Cache allows a non-zero storage offset and a non-contiguous first axis, its element stride must be `(stride0,Dcache,Dcache,1)`, `stride0>=S*Dcache`, and inter-page gaps stay unchanged.
- The caller ensures that non-negative `cache_index` values are within `[0,B*S)` and unique; both the execution entry and `precheck` do not read back index values. Negative indexes only skip the Cache write, not the Q/QR computation or global quantization statistics.
- `norm_eps` must be finite and greater than 0 after conversion to FP32; `qr_scale/kvr_scale` must be finite FP32, with 0 and negative numbers allowed; all three attributes reject bool. The `quant_scale_kv` of modes 2/3 must be finite and non-negative; call `precheck` before non-empty execution, and re-check after updating its content.
- The original Python entry `quant_mla_prolog` accepts the enum members on this function and can also be constructed through `QkvQuantMode(1)` and similar ways, and does not accept bare integers, strings, or bool. `Dr=0` must specify `NO_ROPE`; when RoPE is disabled, sin/cos can be omitted together, and Shape and type are still checked when passed.
- `T=0` returns the corresponding empty outputs, does not launch the Kernel, and does not update the Cache. The return value is fixed to `(q,descale_q,qr,descale_qr)` and does not additionally return the Cache; automatic differentiation and functionalized Cache are not supported.
- Outputs and temporary space are internally allocated on demand, with no external workspace API; temporary space is reused by stage, large T is chunked by capacity, and HiF8 keeps the global scale across all T. Non-empty calls execute with the available MIX core resources of the current Stream.

## Invocation

| Invocation Method | Sample Code | Description |
| --- | --- | --- |
| PyTorch API | [Quantized MLA test](../../../test/attention/quant_mla_prolog/test_quant_mla_prolog.py) | Called through [quant_mla_prolog](quant_mla_prolog.py), supporting Eager, ACLGraph, and the `npugraph_ex` backend of `torch.compile`. |

Call after installing the wheel containing this operator:

```python
from ops.quant_mla_prolog import quant_mla_prolog as prolog

attrs = dict(
    w_qr_quant_mode=prolog.WQrQuantMode.A8W8_MXFP8,
    qkv_quant_mode=prolog.QkvQuantMode.A16C16,
    cache_mode=prolog.CacheMode.PA_BSND,
)
# Prepare inputs according to the parameter table; precheck does not execute the fused Kernel or update the Cache.
prolog.precheck(**inputs, **attrs)
q, descale_q, qr, descale_qr = prolog(**inputs, **attrs)
```

When integer mode parameters are needed, use the Torch wrapper entry in the same module:

```python
from ops.quant_mla_prolog import torch_quant_mla_prolog as torch_prolog

attrs = dict(w_qr_quant_mode=1, qkv_quant_mode=0, cache_mode=0, rope_mode=1)
torch_prolog.precheck(**inputs, **attrs)
q, descale_q, qr, descale_qr = torch_prolog(**inputs, **attrs)
```

`torch_quant_mla_prolog` and its `precheck` accept integers or the corresponding mode enums, and reject bool.
`w_qr_quant_mode` and `qkv_quant_mode` must be passed explicitly.
`torch.ops.cann_ops_transformer.quant_mla_prolog` also uses integers or the corresponding integer enums;
graph execution uses the Python wrapper entry to complete automatic dispatch.

For source-code runs, add this directory to `PYTHONPATH` and import the function of the same name from the `quant_mla_prolog` module.
ACLGraph/NPUGraph-EX use the same public entry; complete prechecks and compilation preparation outside the graph, and the preparation call updates the Cache.
Keep Shape, dtype, format, and addresses unchanged during capture and replay; after input contents are updated, ensure that indexes/scales are valid and establish stream dependencies.
NPUGraph-EX uses `fullgraph=True,dynamic=False,options={"force_eager":False,"clone_input":False}`, and graph replay does not re-execute Python value checks.

In an environment with CANN and DSL 0.8.2 activated, build the package from the repository root directory:

```bash
python packaging/native/build.py --operator=quant_mla_prolog --soc=ascend950
```

The native package must cover the compilation keys of actual calls; when the in-package index matches, binaries are loaded directly without rebuilding IR.
With other compilation conditions identical, different T values such as 8191, 8192, and 8193 reuse the native package; changing the NZ `(dim,q_lora)` may still require different binaries.
The wheel generated by the build resides in `packaging/native/output/`. When the same environment needs both MLA Prolog operators,
use `--operators mla_prolog_v4 quant_mla_prolog` to pack them into the same wheel.
For installation and native mode settings, see [the native packaging instructions](../../../packaging/README_en.md).
