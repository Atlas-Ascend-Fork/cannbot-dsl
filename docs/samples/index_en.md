# Operator Samples

CANNBot-DSL operator source code and sample documentation are in the `samples/` directory at the repository root.

See the [operator sample directory](https://gitcode.com/cann/cannbot-dsl/tree/master/samples) for source code, API documentation, and instructions.

- [mega_mla](https://gitcode.com/cann/cannbot-dsl/blob/1a141a09bd0cd280a65f5ff5231b177315f699d6/samples/attention/mega_mla/README.md) fuses Q/KV projection, RMSNorm, RoPE, window cache updates, and dual-path sparse attention.
- [mega_reindex](https://gitcode.com/cann/cannbot-dsl/tree/master/samples/attention/mega_reindex) implements the DeepSeek V4.1 candidate consumption layer indexer. It fuses quantization, projection, RMSNorm, RoPE, candidate scoring, and TopK. It supports TND and PA paged KV layouts and ds41 Native packaging.
