# Operator Testing

English | [简体中文](./README.md)

Tests are classified into `attention`, `matmul`, `vector`, and `mc2`, corresponding to
[operator samples](../samples/README_en.md). Each directory contains operator tests, reference result computation, and parameter sets.

Run in the repository root directory:

```bash
python3 -m pytest test/attention/flash_kda -v
python3 -m pytest test/vector -v
bash scripts/ci/run_tests.sh --ops=attention/flash_kda --mode=cpu
```

For the environment requirements of CPU, toolchain, and NPU cases, see the test markers and the corresponding operator READMEs.
`conftest.py` provides shared configuration. `_samples_path.py` loads samples by paths relative to `samples/`,
such as `attention/flash_kda/flash_kda.py`.

[test_config.yaml](test_config.yaml) defines the test selection rules of CI. `src` uses paths relative to the repository root directory,
and `options` uses paths relative to `test/`. Operator directories or specific test files can be selected.
Rules are maintained in the [operator list](../catalog/README_en.md).

The standalone tests and device performance benchmarks of Moonep weight prefetch are located in `mc2/moonep/`.
