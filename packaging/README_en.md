# Building Precompiled Operator Packages

English | [简体中文](./README.md)

## Build

### Environment Preparation

Install dependencies and load CANN environment variables as described in [Environment Preparation](../docs/zh/guide/getting-started/environment.md), and then install the tools required to build the wheel.

```bash
python3 -m pip install 'setuptools>=70.1' wheel
```

### Compilation Command

Run the following command in the repository root directory to compile all registered operators.

```bash
python3 packaging/native/build.py
```

`--group` and `--ops` are mutually exclusive.

| Parameter | Purpose | Example or Default Value |
| --- | --- | --- |
| `--group` | Builds the specified [network operator group](net/README_en.md) | `--group=xxx` |
| `--ops` | Builds specified operators by export name, with multiple export names separated by commas | Single: `--ops=xxx`; multiple: `--ops=xxx,xxx2,xxx3` |
| `--list` | Lists operator export names and group names | `--list` |
| `--soc` | Specifies the target SoC | `--soc=ascend950` (default) |
| `-j`, `--jobs` | Sets the upper limit of compilation concurrency | `--jobs=32` (default) |
| `-v`, `--verbose` | Outputs detailed compilation logs | `--verbose` |
| `--output-dir` | Specifies the wheel release directory | `--output-dir=packaging/native/output/` (default) |
| `--work-dir` | Specifies the cache and temporary file directory | `--work-dir=packaging/native/.build/` (default) |
| `-h`, `--help` | Displays help | `--help` |

Run the following command in the repository root directory to view available names.

```bash
python3 packaging/native/build.py --list
```

When you use `--ops` to select one or more operators, enter the export name before the colon on each line under `Operators:`. When you use `--group` to build a group of operators, enter the group name under `Groups:`.

In the [operator list](native/operators.json), the keys of the `operators` object are registration IDs, and the `export` field of each entry is the export name. The [network operator group configuration](net/network.json) references group members by registration ID. If the registration ID of an operator differs from its export name, the `export` field prevails when you use `--ops`.

### Obtaining Compilation Logs

In Bash, you can use the following command to build a specified operator group and save detailed compilation logs.

```bash
set -o pipefail
python3 packaging/native/build.py --group=xxx --verbose 2>&1 | tee xxx-build.log
```

## Artifacts

### Default Directory Layout

```text
packaging/native/
├── output/                    # Published wheels
└── .build/
    ├── cache/                 # Compilation cache reusable across builds
    └── staging/build-*/       # Staging directory of the current build
        ├── aicore-*/artifacts/ # Precompiled artifacts staged by operator (if any)
        ├── wheel-project/     # Wheel project containing source code and precompiled artifacts
        └── wheel-output/      # Wheels to be released
```

The staging directory is cleaned up when the build exits. A successful release replaces the wheel with the same name in the output directory.
The installed `ops/` contains the operator Python source code, the AICore binaries and manifests under `_native/`, and the `_aicpu/` resources generated on demand.

### Wheel Naming and Installation

| Build Result | Example Wheel File Name (CPython 3.12, Linux x86_64) |
| --- | --- |
| All or specified operators | `cannbot_dsl_ops-0.3.0-cp312-cp312-linux_x86_64.whl` |
| Specified group `xxx` | `cannbot_dsl_ops_xxx-0.3.0-cp312-cp312-linux_x86_64.whl` |

The wheel is released after all selected operators are compiled successfully. If any operator fails to compile, the command returns a non-zero value, the build does not release the wheel, and no package with the `partial` marker is generated.

Install the wheel in the default output directory in the repository root directory. The following uses the `xxx` group with Python 3.12 and Linux x86_64 as an example. For the actual file path, refer to the `Wheel:` output of the current build.

```bash
python3 -m pip install --force-reinstall --no-deps packaging/native/output/cannbot_dsl_ops_xxx-0.3.0-cp312-cp312-linux_x86_64.whl
```

Each precompiled operator package provides the `ops` module. Before switching between the full package, a group package, or migrating from an earlier version, uninstall the installed operator package.

## Source Code and Exports

`native/operators.json` registers export names, source code paths relative to `samples/`, and AICPU kernel mappings, and the [network manifest](net/network.json) defines group members. Operators that support overriding compilation specifications can specify a JSON file through `CANNBOTDSL_DS41_PROFILES`; for a configuration example, see [the packaging instructions of `attn_epilogue`](../samples/attention/attn_epilogue/README_en.md#native-installation-package).

Multi-file operators list the common root directory and the `__init__.py` of subpackages in `sources`, and the root directory name must match the export name. The build tool preserves the directory structure of the package in the wheel, for example, `ops/attn_prologue/impl/`. Other operators use the flat layout.
