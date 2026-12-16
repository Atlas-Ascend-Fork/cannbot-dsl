# CI Operator Catalog

English | [简体中文](./README.md)

[operators.json](operators.json) defines the operator IDs, source paths, test paths, and test routing used by CI.

| Field | Description |
| --- | --- |
| `operators` | Definitions keyed by operator ID; `source` and `test` use paths relative to the repository root. |
| `ci.inventory` | Source code coverage and order for CI. |
| `ci.rules` | Rule matching order, enabled status, and associated tests. |
| `inventory_path` and `ci_test` | Path configuration used when the source code coverage or test directory differs from the operator directory. |

`@<ID>/source/<*file*>` and `@<ID>/test` reference the registered source code or test paths.

After you modify CI-related catalogs, generate and check the configuration in the repository root:

```bash
python3 scripts/ci/sync_catalog.py --write
python3 scripts/ci/sync_catalog.py --check
```

The generator uses the Python standard library and outputs the following files:

- [CI operator catalog](../scripts/ci/operator_list.yaml)
- [CI test routing](../test/test_config.yaml)

Commit the CI catalog and the generated files together.

`scripts/ci/sync_catalog.py` reads the catalog directly, expands path references, and validates the configuration.
This directory is used only by CI and is not included in Native packaging.

The CI rule for network configuration is `network_groups`; keep `enabled: false`.
When you modify this policy, also update the generated CI configuration.
