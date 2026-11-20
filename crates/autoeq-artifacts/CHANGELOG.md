# Changelog

## Unreleased

## 0.5.2

- Deprecated `reserve_convolution_artifact_path`: it is non-atomic and two
  pending calls can return the same path. Use `reserve_convolution_artifact`,
  which atomically claims the destination; all workflow writers migrated.

- Inherited the workspace policy forbidding unsafe Rust code.
- Documented crate ownership and verification expectations.

## 0.4.51

- Established `autoeq-artifacts` as the canonical artifact-storage boundary for application workflows.
