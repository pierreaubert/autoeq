# Changelog

## Unreleased

## 0.5.4

- Checked Kirkeby designs now refuse correction bands disjoint from
  measurement support (or target knots for measured targets) by name;
  the detailed checked API declares analytic/extended targets and
  returns the effective supported band.

- Inherited the workspace policy forbidding unsafe Rust code.
- Documented crate ownership and verification expectations.

## 0.4.51

- Established `autoeq-fir` as the canonical owner of FIR design and serialization primitives.
