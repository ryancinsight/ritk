# 0070 — Keep voxel spacing finite and positive after construction

Status: Accepted

[Issue #1170](https://github.com/ryancinsight/ritk/issues/1170) · breaking change in ritk-spatial 0.7.0. The owner approved the source migration on 2026-12-11.

## Problem

For every axis i, a valid spacing s satisfies 0 < s[i] < ∞. Both signed zeros,
NaN and the infinities are invalid. A positive subnormal is valid spacing.
A downstream inverse or scaled axis may still overflow or underflow and must
check the result in its own arithmetic domain.

The published 0.6.0 deserializer accepts [0, −2, 1]. The 0.6 development branch validates the array
and supplies `try_set` since `67fa5e2ed`. However, a safe program on `5e47e2541`
can still build invalid spacing through either of the following operations.

```rust
use ritk_spatial::{Spacing, Vector};

let mut s = Spacing::<3>::uniform(1.0);
s[1] = 0.0;
let components: &mut Vector<3> = &mut s;
components[2] = f64::INFINITY;
```

## Decision

Remove `DerefMut`. Retain immutable indexing, immutable dereferencing,
transparent layout, checked construction and `try_set`. A successful update
replaces one component by a finite positive number. A failed update performs
no write. Induction on the sequence of calls preserves the invariant for
all dimensions and all safe constructors. The unsafe constructor retains
its documented precondition.

Checking only the index operator leaves mutable vector coercion open.
Checking on the next read cannot protect consumers that received a mutable
reference. Rust cannot deprecate assignment through a particular trait
implementation while continuing to enforce the invariant.

## Migration and verification

Use `s.try_set(axis, next)?` in fallible code. For batch changes, modify a
copy returned by `s.to_array()`, then call `Spacing::try_new` before committing.
Downsampling, pyramid construction and bin averaging share a checked stride
product, even for an empty output. Overflow returns a typed axis error in
fallible APIs and panics in infallible ones. Test invalid raw volume metadata
before construction. Two compile-fail tests cover assignment and coercion.
For stride two, compare `f64::MAX / 2` with its successor 2^1023. Only the
first doubles to a finite value. Verify retained samples and complete-bin means.

A release requires a coordinated version update for downstream crates.
Keep 0.7.0 out of automatic publication until the registry cohort is approved. [#1505](https://github.com/ryancinsight/ritk/pull/1505) enrolls the coordinated cohort; merging it is that approval.
