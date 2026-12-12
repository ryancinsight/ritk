# 0070 — Keep voxel spacing finite and positive after construction

Status: Proposed

[Issue #1170](https://github.com/ryancinsight/ritk/issues/1170) · proposed breaking change in ritk-spatial 0.7.0, subject to owner approval.

## Problem

For every axis i, a valid spacing s satisfies 0 < s[i] < ∞. Both signed zeros,
NaN and the infinities are invalid. A positive subnormal is valid spacing.
A downstream inverse or scaled axis may still overflow or underflow and must
check the result in its own arithmetic domain.

The published 0.6.0 deserializer accepts [0, −2, 1]. Main validates the array
and supplies `try_set` since `67fa5e2ed`. However, a safe program on main
can still build invalid spacing through either of the following operations.

```rust
use ritk_spatial::{Spacing, Vector};

let mut s = Spacing::<3>::uniform(1.0);
s[1] = 0.0;
let components: &mut Vector<3> = &mut s;
components[2] = f64::INFINITY;
```

## Proposed decision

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
Preserve the failure contract of each caller. In particular check the scaled
spacing in `ritk-filter` downsampling and pyramid construction. Migrate the
three mutable fixtures in `ritk-image-io` without constructing invalid values
through unsafe code. Retain arithmetic overflow and underflow coverage.

Before implementation, obtain owner sign-off. Verify each mutation above
as a separate compile-fail example alongside a compiling read and checked
write. Run all in-tree callers, archive and fresh consumer checks. Record
the expected trait removal in the compatibility report and migration guide.
A release requires a coordinated version update for downstream crates.
No version or publication is authorized by this proposal.
