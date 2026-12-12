//! Zero-divisor contract tests for the division filters (#1257).

use super::*;

/// Documented zero-divisor contract (#1257): `DivideImageFilter` yields 0
/// (ITK `DivideOrZeroOut`-style); `DivideRealImageFilter` yields `f32::MAX`
/// (ITK `Functor::Div`). Both agree with plain division elsewhere.
#[test]
fn divide_zero_divisor_contract() {
    assert_eq!(<DivideOp as BinaryOp>::apply(1.0, 0.0), 0.0);
    assert_eq!(<DivideRealOp as BinaryOp>::apply(1.0, 0.0), f32::MAX);
    assert_eq!(<DivideOp as BinaryOp>::apply(2.0, 2.0), 1.0);
    assert_eq!(<DivideRealOp as BinaryOp>::apply(2.0, 2.0), 1.0);
}
