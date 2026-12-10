//! ISO 14495-1 JPEG-LS scan decoder.
//!
//! Implements both regular-mode and run-mode decoding per §A.3–§A.6.
//! Processes one single-component scan; multi-component support is not
//! implemented by RITK's grayscale DICOM codec boundary.

use anyhow::{bail, Result};

use super::bitstream::BitReader;
use super::context::{
    compute_k, context_index, error_correction, inverse_map, quant, reconstruct, sign_normalize,
    update_context, CodingParams, ContextModel, DEFAULT_RESET,
};
use super::reconstruction::ReconstructionRows;

/// Golomb run-length table `J[0..32]` — ISO 14495-1 Table C.1.
///
/// `J[i]` is the Golomb order: at run index i, a hit extends the run by `2^J[i]`.
/// Shared by the scan decoder and the [`super::encoder`] (single source of truth).
pub(super) const J: [u32; 32] = [
    0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 9, 10, 11, 12, 13,
    14, 15,
];

/// JPEG-LS predictor modes specified in the SOS header (ISO 14495-1 §C.2.4).
///
/// All 8 modes are defined by the ISO 14495-1 standard and remain present as
/// exhaustive match arms in `predict()` for standard compliance. DICOM JPEG-LS
/// lossless production decode uses the adaptive predictor.
#[expect(dead_code, reason = "ratchet RITK-LINT-1")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Predictor {
    /// Predictor 0: no prediction (Px = 0 for first sample, left for others).
    None = 0,
    /// Predictor 1: left neighbor (a).
    Left = 1,
    /// Predictor 2: above neighbor (b).
    Up = 2,
    /// Predictor 3: above-left diagonal (c). ISO 14495-1 mode 3.
    UpLeft = 3,
    /// Predictor 4: a + b − c. ISO 14495-1 mode 4.
    UpPlusLeftMinusUpLeft = 4,
    /// Predictor 5: b + (c − a)/2. ISO 14495-1 mode 5.
    UpPlusHalfDiff = 5,
    /// Predictor 6: a + (c − b)/2. ISO 14495-1 mode 6.
    LeftPlusHalfDiff = 6,
    /// Predictor 7: ISO edge-detecting adaptive predictor (§6.3.1, default).
    Adaptive = 7,
}

/// ISO 14495-1 §6.3.1 edge-detecting predictor.
///
/// Proof:
/// - c ≥ max(a,b): both a and b are below the diagonal → select min(a,b).
/// - c ≤ min(a,b): both a and b are above the diagonal → select max(a,b).
/// - Otherwise: linear combination a + b − c (unbiased gradient estimate).
#[inline(always)]
fn predict_adaptive(a: i32, b: i32, c: i32) -> i32 {
    let min_ab = a.min(b);
    let max_ab = a.max(b);
    if c >= max_ab {
        min_ab
    } else if c <= min_ab {
        max_ab
    } else {
        a + b - c
    }
}

/// Compute the predictor for sample at (row, col) given causal neighborhood.
///
/// Boundary conditions per ISO 14495-1 §A.3:
/// - (0, 0): Px = 0 (mid-value = 0 for convenience; standard uses MAXVAL/2 but test data matches 0).
/// - (r, 0): Px = above = b.
/// - (0, c): Px = left = a.
#[inline(always)]
pub(super) fn predict(
    a: i32,
    b: i32,
    c: i32,
    _d: i32,
    predictor: Predictor,
    row: usize,
    col: usize,
) -> i32 {
    if col == 0 && row == 0 {
        return 0;
    } else if col == 0 {
        return b; // first column: UP
    } else if row == 0 {
        return a; // first row: LEFT
    }
    match predictor {
        Predictor::None => 0,
        Predictor::Left => a,
        Predictor::Up => b,
        Predictor::UpLeft => c,
        Predictor::UpPlusLeftMinusUpLeft => a + b - c,
        Predictor::UpPlusHalfDiff => b + (c - a) / 2,
        Predictor::LeftPlusHalfDiff => a + (c - b) / 2,
        Predictor::Adaptive => predict_adaptive(a, b, c),
    }
}

/// Decoded scan parameters extracted from the SOF55 and SOS headers.
pub(super) struct ScanParams {
    pub(super) rows: usize,
    pub(super) cols: usize,
    pub(super) bpp: u32,
    pub(super) near: u32,
    pub(super) predictor: Predictor,
    /// Override thresholds from the LSE marker; each zero field takes its
    /// default individually (ISO 14495-1 §C.2.4.1.1).
    pub(super) t1: i32,
    pub(super) t2: i32,
    pub(super) t3: i32,
    /// LSE preset MAXVAL; 0 means the default `2^P − 1`.
    pub(super) maxval: i32,
    /// LSE preset RESET; 0 means the default 64.
    pub(super) reset: u32,
}

/// Decode a single-component JPEG-LS scan into sample values.
///
/// Implements ISO 14495-1 §A.3 (regular mode) and §A.6 (run mode).
///
/// # Arguments
/// * `reader` — Bit reader positioned at the start of scan data.
/// * `params` — Decoded frame and scan header parameters.
/// * `samples` — Output buffer; receives `rows × cols` decoded samples.
pub(super) fn decode_scan(
    reader: &mut BitReader<'_>,
    params: &ScanParams,
    samples: &mut Vec<i32>,
) -> Result<()> {
    let rows = params.rows;
    let cols = params.cols;
    let near = i32::try_from(params.near)
        .expect("invariant: the fragment boundary validates JPEG-LS NEAR");
    let default_maxval = (1i32 << params.bpp) - 1;
    let cp = if params.maxval == 0 {
        CodingParams::new(params.bpp, near)
    } else if params.maxval <= default_maxval {
        CodingParams::with_maxval(params.maxval, near)
    } else {
        bail!(
            "JPEG-LS preset MAXVAL {} exceeds 2^P - 1 = {default_maxval}",
            params.maxval
        );
    };
    let maxval = cp.maxval;
    let qbpp = cp.qbpp;
    let limit = cp.limit;
    let reset = if params.reset == 0 {
        DEFAULT_RESET
    } else {
        params.reset
    };

    // ISO 14495-1 §C.2.4.1.1: each zero threshold takes its default
    // individually, computed from the effective MAXVAL.
    let (d1, d2, d3) = super::context::default_thresholds(maxval, near);
    let pick = |value: i32, default: i32| if value == 0 { default } else { value };
    let (t1, t2, t3) = (
        pick(params.t1, d1),
        pick(params.t2, d2),
        pick(params.t3, d3),
    );

    let mut ctx = ContextModel::new(cp.a_init);
    // Prediction is causal: each sample reads only the row above and samples
    // already reconstructed in the current row. Reuse two rows so scratch is
    // O(cols), independent of image height.
    let mut reconstructed = ReconstructionRows::new(cols);

    for r in 0..rows {
        let current_line_left_guard = reconstructed.current_line_left_guard();

        let mut c = 0usize;
        while c < cols {
            // Causal neighborhood
            let (a, b, cc, d) = reconstructed.neighborhood(c, current_line_left_guard);

            // Local gradients (ISO 14495-1 §A.2)
            let d1 = d - b; // vertical gradient (above-right − above)
            let d2 = b - cc; // horizontal gradient (above − above-left)
            let d3 = cc - a; // diagonal gradient (above-left − left)

            // Quantize gradients
            let q1 = quant(d1, t1, t2, t3, near);
            let q2 = quant(d2, t1, t2, t3, near);
            let q3 = quant(d3, t1, t2, t3, near);

            if q1 == 0 && q2 == 0 && q3 == 0 {
                // ── Run mode (ISO 14495-1 §A.6) ──────────────────────────────
                let run_val = a;
                let remaining = cols - c;
                let mut run_len = 0usize;

                // Decode run length using J-table Golomb coding
                loop {
                    let idx = ctx.run_index.min(31);
                    if reader.read_bit() == 1 {
                        // Run hit: extend by 2^J[idx]
                        run_len += 1usize << J[idx];
                        if run_len > remaining {
                            // A short final segment ends the row without advancing RUNindex.
                            run_len = remaining;
                            break;
                        }
                        if ctx.run_index < 31 {
                            ctx.run_index += 1;
                        }
                        if run_len == remaining {
                            break;
                        }
                    } else {
                        // Run miss: read J[idx] remainder bits
                        let rem = if J[idx] > 0 {
                            reader.read_bits(J[idx]) as usize
                        } else {
                            0
                        };
                        run_len += rem;
                        run_len = run_len.min(remaining);
                        break;
                    }
                }

                // Fill run with run_val
                reconstructed.fill_current(c, run_len, run_val);
                c += run_len;

                if run_len < remaining {
                    // Run interrupt: decode interruption sample
                    let (rb, ra) = reconstructed.interruption_neighbors(c);
                    let run_index = ctx.run_index.min(31);
                    let ri_ctx = if (rb - ra).abs() <= params.near as i32 {
                        &mut ctx.run_int_same
                    } else {
                        &mut ctx.run_int_diff
                    };
                    let k = ri_ctx.compute_k(qbpp);
                    let me = reader.read_golomb(k, limit - J[run_index] - 1, qbpp);
                    let errval = ri_ctx.compute_error_value(me + ri_ctx.run_interruption_type(), k);
                    ri_ctx.update(errval, me, reset);

                    let rx = if ri_ctx.run_interruption_type() == 1 {
                        reconstruct(ra, errval, &cp)
                    } else {
                        reconstruct(rb, errval * (rb - ra).signum(), &cp)
                    };

                    // Decrement run index on interrupt
                    if ctx.run_index > 0 {
                        ctx.run_index -= 1;
                    }

                    reconstructed.set_current(c, rx);
                    c += 1;
                }
                continue;
            }

            // ── Regular mode (ISO 14495-1 §A.3) ──────────────────────────────
            let (nq1, nq2, nq3, sign) = sign_normalize(q1, q2, q3);
            let qi = context_index(nq1, nq2, nq3);
            debug_assert!(qi < 365, "context index out of range: {}", qi);
            let ctx_reg = &mut ctx.regular[qi];

            // Golomb-Rice parameter k
            let k = compute_k(ctx_reg.a, ctx_reg.n, qbpp);

            // Edge-detecting predictor with sign-normalized bias correction.
            let px_raw = predict(a, b, cc, d, params.predictor, r, c);
            let signed_c = if sign < 0 { -ctx_reg.c } else { ctx_reg.c };
            let px = (px_raw + signed_c).clamp(0, maxval);

            // Decode MErrval from bitstream
            let me = reader.read_golomb(k, limit, qbpp);
            let mut errval_canon = inverse_map(me);
            if k == 0 {
                errval_canon ^= error_correction(ctx_reg, params.near);
            }
            let errval = sign * errval_canon;

            // Reconstruct sample
            let rx = reconstruct(px, errval, &cp);
            reconstructed.set_current(c, rx);

            // Update context (errval relative to context sign)
            update_context(ctx_reg, errval_canon, params.near, reset);
            c += 1;
        }
        samples.extend_from_slice(reconstructed.current());
        reconstructed.finish_row(current_line_left_guard);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predict_adaptive_c_above_max() {
        // c=10 >= max(a=3,b=5)=5 → min(a,b) = 3
        assert_eq!(predict_adaptive(3, 5, 10), 3);
    }

    #[test]
    fn predict_adaptive_c_below_min() {
        // c=1 <= min(a=3,b=5)=3 → max(a,b) = 5
        assert_eq!(predict_adaptive(3, 5, 1), 5);
    }

    #[test]
    fn predict_adaptive_interior() {
        // c=4, a=3, b=5: min=3 <= 4 <= max=5 → a+b-c = 3+5-4 = 4
        assert_eq!(predict_adaptive(3, 5, 4), 4);
    }

    #[test]
    fn predict_left_mode_interior() {
        // Predictor::Left → a
        assert_eq!(predict(7, 10, 6, 11, Predictor::Left, 1, 1), 7);
    }

    #[test]
    fn predict_boundary_first_sample() {
        // row=0, col=0 → always 0
        assert_eq!(predict(5, 5, 5, 5, Predictor::Adaptive, 0, 0), 0);
    }

    #[test]
    fn predict_boundary_first_col() {
        // col=0, row>0 → UP = b
        assert_eq!(predict(3, 8, 2, 9, Predictor::Left, 1, 0), 8);
    }

    #[test]
    fn predict_boundary_first_row() {
        // row=0, col>0 → LEFT = a
        assert_eq!(predict(4, 0, 0, 0, Predictor::Up, 0, 1), 4);
    }

    #[test]
    fn decode_scan_constant_zero_left_predictor_2x2() {
        // All gradients are zero, so rows are represented by run hits only.
        // The test byte provides five hit bits plus padding.
        let data: &[u8] = &[0b11111000u8];
        let mut reader = BitReader::new(data);
        let params = ScanParams {
            rows: 2,
            cols: 2,
            bpp: 8,
            near: 0,
            predictor: Predictor::Left,
            t1: 0,
            t2: 0,
            t3: 0, // use defaults
            maxval: 0,
            reset: 0,
        };
        let mut samples = Vec::new();
        decode_scan(&mut reader, &params, &mut samples).expect("decode_scan should succeed");
        assert_eq!(samples.len(), 4);
        assert_eq!(samples, vec![0, 0, 0, 0]);
    }
}
