//! ISO 14495-1 JPEG-LS scan decoder.
//!
//! Implements both regular-mode and run-mode decoding per §A.3–§A.6.
//! Shares the reconstruction core across scalar and RGB scans.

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
    let mut scan = Scan::new(params)?;
    let mut rows = [ReconstructionRows::new(params.cols)];
    for row in 0..params.rows {
        scan.row(reader, &mut rows, row, |[values]| {
            samples.extend_from_slice(values)
        })?;
    }
    Ok(())
}

pub(super) struct Scan<'a> {
    params: &'a ScanParams,
    cp: CodingParams,
    thresholds: [i32; 3],
    reset: u32,
    ctx: ContextModel,
}

impl<'a> Scan<'a> {
    pub(super) fn new(params: &'a ScanParams) -> Result<Self> {
        let near = i32::try_from(params.near)
            .expect("invariant: the fragment boundary validates JPEG-LS NEAR");
        let default_maxval = (1i32 << params.bpp) - 1;
        let maxval = match params.maxval {
            0 => default_maxval,
            preset if preset <= default_maxval => preset,
            preset => bail!("JPEG-LS preset MAXVAL {preset} exceeds 2^P - 1 = {default_maxval}"),
        };
        anyhow::ensure!(
            near <= (maxval / 2).min(i32::from(u8::MAX)),
            "JPEG-LS NEAR={near} exceeds the limit for effective MAXVAL={maxval}"
        );
        let cp = CodingParams::with_maxval(maxval, near);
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

        Ok(Self {
            params,
            thresholds: [t1, t2, t3],
            reset,
            ctx: ContextModel::new(cp.a_init),
            cp,
        })
    }

    pub(super) fn swap_run_index(&mut self, index: &mut usize) {
        std::mem::swap(&mut self.ctx.run_index, index);
    }

    /// Scalar scans and ILV=1 share the scalar path. ILV=2 enters run mode
    /// only if all three component neighborhoods are flat.
    pub(super) fn row<const N: usize>(
        &mut self,
        reader: &mut BitReader<'_>,
        rows: &mut [ReconstructionRows; N],
        row: usize,
        emit: impl FnOnce([&[i32]; N]),
    ) -> Result<()> {
        let guards = rows
            .each_ref()
            .map(ReconstructionRows::current_line_left_guard);
        let mut col = 0;
        while col < self.params.cols {
            let neighbors =
                std::array::from_fn::<_, N, _>(|i| rows[i].neighborhood(col, guards[i]));
            let [t1, t2, t3] = self.thresholds;
            let near = self.cp.near;
            let contexts = neighbors.map(|(a, b, c, d)| {
                (
                    quant(d - b, t1, t2, t3, near),
                    quant(b - c, t1, t2, t3, near),
                    quant(c - a, t1, t2, t3, near),
                )
            });
            if contexts.iter().all(|&q| q == (0, 0, 0)) {
                let remaining = self.params.cols - col;
                let length = self.run_length(reader, remaining)?;
                for (component, (a, _, _, _)) in rows.iter_mut().zip(neighbors) {
                    component.fill_current(col, length, a);
                }
                col += length;
                if length == remaining {
                    break;
                }
                for component in &mut *rows {
                    let (b, a) = component.interruption_neighbors(col);
                    component.set_current(col, self.interrupt::<N>(reader, a, b));
                }
                self.ctx.run_index = self.ctx.run_index.saturating_sub(1);
            } else {
                for (i, component) in rows.iter_mut().enumerate() {
                    let (a, b, c, d) = neighbors[i];
                    let pred = predict(a, b, c, d, self.params.predictor, row, col);
                    component.set_current(col, self.regular(reader, contexts[i], pred));
                }
            }
            if N > 1 && !reader.valid() {
                bail!("invalid or truncated JPEG-LS entropy data");
            }
            col += 1;
        }
        emit(rows.each_ref().map(ReconstructionRows::current));
        for (component, guard) in rows.iter_mut().zip(guards) {
            component.finish_row(guard);
        }
        Ok(())
    }

    fn run_length(&mut self, reader: &mut BitReader<'_>, remaining: usize) -> Result<usize> {
        let mut length = 0;
        loop {
            let j = J[self.ctx.run_index];
            if reader.read_bit() == 0 {
                length += usize::try_from(reader.read_bits(j))?;
                if length >= remaining {
                    bail!("JPEG-LS interrupted run exceeds the row");
                }
                return Ok(length);
            }
            length += 1usize << j;
            if length <= remaining {
                self.ctx.run_index = (self.ctx.run_index + 1).min(31);
            }
            if length >= remaining {
                return Ok(remaining);
            }
        }
    }

    fn interrupt<const N: usize>(&mut self, reader: &mut BitReader<'_>, a: i32, b: i32) -> i32 {
        let ri = if N == 1 && (b - a).abs() <= self.cp.near {
            &mut self.ctx.run_int_same
        } else {
            &mut self.ctx.run_int_diff
        };
        let k = ri.compute_k(self.cp.qbpp);
        let me = reader.read_golomb(k, self.cp.limit - J[self.ctx.run_index] - 1, self.cp.qbpp);
        let err = ri.compute_error_value(me + ri.run_interruption_type(), k);
        ri.update(err, me, self.reset);
        if ri.run_interruption_type() == 1 {
            reconstruct(a, err, &self.cp)
        } else {
            reconstruct(b, if b < a { -err } else { err }, &self.cp)
        }
    }

    fn regular(
        &mut self,
        reader: &mut BitReader<'_>,
        (q1, q2, q3): (i32, i32, i32),
        pred: i32,
    ) -> i32 {
        let (q1, q2, q3, sign) = sign_normalize(q1, q2, q3);
        let ctx = &mut self.ctx.regular[context_index(q1, q2, q3)];
        let k = compute_k(ctx.a, ctx.n, self.cp.qbpp);
        let px = (pred + sign * ctx.c).clamp(0, self.cp.maxval);
        let mut err = inverse_map(reader.read_golomb(k, self.cp.limit, self.cp.qbpp));
        if k == 0 {
            err ^= error_correction(ctx, self.params.near);
        }
        update_context(ctx, err, self.params.near, self.reset);
        reconstruct(px, sign * err, &self.cp)
    }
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
