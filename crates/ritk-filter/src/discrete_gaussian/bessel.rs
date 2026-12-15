/// Largest order needed by the bounded image operator.
pub(super) const MAX_ORDER: usize = 128;

/// Return exp(-t) I_n(t) for nonnegative pixel variance, starting at n=0.
/// The finite support here bounds storage, not the normalization sum.
pub(super) fn scaled_orders(t: f64) -> [f64; MAX_ORDER + 1] {
    let mut a = [0.0; MAX_ORDER + 1];
    if t > 4096.0 {
        // At most two standard deviations. Forward recurrence is well
        // conditioned on this short interval. Split the leading factor
        // so even 2*pi*t need never be represented.
        let scale = (0.5 / std::f64::consts::PI).sqrt() / t.sqrt();
        for (slot, mu) in a.iter_mut().zip([0.0, 4.0]) {
            let mut term = 1.0;
            let mut sum = 1.0;
            for k in 1..=5 {
                let odd = f64::from(2 * k - 1);
                term *= (odd * odd - mu) / (8.0 * f64::from(k)) / t;
                sum += term;
            }
            *slot = scale * sum;
        }
        for n in 1..MAX_ORDER {
            a[n + 1] = a[n - 1] - (2.0 * n as f64 / t) * a[n];
        }
        return a;
    }

    // Backward ratios r_n = I_n / I_(n-1) avoid both Miller rescaling
    // and division by t. Accumulate the relative one-sided tail alongside
    // them. I_0 + 2 sum I_n = exp(t) fixes the absolute scale.
    let start = 24 + (10.0 * t.sqrt()).ceil() as usize;
    let mut ratio = 0.0;
    let mut tail = 0.0;
    for n in (1..=start).rev() {
        ratio = t / (2.0 * n as f64 + t * ratio);
        tail = ratio * (1.0 + tail);
        if n <= MAX_ORDER {
            a[n] = ratio;
        }
    }
    a[0] = 1.0 / (1.0 + 2.0 * tail);
    for n in 1..=MAX_ORDER.min(start) {
        a[n] = a[n - 1] * a[n];
    }
    a
}
