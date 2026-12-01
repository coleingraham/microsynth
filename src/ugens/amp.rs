//! Guitar, bass and keyboard amplification: four composable stages.
//!
//! - [`TubeStage`] (`tubeStage`): one triode gain stage, an anti-aliased
//!   asymmetric soft clipper between a coupling high-pass, a cathode shelf
//!   and a plate low-pass, with a grid-conduction bias shift.
//! - [`ToneStack`] (`toneStack`): the passive three-knob tone stack, the
//!   exact third-order transfer function of its netlist (Yeh & Smith 2006).
//! - [`PowerAmp`] (`powerAmp`): the output stage: push-pull to
//!   single-ended clipping, crossover, supply sag, output-transformer
//!   low-frequency saturation, the speaker's resonance and presence, and a
//!   bias tremolo.
//! - [`Cabinet`] (`cabinet`): a parametric speaker and cabinet, a cascade of
//!   biquads fitted to five design curves.
//!
//! An amplifier is a chain of these, e.g.
//! `cabinet (powerAmp (toneStack (tubeStage sig 12.0) 0.5 0.5 0.6) 6.0) 1.0`.
//!
//! # Shared rules
//!
//! - Every stage keeps its state per channel (`[ChannelState; 2]`); a third
//!   or later channel runs on channel 1's state, as the delay-line kinds do.
//! - Every filter state, coefficient and nonlinear computation is `f64`;
//!   the signal is converted from and back to `f32` at the ports.
//! - Scalar parameters are read once per block, at the block's first sample
//!   on channel 0; `tubeStage`'s and `powerAmp`'s `drive` are audio-rate.
//! - A non-finite input sample reads as 0, a non-finite parameter as its
//!   default.
//! - At the end of each block every `f64` filter or envelope state with
//!   |s| < 1e-30 is flushed to 0 (the tone stack zeroes its three states
//!   together under 1e-20), and a channel whose state has gone
//!   non-finite is reset to rest.
//! - Zero input gives exactly zero output.
//!
//! # Oversampling
//!
//! The two nonlinear stages run their nonlinearity at `L` times the sample
//! rate (`os` port, `L` ∈ {1, 2, 4, 8}, default 4) through a polyphase FIR:
//!
//! ```text
//! h[n] = sinc(2·fc·(n − 12L)) · kaiser(n; N, β = 8),   N = 24L + 1,   fc = 0.45 / L
//! ```
//!
//! normalised to Σh = 1. Up: zero-stuff, × `L`, filter (about 24 taps per
//! phase). Down: filter and keep every `L`-th sample (`N` taps per base
//! sample). Each filter is linear-phase with a delay of 12 base samples, so
//! an up/down pair delays the signal by exactly **24 base samples**
//! ([`AMP_OS_LATENCY`]). `L` = 1 bypasses both filters (no latency, the
//! naive path). The filter is down 0.8 dB at 0.4·fs and −6 dB at 0.45·fs,
//! and at least −63 dB from 0.55·fs (−80 dB from 0.6·fs): the up/down pair
//! is flat within 0.02 dB to 0.35·fs (16.8 kHz at 48 kHz) and −1.6 dB at
//! 0.4·fs.
//!
//! # Antiderivative antialiasing (ADAA)
//!
//! Each memoryless nonlinearity `f` with antiderivative `F` runs as its
//! first-order ADAA form at the oversampled rate (Parker, Zavalishin & Le
//! Bivic, DAFx-16):
//!
//! ```text
//! y = (F(u) − F(u₁)) / (u − u₁)      if |u − u₁| > 1e-9 · max(1, |u|)
//! y = f((u + u₁) / 2)                 otherwise
//! ```
//!
//! It adds half an oversampled sample of delay (0.125 base samples at
//! `L` = 4), which is ignored. With 4× oversampling it brings the alias
//! products of a 2.5 kHz partial driven 26 dB into the clipper below
//! −75 dB (`softClip`, the naive path, leaves them near −20 dB).
//!
//! The asymmetric soft clipper, limits `Lp`, `Ln` > 0:
//!
//! ```text
//! f(u) = Lp·tanh(u/Lp) (u ≥ 0),  Ln·tanh(u/Ln) (u < 0)      slope 1 and curvature 0 at 0
//! F(u) = Lp²·lncosh(u/Lp),       Ln²·lncosh(u/Ln)           lncosh x = |x| + ln1p(e^(−2|x|)) − ln 2
//! ```
//!
//! The crossover pre-shaper, depth `k`, width `w`:
//! `c(v) = v − k·w·tanh(v/w)`, `C(v) = v²/2 − k·w²·lncosh(v/w)`.
//!
//! # Grey-box constants
//!
//! The constants below marked "engineering choice" (the grid-conduction
//! threshold and attack, the sag law, the crossover width, the transformer
//! split) are design starting points, not fitted values; they are kept as
//! named constants so they can be tuned by ear.
//!
//! # Latency and dry blending
//!
//! An oversampled stage delays its signal by 24 base samples (0.5 ms at
//! 48 kHz). A chain's outer dry/wet crossfade with the undelayed input would
//! comb-filter, so amplifier stages run fully wet; `tubeStage` has its own
//! latency-matched `mix`.

use crate::buffer::{AudioBuffer, channel_wrapped, read_input, require_input};
use crate::context::ProcessContext;
use crate::node::UGen;
use alloc::vec::Vec;
use core::f64::consts::{LN_2, PI, TAU};

// ------------------------------------------------------------------ constants

/// Base samples of delay of one oversampled stage (`os` > 1): its up and
/// down filters each delay the signal by 12 base samples.
pub const AMP_OS_LATENCY: usize = 24;

/// Taps per side of the oversampling prototype, in base samples.
const OS_HALF: usize = 12;
/// Taps per up-sampling phase, the longest (`2·OS_HALF + 1`).
const UP_LEN: usize = 2 * OS_HALF + 1;
/// The largest oversampling factor.
const OS_MAX: usize = 8;
/// Kaiser window shape of the oversampling prototype.
const OS_KAISER_BETA: f64 = 8.0;
/// Prototype cutoff, cycles per base sample.
const OS_CUTOFF: f64 = 0.45;

/// The ADAA difference quotient is used when |u − u₁| exceeds this times
/// max(1, |u|); below it, the midpoint value.
const ADAA_EPS: f64 = 1e-9;

/// States below this magnitude are flushed to 0 at the end of each block.
const FLUSH: f64 = 1e-30;

/// The tone stack's three states are zeroed together once all are below this.
const TONE_STACK_FLUSH: f64 = 1e-20;

/// Low-pass corners and plate filters stay below this fraction of fs.
const NYQ_CAP: f64 = 0.45;

// tubeStage
/// `asym` moves the clipper's limits apart: `Lp = 1 − 0.6·asym`,
/// `Ln = 1 + 0.6·asym`.
const TUBE_ASYM_SPREAD: f64 = 0.6;
/// Grid conduction starts at this share of the positive limit above the
/// operating point (engineering choice).
const GRID_THRESHOLD: f64 = 0.5;
/// Attack time constant of the grid-conduction bias shift, s (engineering
/// choice).
const GRID_ATTACK_S: f64 = 0.002;
/// The bias shift is clamped to `GRID_SHIFT_MIN ..= 0`.
const GRID_SHIFT_MIN: f64 = -2.0;
/// Corner of the plate's output coupling capacitor, a one-pole high-pass
/// on the wet path, Hz (engineering choice: −0.25 dB at 41 Hz, the low E of
/// a bass; it removes the DC the asymmetric curve rectifies, with a 16 ms
/// time constant).
const OUT_COUPLING_HZ: f64 = 10.0;

// powerAmp
/// Attack time constant of the supply-sag envelope, s (engineering choice).
const SAG_ATTACK_S: f64 = 0.010;
/// Sag gain law: `gs = 1 / (1 + SAG_GAIN·sag·e)` (engineering choice).
const SAG_GAIN: f64 = 2.0;
/// Sag limit law: `Ls = 1 − SAG_LIMIT·sag·min(e, 1)` (engineering choice).
const SAG_LIMIT: f64 = 0.3;
/// The crossover depth is `XOVER_DEPTH · xover`.
const XOVER_DEPTH: f64 = 0.9;
/// Width of the crossover region (engineering choice).
const XOVER_WIDTH: f64 = 0.05;
/// `asym` offsets the power clipper's operating point by this times `asym`.
const POWER_ASYM_BIAS: f64 = 0.4;
/// `asym` lowers the positive limit by this times `asym`.
const POWER_ASYM_LIMIT: f64 = 0.5;
/// The transformer saturates the band below this frequency, Hz
/// (engineering choice).
const XFMR_SPLIT_HZ: f64 = 100.0;
/// The transformer's low-frequency limit is `max(XFMR_BASE − xfmr, XFMR_MIN)`.
const XFMR_BASE: f64 = 1.2;
const XFMR_MIN: f64 = 0.2;
/// The transformer's band limits: 2nd-order high-pass and 1st-order
/// low-pass.
const XFMR_HPF_HZ: f64 = 35.0;
const XFMR_HPF_Q: f64 = 0.6;
const XFMR_LPF_HZ: f64 = 18000.0;
/// Q of the speaker-resonance bump.
const RESONANCE_Q: f64 = 1.8;
/// Corner of the presence shelf, Hz.
const PRESENCE_HZ: f64 = 3500.0;

// cabinet
/// Corner of the cabinet's `bright` high shelf, Hz.
const CAB_BRIGHT_HZ: f64 = 2000.0;
/// Corner of the cabinet's `low` low shelf, Hz.
const CAB_LOW_HZ: f64 = 120.0;
/// Most biquad sections in one voicing.
const CAB_MAX_SECTIONS: usize = 8;

// ------------------------------------------------------------------ helpers

#[inline]
fn finite_or(x: f32, default: f32) -> f64 {
    if x.is_finite() {
        x as f64
    } else {
        default as f64
    }
}

/// Read a block-rate parameter: the first sample of channel 0, the default
/// if unconnected or non-finite, clamped to `lo ..= hi`.
#[inline]
fn block_param(buf: Option<&AudioBuffer>, default: f32, lo: f64, hi: f64) -> f64 {
    finite_or(read_input(buf, 0, 0, default), default).clamp(lo, hi)
}

#[inline]
fn db_to_gain(db: f64) -> f64 {
    libm_pow10(db / 20.0)
}

#[inline]
fn libm_pow10(x: f64) -> f64 {
    (x * core::f64::consts::LN_10).exp()
}

#[inline]
fn flush(v: f64) -> f64 {
    if v.abs() < FLUSH { 0.0 } else { v }
}

/// `ln cosh x`, overflow-safe.
#[inline]
fn lncosh(x: f64) -> f64 {
    let a = x.abs();
    a + (-2.0 * a).exp().ln_1p() - LN_2
}

/// Zeroth-order modified Bessel function of the first kind (power series).
fn bessel_i0(x: f64) -> f64 {
    let q = 0.25 * x * x;
    let mut term = 1.0;
    let mut sum = 1.0;
    let mut k = 1.0;
    while term > 1e-17 * sum {
        term *= q / (k * k);
        sum += term;
        k += 1.0;
    }
    sum
}

#[inline]
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let px = PI * x;
        px.sin() / px
    }
}

/// Round a requested oversampling factor down to 1, 2, 4 or 8.
fn os_factor(x: f64) -> usize {
    if x >= 8.0 {
        8
    } else if x >= 4.0 {
        4
    } else if x >= 2.0 {
        2
    } else {
        1
    }
}

/// Dot product with four independent accumulators (the FIR filters' inner
/// loop: one serial sum would be bound by the add latency).
#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0.0f64; 4];
    let (ca, cb) = (a.chunks_exact(4), b.chunks_exact(4));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) {
        acc[0] += x[0] * y[0];
        acc[1] += x[1] * y[1];
        acc[2] += x[2] * y[2];
        acc[3] += x[3] * y[3];
    }
    let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

// ---------------------------------------------------------- the oversampler

/// The polyphase prototype for one factor `L`, shared by both channels.
struct OsKernel {
    l: usize,
    /// The prototype, `24L + 1` taps (empty for `L` = 1).
    h: Vec<f64>,
    /// Up-sampling phases: `poly[p·UP_LEN + j] = L·h[p + j·L]` (0 past the end).
    poly: Vec<f64>,
}

impl OsKernel {
    fn new() -> Self {
        OsKernel {
            l: 1,
            h: Vec::new(),
            poly: Vec::new(),
        }
    }

    /// Allocate for the largest factor (call from `init`).
    fn reserve(&mut self) {
        self.h = Vec::with_capacity(2 * OS_HALF * OS_MAX + 1);
        self.poly = Vec::with_capacity(OS_MAX * UP_LEN);
    }

    /// Compute the prototype for factor `l` (within the reserved capacity:
    /// no allocation).
    fn set(&mut self, l: usize) {
        self.l = l;
        self.h.clear();
        self.poly.clear();
        if l == 1 {
            return;
        }
        let n = 2 * OS_HALF * l + 1;
        let fc = OS_CUTOFF / l as f64;
        let mid = (OS_HALF * l) as f64;
        let i0b = bessel_i0(OS_KAISER_BETA);
        let mut sum = 0.0;
        for i in 0..n {
            let r = (i as f64 - mid) / mid;
            let w = bessel_i0(OS_KAISER_BETA * (1.0 - r * r).max(0.0).sqrt()) / i0b;
            let v = sinc(2.0 * fc * (i as f64 - mid)) * w;
            self.h.push(v);
            sum += v;
        }
        for v in &mut self.h {
            *v /= sum;
        }
        let lf = l as f64;
        for p in 0..l {
            for j in 0..UP_LEN {
                let k = p + j * l;
                self.poly.push(if k < n { self.h[k] * lf } else { 0.0 });
            }
        }
    }
}

/// One channel's oversampler histories, as doubled rings (each value is
/// written twice, so every read is one contiguous slice).
struct OsChan {
    /// The last `UP_LEN` base-rate inputs, newest at `up_pos`.
    up: Vec<f64>,
    up_pos: usize,
    /// The last `25·L` oversampled values, newest at `down_pos`.
    down: Vec<f64>,
    down_pos: usize,
}

impl OsChan {
    fn new() -> Self {
        OsChan {
            up: Vec::new(),
            up_pos: 0,
            down: Vec::new(),
            down_pos: 0,
        }
    }

    fn alloc(&mut self) {
        self.up = alloc::vec![0.0; 2 * UP_LEN];
        self.down = alloc::vec![0.0; 2 * UP_LEN * OS_MAX];
        self.clear();
    }

    fn clear(&mut self) {
        self.up.fill(0.0);
        self.down.fill(0.0);
        self.up_pos = 0;
        self.down_pos = 0;
    }

    #[inline]
    fn push_up(&mut self, x: f64) {
        self.up_pos = if self.up_pos == 0 {
            UP_LEN - 1
        } else {
            self.up_pos - 1
        };
        self.up[self.up_pos] = x;
        self.up[self.up_pos + UP_LEN] = x;
    }

    /// Up-sampled value of phase `p` of the newest base sample.
    #[inline]
    fn up_phase(&self, k: &OsKernel, p: usize) -> f64 {
        dot(
            &k.poly[p * UP_LEN..(p + 1) * UP_LEN],
            &self.up[self.up_pos..self.up_pos + UP_LEN],
        )
    }

    #[inline]
    fn push_down(&mut self, k: &OsKernel, v: f64) {
        let m = UP_LEN * k.l;
        self.down_pos = if self.down_pos == 0 {
            m - 1
        } else {
            self.down_pos - 1
        };
        self.down[self.down_pos] = v;
        self.down[self.down_pos + m] = v;
    }

    /// The down-sampled output once all `L` phases of a base sample are
    /// pushed: `Σ h[k]·v[nL − k]`.
    #[inline]
    fn down_out(&self, k: &OsKernel) -> f64 {
        let start = self.down_pos + (k.l - 1);
        dot(&k.h, &self.down[start..start + k.h.len()])
    }
}

// --------------------------------------------------------------- ADAA forms

/// A memoryless curve with its antiderivative.
trait Shaper: Copy + PartialEq {
    fn f(&self, u: f64) -> f64;
    fn big_f(&self, u: f64) -> f64;
}

/// The asymmetric soft clipper (limits `lp`, `ln` > 0).
#[derive(Clone, Copy, PartialEq, Debug)]
struct Clipper {
    lp: f64,
    ln: f64,
}

impl Shaper for Clipper {
    #[inline]
    fn f(&self, u: f64) -> f64 {
        if u >= 0.0 {
            self.lp * (u / self.lp).tanh()
        } else {
            self.ln * (u / self.ln).tanh()
        }
    }
    #[inline]
    fn big_f(&self, u: f64) -> f64 {
        if u >= 0.0 {
            self.lp * self.lp * lncosh(u / self.lp)
        } else {
            self.ln * self.ln * lncosh(u / self.ln)
        }
    }
}

/// The crossover pre-shaper (depth `k`, width `w`).
#[derive(Clone, Copy, PartialEq, Debug)]
struct Crossover {
    k: f64,
    w: f64,
}

impl Shaper for Crossover {
    #[inline]
    fn f(&self, v: f64) -> f64 {
        v - self.k * self.w * (v / self.w).tanh()
    }
    #[inline]
    fn big_f(&self, v: f64) -> f64 {
        0.5 * v * v - self.k * self.w * self.w * lncosh(v / self.w)
    }
}

/// First-order ADAA state: the previous input and its antiderivative under
/// the curve it was computed with. While its shaper is bypassed the state
/// tracks the input (`track`), so re-enabling it starts from the signal.
#[derive(Clone, Copy)]
struct Adaa<S: Shaper> {
    shape: S,
    u1: f64,
    f1: f64,
    /// `f1` is not `F(u1)` yet (tracked while bypassed): computed on the
    /// next `process`.
    stale: bool,
}

impl<S: Shaper> Adaa<S> {
    fn at_rest(shape: S, u0: f64) -> Self {
        Adaa {
            shape,
            u1: u0,
            f1: shape.big_f(u0),
            stale: false,
        }
    }

    /// Switch to a new curve; the stored antiderivative is recomputed so the
    /// next difference quotient uses one curve.
    #[inline]
    fn set_shape(&mut self, shape: S) {
        if shape != self.shape {
            self.shape = shape;
            if !self.stale {
                self.f1 = shape.big_f(self.u1);
            }
        }
    }

    /// Follow the input while the shaper is bypassed (cheap: the
    /// antiderivative is computed once, when the shaper is used again).
    #[inline]
    fn track(&mut self, u: f64) {
        self.u1 = u;
        self.stale = true;
    }

    #[inline]
    fn process(&mut self, u: f64, adaa: bool) -> f64 {
        if !adaa {
            self.track(u);
            return self.shape.f(u);
        }
        if self.stale {
            self.f1 = self.shape.big_f(self.u1);
            self.stale = false;
        }
        let fu = self.shape.big_f(u);
        let d = u - self.u1;
        let y = if d.abs() > ADAA_EPS * u.abs().max(1.0) {
            (fu - self.f1) / d
        } else {
            self.shape.f(0.5 * (u + self.u1))
        };
        self.u1 = u;
        self.f1 = fu;
        y
    }

    fn is_finite(&self) -> bool {
        self.u1.is_finite() && self.f1.is_finite()
    }
}

// ----------------------------------------------------------- linear sections

/// A one-pole coefficient `a = exp(−2π·fc/fs)`.
#[inline]
fn one_pole_a(fc: f64, fs: f64) -> f64 {
    (-TAU * fc / fs).exp()
}

/// First-order low-cut shelf (cathode bypass), bilinear with prewarp:
/// `H(s) = (s + ω0·G)/(s + ω0)`, `G = 10^(−depth/20)`. Returns
/// `(b0, b1, a1)` for `y = b0·x + b1·x1 − a1·y1`, or `None` for `fc` = 0.
fn cathode_shelf(fc: f64, depth_db: f64, fs: f64) -> Option<(f64, f64, f64)> {
    if fc <= 0.0 {
        return None;
    }
    let g = db_to_gain(-depth_db);
    let k = (PI * fc / fs).tan();
    let n = 1.0 + k;
    Some(((1.0 + g * k) / n, (g * k - 1.0) / n, (k - 1.0) / n))
}

/// A biquad in `f64`, normalised (`a0` = 1).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Bq {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl Bq {
    const IDENTITY: Bq = Bq {
        b0: 1.0,
        b1: 0.0,
        b2: 0.0,
        a1: 0.0,
        a2: 0.0,
    };

    fn norm(b0: f64, b1: f64, b2: f64, a0: f64, a1: f64, a2: f64) -> Bq {
        Bq {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: a1 / a0,
            a2: a2 / a0,
        }
    }

    fn params(f: f64, q: f64, fs: f64) -> (f64, f64) {
        let w0 = TAU * f / fs;
        (w0.cos(), w0.sin() / (2.0 * q))
    }

    /// RBJ low-pass.
    fn lpf(f: f64, q: f64, fs: f64) -> Bq {
        let (c, al) = Bq::params(f, q, fs);
        let b1 = 1.0 - c;
        Bq::norm(0.5 * b1, b1, 0.5 * b1, 1.0 + al, -2.0 * c, 1.0 - al)
    }

    /// RBJ high-pass.
    fn hpf(f: f64, q: f64, fs: f64) -> Bq {
        let (c, al) = Bq::params(f, q, fs);
        let b1 = -(1.0 + c);
        Bq::norm(-0.5 * b1, b1, -0.5 * b1, 1.0 + al, -2.0 * c, 1.0 - al)
    }

    /// RBJ peaking EQ.
    fn peak(f: f64, q: f64, db: f64, fs: f64) -> Bq {
        let (c, al) = Bq::params(f, q, fs);
        let a = libm_pow10(db / 40.0);
        Bq::norm(
            1.0 + al * a,
            -2.0 * c,
            1.0 - al * a,
            1.0 + al / a,
            -2.0 * c,
            1.0 - al / a,
        )
    }

    /// RBJ low shelf, slope S = 1.
    fn low_shelf(f: f64, db: f64, fs: f64) -> Bq {
        let (c, al) = Bq::params(f, core::f64::consts::FRAC_1_SQRT_2, fs);
        let a = libm_pow10(db / 40.0);
        let t = 2.0 * a.sqrt() * al;
        Bq::norm(
            a * ((a + 1.0) - (a - 1.0) * c + t),
            2.0 * a * ((a - 1.0) - (a + 1.0) * c),
            a * ((a + 1.0) - (a - 1.0) * c - t),
            (a + 1.0) + (a - 1.0) * c + t,
            -2.0 * ((a - 1.0) + (a + 1.0) * c),
            (a + 1.0) + (a - 1.0) * c - t,
        )
    }

    /// RBJ high shelf, slope S = 1.
    fn high_shelf(f: f64, db: f64, fs: f64) -> Bq {
        let (c, al) = Bq::params(f, core::f64::consts::FRAC_1_SQRT_2, fs);
        let a = libm_pow10(db / 40.0);
        let t = 2.0 * a.sqrt() * al;
        Bq::norm(
            a * ((a + 1.0) + (a - 1.0) * c + t),
            -2.0 * a * ((a - 1.0) + (a + 1.0) * c),
            a * ((a + 1.0) + (a - 1.0) * c - t),
            (a + 1.0) - (a - 1.0) * c + t,
            2.0 * ((a - 1.0) - (a + 1.0) * c),
            (a + 1.0) - (a - 1.0) * c - t,
        )
    }

    /// |H(e^{jω})| at frequency `f`.
    fn mag(&self, f: f64, fs: f64) -> f64 {
        let w = TAU * f / fs;
        let (c1, s1, c2, s2) = (w.cos(), w.sin(), (2.0 * w).cos(), (2.0 * w).sin());
        let nr = self.b0 + self.b1 * c1 + self.b2 * c2;
        let ni = -(self.b1 * s1 + self.b2 * s2);
        let dr = 1.0 + self.a1 * c1 + self.a2 * c2;
        let di = -(self.a1 * s1 + self.a2 * s2);
        ((nr * nr + ni * ni) / (dr * dr + di * di)).sqrt()
    }

    /// One sample, transposed direct form II.
    #[inline]
    fn run(&self, s: &mut BqState, x: f64) -> f64 {
        let y = self.b0 * x + s.z1;
        s.z1 = self.b1 * x - self.a1 * y + s.z2;
        s.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

#[derive(Clone, Copy, Default, Debug)]
struct BqState {
    z1: f64,
    z2: f64,
}

impl BqState {
    fn flush(&mut self) {
        self.z1 = flush(self.z1);
        self.z2 = flush(self.z2);
    }
    fn is_finite(&self) -> bool {
        self.z1.is_finite() && self.z2.is_finite()
    }
}

// ================================================================ tubeStage

const TUBE_DRIVE: f32 = 12.0;
const TUBE_BIAS: f32 = 0.2;
const TUBE_ASYM: f32 = 0.2;
const TUBE_HPF: f32 = 20.0;
const TUBE_LPF: f32 = 12000.0;
const TUBE_CATHODE: f32 = 0.0;
const TUBE_CATHODE_DB: f32 = 6.0;
const TUBE_BLOCK: f32 = 0.2;
const TUBE_RECOVER: f32 = 0.06;
const TUBE_LEVEL: f32 = 0.0;
const TUBE_MIX: f32 = 1.0;
const AMP_OS: f32 = 4.0;

/// One triode gain stage: an oversampled, antialiased asymmetric soft
/// clipper between a coupling high-pass, a cathode shelf and a plate
/// low-pass, with a grid-conduction bias shift ("blocking").
///
/// Per base sample and channel:
///
/// ```text
/// x → coupling HPF(hpf) → cathode shelf(cathode, cathodeDb) → × g_in → up ×L
///   → per oversampled sample:  u = v + b0 + b;   y = ADAA_f(u) − f(b0 + b);   update b
///   → down → plate LPF(lpf) → output coupling HPF (10 Hz) → × g_out
///   → out = mix·out + (1 − mix)·x_delayed
/// ```
///
/// - `g_in = 10^(drive/20)`, `g_out = 10^(level/20)`.
/// - Limits `Lp = 1 − 0.6·asym`, `Ln = 1 + 0.6·asym`.
/// - `b0 = bias` is the static operating point: it adds a quadratic term,
///   so the second harmonic grows with level. Subtracting `f(b0 + b)`, the
///   static output at the current operating point, removes the static
///   offset exactly: silence in gives silence out at any bias shift.
/// - Grid conduction, a state `b` per channel at the oversampled rate
///   `fs_os = L·fs`:
///
///   ```text
///   θ = 0.5·Lp,  e = max(u − b0 − θ, 0)
///   b ← b − block·(1 − exp(−1/(0.002·fs_os)))·e     (attack 2 ms)
///   b ← b · exp(−1/(recover·fs_os))                  (recovery)
///   b ← clamp(b, −2, 0)
///   ```
///
///   A loud onset pushes the operating point down: the stage grows more
///   asymmetric, then recovers. Subtracting `f(b0 + b)` also removes the
///   plate voltage's slow swing that comes with the shift. That is a
///   deliberate simplification: a real coupling capacitor would pass that
///   swing as a low-frequency thump (attack 2 ms, release `recover`), which
///   this model leaves out so the stage ends a note cleanly.
/// - Output coupling: a one-pole high-pass at 10 Hz after the plate
///   low-pass, on the wet path only, removes the DC the asymmetric curve
///   rectifies from a signal (its time constant is 16 ms), so the stage
///   ends a note with no DC left on its output.
/// - `x_delayed` is the input delayed by the oversampler's latency, exactly
///   24 base samples for `os` > 1 and none for `os` 1, so `mix` blends
///   without combing. The high-pass and shelf are not on the dry path.
///
/// One-pole sections: low-pass `y ← y + (1 − a)(x − y)`, high-pass
/// `y[n] = a·(y[n−1] + x[n] − x[n−1])`, `a = exp(−2π·fc/fs)`. Cathode shelf:
/// `H(s) = (s + ω0·G)/(s + ω0)`, `G = 10^(−cathodeDb/20)` (gain `G` at DC, 1
/// at high frequency), bilinear with prewarp; `cathode` 0 bypasses it (a
/// fully bypassed cathode). While bypassed the shelf's states follow its
/// input, so switching it back on starts from the signal, not from stale
/// values.
///
/// | port | meaning | default | range (clamped) | read |
/// |---|---|---|---|---|
/// | `in` | signal | — | — | audio |
/// | `drive` | input gain, dB | 12 | −24 … 48 | every sample |
/// | `bias` | operating point `b0` | 0.2 | −0.9 … 0.9 | block |
/// | `asym` | limit asymmetry | 0.2 | 0 … 0.8 | block |
/// | `hpf` | coupling high-pass, Hz | 20 | 5 … 2000 | block |
/// | `lpf` | plate low-pass, Hz | 12000 | min(500, 0.45·fs) … 0.45·fs | block |
/// | `cathode` | shelf corner, Hz (0 = bypass) | 0 | 0 … min(2000, 0.45·fs) | block |
/// | `cathodeDb` | shelf depth, dB | 6 | 0 … 18 | block |
/// | `block` | grid-conduction amount | 0.2 | 0 … 1 | block |
/// | `recover` | bias recovery τ, s | 0.06 | 0.005 … 1 | block |
/// | `level` | output gain, dB | 0 | −48 … 24 | block |
/// | `mix` | wet share (the dry share is latency-matched) | 1 | 0 … 1 | block |
/// | `os` | oversampling factor, rounded down to 1, 2, 4 or 8 | 4 | 1 … 8 | first block only |
///
/// `drive` is read every base sample and held across the oversampled
/// sub-samples, so a score can ride it. `os` is fixed at the first block the
/// node processes: the filter length and the latency depend on it, and a
/// later change is ignored.
///
/// **State per channel:** the high-pass and shelf (x1, y1), the plate
/// low-pass, the output coupling (x1, y1), the ADAA state, `b`, the oversampler rings and a 24-sample dry
/// ring. **Memory:** about 3.9 kB per channel (rings sized for `os` 8 at
/// `init`) plus 3.2 kB of shared filter taps, 11 kB per node; nothing
/// allocates while rendering.
pub struct TubeStage {
    sample_rate: f64,
    kernel: OsKernel,
    os_fixed: bool,
    chans: [TubeChan; 2],
    #[cfg(test)]
    adaa_off: bool,
}

struct TubeChan {
    os: OsChan,
    dry: Vec<f32>,
    dry_pos: usize,
    hp_x1: f64,
    hp_y1: f64,
    sh_x1: f64,
    sh_y1: f64,
    lp: f64,
    oc_x1: f64,
    oc_y1: f64,
    clip: Adaa<Clipper>,
    b: f64,
    drive_db: f64,
    g_in: f64,
}

impl TubeChan {
    fn new() -> Self {
        TubeChan {
            os: OsChan::new(),
            dry: Vec::new(),
            dry_pos: 0,
            hp_x1: 0.0,
            hp_y1: 0.0,
            sh_x1: 0.0,
            sh_y1: 0.0,
            lp: 0.0,
            oc_x1: 0.0,
            oc_y1: 0.0,
            clip: Adaa::at_rest(Clipper { lp: 1.0, ln: 1.0 }, 0.0),
            b: 0.0,
            drive_db: f64::NAN,
            g_in: 1.0,
        }
    }

    /// Back to rest at operating point `b0` on curve `shape`.
    fn rest(&mut self, shape: Clipper, b0: f64) {
        self.os.clear();
        self.dry.fill(0.0);
        self.dry_pos = 0;
        self.hp_x1 = 0.0;
        self.hp_y1 = 0.0;
        self.sh_x1 = 0.0;
        self.sh_y1 = 0.0;
        self.lp = 0.0;
        self.oc_x1 = 0.0;
        self.oc_y1 = 0.0;
        self.clip = Adaa::at_rest(shape, b0);
        self.b = 0.0;
    }

    fn is_finite(&self) -> bool {
        [
            self.hp_x1, self.hp_y1, self.sh_x1, self.sh_y1, self.lp, self.oc_x1, self.oc_y1, self.b,
        ]
        .iter()
        .all(|v| v.is_finite())
            && self.clip.is_finite()
    }
}

impl Default for TubeStage {
    fn default() -> Self {
        Self::new()
    }
}

impl TubeStage {
    pub fn new() -> Self {
        TubeStage {
            sample_rate: 44100.0,
            kernel: OsKernel::new(),
            os_fixed: false,
            chans: [TubeChan::new(), TubeChan::new()],
            #[cfg(test)]
            adaa_off: false,
        }
    }

    /// The oversampling factor in use (1 until the first block).
    pub fn os_factor(&self) -> usize {
        self.kernel.l
    }

    #[cfg(test)]
    fn adaa_enabled(&self) -> bool {
        !self.adaa_off
    }
    #[cfg(not(test))]
    #[inline]
    fn adaa_enabled(&self) -> bool {
        true
    }

    /// The grid-conduction bias shift `b` of channel `ch`.
    #[cfg(test)]
    pub(crate) fn bias_shift(&self, ch: usize) -> f64 {
        self.chans[ch].b
    }
}

impl UGen for TubeStage {
    ugen_spec!(
        "TubeStage",
        category = Effect,
        inputs = ["in"],
        optional_inputs = [
            "drive",
            "bias",
            "asym",
            "hpf",
            "lpf",
            "cathode",
            "cathodeDb",
            "block",
            "recover",
            "level",
            "mix",
            "os"
        ],
        outputs = ["out"]
    );

    fn init(&mut self, context: &ProcessContext) {
        self.sample_rate = context.sample_rate as f64;
        self.kernel.reserve();
        self.os_fixed = false;
        for c in &mut self.chans {
            c.os.alloc();
            c.dry = alloc::vec![0.0; AMP_OS_LATENCY];
            c.rest(Clipper { lp: 1.0, ln: 1.0 }, 0.0);
        }
    }

    fn reset(&mut self) {
        self.os_fixed = false;
        for c in &mut self.chans {
            c.rest(Clipper { lp: 1.0, ln: 1.0 }, 0.0);
            c.drive_db = f64::NAN;
        }
    }

    fn process(
        &mut self,
        _context: &ProcessContext,
        inputs: &[Option<&AudioBuffer>],
        output: &mut AudioBuffer,
    ) {
        let in_buf = require_input(inputs, 0, self.spec().name, "in");
        if self.chans[0].dry.is_empty() {
            return;
        }
        let port = |k: usize| inputs.get(k).copied().flatten();
        let fs = self.sample_rate;
        let top = NYQ_CAP * fs;

        // Per-block parameters (first sample of channel 0).
        let bias = block_param(port(2), TUBE_BIAS, -0.9, 0.9);
        let asym = block_param(port(3), TUBE_ASYM, 0.0, 0.8);
        let hpf = block_param(port(4), TUBE_HPF, 5.0, 2000.0);
        let lpf = block_param(port(5), TUBE_LPF, 500.0f64.min(top), top);
        let cathode = block_param(port(6), TUBE_CATHODE, 0.0, 2000.0f64.min(top));
        let cathode_db = block_param(port(7), TUBE_CATHODE_DB, 0.0, 18.0);
        let block = block_param(port(8), TUBE_BLOCK, 0.0, 1.0);
        let recover = block_param(port(9), TUBE_RECOVER, 0.005, 1.0);
        let g_out = db_to_gain(block_param(port(10), TUBE_LEVEL, -48.0, 24.0));
        let mix = block_param(port(11), TUBE_MIX, 0.0, 1.0);

        let shape = Clipper {
            lp: 1.0 - TUBE_ASYM_SPREAD * asym,
            ln: 1.0 + TUBE_ASYM_SPREAD * asym,
        };
        if !self.os_fixed {
            let l = os_factor(block_param(port(12), AMP_OS, 1.0, 8.0));
            self.kernel.set(l);
            self.os_fixed = true;
            for c in &mut self.chans {
                c.rest(shape, bias);
            }
        }
        let l = self.kernel.l;
        let fs_os = fs * l as f64;
        let hp_a = one_pole_a(hpf, fs);
        let lp_a = one_pole_a(lpf, fs);
        let oc_a = one_pole_a(OUT_COUPLING_HZ, fs);
        let shelf = cathode_shelf(cathode, cathode_db, fs);
        let theta = GRID_THRESHOLD * shape.lp;
        let k_att = block * (1.0 - (-1.0 / (GRID_ATTACK_S * fs_os)).exp());
        let k_rec = (-1.0 / (recover * fs_os)).exp();
        let adaa = self.adaa_enabled();
        let kernel = &self.kernel;
        let drive_buf = port(1);

        // One state per channel: see filters::OnePole's process(). A third
        // or later channel runs on channel 1's.
        for ch in 0..output.num_channels() {
            let st = &mut self.chans[ch.min(1)];
            st.clip.set_shape(shape);
            let in_ch = channel_wrapped(in_buf, ch);
            let out = output.channel_mut(ch).samples_mut();
            for (i, o) in out.iter_mut().enumerate() {
                let xs = in_ch[i];
                let xs = if xs.is_finite() { xs } else { 0.0 };
                let x = xs as f64;
                let dry = if l > 1 {
                    let d = st.dry[st.dry_pos];
                    st.dry[st.dry_pos] = xs;
                    st.dry_pos = (st.dry_pos + 1) % AMP_OS_LATENCY;
                    d as f64
                } else {
                    x
                };

                // coupling high-pass, cathode shelf
                let hp = hp_a * (st.hp_y1 + x - st.hp_x1);
                st.hp_x1 = x;
                st.hp_y1 = hp;
                let sh = match shelf {
                    Some((b0, b1, a1)) => {
                        let y = b0 * hp + b1 * st.sh_x1 - a1 * st.sh_y1;
                        st.sh_x1 = hp;
                        st.sh_y1 = y;
                        y
                    }
                    None => {
                        // follow the input, so a re-enabled shelf starts from it
                        st.sh_x1 = hp;
                        st.sh_y1 = hp;
                        hp
                    }
                };

                let d = finite_or(read_input(drive_buf, ch, i, TUBE_DRIVE), TUBE_DRIVE)
                    .clamp(-24.0, 48.0);
                if d != st.drive_db {
                    st.drive_db = d;
                    st.g_in = db_to_gain(d);
                }
                let v = sh * st.g_in;

                let stage = |v: f64, st_clip: &mut Adaa<Clipper>, b: &mut f64| -> f64 {
                    let u = v + bias + *b;
                    let y = st_clip.process(u, adaa) - shape.f(bias + *b);
                    let e = (u - bias - theta).max(0.0);
                    *b = ((*b - k_att * e) * k_rec).clamp(GRID_SHIFT_MIN, 0.0);
                    y
                };
                let w = if l == 1 {
                    stage(v, &mut st.clip, &mut st.b)
                } else {
                    st.os.push_up(v);
                    for p in 0..l {
                        let vv = st.os.up_phase(kernel, p);
                        let y = stage(vv, &mut st.clip, &mut st.b);
                        st.os.push_down(kernel, y);
                    }
                    st.os.down_out(kernel)
                };

                st.lp += (1.0 - lp_a) * (w - st.lp);
                // output coupling capacitor
                let oc = oc_a * (st.oc_y1 + st.lp - st.oc_x1);
                st.oc_x1 = st.lp;
                st.oc_y1 = oc;
                let y = mix * (oc * g_out) + (1.0 - mix) * dry;
                let y = y as f32;
                *o = if y.is_finite() { y } else { 0.0 };
            }

            st.hp_x1 = flush(st.hp_x1);
            st.hp_y1 = flush(st.hp_y1);
            st.sh_x1 = flush(st.sh_x1);
            st.sh_y1 = flush(st.sh_y1);
            st.lp = flush(st.lp);
            st.oc_x1 = flush(st.oc_x1);
            st.oc_y1 = flush(st.oc_y1);
            st.b = flush(st.b);
            if !st.is_finite() {
                st.rest(shape, bias);
            }
        }
    }
}

// ================================================================ toneStack

/// One tone-stack component set: treble pot R1, bass pot R2, mid pot R3,
/// slope resistor R4, capacitors C1–C3 (ohms, farads).
#[derive(Clone, Copy, Debug)]
pub struct ToneStackParts {
    pub r1: f64,
    pub r2: f64,
    pub r3: f64,
    pub r4: f64,
    pub c1: f64,
    pub c2: f64,
    pub c3: f64,
}

/// The five `toneStack` models (`model` 0–4): `warm`, `forward`, `scoop`,
/// `small`, `modern`. Published component values.
pub const TONE_STACK_MODELS: [ToneStackParts; 5] = [
    // 0 warm
    ToneStackParts {
        r1: 250e3,
        r2: 1e6,
        r3: 25e3,
        r4: 56e3,
        c1: 250e-12,
        c2: 20e-9,
        c3: 20e-9,
    },
    // 1 forward
    ToneStackParts {
        r1: 220e3,
        r2: 1e6,
        r3: 22e3,
        r4: 33e3,
        c1: 470e-12,
        c2: 22e-9,
        c3: 22e-9,
    },
    // 2 scoop
    ToneStackParts {
        r1: 250e3,
        r2: 250e3,
        r3: 10e3,
        r4: 100e3,
        c1: 120e-12,
        c2: 100e-9,
        c3: 47e-9,
    },
    // 3 small
    ToneStackParts {
        r1: 250e3,
        r2: 250e3,
        r3: 4.8e3,
        r4: 100e3,
        c1: 250e-12,
        c2: 100e-9,
        c3: 47e-9,
    },
    // 4 modern
    ToneStackParts {
        r1: 250e3,
        r2: 1e6,
        r3: 25e3,
        r4: 47e3,
        c1: 600e-12,
        c2: 20e-9,
        c3: 20e-9,
    },
];

/// The treble and bass pots' audio taper: `T(k) = (81^k − 1)/80`
/// (`T(0.5)` = 0.1). A modelling choice; the mid pot is linear.
pub fn tone_stack_taper(k: f64) -> f64 {
    ((k * 81f64.ln()).exp() - 1.0) / 80.0
}

/// The analog transfer function `H(s) = (b1 s + b2 s² + b3 s³) /
/// (1 + a1 s + a2 s² + a3 s³)` at knob positions `bass`, `mid`, `treble`
/// (0..1, before the taper), as `([0, b1, b2, b3], [1, a1, a2, a3])`.
pub fn tone_stack_analog(
    p: &ToneStackParts,
    bass: f64,
    mid: f64,
    treble: f64,
) -> ([f64; 4], [f64; 4]) {
    let t = tone_stack_taper(treble);
    let l = tone_stack_taper(bass);
    let m = mid;
    let ToneStackParts {
        r1,
        r2,
        r3,
        r4,
        c1,
        c2,
        c3,
    } = *p;
    let b1 = t * c1 * r1 + m * c3 * r3 + l * (c1 * r2 + c2 * r2) + (c1 * r3 + c2 * r3);
    let b2 = t * (c1 * c2 * r1 * r4 + c1 * c3 * r1 * r4)
        - m * m * (c1 * c3 * r3 * r3 + c2 * c3 * r3 * r3)
        + m * (c1 * c3 * r1 * r3 + c1 * c3 * r3 * r3 + c2 * c3 * r3 * r3)
        + l * (c1 * c2 * r1 * r2 + c1 * c2 * r2 * r4 + c1 * c3 * r2 * r4)
        + l * m * (c1 * c3 * r2 * r3 + c2 * c3 * r2 * r3)
        + (c1 * c2 * r1 * r3 + c1 * c2 * r3 * r4 + c1 * c3 * r3 * r4);
    let c123 = c1 * c2 * c3;
    let b3 = l * m * (c123 * r1 * r2 * r3 + c123 * r2 * r3 * r4)
        - m * m * (c123 * r1 * r3 * r3 + c123 * r3 * r3 * r4)
        + m * (c123 * r1 * r3 * r3 + c123 * r3 * r3 * r4)
        + t * c123 * r1 * r3 * r4
        - t * m * c123 * r1 * r3 * r4
        + t * l * c123 * r1 * r2 * r4;
    let a1 =
        (c1 * r1 + c1 * r3 + c2 * r3 + c2 * r4 + c3 * r4) + m * c3 * r3 + l * (c1 * r2 + c2 * r2);
    let a2 = m * (c1 * c3 * r1 * r3 - c2 * c3 * r3 * r4 + c1 * c3 * r3 * r3 + c2 * c3 * r3 * r3)
        + l * m * (c1 * c3 * r2 * r3 + c2 * c3 * r2 * r3)
        - m * m * (c1 * c3 * r3 * r3 + c2 * c3 * r3 * r3)
        + l * (c1 * c2 * r2 * r4 + c1 * c2 * r1 * r2 + c1 * c3 * r2 * r4 + c2 * c3 * r2 * r4)
        + (c1 * c2 * r1 * r4
            + c1 * c3 * r1 * r4
            + c1 * c2 * r3 * r4
            + c1 * c2 * r1 * r3
            + c1 * c3 * r3 * r4
            + c2 * c3 * r3 * r4);
    let a3 = l * m * (c123 * r1 * r2 * r3 + c123 * r2 * r3 * r4)
        - m * m * (c123 * r1 * r3 * r3 + c123 * r3 * r3 * r4)
        + m * (c123 * r3 * r3 * r4 + c123 * r1 * r3 * r3 - c123 * r1 * r3 * r4)
        + l * c123 * r1 * r2 * r4
        + c123 * r1 * r3 * r4;
    ([0.0, b1, b2, b3], [1.0, a1, a2, a3])
}

/// |H(j·2π·f)| of an analog `(num, den)` in ascending powers of s.
pub fn analog_mag(num: &[f64; 4], den: &[f64; 4], f: f64) -> f64 {
    let w = TAU * f;
    // s^k = (jw)^k: real/imag parts cycle 1, j, −1, −j
    let eval = |c: &[f64; 4]| {
        let re = c[0] - c[2] * w * w;
        let im = c[1] * w - c[3] * w * w * w;
        (re, im)
    };
    let (nr, ni) = eval(num);
    let (dr, di) = eval(den);
    ((nr * nr + ni * ni) / (dr * dr + di * di)).sqrt()
}

/// The fixed per-model makeup: `1 / |H(j·2π·1000)|` at bass = mid = treble
/// = 0.5, so the knobs change the tone, not the loudness, at 1 kHz.
pub fn tone_stack_makeup(model: usize) -> f64 {
    let p = &TONE_STACK_MODELS[model.min(4)];
    let (n, d) = tone_stack_analog(p, 0.5, 0.5, 0.5);
    1.0 / analog_mag(&n, &d, 1000.0)
}

/// Bilinear transform (`c = 2·fs`, no prewarp) of a third-order analog
/// `(num, den)` to normalised digital `(b, a)` with `a[0]` = 1.
fn bilinear3(num: &[f64; 4], den: &[f64; 4], fs: f64) -> ([f64; 4], [f64; 4]) {
    let c = 2.0 * fs;
    let (c2, c3) = (c * c, c * c * c);
    let (b1, b2, b3) = (num[1], num[2], num[3]);
    let (a1, a2, a3) = (den[1], den[2], den[3]);
    let bb = [
        -b1 * c - b2 * c2 - b3 * c3,
        -b1 * c + b2 * c2 + 3.0 * b3 * c3,
        b1 * c + b2 * c2 - 3.0 * b3 * c3,
        b1 * c - b2 * c2 + b3 * c3,
    ];
    let aa = [
        -1.0 - a1 * c - a2 * c2 - a3 * c3,
        -3.0 - a1 * c + a2 * c2 + 3.0 * a3 * c3,
        -3.0 + a1 * c + a2 * c2 - 3.0 * a3 * c3,
        -1.0 + a1 * c - a2 * c2 + a3 * c3,
    ];
    let a0 = aa[0];
    (
        [bb[0] / a0, bb[1] / a0, bb[2] / a0, bb[3] / a0],
        [1.0, aa[1] / a0, aa[2] / a0, aa[3] / a0],
    )
}

/// The passive three-knob tone stack: the third-order transfer function of
/// Yeh & Smith (DAFx-06), discretised with the bilinear transform.
///
/// ```text
/// H(s) = (b1 s + b2 s² + b3 s³) / (1 + a1 s + a2 s² + a3 s³)
/// ```
///
/// with `b1 … a3` polynomials in the pot positions `t = T(treble)`,
/// `l = T(bass)`, `m = mid` and the components (see
/// [`tone_stack_analog`]). It is exactly the transfer function of this
/// netlist: an ideal source at IN; C1 from IN to the top of the treble pot
/// R1, whose wiper is OUT with `t·R1` below it to the pot's bottom end Y;
/// R4 from IN to X; C2 from X to Y; the bass rheostat `l·R2` from Y to Z;
/// the mid pot R3 from Z to ground with its wiper W at `m·R3`; C3 from X
/// to W; OUT unloaded. Treble and bass use the audio taper
/// `T(k) = (81^k − 1)/80` (a modelling choice), mid is linear.
///
/// Discretisation: bilinear with `c = 2·fs` and no prewarp, run as a third-order
/// transposed direct form II in `f64`. The coefficients are recomputed only
/// when a knob or `model` changes; the filter state is kept across a change,
/// so a knob moved mid-note may click. The digital response is `H` at the
/// warped frequency `2fs·tan(πf/fs)`; against the analog response it is
/// within 0.05 dB to 2 kHz at 48 kHz, and the warping grows above that where
/// the response is steep (0.17 dB at 4 kHz and 0.80 dB at 8 kHz for model 0
/// with every knob at 0; 0.22 dB at 8 kHz for model 2 at noon).
///
/// Output = makeup × H × `10^(level/20)`, the makeup a fixed constant per
/// model ([`tone_stack_makeup`]): 0 dB at 1 kHz with the knobs at noon.
///
/// | `model` | name | R1 | R2 | R3 | R4 | C1 | C2 | C3 | makeup |
/// |---|---|---|---|---|---|---|---|---|---|
/// | 0 | `warm` | 250k | 1M | 25k | 56k | 250p | 20n | 20n | +12.45 dB |
/// | 1 | `forward` | 220k | 1M | 22k | 33k | 470p | 22n | 22n | +9.52 dB |
/// | 2 | `scoop` | 250k | 250k | 10k | 100k | 120p | 100n | 47n | +24.33 dB |
/// | 3 | `small` | 250k | 250k | 4.8k | 100k | 250p | 100n | 47n | +26.04 dB |
/// | 4 | `modern` | 250k | 1M | 25k | 47k | 600p | 20n | 20n | +10.23 dB |
///
/// | port | meaning | default | range (clamped) | read |
/// |---|---|---|---|---|
/// | `in` | signal | — | — | audio |
/// | `bass` | bass pot | 0.5 | 0 … 1 | block |
/// | `mid` | mid pot | 0.5 | 0 … 1 | block |
/// | `treble` | treble pot | 0.5 | 0 … 1 | block |
/// | `model` | component set, rounded | 0 | 0 … 4 | block |
/// | `level` | output gain, dB | 0 | −24 … 24 | block |
///
/// **State per channel:** three `f64`, zeroed together once all are under
/// 1e-20 (instead of the per-value 1e-30 flush of the other stages). Linear,
/// no latency.
pub struct ToneStack {
    sample_rate: f64,
    key: Option<(usize, f64, f64, f64)>,
    b: [f64; 4],
    a: [f64; 4],
    makeup: f64,
    chans: [[f64; 3]; 2],
}

impl Default for ToneStack {
    fn default() -> Self {
        Self::new()
    }
}

impl ToneStack {
    pub fn new() -> Self {
        ToneStack {
            sample_rate: 44100.0,
            key: None,
            b: [0.0; 4],
            a: [1.0, 0.0, 0.0, 0.0],
            makeup: 1.0,
            chans: [[0.0; 3]; 2],
        }
    }

    /// The digital coefficients `(b, a)` (normalised, `a[0]` = 1) for one
    /// setting at sample rate `fs`, without the makeup.
    pub fn coefficients(
        model: usize,
        bass: f64,
        mid: f64,
        treble: f64,
        fs: f64,
    ) -> ([f64; 4], [f64; 4]) {
        let (n, d) = tone_stack_analog(&TONE_STACK_MODELS[model.min(4)], bass, mid, treble);
        bilinear3(&n, &d, fs)
    }
}

impl UGen for ToneStack {
    ugen_spec!(
        "ToneStack",
        category = Effect,
        inputs = ["in"],
        optional_inputs = ["bass", "mid", "treble", "model", "level"],
        outputs = ["out"]
    );

    fn init(&mut self, context: &ProcessContext) {
        self.sample_rate = context.sample_rate as f64;
        self.key = None;
        self.chans = [[0.0; 3]; 2];
    }

    fn reset(&mut self) {
        self.key = None;
        self.chans = [[0.0; 3]; 2];
    }

    fn process(
        &mut self,
        _context: &ProcessContext,
        inputs: &[Option<&AudioBuffer>],
        output: &mut AudioBuffer,
    ) {
        let in_buf = require_input(inputs, 0, self.spec().name, "in");
        let port = |k: usize| inputs.get(k).copied().flatten();
        let bass = block_param(port(1), 0.5, 0.0, 1.0);
        let mid = block_param(port(2), 0.5, 0.0, 1.0);
        let treble = block_param(port(3), 0.5, 0.0, 1.0);
        let model = block_param(port(4), 0.0, 0.0, 4.0).round() as usize;
        let g = db_to_gain(block_param(port(5), 0.0, -24.0, 24.0));
        let key = (model, bass, mid, treble);
        if self.key != Some(key) {
            let (b, a) = ToneStack::coefficients(model, bass, mid, treble, self.sample_rate);
            self.b = b;
            self.a = a;
            self.makeup = tone_stack_makeup(model);
            self.key = Some(key);
        }
        let gain = self.makeup * g;
        let (b, a) = (self.b, self.a);

        // One state per channel: see filters::OnePole's process().
        for ch in 0..output.num_channels() {
            let z = &mut self.chans[ch.min(1)];
            let in_ch = channel_wrapped(in_buf, ch);
            let out = output.channel_mut(ch).samples_mut();
            for (i, o) in out.iter_mut().enumerate() {
                let x = in_ch[i];
                let x = if x.is_finite() { x as f64 } else { 0.0 };
                let y = b[0] * x + z[0];
                z[0] = b[1] * x - a[1] * y + z[1];
                z[1] = b[2] * x - a[2] * y + z[2];
                z[2] = b[3] * x - a[3] * y;
                let y = (y * gain) as f32;
                *o = if y.is_finite() { y } else { 0.0 };
            }
            // the third-order recursion lingers for tens of seconds just above
            // a per-value flush, so the three states go to 0 together once
            // all are under TONE_STACK_FLUSH (inaudible: the output is z[0]
            // times a gain of at most a few tens)
            if z.iter().all(|v| v.abs() < TONE_STACK_FLUSH) {
                *z = [0.0; 3];
            }
            if !z.iter().all(|v| v.is_finite()) {
                *z = [0.0; 3];
            }
        }
    }
}

// ================================================================= powerAmp

const PA_DRIVE: f32 = 6.0;
const PA_ASYM: f32 = 0.0;
const PA_XOVER: f32 = 0.1;
const PA_SAG: f32 = 0.3;
const PA_SAG_TIME: f32 = 0.15;
const PA_XFMR: f32 = 0.2;
const PA_RESONANCE: f32 = 3.0;
const PA_RES_HZ: f32 = 100.0;
const PA_PRESENCE: f32 = 3.0;
const PA_TREM_RATE: f32 = 5.0;
const PA_TREM_DEPTH: f32 = 0.0;
const PA_LEVEL: f32 = 0.0;

/// The output stage: push-pull to single-ended clipping with crossover,
/// supply sag, output-transformer saturation and band limits, the speaker's
/// resonance and presence, and a bias tremolo.
///
/// Per base sample and channel:
///
/// ```text
/// 1. tremolo  gT = 1 − tremDepth·0.5·(1 − cos 2πφ),  φ += tremRate/fs   (φ starts at 0)
/// 2. sag      e ← e + α·(|y_prev| − e),  α = 1 − exp(−1/(0.010·fs)) if |y_prev| > e,
///                                            1 − exp(−1/(sagTime·fs)) otherwise
///             gs = 1/(1 + 2·sag·e),  Ls = 1 − 0.3·sag·min(e, 1)
/// 3. v = x · 10^(drive/20) · gT · gs  → up ×L
/// 4. per oversampled sample:  c = ADAA_crossover(v; k = 0.9·xover, w = 0.05)
///                             p = ADAA_f(c + bA) − f(bA),  bA = 0.4·asym,
///                                 Lp = Ls·(1 − 0.5·asym), Ln = Ls
/// 5. down → p;  y_prev = |p|
/// 6. transformer  yl = LPF1(100 Hz)(p), yh = p − yl, Lx = max(1.2 − xfmr, 0.2)
///                 p' = yh + Lx·tanh(yl/Lx);  then HPF2 (35 Hz, Q 0.6), LPF1 (18 kHz)
/// 7. speaker      peaking EQ (resHz, Q 1.8, +resonance dB); high shelf (3500 Hz, +presence dB)
/// 8. × 10^(level/20)
/// ```
///
/// - The clipper's limits move with `Ls` every base sample; the ADAA state's
///   antiderivative is recomputed on the current curve, so each difference
///   quotient uses one curve.
/// - With `asym` 0 and `xover` 0 the stage is exactly odd-symmetric (only
///   odd harmonics). `xover` 0 skips the crossover shaper (its ADAA form of
///   the identity would be a half-sample average).
/// - Crossover distortion adds high odd harmonics at *low* levels, so with
///   `xover` > 0 the THD can fall as the level rises: at `xover` 0.5 and the
///   default 6 dB drive it peaks near −20 dBFS and falls by about 7 dB to
///   −12 dBFS (the crossover region is 0.05 wide), before clipping takes
///   over. While `xover` is 0 the shaper's state follows its input, so
///   automating it back on does not step.
/// - The transformer's saturation runs at the base rate: its input is
///   band-limited below 100 Hz, so its aliasing is negligible.
/// - The tremolo multiplies the input, so silence in gives silence out; its
///   phase runs only while the node runs.
///
/// | port | meaning | default | range (clamped) | read |
/// |---|---|---|---|---|
/// | `in` | signal | — | — | audio |
/// | `drive` | input gain, dB | 6 | −24 … 36 | every sample |
/// | `asym` | 0 push-pull … 1 single-ended | 0 | 0 … 1 | block |
/// | `xover` | crossover depth | 0.1 | 0 … 1 | block |
/// | `sag` | supply sag amount | 0.3 | 0 … 1 | block |
/// | `sagTime` | sag release, s | 0.15 | 0.02 … 1 | block |
/// | `xfmr` | transformer LF saturation | 0.2 | 0 … 1 | block |
/// | `resonance` | speaker-resonance bump, dB | 3 | 0 … 9 | block |
/// | `resHz` | bump frequency, Hz | 100 | 40 … 200 | block |
/// | `presence` | HF shelf, dB | 3 | −3 … 9 | block |
/// | `tremRate` | Hz | 5 | 0.5 … 12 | block |
/// | `tremDepth` | 0 … 1 | 0 | 0 … 1 | block |
/// | `level` | output gain, dB | 0 | −48 … 24 | block |
/// | `os` | oversampling factor, rounded down to 1, 2, 4 or 8 | 4 | 1 … 8 | first block only |
///
/// **Latency:** 24 base samples for `os` > 1. **State per channel:** the
/// tremolo phase, the sag envelope, two ADAA states, the oversampler rings,
/// the transformer split, four filter sections. **Memory:** about 3.8 kB
/// per channel plus 3.2 kB of shared taps.
pub struct PowerAmp {
    sample_rate: f64,
    kernel: OsKernel,
    os_fixed: bool,
    chans: [PowerChan; 2],
    #[cfg(test)]
    adaa_off: bool,
}

struct PowerChan {
    os: OsChan,
    phase: f64,
    env: f64,
    y_prev: f64,
    xover: Adaa<Crossover>,
    clip: Adaa<Clipper>,
    xl: f64,
    hpf: BqState,
    lpf: f64,
    res: BqState,
    pres: BqState,
    drive_db: f64,
    g_in: f64,
    /// `f(bA)` on the current curve, and the curve and `bA` it is for.
    f_ba: f64,
    ba_key: (Clipper, f64),
}

impl PowerChan {
    fn new() -> Self {
        PowerChan {
            os: OsChan::new(),
            phase: 0.0,
            env: 0.0,
            y_prev: 0.0,
            xover: Adaa::at_rest(
                Crossover {
                    k: 0.0,
                    w: XOVER_WIDTH,
                },
                0.0,
            ),
            clip: Adaa::at_rest(Clipper { lp: 1.0, ln: 1.0 }, 0.0),
            xl: 0.0,
            hpf: BqState::default(),
            lpf: 0.0,
            res: BqState::default(),
            pres: BqState::default(),
            drive_db: f64::NAN,
            g_in: 1.0,
            f_ba: 0.0,
            ba_key: (
                Clipper {
                    lp: f64::NAN,
                    ln: f64::NAN,
                },
                f64::NAN,
            ),
        }
    }

    fn rest(&mut self, xover: Crossover, clip: Clipper, b_a: f64) {
        self.os.clear();
        self.phase = 0.0;
        self.env = 0.0;
        self.y_prev = 0.0;
        self.xover = Adaa::at_rest(xover, 0.0);
        self.clip = Adaa::at_rest(clip, b_a);
        self.xl = 0.0;
        self.hpf = BqState::default();
        self.lpf = 0.0;
        self.res = BqState::default();
        self.pres = BqState::default();
        self.ba_key = (
            Clipper {
                lp: f64::NAN,
                ln: f64::NAN,
            },
            f64::NAN,
        );
    }

    fn is_finite(&self) -> bool {
        [self.phase, self.env, self.y_prev, self.xl, self.lpf]
            .iter()
            .all(|v| v.is_finite())
            && self.xover.is_finite()
            && self.clip.is_finite()
            && self.hpf.is_finite()
            && self.res.is_finite()
            && self.pres.is_finite()
    }
}

impl Default for PowerAmp {
    fn default() -> Self {
        Self::new()
    }
}

impl PowerAmp {
    pub fn new() -> Self {
        PowerAmp {
            sample_rate: 44100.0,
            kernel: OsKernel::new(),
            os_fixed: false,
            chans: [PowerChan::new(), PowerChan::new()],
            #[cfg(test)]
            adaa_off: false,
        }
    }

    /// The oversampling factor in use (1 until the first block).
    pub fn os_factor(&self) -> usize {
        self.kernel.l
    }

    #[cfg(test)]
    fn adaa_enabled(&self) -> bool {
        !self.adaa_off
    }
    #[cfg(not(test))]
    #[inline]
    fn adaa_enabled(&self) -> bool {
        true
    }
}

impl UGen for PowerAmp {
    ugen_spec!(
        "PowerAmp",
        category = Effect,
        inputs = ["in"],
        optional_inputs = [
            "drive",
            "asym",
            "xover",
            "sag",
            "sagTime",
            "xfmr",
            "resonance",
            "resHz",
            "presence",
            "tremRate",
            "tremDepth",
            "level",
            "os"
        ],
        outputs = ["out"]
    );

    fn init(&mut self, context: &ProcessContext) {
        self.sample_rate = context.sample_rate as f64;
        self.kernel.reserve();
        self.os_fixed = false;
        for c in &mut self.chans {
            c.os.alloc();
        }
        self.reset();
    }

    fn reset(&mut self) {
        self.os_fixed = false;
        for c in &mut self.chans {
            c.rest(
                Crossover {
                    k: 0.0,
                    w: XOVER_WIDTH,
                },
                Clipper { lp: 1.0, ln: 1.0 },
                0.0,
            );
            c.drive_db = f64::NAN;
        }
    }

    fn process(
        &mut self,
        _context: &ProcessContext,
        inputs: &[Option<&AudioBuffer>],
        output: &mut AudioBuffer,
    ) {
        let in_buf = require_input(inputs, 0, self.spec().name, "in");
        if self.chans[0].os.up.is_empty() {
            return;
        }
        let port = |k: usize| inputs.get(k).copied().flatten();
        let fs = self.sample_rate;

        let asym = block_param(port(2), PA_ASYM, 0.0, 1.0);
        let xover = block_param(port(3), PA_XOVER, 0.0, 1.0);
        let sag = block_param(port(4), PA_SAG, 0.0, 1.0);
        let sag_time = block_param(port(5), PA_SAG_TIME, 0.02, 1.0);
        let xfmr = block_param(port(6), PA_XFMR, 0.0, 1.0);
        let resonance = block_param(port(7), PA_RESONANCE, 0.0, 9.0);
        let res_hz = block_param(port(8), PA_RES_HZ, 40.0, 200.0);
        let presence = block_param(port(9), PA_PRESENCE, -3.0, 9.0);
        let trem_rate = block_param(port(10), PA_TREM_RATE, 0.5, 12.0);
        let trem_depth = block_param(port(11), PA_TREM_DEPTH, 0.0, 1.0);
        let g_out = db_to_gain(block_param(port(12), PA_LEVEL, -48.0, 24.0));

        let xshape = Crossover {
            k: XOVER_DEPTH * xover,
            w: XOVER_WIDTH,
        };
        let b_a = POWER_ASYM_BIAS * asym;
        let lp_scale = 1.0 - POWER_ASYM_LIMIT * asym;
        if !self.os_fixed {
            let l = os_factor(block_param(port(13), AMP_OS, 1.0, 8.0));
            self.kernel.set(l);
            self.os_fixed = true;
            let clip = Clipper {
                lp: lp_scale,
                ln: 1.0,
            };
            for c in &mut self.chans {
                c.rest(xshape, clip, b_a);
            }
        }
        let l = self.kernel.l;
        let a_att = 1.0 - (-1.0 / (SAG_ATTACK_S * fs)).exp();
        let a_rel = 1.0 - (-1.0 / (sag_time * fs)).exp();
        let x_a = one_pole_a(XFMR_SPLIT_HZ, fs);
        let lx = (XFMR_BASE - xfmr).max(XFMR_MIN);
        let hpf = Bq::hpf(XFMR_HPF_HZ, XFMR_HPF_Q, fs);
        let lpf_a = one_pole_a(XFMR_LPF_HZ.min(NYQ_CAP * fs), fs);
        let res = Bq::peak(res_hz, RESONANCE_Q, resonance, fs);
        // a section above 0.45·fs is skipped (a conservative cap below Nyquist)
        let pres = if PRESENCE_HZ <= NYQ_CAP * fs {
            Bq::high_shelf(PRESENCE_HZ, presence, fs)
        } else {
            Bq::IDENTITY
        };
        let dphi = trem_rate / fs;
        let use_xover = xshape.k > 0.0;
        let adaa = self.adaa_enabled();
        let kernel = &self.kernel;
        let drive_buf = port(1);

        // One state per channel: see filters::OnePole's process().
        for ch in 0..output.num_channels() {
            let st = &mut self.chans[ch.min(1)];
            st.xover.set_shape(xshape);
            let in_ch = channel_wrapped(in_buf, ch);
            let out = output.channel_mut(ch).samples_mut();
            for (i, o) in out.iter_mut().enumerate() {
                let x = in_ch[i];
                let x = if x.is_finite() { x as f64 } else { 0.0 };

                // tremolo
                let g_t = if trem_depth > 0.0 {
                    1.0 - trem_depth * 0.5 * (1.0 - (TAU * st.phase).cos())
                } else {
                    1.0
                };
                st.phase += dphi;
                if st.phase >= 1.0 {
                    st.phase -= 1.0;
                }
                // sag
                let a = if st.y_prev > st.env { a_att } else { a_rel };
                st.env += a * (st.y_prev - st.env);
                let g_s = 1.0 / (1.0 + SAG_GAIN * sag * st.env);
                let ls = 1.0 - SAG_LIMIT * sag * st.env.min(1.0);
                let shape = Clipper {
                    lp: ls * lp_scale,
                    ln: ls,
                };
                st.clip.set_shape(shape);
                if (shape, b_a) != st.ba_key {
                    st.ba_key = (shape, b_a);
                    st.f_ba = shape.f(b_a);
                }
                let f_ba = st.f_ba;

                let d =
                    finite_or(read_input(drive_buf, ch, i, PA_DRIVE), PA_DRIVE).clamp(-24.0, 36.0);
                if d != st.drive_db {
                    st.drive_db = d;
                    st.g_in = db_to_gain(d);
                }
                let v = x * st.g_in * g_t * g_s;

                let stage = |v: f64, xo: &mut Adaa<Crossover>, cl: &mut Adaa<Clipper>| {
                    let c = if use_xover {
                        xo.process(v, adaa)
                    } else {
                        // bypassed: keep the state on the signal for a later re-enable
                        xo.track(v);
                        v
                    };
                    cl.process(c + b_a, adaa) - f_ba
                };
                let p = if l == 1 {
                    stage(v, &mut st.xover, &mut st.clip)
                } else {
                    st.os.push_up(v);
                    for ph in 0..l {
                        let vv = st.os.up_phase(kernel, ph);
                        let y = stage(vv, &mut st.xover, &mut st.clip);
                        st.os.push_down(kernel, y);
                    }
                    st.os.down_out(kernel)
                };
                st.y_prev = p.abs();

                // transformer
                st.xl += (1.0 - x_a) * (p - st.xl);
                let yh = p - st.xl;
                let pt = yh + lx * (st.xl / lx).tanh();
                let pt = hpf.run(&mut st.hpf, pt);
                st.lpf += (1.0 - lpf_a) * (pt - st.lpf);
                // speaker interaction
                let y = res.run(&mut st.res, st.lpf);
                let y = pres.run(&mut st.pres, y) * g_out;
                let y = y as f32;
                *o = if y.is_finite() { y } else { 0.0 };
            }

            st.env = flush(st.env);
            st.y_prev = flush(st.y_prev);
            st.xl = flush(st.xl);
            st.lpf = flush(st.lpf);
            st.hpf.flush();
            st.res.flush();
            st.pres.flush();
            if !st.is_finite() {
                st.rest(
                    xshape,
                    Clipper {
                        lp: lp_scale,
                        ln: 1.0,
                    },
                    b_a,
                );
            }
        }
    }
}

// ================================================================== cabinet

/// One cabinet section: 2nd-order high-pass or low-pass `(f, Q)`, or a
/// peaking EQ `(f, Q, gain dB)`.
#[derive(Clone, Copy, Debug)]
pub enum CabSection {
    Hp(f64, f64),
    Lp(f64, f64),
    Pk(f64, f64, f64),
}

/// One cabinet voicing: its name and its sections in series.
#[derive(Clone, Copy, Debug)]
pub struct CabVoicing {
    pub name: &'static str,
    pub sections: &'static [CabSection],
}

use CabSection::{Hp, Lp, Pk};

/// The five `cabinet` voicings (`model` 0–4): least-squares fits of RBJ
/// sections to design target curves read from published speaker data. The
/// individual sections are not physically meaningful; the curve is the
/// specification.
pub const CABINET_VOICINGS: [CabVoicing; 5] = [
    CabVoicing {
        name: "closed-4x12",
        sections: &[
            Hp(119.2, 1.059),
            Pk(78.8, 0.72, 10.0),
            Pk(913.8, 1.548, 4.6),
            Pk(2122.7, 2.163, 7.41),
            Pk(393.8, 0.5, 8.72),
            Lp(3884.9, 2.257),
            Lp(2973.3, 1.993),
            Lp(12000.0, 0.937),
        ],
    },
    CabVoicing {
        name: "open-1x12",
        sections: &[
            Hp(110.6, 1.447),
            Pk(1391.2, 1.696, -10.0),
            Pk(292.4, 0.5, 7.71),
            Pk(3944.1, 0.576, 10.0),
            Pk(1206.6, 0.5, 10.0),
            Lp(3810.4, 2.107),
            Lp(2080.2, 2.121),
            Lp(11228.0, 2.096),
        ],
    },
    CabVoicing {
        name: "open-2x12-dark",
        sections: &[
            Hp(118.9, 1.855),
            Pk(594.8, 1.857, -4.05),
            Pk(121.8, 2.299, -4.97),
            Pk(2479.9, 0.685, 10.0),
            Lp(3955.7, 2.315),
            Lp(2144.0, 0.598),
            Lp(12000.0, 1.109),
        ],
    },
    CabVoicing {
        name: "bass-4x10",
        sections: &[
            Hp(75.3, 0.835),
            Hp(46.5, 1.532),
            Pk(203.1, 0.5, 1.21),
            Pk(686.9, 2.786, -0.59),
            Pk(4248.7, 2.804, 4.87),
            Lp(2987.8, 2.205),
            Lp(2143.5, 0.862),
            Lp(11473.6, 2.033),
        ],
    },
    CabVoicing {
        name: "bass-1x15",
        sections: &[
            Hp(33.0, 1.754),
            Hp(75.1, 1.706),
            Pk(77.1, 2.226, -4.44),
            Pk(2975.5, 3.518, 3.33),
            Pk(763.2, 0.5, 1.49),
            Lp(2000.0, 1.326),
            Lp(2000.0, 0.5),
            Lp(11228.6, 2.5),
        ],
    },
];

/// The biquads of one voicing at sample rate `fs` (low-pass corners capped
/// at 0.45·fs) and the normalising gain that puts |H(1 kHz)| at 0 dB.
fn cabinet_sections(model: usize, fs: f64) -> ([Bq; CAB_MAX_SECTIONS], usize, f64) {
    let v = &CABINET_VOICINGS[model.min(4)];
    let mut bq = [Bq::IDENTITY; CAB_MAX_SECTIONS];
    let mut m1k = 1.0;
    let top = NYQ_CAP * fs;
    for (k, s) in v.sections.iter().enumerate() {
        // low-pass corners are capped at 0.45·fs; any other section above it
        // is skipped (a conservative cap: a corner above Nyquist is unstable)
        bq[k] = match *s {
            Hp(f, q) if f <= top => Bq::hpf(f, q, fs),
            Lp(f, q) => Bq::lpf(f.min(top), q, fs),
            Pk(f, q, g) if f <= top => Bq::peak(f, q, g, fs),
            _ => Bq::IDENTITY,
        };
        m1k *= bq[k].mag(1000.0, fs);
    }
    (bq, v.sections.len(), 1.0 / m1k)
}

/// |H(e^{jω})| of one voicing's sections at frequency `f` and rate `fs`,
/// normalised (1 at 1 kHz), as the node runs them at `bright` = `low` = 0.
pub fn cabinet_response(model: usize, f: f64, fs: f64) -> f64 {
    let (bq, n, norm) = cabinet_sections(model, fs);
    norm * bq[..n].iter().map(|b| b.mag(f, fs)).product::<f64>()
}

/// A parametric speaker and cabinet: a cascade of RBJ biquads in `f64`,
/// normalised so |H(1 kHz)| = 0 dB at the node's sample rate, then a low
/// shelf (`low`, 120 Hz) and a high shelf (`bright`, 2 kHz), slope 1.
///
/// | `model` | name | design target |
/// |---|---|---|
/// | 0 | `closed-4x12` | 4×12 closed back: −24 dB at 40 Hz, flat 130 Hz–1 kHz, dip at 1.4 kHz, +6 dB at 2.2 kHz, −15 dB at 5 kHz, −50 dB at 10 kHz |
/// | 1 | `open-1x12` | 1×12 open back: weaker lows (−7 dB at 100 Hz), +8 dB at 2 kHz, −25 dB at 6 kHz |
/// | 2 | `open-2x12-dark` | 2×12 open back for keys: −5 dB dip at 600 Hz, +6 dB at 2.2 kHz, −12 dB at 5 kHz |
/// | 3 | `bass-4x10` | 4×10 bass: −10 dB at 40 Hz, +1 dB at 100 Hz, +3 dB at 2.5 kHz, −20 dB at 5 kHz |
/// | 4 | `bass-1x15` | 1×15 bass: −5 dB at 40 Hz, +2 dB at 100 Hz, −12 dB at 3 kHz, −25 dB at 4 kHz |
///
/// The sections are least-squares fits to these curves (maximum error
/// 0.5–1.9 dB over the target span at 48 and 44.1 kHz, see
/// [`CABINET_VOICINGS`]); low-pass corners are capped at 0.45·fs, and any
/// other section (or shelf) above 0.45·fs is skipped, so the cascade stays
/// stable at low sample rates (at 8 kHz a voicing loses its top peaks).
/// Linear, no latency, no cone breakup.
///
/// | port | meaning | default | range (clamped) | read |
/// |---|---|---|---|---|
/// | `in` | signal | — | — | audio |
/// | `model` | voicing, rounded | 0 | 0 … 4 | block |
/// | `bright` | high shelf at 2 kHz, dB | 0 | −6 … 6 | block |
/// | `low` | low shelf at 120 Hz, dB | 0 | −6 … 6 | block |
/// | `level` | output gain, dB | 0 | −48 … 24 | block |
///
/// The sections are recomputed when `model`, `bright` or `low` changes; the
/// filter state is kept. **State per channel:** ten biquads, 160 bytes.
pub struct Cabinet {
    sample_rate: f64,
    model: Option<usize>,
    bq: [Bq; CAB_MAX_SECTIONS],
    n: usize,
    norm: f64,
    shelf_key: Option<(f64, f64)>,
    low: Bq,
    bright: Bq,
    chans: [[BqState; CAB_MAX_SECTIONS + 2]; 2],
}

impl Default for Cabinet {
    fn default() -> Self {
        Self::new()
    }
}

impl Cabinet {
    pub fn new() -> Self {
        Cabinet {
            sample_rate: 44100.0,
            model: None,
            bq: [Bq::IDENTITY; CAB_MAX_SECTIONS],
            n: 0,
            norm: 1.0,
            shelf_key: None,
            low: Bq::IDENTITY,
            bright: Bq::IDENTITY,
            chans: [[BqState::default(); CAB_MAX_SECTIONS + 2]; 2],
        }
    }
}

impl UGen for Cabinet {
    ugen_spec!(
        "Cabinet",
        category = Effect,
        inputs = ["in"],
        optional_inputs = ["model", "bright", "low", "level"],
        outputs = ["out"]
    );

    fn init(&mut self, context: &ProcessContext) {
        self.sample_rate = context.sample_rate as f64;
        self.reset();
    }

    fn reset(&mut self) {
        self.model = None;
        self.shelf_key = None;
        self.chans = [[BqState::default(); CAB_MAX_SECTIONS + 2]; 2];
    }

    fn process(
        &mut self,
        _context: &ProcessContext,
        inputs: &[Option<&AudioBuffer>],
        output: &mut AudioBuffer,
    ) {
        let in_buf = require_input(inputs, 0, self.spec().name, "in");
        let port = |k: usize| inputs.get(k).copied().flatten();
        let fs = self.sample_rate;
        let model = block_param(port(1), 0.0, 0.0, 4.0).round() as usize;
        let bright = block_param(port(2), 0.0, -6.0, 6.0);
        let low = block_param(port(3), 0.0, -6.0, 6.0);
        let g = db_to_gain(block_param(port(4), 0.0, -48.0, 24.0));
        if self.model != Some(model) {
            let (bq, n, norm) = cabinet_sections(model, fs);
            self.bq = bq;
            self.n = n;
            self.norm = norm;
            self.model = Some(model);
        }
        if self.shelf_key != Some((bright, low)) {
            let top = NYQ_CAP * fs;
            self.low = if low != 0.0 && CAB_LOW_HZ <= top {
                Bq::low_shelf(CAB_LOW_HZ, low, fs)
            } else {
                Bq::IDENTITY
            };
            self.bright = if bright != 0.0 && CAB_BRIGHT_HZ <= top {
                Bq::high_shelf(CAB_BRIGHT_HZ, bright, fs)
            } else {
                Bq::IDENTITY
            };
            self.shelf_key = Some((bright, low));
        }
        let gain = self.norm * g;
        let n = self.n;

        // One state per channel: see filters::OnePole's process().
        for ch in 0..output.num_channels() {
            let st = &mut self.chans[ch.min(1)];
            let in_ch = channel_wrapped(in_buf, ch);
            let out = output.channel_mut(ch).samples_mut();
            for (i, o) in out.iter_mut().enumerate() {
                let x = in_ch[i];
                let mut y = if x.is_finite() { x as f64 } else { 0.0 };
                for (bq, z) in self.bq[..n].iter().zip(st.iter_mut()) {
                    y = bq.run(z, y);
                }
                y = self.low.run(&mut st[CAB_MAX_SECTIONS], y);
                y = self.bright.run(&mut st[CAB_MAX_SECTIONS + 1], y);
                let y = (y * gain) as f32;
                *o = if y.is_finite() { y } else { 0.0 };
            }
            for s in st.iter_mut() {
                s.flush();
            }
            if !st.iter().all(|s| s.is_finite()) {
                *st = [BqState::default(); CAB_MAX_SECTIONS + 2];
            }
        }
    }
}

#[cfg(test)]
mod tests;
