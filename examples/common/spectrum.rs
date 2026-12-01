//! Spectral measurements shared by the `amp_render` example and the
//! amplifier tests (`src/ugens/amp/tests.rs` includes this file by path):
//! a radix-2 FFT, the 7-term Blackman–Harris window, harmonic levels, THD
//! and inharmonic (alias) energy of a driven sine.
//!
//! Included via `#[path]`, so each including crate compiles its own copy and
//! uses only part of it, hence the blanket allow below.
#![allow(dead_code)]

use std::f64::consts::PI;

/// Samples analysed by [`harmonics`] and [`inharmonic_db`]: 2^16 (1.37 s at
/// 48 kHz, 0.73 Hz bins).
pub const ANALYSIS_LEN: usize = 1 << 16;

/// 7-term Blackman–Harris window (side lobes near −180 dB).
pub fn bh7(n: usize) -> Vec<f64> {
    const A: [f64; 7] = [
        0.271_051_400_693_42,
        0.433_297_939_234_48,
        0.218_122_999_543_11,
        0.065_925_446_388_03,
        0.010_811_742_098_37,
        0.000_776_584_825_22,
        0.000_013_887_217_35,
    ];
    (0..n)
        .map(|i| {
            let x = 2.0 * PI * i as f64 / n as f64;
            A.iter()
                .enumerate()
                .map(|(k, a)| if k % 2 == 0 { *a } else { -*a } * (k as f64 * x).cos())
                .sum()
        })
        .collect()
}

/// In-place radix-2 FFT (`re.len()` a power of two).
pub fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    assert!(n.is_power_of_two() && im.len() == n);
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * PI / len as f64;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (s, c) = (ang * k as f64).sin_cos();
                let (a, b) = (start + k, start + k + len / 2);
                let tr = re[b] * c - im[b] * s;
                let ti = re[b] * s + im[b] * c;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

/// Windowed power spectrum of `x` (length a power of two), bins 0..=n/2.
pub fn power_spectrum(x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let w = bh7(n);
    let mut re: Vec<f64> = x.iter().zip(&w).map(|(a, b)| a * b).collect();
    let mut im = vec![0.0; n];
    fft(&mut re, &mut im);
    (0..=n / 2).map(|k| re[k] * re[k] + im[k] * im[k]).collect()
}

/// Power of the bins within `half_hz` of `f`.
fn band_power(p: &[f64], f: f64, half_hz: f64, bin_hz: f64) -> f64 {
    let lo = ((f - half_hz) / bin_hz).ceil().max(0.0) as usize;
    let hi = (((f + half_hz) / bin_hz).floor() as usize).min(p.len() - 1);
    if lo > hi {
        0.0
    } else {
        p[lo..=hi].iter().sum()
    }
}

/// Analyse [`ANALYSIS_LEN`] samples of `y` from `start`.
fn window_of(y: &[f32], start: usize) -> Vec<f64> {
    y[start..start + ANALYSIS_LEN]
        .iter()
        .map(|v| *v as f64)
        .collect()
}

/// Power of harmonics 1..=`count` of `f0` (bins within ±8 Hz), from
/// [`ANALYSIS_LEN`] samples of `y` starting at `start`.
pub fn harmonics(y: &[f32], start: usize, f0: f64, sr: f64, count: usize) -> Vec<f64> {
    let p = power_spectrum(&window_of(y, start));
    let bin = sr / ANALYSIS_LEN as f64;
    (1..=count)
        .map(|k| {
            let f = k as f64 * f0;
            if f < 0.5 * sr - 8.0 {
                band_power(&p, f, 8.0, bin)
            } else {
                0.0
            }
        })
        .collect()
}

/// THD in dB: `10·log10(Σ h2..h10 / h1)`.
pub fn thd_db(h: &[f64]) -> f64 {
    let rest: f64 = h[1..].iter().sum();
    10.0 * (rest / h[0]).max(1e-30).log10()
}

/// Inharmonic energy re the fundamental, dB: the power of every bin farther
/// than 40 Hz from each harmonic `k·f0` (k ≥ 1, to Nyquist) and above 20
/// Hz, over the power within 40 Hz of `f0`.
pub fn inharmonic_db(y: &[f32], start: usize, f0: f64, sr: f64) -> f64 {
    let p = power_spectrum(&window_of(y, start));
    let bin = sr / ANALYSIS_LEN as f64;
    let mut fund = 0.0;
    let mut other = 0.0;
    for (k, v) in p.iter().enumerate() {
        let f = k as f64 * bin;
        let h = (f / f0).round();
        let near = h >= 1.0 && (f - h * f0).abs() <= 40.0;
        if near {
            if h == 1.0 {
                fund += v;
            }
        } else if f > 20.0 {
            other += v;
        }
    }
    10.0 * (other / fund).max(1e-30).log10()
}

/// RMS of a slice.
pub fn rms(x: &[f32]) -> f64 {
    (x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / x.len().max(1) as f64).sqrt()
}

/// Mean of a slice.
pub fn mean(x: &[f32]) -> f64 {
    x.iter().map(|v| *v as f64).sum::<f64>() / x.len().max(1) as f64
}

/// Magnitude of the DFT of `x` at frequency `f` (Hz), unwindowed.
pub fn dft_mag(x: &[f32], f: f64, sr: f64) -> f64 {
    let w = 2.0 * PI * f / sr;
    let (mut re, mut im) = (0.0, 0.0);
    for (n, v) in x.iter().enumerate() {
        let (s, c) = (w * n as f64).sin_cos();
        re += *v as f64 * c;
        im -= *v as f64 * s;
    }
    (re * re + im * im).sqrt()
}

/// Hann-windowed amplitude of `x` at frequency `f` (Hz).
pub fn hann_amp(x: &[f32], f: f64, sr: f64) -> f64 {
    let n = x.len();
    let w = 2.0 * PI * f / sr;
    let (mut re, mut im, mut ws) = (0.0, 0.0, 0.0);
    for (i, v) in x.iter().enumerate() {
        let h = 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos();
        let (s, c) = (w * i as f64).sin_cos();
        re += *v as f64 * h * c;
        im -= *v as f64 * h * s;
        ws += h;
    }
    2.0 * (re * re + im * im).sqrt() / ws
}
