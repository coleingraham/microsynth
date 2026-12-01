//! Amplifier audition and measurement tool: run a WAV file through an
//! amplifier variety (a chain of `tubeStage`, `toneStack`, `powerAmp`,
//! `cabinet` and any other registered effect kind), or measure every
//! variety on synthetic signals.
//!
//! Not part of the test suite -- run manually, from this crate's root:
//!
//! ```text
//! cargo run --release --example amp_render -- --varieties varieties.json \
//!     <variety | chain.json> in.wav out.wav \
//!     [--os N] [--nominal-db X | --no-nominal] [--restore] [--no-makeup] \
//!     [--set STAGE.PARAM=VALUE]... [--no-align] [--out-gain-db X]
//! cargo run --release --example amp_render -- --varieties varieties.json --measure
//! cargo run --release --example amp_render -- --varieties varieties.json --list
//! ```
//!
//! **Varieties file.** No file ships with the crate: the caller supplies
//! one (a host project keeps its tuned varieties in its own repository). A
//! minimal one runs the four stages at their defaults:
//! `{"varieties": [{"name": "amp", "stages": [{"kind": "tubeStage"},
//! {"kind": "toneStack"}, {"kind": "powerAmp"}, {"kind": "cabinet"}]}]}`.
//! JSON: `{"varieties": [{"name", "stages": [{"kind",
//! "params": {port: value}}], "makeup_db"}]}`. A variety's makeup is added to
//! its last stage's `level`. A `chain.json` holds one such object
//! (`stages`, optional `makeup_db`).
//!
//! **Input level.** The varieties are tuned for a nominal input level. By
//! default the input's gated RMS (the power of the 100 ms windows above
//! −60 dBFS, all channels) is measured and a pre-gain brings it to
//! `--nominal-db` (default −18 dBFS RMS) before the chain; the makeup then
//! matches the output's loudness to the pre-gained input's. `--restore`
//! undoes the pre-gain after the chain, so the output sits at the input
//! file's own level. `--no-nominal` applies no pre-gain.
//!
//! **Alignment.** Each oversampled stage delays the signal by 24 samples;
//! by default the output is advanced by the chain's total latency (and
//! padded at the end) so it lines up with the input sample for sample.
//!
//! `--set 0.drive=18` overrides one stage's parameter (stage index from 0);
//! `--os N` sets `os` on every oversampling stage. `--out-gain-db X` scales the
//! output by a fixed gain (for chains without a `level` port, e.g. `softClip`).
//!
//! The tool prints one JSON line: pre-gain, makeup, latency, CPU time and
//! render cost. Loudness is measured elsewhere (the project's BS.1770
//! code), not here.
//!
//! `--measure` prints, per variety: inharmonic (alias) energy on a 2489 Hz
//! sine at the nominal input, THD at the nominal input and 6 and 12 dB
//! above it, h2/h3 at −30 to −12 dBFS, a small-signal response, and the
//! render cost (CPU seconds per second of stereo audio); and the
//! measurements of each variety's intended character.

#[path = "common/spectrum.rs"]
mod spectrum;
#[path = "common/wav.rs"]
mod wav;

use microsynth::dsl::compiler::UGenRegistry;
use microsynth::node::UGen;
use microsynth::ugens::register_builtins;
use microsynth::{AudioBuffer, ProcessContext};
use serde_json::Value;
use spectrum::*;
use std::f64::consts::TAU;
use std::time::Instant;

const BLOCK: usize = 128;
const LATENCY: usize = 24;

// ------------------------------------------------------------------ chains

#[derive(Clone, Debug)]
struct Stage {
    kind: String,
    params: Vec<(String, f32)>,
}

#[derive(Clone, Debug)]
struct Chain {
    name: String,
    stages: Vec<Stage>,
    makeup_db: f32,
}

fn parse_chain(v: &Value, name: &str) -> Chain {
    let stages = v["stages"]
        .as_array()
        .unwrap_or_else(|| panic!("{name}: no stages"))
        .iter()
        .map(|s| Stage {
            kind: s["kind"].as_str().expect("stage kind").to_string(),
            params: s["params"]
                .as_object()
                .map(|o| {
                    o.iter()
                        .map(|(k, v)| (k.clone(), v.as_f64().expect("numeric param") as f32))
                        .collect()
                })
                .unwrap_or_default(),
        })
        .collect();
    Chain {
        name: name.to_string(),
        stages,
        makeup_db: v["makeup_db"].as_f64().unwrap_or(0.0) as f32,
    }
}

fn load_varieties(path: &str) -> Vec<Chain> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let v: Value = serde_json::from_str(&text).expect("varieties JSON");
    v["varieties"]
        .as_array()
        .expect("varieties list")
        .iter()
        .map(|c| parse_chain(c, c["name"].as_str().expect("variety name")))
        .collect()
}

impl Chain {
    fn set(&mut self, stage: usize, port: &str, value: f32) {
        let p = &mut self.stages[stage].params;
        match p.iter_mut().find(|(k, _)| k == port) {
            Some(e) => e.1 = value,
            None => p.push((port.to_string(), value)),
        }
    }

    fn get(&self, stage: usize, port: &str) -> Option<f32> {
        self.stages[stage]
            .params
            .iter()
            .find(|(k, _)| k == port)
            .map(|e| e.1)
    }

    /// The stages with the makeup folded into the last stage's `level`.
    fn with_makeup(&self, makeup: bool) -> Chain {
        let mut c = self.clone();
        if makeup && self.makeup_db != 0.0 {
            let last = c.stages.len() - 1;
            let level = c.get(last, "level").unwrap_or(0.0);
            c.set(last, "level", level + self.makeup_db);
        }
        c
    }

    fn set_os(&mut self, os: f32) {
        for i in 0..self.stages.len() {
            if matches!(self.stages[i].kind.as_str(), "tubeStage" | "powerAmp") {
                self.set(i, "os", os);
            }
        }
    }

    /// Total latency in samples: 24 per oversampling stage.
    fn latency(&self) -> usize {
        self.stages
            .iter()
            .enumerate()
            .filter(|(_, s)| matches!(s.kind.as_str(), "tubeStage" | "powerAmp"))
            .filter(|(i, _)| self.get(*i, "os").unwrap_or(4.0) >= 2.0)
            .count()
            * LATENCY
    }
}

/// One built node with constant parameter buffers.
struct Node {
    ugen: Box<dyn UGen>,
    params: Vec<(usize, f32)>,
    n_ports: usize,
}

fn build(chain: &Chain, reg: &UGenRegistry, sr: f32) -> Vec<Node> {
    chain
        .stages
        .iter()
        .map(|s| {
            let entry = reg
                .entry(&s.kind)
                .unwrap_or_else(|| panic!("unknown kind {}", s.kind));
            let mut ugen = (entry.factory)();
            let spec = ugen.spec();
            let names: Vec<&str> = spec.inputs.iter().map(|p| p.name).collect();
            let params = s
                .params
                .iter()
                .map(|(k, v)| {
                    let i = names
                        .iter()
                        .position(|n| n == k)
                        .unwrap_or_else(|| panic!("{}: no port {k} (ports {names:?})", s.kind));
                    (i, *v)
                })
                .collect();
            ugen.init(&ProcessContext::new(sr, BLOCK));
            Node {
                ugen,
                params,
                n_ports: names.len(),
            }
        })
        .collect()
}

/// Run every channel of `x` through the chain, block by block.
fn run(nodes: &mut [Node], x: &[Vec<f32>], sr: f32) -> Vec<Vec<f32>> {
    let c = x.len();
    let n = x[0].len();
    let ctx = ProcessContext::new(sr, BLOCK);
    let mut out: Vec<Vec<f32>> = vec![Vec::with_capacity(n); c];
    let mut start = 0;
    while start < n {
        let len = BLOCK.min(n - start);
        let mut buf = AudioBuffer::new(c, len);
        for (ch, s) in x.iter().enumerate() {
            buf.channel_mut(ch)
                .samples_mut()
                .copy_from_slice(&s[start..start + len]);
        }
        for node in nodes.iter_mut() {
            let mut bufs: Vec<Option<AudioBuffer>> = (0..node.n_ports).map(|_| None).collect();
            for &(k, v) in &node.params {
                let mut b = AudioBuffer::new(1, len);
                b.channel_mut(0).samples_mut().fill(v);
                bufs[k] = Some(b);
            }
            let mut refs: Vec<Option<&AudioBuffer>> = bufs.iter().map(|b| b.as_ref()).collect();
            refs[0] = Some(&buf);
            let mut o = AudioBuffer::new(c, len);
            node.ugen.process(&ctx, &refs, &mut o);
            buf = o;
        }
        for (ch, o) in out.iter_mut().enumerate() {
            o.extend_from_slice(buf.channel(ch).samples());
        }
        start += len;
    }
    out
}

/// Gated RMS (dBFS): the mean power of the 100 ms windows (all channels)
/// whose own RMS is above −60 dBFS.
fn gated_rms_db(x: &[Vec<f32>], sr: f32) -> f64 {
    let w = (0.1 * sr) as usize;
    let n = x[0].len();
    let (mut sum, mut count) = (0.0, 0usize);
    let mut start = 0;
    while start + w <= n {
        let p: f64 = x
            .iter()
            .map(|c| {
                c[start..start + w]
                    .iter()
                    .map(|v| (*v as f64).powi(2))
                    .sum::<f64>()
            })
            .sum::<f64>()
            / (w * x.len()) as f64;
        if p > 1e-6 {
            sum += p;
            count += 1;
        }
        start += w;
    }
    if count == 0 {
        -200.0
    } else {
        10.0 * (sum / count as f64).log10()
    }
}

// ------------------------------------------------------------------ render

struct Opts {
    varieties: Option<String>,
    os: Option<f32>,
    nominal: Option<f64>,
    restore: bool,
    out_gain_db: f64,
    makeup: bool,
    align: bool,
    sets: Vec<(usize, String, f32)>,
    positional: Vec<String>,
    measure: bool,
    list: bool,
}

fn parse_args() -> Opts {
    let mut o = Opts {
        varieties: None,
        os: None,
        nominal: Some(-18.0),
        restore: false,
        out_gain_db: 0.0,
        makeup: true,
        align: true,
        sets: vec![],
        positional: vec![],
        measure: false,
        list: false,
    };
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        let mut next = || {
            i += 1;
            args.get(i)
                .cloned()
                .unwrap_or_else(|| panic!("{a} needs a value"))
        };
        match a.as_str() {
            "--varieties" => o.varieties = Some(next()),
            "--os" => o.os = Some(next().parse().expect("--os N")),
            "--nominal-db" => o.nominal = Some(next().parse().expect("--nominal-db X")),
            "--no-nominal" => o.nominal = None,
            "--restore" => o.restore = true,
            "--out-gain-db" => o.out_gain_db = next().parse().expect("--out-gain-db X"),
            "--no-makeup" => o.makeup = false,
            "--no-align" => o.align = false,
            "--measure" => o.measure = true,
            "--list" => o.list = true,
            "--set" => {
                let v = next();
                let (lhs, val) = v.split_once('=').expect("--set STAGE.PARAM=VALUE");
                let (st, port) = lhs.split_once('.').expect("--set STAGE.PARAM=VALUE");
                o.sets.push((
                    st.parse().expect("stage index"),
                    port.to_string(),
                    val.parse().expect("value"),
                ));
            }
            _ => o.positional.push(a.clone()),
        }
        i += 1;
    }
    o
}

fn resolve_chain(o: &Opts, what: &str) -> Chain {
    let mut c = if what.ends_with(".json") {
        let text = std::fs::read_to_string(what).unwrap_or_else(|e| panic!("{what}: {e}"));
        parse_chain(&serde_json::from_str(&text).expect("chain JSON"), what)
    } else {
        let path = o.varieties.as_deref().expect("--varieties FILE");
        load_varieties(path)
            .into_iter()
            .find(|c| c.name == what)
            .unwrap_or_else(|| panic!("no variety {what} in {path}"))
    };
    for (st, port, v) in &o.sets {
        c.set(*st, port, *v);
    }
    if let Some(os) = o.os {
        c.set_os(os);
    }
    c
}

fn render_file(o: &Opts) {
    let [what, inp, outp] = &o.positional[..] else {
        panic!("usage: amp_render <variety|chain.json> in.wav out.wav [options]")
    };
    let chain = resolve_chain(o, what);
    let (mut x, sr) = wav::read(inp).unwrap_or_else(|e| {
        eprintln!("amp_render: {e}");
        std::process::exit(1)
    });
    let sr = sr as f32;
    x.truncate(2);
    let in_db = gated_rms_db(&x, sr);
    let pre_gain_db = match o.nominal {
        Some(n) if in_db > -150.0 => n - in_db,
        _ => 0.0,
    };
    let g = 10f64.powf(pre_gain_db / 20.0) as f32;
    let latency = if o.align { chain.latency() } else { 0 };
    let n = x[0].len();
    for c in x.iter_mut() {
        for v in c.iter_mut() {
            *v *= g;
        }
        c.extend(std::iter::repeat_n(0.0, latency));
    }
    let built = chain.with_makeup(o.makeup);
    let reg = {
        let mut r = UGenRegistry::new();
        register_builtins(&mut r);
        r
    };
    let mut nodes = build(&built, &reg, sr);
    let t = Instant::now();
    let mut y = run(&mut nodes, &x, sr);
    let cpu = t.elapsed().as_secs_f64();
    let post = if o.restore { 1.0 / g } else { 1.0 } * 10f64.powf(o.out_gain_db / 20.0) as f32;
    for c in y.iter_mut() {
        c.drain(..latency);
        c.truncate(n);
        for v in c.iter_mut() {
            *v *= post;
        }
    }
    wav::write_f32(&y, sr, outp);
    let audio_s = n as f64 / sr as f64;
    println!(
        "{}",
        serde_json::json!({
            "chain": chain.name,
            "input": inp,
            "output": outp,
            "sample_rate": sr,
            "channels": y.len(),
            "input_gated_rms_dbfs": in_db,
            "pre_gain_db": pre_gain_db,
            "restored": o.restore,
            "out_gain_db": o.out_gain_db,
            "makeup_db": if o.makeup { chain.makeup_db } else { 0.0 },
            "latency_samples": latency,
            "cpu_s": cpu,
            "audio_s": audio_s,
            "cost_cpu_s_per_s": cpu / audio_s,
            "stages": built.stages.iter().map(|s| serde_json::json!({
                "kind": s.kind,
                "params": s.params.iter().map(|(k, v)| (k.clone(), serde_json::json!(v))).collect::<serde_json::Map<_, _>>(),
            })).collect::<Vec<_>>(),
        })
    );
}

// ----------------------------------------------------------------- measure

const SR: f32 = 48000.0;
/// Peak of a sine at −18 dBFS RMS.
const NOMINAL_PEAK: f64 = 0.177_827_941;

fn sine(f: f64, amp: f64, n: usize, phase0: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (amp * (TAU * f * (i + phase0) as f64 / SR as f64).sin()) as f32)
        .collect()
}

fn mono(chain: &Chain, reg: &UGenRegistry, x: &[f32]) -> Vec<f32> {
    let mut nodes = build(chain, reg, SR);
    run(&mut nodes, &[x.to_vec()], SR).remove(0)
}

fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
        })
        .collect()
}

fn db(x: f64) -> f64 {
    20.0 * x.max(1e-300).log10()
}

/// CPU seconds per second of stereo audio: 10 s of noise at −18 dBFS RMS.
fn cost(chain: &Chain, reg: &UGenRegistry) -> f64 {
    let n = (10.0 * SR) as usize;
    let g = (NOMINAL_PEAK / 2f64.sqrt() * 3f64.sqrt()) as f32;
    let x: Vec<Vec<f32>> = (0..2)
        .map(|c| noise(n, 11 + c).iter().map(|v| v * g).collect())
        .collect();
    let mut best = f64::MAX;
    for _ in 0..3 {
        let mut nodes = build(chain, reg, SR);
        let t = Instant::now();
        let _ = run(&mut nodes, &x, SR);
        best = best.min(t.elapsed().as_secs_f64());
    }
    best / 10.0
}

fn measure(o: &Opts) {
    let path = o.varieties.as_deref().expect("--varieties FILE");
    let reg = {
        let mut r = UGenRegistry::new();
        register_builtins(&mut r);
        r
    };
    let mut results = serde_json::Map::new();
    let settle = 12000;
    for v in load_varieties(path) {
        let c = v.with_makeup(true);
        let mut r = serde_json::Map::new();
        // aliasing at the nominal input
        let x = sine(2489.0, NOMINAL_PEAK, settle + ANALYSIS_LEN, 0);
        let alias = inharmonic_db(&mono(&c, &reg, &x), settle, 2489.0, SR as f64);
        r.insert("alias_2489_nominal_db".into(), alias.into());
        // THD at nominal, +6, +12 dB
        for (label, up) in [("nominal", 0.0), ("plus6", 6.0), ("plus12", 12.0)] {
            let a = NOMINAL_PEAK * 10f64.powf(up / 20.0);
            let x = sine(1031.0, a, settle + ANALYSIS_LEN, 0);
            let h = harmonics(&mono(&c, &reg, &x), settle, 1031.0, SR as f64, 10);
            let thd = 100.0 * (h[1..].iter().sum::<f64>() / h[0]).sqrt();
            r.insert(format!("thd_pct_{label}"), thd.into());
            if label == "nominal" {
                r.insert(
                    "h2_db_re_h1_nominal".into(),
                    (10.0 * (h[1] / h[0]).log10()).into(),
                );
                r.insert(
                    "h3_db_re_h1_nominal".into(),
                    (10.0 * (h[2] / h[0]).log10()).into(),
                );
            }
        }
        // THD against the input level re nominal, at the chain's output and, when the chain
        // ends in a cabinet, before it (the amplifier's own THD; the cabinet's presence peak
        // lifts the 2nd and 3rd harmonics of 1031 Hz by several dB at the output)
        let pre = if c.stages.len() > 1 && c.stages.last().is_some_and(|s| s.kind == "cabinet") {
            let mut p = c.clone();
            p.stages.pop();
            Some(p)
        } else {
            None
        };
        let mut sweep = vec![];
        for off in [-30.0, -24.0, -18.0, -12.0, -6.0, 0.0, 6.0, 12.0] {
            let a = NOMINAL_PEAK * 10f64.powf(off / 20.0);
            let x = sine(1031.0, a, settle + ANALYSIS_LEN, 0);
            let thd = |ch: &Chain| {
                let h = harmonics(&mono(ch, &reg, &x), settle, 1031.0, SR as f64, 10);
                100.0 * (h[1..].iter().sum::<f64>() / h[0]).sqrt()
            };
            sweep.push(serde_json::json!({"re_nominal_db": off, "thd_pct": thd(&c),
                "thd_pct_before_cabinet": pre.as_ref().map(thd)}));
        }
        r.insert("thd_by_level".into(), sweep.into());
        // h2 vs h3 at −30 … −12 dBFS
        let mut h23 = vec![];
        for lvl in [-30.0, -24.0, -18.0, -12.0] {
            let x = sine(1031.0, 10f64.powf(lvl / 20.0), settle + ANALYSIS_LEN, 0);
            let h = harmonics(&mono(&c, &reg, &x), settle, 1031.0, SR as f64, 3);
            h23.push(serde_json::json!({"level_dbfs": lvl,
                "h2_db": 10.0 * (h[1] / h[0]).log10(), "h3_db": 10.0 * (h[2] / h[0]).log10()}));
        }
        r.insert("h2_h3_by_level".into(), h23.into());
        // small-signal response (−40 dBFS sines), dB re 1 kHz
        let freqs = [
            50.0, 82.0, 100.0, 250.0, 500.0, 1000.0, 2000.0, 2500.0, 3000.0, 4500.0, 6000.0, 8000.0,
        ];
        let amp_at = |f: f64| {
            let x = sine(f, 0.01, 24000, 0);
            let y = mono(&c, &reg, &x);
            hann_amp(&y[12000..], f, SR as f64)
        };
        let ref1k = amp_at(1000.0);
        let resp: serde_json::Map<String, Value> = freqs
            .iter()
            .map(|f| (format!("{f}"), db(amp_at(*f) / ref1k).into()))
            .collect();
        r.insert("small_signal_db_re_1k".into(), resp.into());
        // the character measurements
        character(&v, &c, &reg, &mut r);
        r.insert(
            "cost_native_cpu_s_per_s_stereo".into(),
            cost(&c, &reg).into(),
        );
        if v.name == "high-gain-tight" {
            for os in [2.0, 8.0] {
                let mut c2 = c.clone();
                c2.set_os(os);
                r.insert(format!("cost_os{os}"), cost(&c2, &reg).into());
            }
        }
        eprintln!("measured {}", v.name);
        results.insert(v.name.clone(), r.into());
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&Value::Object(results)).unwrap()
    );
}

/// Measurements of a variety's intended character (its measurable design aims).
fn character(v: &Chain, c: &Chain, reg: &UGenRegistry, r: &mut serde_json::Map<String, Value>) {
    let fs = SR as f64;
    // a held C major chord at the nominal level: three sines
    let chord = |n: usize| -> Vec<f32> {
        let f = [261.63, 329.63, 392.0];
        let a = NOMINAL_PEAK / 2.0;
        (0..n)
            .map(|i| {
                f.iter()
                    .map(|f| (a * (TAU * f * i as f64 / fs).sin()) as f32)
                    .sum()
            })
            .collect()
    };
    // gain trajectory of a held chord after 0.5 s of silence (10 ms windows)
    let mut x = vec![0.0f32; 24000];
    x.extend(chord(72000));
    let y = mono(c, reg, &x);
    let lat = c.latency();
    let win = 480;
    let g: Vec<f64> = (0..140)
        .map(|k| {
            let s = 24000 + k * win;
            db(rms(&y[s + lat..s + lat + win]) / rms(&x[s..s + win]))
        })
        .collect();
    r.insert(
        "held_chord_gain_drop_db".into(),
        (g[1] - g[100..140].iter().sum::<f64>() / 40.0).into(),
    );
    // envelope modulation on the held chord, 5 ms windows (peak-to-trough)
    let env: Vec<f64> = y[24000 + 24000..]
        .chunks(240)
        .filter(|w| w.len() == 240)
        .map(|w| db(rms(w)))
        .collect();
    let pt =
        env.iter().cloned().fold(f64::MIN, f64::max) - env.iter().cloned().fold(f64::MAX, f64::min);
    r.insert("held_chord_peak_to_trough_db".into(), pt.into());
    // sag release: chord off → a quiet −30 dBFS probe; gain recovery τ
    if v.name.starts_with("edge-breakup") {
        let mut x = chord(48000);
        x.extend(sine(1031.0, 0.0316, 48000, 48000));
        let y = mono(c, reg, &x);
        let gr: Vec<f64> = (0..95)
            .map(|k| {
                let s = 48000 + k * win;
                db(rms(&y[s + lat..s + lat + win]) / rms(&x[s..s + win]))
            })
            .collect();
        let fin = gr[90];
        let pts: Vec<(f64, f64)> = (3..40)
            .map(|k| {
                (
                    k as f64 * win as f64 / fs,
                    (fin - gr[k]).abs().max(1e-6).ln(),
                )
            })
            .collect();
        let n = pts.len() as f64;
        let (mx, my) = pts
            .iter()
            .fold((0.0, 0.0), |a, p| (a.0 + p.0 / n, a.1 + p.1 / n));
        let slope = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum::<f64>()
            / pts.iter().map(|p| (p.0 - mx).powi(2)).sum::<f64>();
        r.insert("sag_release_tau_s".into(), (-1.0 / slope).into());
        r.insert("sag_release_gain_step_db".into(), (fin - gr[0]).into());
    }
    // low E + A dyad: intermodulation below 60 Hz re the 82 Hz component
    if v.name.starts_with("high-gain") || v.name.starts_with("mid-crunch") {
        let n = settle_len();
        let x: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f64 / fs;
                (NOMINAL_PEAK / 2.0 * ((TAU * 82.41 * t).sin() + (TAU * 110.0 * t).sin())) as f32
            })
            .collect();
        let y = mono(c, reg, &x);
        let p = power_spectrum(
            &y[12000..12000 + ANALYSIS_LEN]
                .iter()
                .map(|v| *v as f64)
                .collect::<Vec<_>>(),
        );
        let bin = fs / ANALYSIS_LEN as f64;
        let at = |f: f64| -> f64 {
            let k = (f / bin).round() as usize;
            p[k - 10..=k + 10].iter().sum()
        };
        let low_p: f64 = p[(20.0 / bin) as usize..(60.0 / bin) as usize].iter().sum();
        r.insert(
            "imd_below_60_db_re_82".into(),
            (10.0 * (low_p / at(82.41)).log10()).into(),
        );
    }
    // pink-ish noise at low level: 500 Hz–2 kHz band re 100 Hz band
    {
        let n = settle_len();
        let wn = noise(n, 5);
        let mut b = [0.0f64; 3];
        let x: Vec<f32> = wn
            .iter()
            .map(|w| {
                // Kellet's economy pink filter
                let w = *w as f64;
                b[0] = 0.99765 * b[0] + w * 0.0990460;
                b[1] = 0.96300 * b[1] + w * 0.2965164;
                b[2] = 0.57000 * b[2] + w * 1.0526913;
                ((b[0] + b[1] + b[2] + w * 0.1848) * 0.01) as f32
            })
            .collect();
        let y = mono(c, reg, &x);
        let px = power_spectrum(
            &x[12000..12000 + ANALYSIS_LEN]
                .iter()
                .map(|v| *v as f64)
                .collect::<Vec<_>>(),
        );
        let py = power_spectrum(
            &y[12000..12000 + ANALYSIS_LEN]
                .iter()
                .map(|v| *v as f64)
                .collect::<Vec<_>>(),
        );
        let bin = fs / ANALYSIS_LEN as f64;
        let band = |p: &[f64], lo: f64, hi: f64| -> f64 {
            p[(lo / bin) as usize..(hi / bin) as usize]
                .iter()
                .sum::<f64>()
                / ((hi - lo) / bin)
        };
        let gain = |lo: f64, hi: f64| 10.0 * (band(&py, lo, hi) / band(&px, lo, hi)).log10();
        r.insert(
            "pink_gain_500_2k_minus_100_db".into(),
            (gain(500.0, 2000.0) - gain(80.0, 125.0)).into(),
        );
        r.insert(
            "pink_gain_above_4k_minus_1k_db".into(),
            (gain(4000.0, 12000.0) - gain(900.0, 1100.0)).into(),
        );
        r.insert(
            "pink_gain_2k_3k_minus_1k_db".into(),
            (gain(2000.0, 3000.0) - gain(900.0, 1100.0)).into(),
        );
    }
}

fn settle_len() -> usize {
    12000 + ANALYSIS_LEN
}

fn main() {
    let o = parse_args();
    if o.list {
        for v in load_varieties(o.varieties.as_deref().expect("--varieties FILE")) {
            println!(
                "{} ({} stages, makeup {:+.2} dB)",
                v.name,
                v.stages.len(),
                v.makeup_db
            );
        }
    } else if o.measure {
        measure(&o);
    } else {
        render_file(&o);
    }
}
