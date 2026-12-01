//! Built-in UGens for the microsynth engine.
//!
//! Organized by category:
//! - `math`: Const, BinOp, Neg (arithmetic primitives)
//! - `oscillators`: SinOsc, Saw, Pulse, Tri, Phasor
//! - `bl_oscillators`: BlSaw, BlPulse, BlTri (band-limited via polyBLEP)
//! - `noise`: WhiteNoise, PinkNoise
//! - `filters`: OnePole, BiquadLPF, BiquadHPF, BiquadBPF, BiquadNotch, AllpassFilter,
//!   BiquadPeaking, BiquadLowShelf, BiquadHighShelf, ParametricEq3, CombFilter, GVerb,
//!   Compressor, Limiter
//! - `envelopes`: Line, XLine, Perc, ExpPerc, ASR, ADSR
//! - `delay`: Delay, FeedbackDelay
//! - `distortion`: SoftClip, Overdrive, WaveFolder
//! - `amp`: TubeStage, ToneStack, PowerAmp, Cabinet (guitar, bass and keyboard
//!   amplification: oversampled antialiased tube stages, the passive tone
//!   stack, the output stage, a parametric speaker cabinet)
//! - `steepen`: Steepen (waveform steepening in a bore: brass brightening with a
//!   smooth harmonic envelope)
//! - `modulation`: Chorus, Flanger, Phaser, WowFlutter
//! - `fm`: FmOsc (two-operator FM synthesis with self-feedback), FmOp (one
//!   phase-modulation operator with OPL waveforms, for DX7/OPN/OPL algorithms)
//! - `formant`: Paf (phase-aligned formant generator: one formant of a
//!   harmonic tone, centre and bandwidth as audio-rate controls)
//! - `freqshift`: FreqShift (Hilbert transform frequency shifter)
//! - `lfo`: Lfo (multi-shape unipolar LFO)
//! - `stereo`: StereoWidth, PingPongDelay
//! - `bitcrush`: Bitcrusher (sample rate / bit depth reduction)
//! - `noise`: WhiteNoise, PinkNoise, VinylCrackle (seeded click noise)
//! - `utility`: Pan2, Mix, SampleAndHold, Impulse, Lag, Clip
//! - `plane`: Plane2d (linear interpolation of a quantity over a triangle mesh
//!   in the plane, e.g. formants over the vowel trapezium)
//! - `playbuf`: PlayBuf (sample playback)
//! - `sample_voice`: SampleVoice (one note of a compiled sample program:
//!   region selection, resampling, loops, amp envelope, release triggers,
//!   chokes; bound to an uploaded program by id)
//! - `wavetable`: WaveTable (wavetable oscillator)
//! - `physical`: Pluck (Karplus-Strong), Bowed (waveguide bowed string)
//! - `guitar`: GuitarString (a plucked steel string: two-polarisation
//!   waveguide with a fitted loss filter, stiffness and a parametric pluck)
//! - `modal`: ModalBank (a bank of damped two-pole resonators for modal synthesis)
//! - `turns`: `sin_cos_turns`, sine and cosine of a phase in turns (a helper,
//!   not a UGen)
//! - `spectral`: SpectralFreeze, PitchShift, SpectralFilter, SpectralGate, SpectralBlur, Convolution
//!
//! # Adding a UGen
//!
//! To avoid re-introducing the boilerplate this layer was refactored to remove,
//! follow the shared patterns (see the "Authoring a new UGen" section of
//! `PLAN.md` for the full checklist):
//!
//! - Generate `spec()` with the `ugen_spec!` macro instead of hand-written
//!   `static InputSpec`/`OutputSpec` arrays (hand-write `spec()` only for
//!   control-rate or runtime-computed ports, as in `math::BinOpUGen` / `Bus`).
//! - Read modulatable inputs with [`crate::buffer::read_input`], not the
//!   `map(...).unwrap_or(...)` channel-wrap idiom.
//! - Register below with [`UGenRegistry::register_spec`] — pass only the DSL
//!   name and a factory; ports come from the UGen's own `spec()`.
//! - For a family of near-identical variants, stamp them with a small local
//!   `macro_rules!` (see `biquad_ugen!` in `filters`).

// Declared first with `#[macro_use]` so the `ugen_spec!` macro it defines is
// in scope for every UGen submodule declared below.
#[macro_use]
mod macros;

pub mod amp;
pub mod bitcrush;
pub mod bl_oscillators;
pub mod bus;
pub mod delay;
pub(crate) mod delayline;
pub mod distortion;
pub mod envelopes;
pub mod filters;
pub mod fm;
pub mod formant;
pub mod freqshift;
pub mod guitar;
pub mod lfo;
pub mod math;
pub mod modal;
pub mod modulation;
pub mod noise;
pub mod oscillators;
pub mod partials;
pub mod partials_blend;
pub mod partials_ensemble;
pub mod physical;
pub mod plane;
pub mod playbuf;
pub(crate) mod rng;
pub mod sample_voice;
pub mod spectral;
pub mod steepen;
pub mod stereo;
pub mod table_value;
pub mod turns;
pub mod utility;
pub mod wavetable;

// Re-export everything for convenience.
pub use amp::*;
pub use bitcrush::*;
pub use bl_oscillators::*;
pub use bus::*;
pub use delay::*;
pub use distortion::*;
pub use envelopes::*;
pub use filters::*;
pub use fm::*;
pub use formant::*;
pub use freqshift::*;
pub use guitar::*;
pub use lfo::*;
pub use math::*;
pub use modal::*;
pub use modulation::*;
pub use noise::*;
pub use oscillators::*;
pub use partials::PartialsNoise;
pub use partials_blend::PartialsBlend;
pub use partials_ensemble::PartialsEnsemble;
pub use physical::*;
pub use plane::*;
pub use playbuf::*;
pub use sample_voice::SampleVoice;
pub use spectral::*;
pub use steepen::*;
pub use stereo::*;
pub use table_value::TableValue;
pub use utility::*;
pub use wavetable::*;

use crate::dsl::compiler::UGenRegistry;
use alloc::boxed::Box;

/// Register all built-in UGens with a DSL registry.
///
/// This gives the DSL access to every standard UGen via its camelCase name:
/// `sinOsc`, `saw`, `pulse`, `tri`, `whiteNoise`, `pinkNoise`,
/// `onePole`, `lpf`, `hpf`, `bpf`, `line`, `asr`,
/// `delay`, `pan2`, `mix`, `sampleAndHold`.
///
/// Port specs are derived from each UGen's own `spec()` via
/// [`UGenRegistry::register_spec`], so the port lists live in exactly one
/// place — the UGen definition — rather than being re-declared here. The DSL
/// name stays explicit because it differs from the UGen's internal
/// `spec().name`, and several DSL names can map to the same UGen type.
pub fn register_builtins(reg: &mut UGenRegistry) {
    // -- Oscillators --
    reg.register_spec("sinOsc", || Box::new(SinOsc::new()));
    reg.register_spec("saw", || Box::new(Saw::new()));
    reg.register_spec("pulse", || Box::new(Pulse::new()));
    reg.register_spec("tri", || Box::new(Tri::new()));
    reg.register_spec("phasor", || Box::new(Phasor::new()));

    // -- Band-limited Oscillators (polyBLEP) --
    reg.register_spec("blSaw", || Box::new(BlSaw::new()));
    reg.register_spec("blPulse", || Box::new(BlPulse::new()));
    reg.register_spec("blTri", || Box::new(BlTri::new()));

    // -- Physical Models --
    reg.register_spec("pluck", || Box::new(Pluck::new()));
    reg.register_spec("bowed", || Box::new(Bowed::new()));
    reg.register_spec("modalBank", || Box::new(ModalBank::new()));
    reg.register_spec("guitarString", || Box::new(GuitarString::new()));

    // -- Noise --
    reg.register_spec("whiteNoise", || Box::new(WhiteNoise::new()));
    reg.register_spec("pinkNoise", || Box::new(PinkNoise::new()));
    reg.register_spec("vinylCrackle", || Box::new(VinylCrackle::new()));

    // -- Filters --
    reg.register_spec("onePole", || Box::new(OnePole::new()));
    reg.register_spec("lpf", || Box::new(BiquadLPF::new()));
    reg.register_spec("hpf", || Box::new(BiquadHPF::new()));
    reg.register_spec("bpf", || Box::new(BiquadBPF::new()));
    reg.register_spec("notch", || Box::new(BiquadNotch::new()));
    reg.register_spec("allpass", || Box::new(AllpassFilter::new()));
    reg.register_spec("combFilter", || Box::new(CombFilter::new()));
    reg.register_spec("gverb", || Box::new(GVerb::new()));

    // -- Parametric EQ --
    reg.register_spec("peakingEq", || Box::new(BiquadPeaking::new()));
    reg.register_spec("lowShelf", || Box::new(BiquadLowShelf::new()));
    reg.register_spec("highShelf", || Box::new(BiquadHighShelf::new()));
    reg.register_spec("parametricEq3", || Box::new(ParametricEq3::new()));

    // -- Envelopes --
    reg.register_spec("line", || Box::new(Line::new()));
    reg.register_spec("xLine", || Box::new(XLine::new()));
    reg.register_spec("perc", || Box::new(Perc::new()));
    reg.register_spec("expPerc", || Box::new(ExpPerc::new()));
    reg.register_spec("asr", || Box::new(ASR::new()));
    reg.register_spec("adsr", || Box::new(ADSR::new()));

    // -- Delay --
    reg.register_spec("delay", || Box::new(Delay::new()));
    reg.register_spec("feedbackDelay", || Box::new(FeedbackDelay::new()));

    // -- Utility --
    reg.register_spec("pan2", || Box::new(Pan2::new()));
    reg.register_spec("mix", || Box::new(Mix::new()));
    reg.register_spec("sampleAndHold", || Box::new(SampleAndHold::new()));
    reg.register_spec("impulse", || Box::new(Impulse::new()));
    reg.register_spec("lag", || Box::new(Lag::new()));
    reg.register_spec("clip", || Box::new(Clip::new()));

    // -- Compressor / Limiter --
    reg.register_spec("compressor", || Box::new(Compressor::new()));
    reg.register_spec("limiter", || Box::new(Limiter::new()));

    // -- FM Synthesis --
    reg.register_spec("fmOsc", || Box::new(FmOsc::new()));
    reg.register_spec("fmOp", || Box::new(FmOp::new()));

    // -- Formant Synthesis --
    reg.register_spec("paf", || Box::new(Paf::new()));

    // -- Frequency Shifter --
    reg.register_spec("freqShift", || Box::new(FreqShift::new()));

    // -- Modulation (Chorus, Flanger, Phaser) --
    reg.register_spec("chorus", || Box::new(Chorus::new()));
    reg.register_spec("flanger", || Box::new(Flanger::new()));
    reg.register_spec("phaser", || Box::new(Phaser::new()));
    reg.register_spec("wowFlutter", || Box::new(WowFlutter::new()));

    // -- Stereo Effects --
    reg.register_spec("stereoWidth", || Box::new(StereoWidth::new()));
    reg.register_spec("pingPongDelay", || Box::new(PingPongDelay::new()));

    // -- Bitcrusher --
    reg.register_spec("bitcrusher", || Box::new(Bitcrusher::new()));

    // -- Distortion --
    reg.register_spec("softClip", || Box::new(SoftClip::new()));
    reg.register_spec("overdrive", || Box::new(Overdrive::new()));
    reg.register_spec("waveFolder", || Box::new(WaveFolder::new()));

    // -- Guitar and keyboard amplification --
    reg.register_spec("tubeStage", || Box::new(TubeStage::new()));
    reg.register_spec("toneStack", || Box::new(ToneStack::new()));
    reg.register_spec("powerAmp", || Box::new(PowerAmp::new()));
    reg.register_spec("cabinet", || Box::new(Cabinet::new()));

    // -- Waveform steepening --
    reg.register_spec("steepen", || Box::new(Steepen::new()));

    // -- LFO --
    reg.register_spec("lfo", || Box::new(Lfo::new()));

    // -- Interpolation over a plane --
    reg.register_spec("plane2d", || Box::new(Plane2d::new()));

    // -- Bus / Routing --
    reg.register_spec("audioIn", || Box::new(AudioIn));

    // -- Wavetable --
    reg.register_spec("waveTable", || Box::new(WaveTable::new()));

    // -- Spectral Processing --
    reg.register_spec("spectralFreeze", || Box::new(SpectralFreeze::new()));
    reg.register_spec("pitchShift", || Box::new(PitchShift::new()));
    reg.register_spec("spectralFilter", || Box::new(SpectralFilter::new()));
    reg.register_spec("spectralGate", || Box::new(SpectralGate::new()));
    reg.register_spec("spectralBlur", || Box::new(SpectralBlur::new()));
    reg.register_spec("convolution", || Box::new(Convolution::new()));

    // -- Pre-built wavetable oscillators --
    reg.register_spec("sinTable", || Box::new(sine_table()));
    reg.register_spec("sawTable", || Box::new(saw_table()));
    reg.register_spec("triTable", || Box::new(tri_table()));
    reg.register_spec("squareTable", || Box::new(square_table()));
}

/// Register every built-in **table-bound** UGen kind (MOT-634's
/// `UGenRegistry::register_table_bound` mechanism) — disjoint from
/// [`register_builtins`] because a table-bound kind's factory needs a
/// resolved [`crate::coeff_table::CoeffTable`] at construction time, which no
/// bare `fn() -> Box<dyn UGen>` factory can capture (see
/// `docs/coeff-table-bank-format.md`). Call this alongside `register_builtins`
/// from any host that resolves table-bound kinds. This registration is not
/// itself `ir`-gated — `IrSynthDef::compile_with_tables` (the step that
/// actually resolves a `table_bindings` entry) is the `ir`-gated one — so
/// calling this unconditionally costs binary size even when `ir` is off and
/// the registration goes unused (see `docs/coeff-table-bank-format.md`'s
/// wasm-reachability section).
///
/// Callers today (MOT-640): all five `UGenRegistry` construction sites in
/// `src/web.rs` (`ms_init_with_bus`, `ms_init`, `ms_routing_init`,
/// `WebSynth::new`, `validate_dsl`) — every wasm entry point that builds a
/// registry calls this. The two native-CLI registry sites in
/// `src/bin/microsynth-cli.rs` do not call this yet; that binary isn't
/// wasm-reachable (its `std` feature requirement excludes it from any `--lib`
/// wasm build) and is a separate, real gap for a table-bound kind used
/// natively via the CLI, not covered by MOT-640's wasm-reachability scope.
///
/// Currently registers `partialsNoise` (`ugens::partials`, MOT-636),
/// `partialsBlend` (`ugens::partials_blend`), `partialsEnsemble`
/// (`ugens::partials_ensemble`), `tableValue` (`ugens::table_value`), the
/// table-bound form of `guitarString` (`ugens::guitar`, its commuted body
/// residual), and the program-bound `sampleVoice` (`ugens::sample_voice`),
/// whose binding names a registered sample program instead of a table
/// (`docs/sample-program-format.md`).
pub fn register_table_bound_builtins(reg: &mut UGenRegistry) {
    partials::register(reg);
    partials_blend::register(reg);
    partials_ensemble::register(reg);
    table_value::register(reg);
    sample_voice::register(reg);
    guitar::register(reg);
}
