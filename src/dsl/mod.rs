//! Text-based DSL for defining synthesis graphs, effects, and routing.
//!
//! The microsynth DSL uses a Haskell-inspired syntax for declaring synthesis
//! graphs (SynthDefs), audio buses, and signal routing chains. It compiles
//! to the engine's internal audio graph representation.
//!
//! # SynthDef Declarations
//!
//! A SynthDef defines a reusable synthesis template. Syntax:
//!
//! ```text
//! synthdef NAME PARAM=DEFAULT ... = BODY
//! ```
//!
//! Parameters are named with default values. The body is an expression whose
//! result is the SynthDef's audio output. Parameters can be changed at runtime
//! with optional glide/portamento for smooth transitions.
//!
//! ```text
//! -- A simple sine oscillator
//! synthdef tone freq=440.0 amp=0.5 =
//!   sinOsc freq 0.0 * amp
//!
//! -- Subtractive synth with filter and envelope
//! synthdef pad freq=440.0 gate=1.0 amp=0.5 =
//!   let osc = saw freq
//!   let env = asr gate 0.3 1.0
//!   let filt = lpf osc (freq * 4.0) 2.0
//!   filt * env * amp
//!
//! -- Percussive hi-hat
//! synthdef hihat amp=0.3 =
//!   let env = perc 0.001 0.08
//!   let sig = whiteNoise
//!   let filt = hpf sig 8000.0 1.0
//!   filt * amp * env
//! ```
//!
//! # Expressions
//!
//! ## Numeric Literals
//!
//! Floating-point numbers: `440.0`, `0.5`, `42` (integer form is also valid).
//!
//! ## Variables
//!
//! Reference parameters or let-bound names by identifier: `freq`, `osc`, `env`.
//!
//! ## Function Application
//!
//! UGens are called by juxtaposition (whitespace-separated positional arguments):
//!
//! ```text
//! sinOsc freq 0.0        -- sinOsc with freq and phase arguments
//! lpf sig cutoff q       -- low-pass filter with three arguments
//! whiteNoise             -- zero-argument UGens need no args
//! ```
//!
//! ## Arithmetic Operators
//!
//! Standard arithmetic with conventional precedence:
//!
//! - `*`, `/` — multiplication, division (higher precedence)
//! - `+`, `-` — addition, subtraction (lower precedence)
//! - `-x` — unary negation (highest precedence)
//!
//! ```text
//! osc * env * amp            -- multiply signals together
//! freq + 100.0               -- offset a frequency
//! dry * (1.0 - wet) + sig * wet  -- wet/dry crossfade
//! ```
//!
//! ## Parentheses
//!
//! Use parentheses to override precedence or group sub-expressions:
//!
//! ```text
//! lpf osc (freq * 4.0) 2.0   -- freq * 4.0 is a single argument to lpf
//! (a + b) * c                 -- addition before multiplication
//! ```
//!
//! # Let-Bindings
//!
//! Bind intermediate results to names for readability and reuse.
//!
//! ## Statement-level (newline or `;` separated)
//!
//! ```text
//! synthdef example freq=440.0 =
//!   let osc = sinOsc freq 0.0
//!   let env = perc 0.01 0.5
//!   osc * env
//! ```
//!
//! ## Inline with `in`
//!
//! ```text
//! synthdef example = let x = 3.0; y = 4.0 in x + y
//! ```
//!
//! # Comments
//!
//! Line comments start with `--` and extend to the end of the line:
//!
//! ```text
//! -- This is a comment
//! synthdef test = 1.0  -- inline comment
//! ```
//!
//! # Built-in UGens
//!
//! ## Oscillators
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `sinOsc` | `freq` (Hz), `phase` (radians) | Sine wave oscillator \[-1, 1\] |
//! | `saw` | `freq` (Hz) | Sawtooth wave \[-1, 1\] |
//! | `pulse` | `freq` (Hz), `width` (\[0, 1\]) | Pulse/square wave with variable duty cycle |
//! | `tri` | `freq` (Hz) | Triangle wave \[-1, 1\] |
//! | `phasor` | `freq` (Hz) | Ramp oscillator \[0, 1\] |
//!
//! ```text
//! sinOsc 440.0 0.0         -- 440 Hz sine, zero phase
//! saw 110.0                -- 110 Hz sawtooth
//! pulse 220.0 0.5          -- 220 Hz square wave (50% duty)
//! pulse 220.0 0.1          -- 220 Hz narrow pulse (10% duty)
//! tri 330.0                -- 330 Hz triangle
//! ```
//!
//! ## Wavetable Oscillators
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `waveTable` | `freq` (Hz) | Wavetable oscillator (custom waveform) |
//! | `sinTable` | `freq` (Hz) | Pre-built sine wavetable |
//! | `sawTable` | `freq` (Hz) | Pre-built sawtooth wavetable |
//! | `triTable` | `freq` (Hz) | Pre-built triangle wavetable |
//! | `squareTable` | `freq` (Hz) | Pre-built square wavetable |
//!
//! ```text
//! sinTable 440.0           -- wavetable sine at 440 Hz
//! sawTable 110.0           -- wavetable sawtooth at 110 Hz
//! ```
//!
//! ## Noise Generators
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `whiteNoise` | _(none)_ | Uniform white noise \[-1, 1\] |
//! | `pinkNoise` | _(none)_ | 1/f pink noise (Voss-McCartney algorithm) |
//!
//! ```text
//! whiteNoise               -- full-spectrum noise
//! pinkNoise                -- spectrally weighted noise (more bass)
//! ```
//!
//! ## Filters
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `onePole` | `in`, `coeff` (\[-1, 1\]) | One-pole low/high-pass filter |
//! | `lpf` | `in`, `freq` (Hz), `q` | Second-order Butterworth low-pass filter |
//! | `hpf` | `in`, `freq` (Hz), `q` | Second-order high-pass filter |
//! | `bpf` | `in`, `freq` (Hz), `q` | Second-order band-pass filter |
//! | `notch` | `in`, `freq` (Hz), `q` | Second-order notch (band-reject) filter |
//! | `allpass` | `in`, `freq` (Hz), `q` | Second-order allpass filter (phase shift) |
//! | `combFilter` | `in`, `delay` (sec), `feedback` | IIR feedback comb filter |
//! | `gverb` | `in`, `roomsize`, `damping`, `wet`, `dry` | Schroeder reverb (stereo output) |
//!
//! ```text
//! lpf sig 1000.0 1.0       -- low-pass at 1 kHz, Q=1
//! hpf sig 200.0 0.7        -- high-pass at 200 Hz
//! bpf noise 800.0 10.0     -- narrow band-pass at 800 Hz
//! combFilter sig 0.01 0.7  -- comb filter, 10ms delay, 70% feedback
//! gverb sig 0.8 0.5 0.3 0.7  -- reverb: room=0.8, damp=0.5, wet=0.3, dry=0.7
//! ```
//!
//! ## Modal Synthesis
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `modalBank` | `in`, `freq` (Hz), `damp`, `pos` (0–1), `bright` (0–1), `alpha`, then `r0 g0 d0` … `r31 g31 d31` | Bank of up to 32 damped two-pole resonators: mode K rings at `rK · freq` with gain `gK` and T60 `dK` seconds (at C4) |
//!
//! The excitation goes in `in`; the mode table is three ports per mode
//! (ratio, gain, T60 at C4), unused modes left at ratio 0. `damp` scales
//! every decay (lower it to choke), `pos` weights slot K by
//! `sin(π · pos · (K+1))` (0 = off), `bright` is the mallet hardness (a
//! lowpass on each mode's input weight, 100 Hz at 0 to 25.6 kHz at 1) and
//! `alpha` keytracks the decays as `(freq / C4)^(-alpha)`. A free–free bar:
//!
//! ```text
//! synthdef bar freq=440.0 =
//!   modalBank (impulse 0.0) freq 1.0 0.22 0.7 1.0  1.0 1.0 2.0  2.756 0.5 0.8  5.404 0.3 0.4
//! ```
//!
//! ## Plucked string
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `guitarString` | `freq` (Hz), `gate`, `vel` (0–1), `string` (1–6, -1 = rule), `pos` (mm from saddle), `angle` (deg), `hard` (0–1), `width` (mm), `damp` (0–1), `exc`, `seed`, `rel` (s), `vary` (0–1), `tap` (0 out, 1 bridge) | A plucked steel string: two detuned polarisations, a loss filter fitted to measured decays, stiffness from `B`, a parametric pluck |
//!
//! A rise of `gate` plucks and a fall damps (a release ramp, not a cut);
//! the node reports done once it has rung out. Velocity changes the pluck's
//! contact time and a dynamic lowpass, so loud notes are brighter. The
//! ports are per-note controls only; the instrument's constants (per string:
//! open pitch, inharmonicity `B`, T60 at the open fundamental and at three
//! anchor frequencies, the bridge's share of the decay, the polarisations'
//! detune and loss ratio; per instrument: scale length, the polarisations'
//! output mix, the velocity→brightness mapping) are a string set read from a
//! bound coefficient table, with a built-in default (standard tuning, a
//! light steel set) when none is bound. The mapping is in `ugens::guitar`'s
//! module doc. Negative literals in positional arguments need parentheses.
//! A string into a low body mode (188 Hz) on a `modalBank` held at 100 Hz:
//!
//! ```text
//! synthdef gtr freq=220.0 gate=1.0 vel=0.8 =
//!   let s = guitarString freq gate vel
//!   s + modalBank s 100.0 1.0 0.0 1.0 0.0 1.88 0.7 0.44
//! ```
//!
//! ## Envelopes
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `line` | `start`, `end`, `dur` (sec) | Linear ramp from start to end, holds at end |
//! | `perc` | `attack` (sec), `release` (sec) | Percussive envelope (attack then release) |
//! | `asr` | `gate`, `attack` (sec), `release` (sec) | Attack-sustain-release (gate-controlled) |
//! | `adsr` | `gate`, `attack`, `decay`, `sustain`, `release` | Full ADSR envelope |
//!
//! ```text
//! perc 0.001 0.1           -- sharp attack, short release
//! asr gate 0.01 0.5        -- gate-controlled with 10ms attack, 500ms release
//! adsr gate 0.01 0.1 0.7 0.5  -- ADSR: 10ms atk, 100ms dec, 70% sus, 500ms rel
//! line 0.0 1.0 2.0         -- ramp from 0 to 1 over 2 seconds
//! ```
//!
//! ## Delay
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `delay` | `in`, `time` (sec, max 5s) | Simple delay line (no feedback) |
//! | `feedbackDelay` | `in`, `time` (sec), `feedback` | Delay with feedback for echo/dub effects |
//!
//! `feedbackDelay` feeds the output back into the delay line:
//! `y[n] = x[n] + feedback * y[n - time]`. Use feedback values
//! between 0.0 and 0.9 for clean repeating echoes; higher values
//! (up to 0.999) produce dub-style runaway repeats.
//!
//! ```text
//! delay sig 0.25                  -- quarter-second delay (no repeats)
//! feedbackDelay sig 0.3 0.5       -- 300ms echo, 50% feedback
//! feedbackDelay sig 0.5 0.7       -- half-second dub delay
//! ```
//!
//! ## Dynamics
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `compressor` | `in`, `sidechain`, `threshold` (dB), `ratio`, `attack` (sec), `release` (sec), `makeup` (dB) | Feed-forward compressor with sidechain |
//!
//! The compressor reduces dynamic range by attenuating signals whose
//! sidechain input exceeds the threshold. The `sidechain` input controls
//! what signal is used for level detection — pass the same signal as `in`
//! for normal compression, or a different signal for sidechain compression
//! (e.g. ducking synths when a kick hits).
//!
//! - `threshold`: level in dB above which compression begins (e.g. -10.0)
//! - `ratio`: compression ratio (e.g. 4.0 = 4:1 compression)
//! - `attack`: how fast the compressor reacts to level increases (seconds)
//! - `release`: how fast the compressor recovers after level drops (seconds)
//! - `makeup`: gain in dB added after compression to restore volume
//!
//! ```text
//! -- Self-sidechain compression (normal compressor)
//! compressor sig sig (0.0 - 10.0) 4.0 0.01 0.1 6.0
//!
//! -- Sidechain compression: duck pads when kick hits
//! -- (in a routing context, kick feeds sidechain input)
//! compressor padSig kickSig (0.0 - 20.0) 8.0 0.001 0.1 0.0
//! ```
//!
//! ### Sidechain Compression with Routing
//!
//! To use sidechain compression in a routing graph, define the compressor
//! effect as a SynthDef with `audioIn` for the main signal and `sidechainIn`
//! for the detector signal:
//!
//! ```text
//! -- Self-compressing effect
//! synthdef busComp threshold=-10.0 ratio=4.0 makeup=6.0 =
//!   let sig = audioIn
//!   compressor sig sig threshold ratio 0.01 0.1 makeup
//!
//! -- Ducking effect: the detector hears another bus
//! synthdef duck threshold=-20.0 ratio=4.0 =
//!   compressor audioIn sidechainIn threshold ratio 0.005 0.15 0.0
//!
//! bus drums 2
//! route drums => busComp => main
//! ```
//!
//! `sidechainIn` is an audio input like `audioIn`, named `"sidechain"`; a def
//! holds one such node however often the name appears. A routing session
//! connects it to the bus given as the effect's sidechain
//! ([`RoutingGraph::add_effect_with_sidechain`](crate::RoutingGraph::add_effect_with_sidechain),
//! or the wasm export `ms_routing_add_effect_sidechain`); with no sidechain bus
//! it receives silence, so the compressor above leaves its input alone. The
//! `route` statement of this language has no sidechain clause. A sidechain bus
//! that receives audio from the effect it keys (directly or through other
//! effects) is a cycle, which `Engine::build_routing_checked` refuses. The
//! compressor detects per channel without linking: a sidechain signal panned
//! off-centre ducks the target's channels unequally, and a one-channel target
//! keyed by a two-channel bus comes out as two channels with unequal ducking.
//!
//! ## FM Synthesis
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `fmOsc` | `freq` (Hz), `ratio`, `index`, `feedback` | Two-operator FM oscillator with self-feedback |
//! | `fmOp` | `freq` (Hz), `pm` (rad), `level`, `feedback`, `wave`, `phase_reset` | One phase-modulation operator (OPL waveforms 0–7) for building DX7/YM2612/OPL algorithms |
//!
//! The FM oscillator implements phase modulation: a modulator sine wave
//! modulates the phase of a carrier sine wave. `ratio` sets the modulator
//! frequency relative to the carrier. `index` controls modulation depth
//! (brightness). `feedback` feeds the modulator's previous output back
//! into its own phase for DX7-style harsh/noise timbres.
//!
//! ```text
//! fmOsc 440.0 1.0 2.0 0.0     -- electric piano: ratio=1, index=2
//! fmOsc 440.0 1.4 5.0 0.0     -- metallic bell: ratio=1.4, index=5
//! fmOsc 440.0 1.0 3.0 0.5     -- DX7 brass: ratio=1, index=3, feedback=0.5
//! ```
//!
//! `fmOp` is a single operator; algorithms are ordinary graph wiring. A
//! modulator's `level` is the index (peak phase deviation, radians) it
//! imposes on the operator whose `pm` it feeds:
//!
//! ```text
//! synthdef epiano freq=440.0 gate=1.0 vel=0.8 =
//!   let m = fmOp (freq * 14.0) 0.0 (expPerc 0.001 0.25 * vel * 2.0) 0.0 0.0
//!   let c = fmOp freq m (expPerc 0.002 2.5) 0.0 0.0
//!   c * 0.5
//! ```
//!
//! ## Formant Synthesis
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `paf` | `freq` (Hz), `center` (Hz), `bw` (Hz, −6 dB), `amp`, `phase_reset` | One phase-aligned formant (Puckette's PAF): harmonics of `freq` under a peak at `center` |
//!
//! Every output component is a harmonic of `freq`, wherever `center` lies,
//! so a formant can sit between harmonics or sweep across them without
//! beating; `center` and `bw` are audio-rate. A vowel is a few `paf`s on
//! one `freq`, summed with per-formant levels:
//!
//! ```text
//! synthdef ah freq=220.0 gate=1.0 =
//!   let v = paf freq 730.0 160.0 1.0 0.0 + paf freq 1090.0 170.0 0.5 0.0 + paf freq 2440.0 200.0 0.25 0.0
//!   v * asr gate 0.05 0.2 * 0.2
//! ```
//!
//! ## Frequency Shifter
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `freqShift` | `in`, `shift` (Hz) | Hilbert-transform single-sideband frequency shifter |
//!
//! Shifts all frequencies by a fixed Hz offset. Small values (0.5–6 Hz)
//! simulate Leslie/rotary speaker effects for Hammond organ. Larger values
//! create metallic, ring-mod-like timbres.
//!
//! ```text
//! freqShift sig 2.0            -- slow Leslie-style shifting
//! freqShift sig 100.0          -- metallic ring-mod effect
//! ```
//!
//! ## Modulation Effects
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `chorus` | `in`, `rate` (Hz), `depth` (sec), `mix` | Stereo chorus (LFO-modulated delay) |
//! | `flanger` | `in`, `rate` (Hz), `depth` (sec), `feedback`, `mix` | Flanger (short modulated delay + feedback) |
//! | `phaser` | `in`, `rate` (Hz), `depth`, `feedback`, `mix` | 4-stage allpass phaser |
//!
//! ```text
//! chorus sig 1.0 0.003 0.5     -- classic chorus: 1Hz rate, 3ms depth
//! flanger sig 0.3 0.002 0.5 0.5  -- jet flanger
//! phaser sig 0.4 0.7 0.3 0.5  -- slow phaser sweep
//! ```
//!
//! ## Stereo Effects
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `stereoWidth` | `in`, `width` (0–1) | Stereo widener via Haas effect |
//! | `pingPongDelay` | `in`, `time` (sec), `feedback`, `mix` | Stereo ping-pong delay |
//!
//! ```text
//! stereoWidth sig 0.7          -- widen stereo image
//! pingPongDelay sig 0.25 0.4 0.4  -- bouncing delay
//! ```
//!
//! ## LFO (Low Frequency Oscillator)
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `lfo` | `freq` (Hz), `shape` (0–3) | Multi-shape unipolar LFO \[0, 1\] |
//!
//! Dedicated modulation source with unipolar \[0, 1\] output. Shape selects waveform:
//! 0=sine, 1=triangle, 2=sawtooth, 3=square. Non-integer values crossfade.
//!
//! ```text
//! -- Wobble bass: LFO modulates filter cutoff
//! synthdef wobbleBass freq=55.0 rate=5.0 =
//!   let osc = blSaw freq
//!   let mod = lfo rate 0.0
//!   let cutoff = mod * 4000.0 + 100.0
//!   lpf osc cutoff 8.0
//!
//! -- Stepped wobble: quantized LFO steps
//! synthdef steppedWobble freq=55.0 rate=4.0 steps=8.0 =
//!   let osc = blSaw freq
//!   let mod = lfo rate 2.0
//!   let stepped = sampleAndHold mod (impulse steps)
//!   let cutoff = stepped * 4000.0 + 100.0
//!   lpf osc cutoff 8.0
//!
//! -- Square LFO for tremolo gating
//! lfo 4.0 3.0                       -- 4Hz square gate
//! ```
//!
//! ## Distortion
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `softClip` | `in`, `drive` | Hyperbolic tangent soft clipper, output bounded to (-1, 1) |
//! | `overdrive` | `in`, `drive`, `tone`, `mix` | Asymmetric tube-style overdrive with tone and mix |
//! | `waveFolder` | `in`, `drive`, `symmetry` | Wavefolder distortion for aggressive harmonic generation |
//!
//! `waveFolder` folds the signal back at ±1 instead of clipping. At high drive
//! values it creates the dense, metallic harmonic content characteristic of neuro
//! bass and Buchla-style timbres. `symmetry` (default 0.0) adds DC offset before
//! folding to introduce even harmonics.
//!
//! ```text
//! softClip sig 3.0              -- warm tanh saturation
//! overdrive sig 4.0 0.5 1.0     -- tube-style overdrive
//! waveFolder sig 1.0 0.0        -- gentle fold, odd harmonics only
//! waveFolder sig 4.0 0.0        -- aggressive neuro bass folding
//! waveFolder sig 3.0 0.3        -- asymmetric fold, even+odd harmonics
//!
//! -- FM Neuro Bass: FM synthesis into wavefolder
//! synthdef neuroBass freq=55.0 =
//!   let fm = fmOsc freq 1.0 5.0 0.5
//!   waveFolder fm 3.0 0.0
//! ```
//!
//! ## Guitar and Keyboard Amplification
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `tubeStage` | `in`, `drive`, `bias`, `asym`, `hpf`, `lpf`, `cathode`, `cathodeDb`, `block`, `recover`, `level`, `mix`, `os` | One triode gain stage: oversampled, antialiased asymmetric soft clipper between a coupling high-pass, a cathode shelf and a plate low-pass, with a grid-conduction bias shift and a 10 Hz output coupling high-pass |
//! | `toneStack` | `in`, `bass`, `mid`, `treble`, `model`, `level` | The passive three-knob tone stack (five component sets), with a fixed makeup so the knobs change tone, not level, at 1 kHz |
//! | `powerAmp` | `in`, `drive`, `asym`, `xover`, `sag`, `sagTime`, `xfmr`, `resonance`, `resHz`, `presence`, `tremRate`, `tremDepth`, `level`, `os` | Output stage: push-pull to single-ended clipping, crossover, supply sag, transformer saturation, speaker resonance and presence, bias tremolo |
//! | `cabinet` | `in`, `model`, `bright`, `low`, `level` | Parametric speaker cabinet: five voicings (`closed-4x12`, `open-1x12`, `open-2x12-dark`, `bass-4x10`, `bass-1x15`) |
//!
//! An amplifier is a chain of these stages. `tubeStage` and `powerAmp`
//! oversample (`os`, default 4) and delay their signal by 24 samples: blend
//! dry signal with `tubeStage`'s latency-matched `mix`, not by summing with
//! the undelayed input. Defaults: `tubeStage` drive 12 dB, bias 0.2, asym
//! 0.2, hpf 20 Hz, lpf 12 kHz, cathode 0 (bypass), cathodeDb 6, block 0.2,
//! recover 0.06 s, level 0 dB, mix 1, os 4; `toneStack` knobs 0.5, model 0,
//! level 0; `powerAmp` drive 6 dB, asym 0, xover 0.1, sag 0.3, sagTime 0.15
//! s, xfmr 0.2, resonance 3 dB at resHz 100, presence 3 dB, tremRate 5 Hz,
//! tremDepth 0, level 0, os 4; `cabinet` model 0, bright 0, low 0, level 0.
//!
//! ```text
//! cabinet (tubeStage sig 12.0) 1.0      -- one stage into the open 1x12
//!
//! -- a small clean amplifier
//! synthdef cleanAmp freq=196.0 gate=1.0 =
//!   let sig = blSaw freq * asr gate 0.005 0.3 * 0.3
//!   let pre = tubeStage sig 8.0 0.15 0.1 20.0 14000.0 0.0 6.0 0.1
//!   let ts = toneStack pre 0.45 0.5 0.65 2.0
//!   cabinet (powerAmp ts 0.0 0.0 0.05 0.15) 1.0
//! ```
//!
//! ## Waveform Steepening
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `steepen` | `in`, `freq`, `drive`, `k1`, `k2`, `stages`, `ref_hz`, `ref_amp`, `tau` | Nonlinear propagation in a bore: compressions advance, rarefactions lag, so the wave steepens towards a shock as `drive` goes 0 → 1 |
//!
//! The brightening of a loud brass tone. `drive` 1 is the shock of a sine of
//! peak `ref_amp` (default 1) at `ref_hz` (default C4); `freq` keytracks the
//! de-emphasis corners (`k1`, `k2` × `freq`, defaults 0.573 and 1.5) and the
//! time scale, so every pitch steepens alike. Below the shock the harmonic
//! envelope falls smoothly, with no holes; `drive` 0 is a short pure delay.
//! `stages` (default 16) and `tau` (total base delay at `ref_hz`, default 0
//! = automatic) are per-instrument constants.
//!
//! ```text
//! synthdef horn freq=261.63 vel=1.0 gate=1.0 =
//!   let env = asr gate 0.03 0.06
//!   let src = blSaw freq * 0.3 + sinOsc freq 0.0 * 0.7
//!   steepen src freq (vel * vel * env) 0.573 1.5 16.0 261.63 1.0 0.0 * env * 0.3
//! ```
//!
//! ## Bitcrusher
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `bitcrusher` | `in`, `bits`, `downsample` | Lo-fi bit/sample rate reduction |
//!
//! ```text
//! bitcrusher sig 8.0 4.0       -- 8-bit at 1/4 sample rate
//! ```
//!
//! ## Utility
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `pan2` | `in`, `pos` (\[-1, 1\]) | Equal-power stereo panner (-1=left, 1=right) |
//! | `mix` | `in` | Sum multichannel signal to mono |
//! | `sampleAndHold` | `in`, `trig` | Sample input value on trigger rising edge |
//! | `impulse` | `freq` (Hz) | Periodic impulse train (1.0 once per period) |
//! | `lag` | `in`, `time` (sec) | Exponential smoothing (low-pass) |
//! | `clip` | `in`, `lo`, `hi` | Hard clamp signal to \[lo, hi\] range |
//!
//! ```text
//! pan2 sig 0.0             -- center pan
//! pan2 sig (0.0 - 0.5)     -- pan left
//! mix stereoSig            -- downmix to mono
//! impulse 4.0              -- trigger 4 times per second
//! lag sig 0.1              -- smooth signal with 100ms lag
//! clip sig (0.0 - 1.0) 1.0 -- clip to [-1, 1]
//! ```
//!
//! ## Interpolation Over a Plane
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `plane2d` | `x`, `y`, `n`, `blend`, `axis`, `lo`, `hi`, `step`, then `v0` … `v15`, `px0 py0` … `px31 py31`, `tri0` … `tri63` | A quantity given at `n` vertices of a triangle mesh, interpolated barycentrically at `(x, y)`; ghost points clamp positions outside the vertices' hull to its edge |
//!
//! Points `0 … n−1` carry the values `v0 …`; the other points named by the
//! triangles are ghosts valued at the nearest point of the valued hull.
//! Each `triK` packs a triangle's point indices as `a + 32·b + 1024·c`
//! (−1 = unused). `axis` 1 or 2 multiplies the result by the exponential
//! `lo · (hi / lo)^c` of `x` or `y` (`step > 0`: its piecewise-linear
//! interpolation, no segment wider than `step`). The mesh is a table of
//! per-instrument constants, written by a generator as inline consts in the
//! IR; the output is recomputed only when the position moves.
//!
//! ## Partial Banks (bound to an uploaded table)
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `partialsNoise` | `freq`, `gain` | Harmonic partials at `m · freq` plus noise bands, amplitudes from one channel of a per-pitch coefficient table |
//! | `partialsBlend` | `freq`, `gain0` … `gain3` | One partial bank blending up to four table channels by audio-rate gains (one sine per partial whatever the channels) |
//! | `partialsEnsemble` | `freq`, `gain0` … `gain3`, `players`, `spread` (cents), `vib` (cents), `onset` (s), `width` (0–1), `ctrl` (samples), `phase` (0–1) | `partialsBlend` sounding as a section of `players`: each partial one sine under a seeded random complex envelope with the statistics of that many detuned players; stereo out |
//! | `tableValue` | `freq`, `slot`, `default` | Entry metadata `value.<slot>` of the bound table, interpolated at `freq` (a per-register constant) |
//!
//! None is written in DSL text: the table is uploaded at run time
//! (`ms_coeff_table_register`; `docs/coeff-table-bank-format.md`) and an IR
//! def binds the node to it through `table_bindings`. Entries are
//! interpolated linearly in f0 between the two bracketing the current
//! `freq`. `partialsEnsemble`'s `players` sets how much each partial's level
//! wanders (`1` none, as one player; large, a Rayleigh wander), `spread` and
//! `vib` how fast (the players' detune and the part of their vibrato that is
//! not common to the section), `onset` smears the attack over that many
//! seconds, `width` decorrelates the right channel, `phase` scatters the
//! partials' start phases; all of these are read at the voice's first sample
//! and every random draw is seeded from the voice. With the default `spread`
//! 0 and `vib` 0 the players have no detune: each partial is held at one
//! random level and phase for the whole note (steady within a note,
//! different from note to note). A moving section needs a spread, e.g. the
//! string sections' `spread` 5, `vib` = the instrument's vibrato depth in
//! cents, `onset` 0.013, `width` 0.7, `players` 6 (small) or 1e6 (large). A `tableValue` bound to the
//! bank's own table carries a def's register-dependent constants (vibrato
//! rate, envelope times) beside the spectra. See `src/ugens/partials.rs`,
//! `partials_blend.rs`, `partials_ensemble.rs`, `table_value.rs`.
//!
//! ```text
//! IR nodes: Param freq, …,
//!           UGen partialsEnsemble <- freq:0, gains:1-4, consts [(5, 6.0), (6, 5.0), (9, 0.7)]
//!           UGen tableValue       <- freq:0, consts [(1, 2.0)]   -- value.2 of the same table
//! table_bindings: [{ node: <partialsEnsemble>, table_id: T }, { node: <tableValue>, table_id: T }]
//! ```
//!
//! ## Sample Playback (bound to an uploaded program)
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `sampleVoice` | `freq`, `gate`, `vel`, `amp`, `seed`, `bend`, `quality` (all optional) | One note of a compiled sample program (an SFZ instrument compiled to a spec): region selection by key, velocity, round robin and `rand`; resampling; loops with crossfades; amp envelope; release triggers; chokes and polyphony limits. Stereo out |
//!
//! Like `partialsNoise`, it is not written in DSL text: the program it plays
//! is uploaded at run time (`ms_sample_register`, `ms_sample_program_register`;
//! `docs/sample-bank-format.md`, `docs/sample-program-format.md`) and an IR
//! def binds the node to it through `table_bindings` (the kind is
//! program-bound, so the id names a program). `freq` selects the key
//! (`round(69 + 12 log2(freq / 440))`; the fraction is a tuning offset),
//! `gate` starts and releases the note, `vel` is velocity 0..1, `amp` a
//! linear output gain (velocity is the program's), `seed` makes the `rand`
//! draws reproducible, `bend` is -1..1 in each region's bend range, and
//! `quality` picks the resampler (0 linear, 1 cubic Hermite, 2 the default
//! windowed sinc). The node reports done when every region it started has
//! ended. See `src/ugens/sample_voice.rs`.
//!
//! ```text
//! IR nodes: Param freq, Param gate (default 0), Param vel,
//!           UGen sampleVoice  <- freq:0, gate:1, vel:2, consts [(3, gain), (4, seed)]
//! table_bindings: [{ node: <sampleVoice>, table_id: <program id> }]
//! ```
//!
//! ## Spectral Processing
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `spectralFreeze` | `in`, `trig` | Capture and hold spectrum on trigger positive edge |
//! | `pitchShift` | `in`, `shift` (ratio) | Phase vocoder pitch shifting (1.0=unison, 2.0=octave up) |
//! | `spectralFilter` | `in`, `freq` (Hz), `bandwidth` (Hz), `gain` | Frequency-domain Gaussian bandpass/notch |
//! | `spectralGate` | `in`, `threshold` (0–1) | Zero bins below threshold × max magnitude |
//! | `spectralBlur` | `in`, `blur` (0–1) | Temporal magnitude smoothing (0=pass-through, 1=infinite hold) |
//! | `convolution` | `in`, `mix` (0–1) | FFT overlap-add convolution with impulse response |
//!
//! Spectral UGens process audio in the frequency domain using STFT (Short-Time
//! Fourier Transform). Each UGen internally handles windowing, FFT, spectral
//! modification, IFFT, and overlap-add. They introduce `fft_size` samples of
//! latency (typically 2048 samples ≈ 46ms at 44100 Hz).
//!
//! ```text
//! -- Freeze a pad's spectrum
//! synthdef frozenPad freq=440.0 trig=0.0 =
//!   spectralFreeze (saw freq) trig
//!
//! -- Pitch shift up one octave
//! synthdef shifted freq=440.0 =
//!   pitchShift (saw freq) 2.0
//!
//! -- Spectral noise gate
//! synthdef gated freq=440.0 threshold=0.1 =
//!   spectralGate (saw freq) threshold
//!
//! -- Spectral blur (smeared pad)
//! synthdef blurred freq=440.0 blur=0.8 =
//!   spectralBlur (saw freq) blur
//!
//! -- Spectral filter boost
//! synthdef filtered freq=440.0 =
//!   spectralFilter (whiteNoise) 1000.0 200.0 5.0
//! ```
//!
//! ## Bus / Routing
//!
//! | Name | Inputs | Description |
//! |------|--------|-------------|
//! | `audioIn` | _(none in DSL)_ | Receives audio from a bus (for effect SynthDefs) |
//!
//! `audioIn` is used in effect SynthDefs to receive audio from the source bus.
//! See the [Effects & Routing](#effects--routing) section below.
//!
//! # Effects & Routing
//!
//! The DSL supports defining effects as SynthDefs and connecting them via
//! named audio buses. This enables flexible signal routing: source voices
//! feed into buses, buses feed through effects, and effects output to other
//! buses or the main stereo output.
//!
//! ## Defining Effect SynthDefs
//!
//! An effect SynthDef uses `audioIn` to receive audio from its source bus:
//!
//! ```text
//! -- Low-pass filter effect
//! synthdef myFilter cutoff=2000.0 q=1.0 =
//!   let sig = audioIn
//!   lpf sig cutoff q
//!
//! -- Simple echo effect
//! synthdef echo mix=0.3 =
//!   let dry = audioIn
//!   let wet = delay dry 0.25
//!   dry * (1.0 - mix) + wet * mix
//!
//! -- Reverb effect
//! synthdef myReverb wet=0.3 roomsize=0.8 damping=0.5 =
//!   gverb audioIn roomsize damping wet (1.0 - wet)
//! ```
//!
//! ## Bus Declarations
//!
//! Declare named audio buses with a channel count:
//!
//! ```text
//! bus NAME CHANNELS
//! ```
//!
//! A `main` bus (stereo) always exists by default — you do not need to
//! declare it. All inputs to a bus are summed per channel.
//!
//! ```text
//! bus drums 2              -- stereo drum bus
//! bus synths 2             -- stereo synth bus
//! bus fx 2                 -- stereo effects send bus
//! ```
//!
//! ## Route Declarations
//!
//! Define signal routing chains with `=>`:
//!
//! ```text
//! route SOURCE_BUS => EFFECT_SYNTHDEF => TARGET_BUS
//! ```
//!
//! The first and last names are buses; middle names are effect SynthDefs.
//! Longer chains pass through multiple effects and intermediate buses:
//!
//! ```text
//! route raw => preFilter => filtered
//! route filtered => postReverb => main
//! ```
//!
//! ### Fan-out
//!
//! A bus can appear as the source in multiple route declarations, sending
//! its audio to multiple destinations in parallel. This is useful for
//! send effects, parallel processing, and sidechain compression:
//!
//! ```text
//! bus synths 2
//!
//! -- Same source feeds two different effect chains
//! route synths => myFilter => main
//! route synths => myReverb => main
//! ```
//!
//! ## Complete Routing Example
//!
//! ```text
//! -- Define effect SynthDefs
//! synthdef drumFilter cutoff=4000.0 q=0.7 =
//!   let sig = audioIn
//!   lpf sig cutoff q
//!
//! synthdef padReverb wet=0.3 roomsize=0.8 damping=0.5 =
//!   gverb audioIn roomsize damping wet (1.0 - wet)
//!
//! -- Declare buses
//! bus drums 2
//! bus pads 2
//!
//! -- Route: drums get filtered, pads get reverbed, both go to main
//! route drums => drumFilter => main
//! route pads => padReverb => main
//! ```
//!
//! ## Multi-hop Routing Example
//!
//! ```text
//! synthdef preFilter cutoff=3000.0 =
//!   lpf audioIn cutoff 1.0
//!
//! synthdef postReverb wet=0.4 roomsize=0.7 damping=0.5 =
//!   gverb audioIn roomsize damping wet (1.0 - wet)
//!
//! bus raw 2
//! bus filtered 2
//!
//! -- Signal flows: raw => preFilter => filtered => postReverb => main
//! route raw => preFilter => filtered
//! route filtered => postReverb => main
//! ```
//!
//! # Rust API
//!
//! ## Compiling SynthDefs
//!
//! ```rust,ignore
//! use microsynth::dsl::{compile, UGenRegistry};
//! use microsynth::ugens::register_builtins;
//!
//! let mut registry = UGenRegistry::new();
//! register_builtins(&mut registry);
//!
//! let source = "
//!   synthdef pad freq=440.0 amp=0.5 =
//!     let osc = sinOsc freq 0.0
//!     let env = perc 0.01 0.5
//!     osc * env * amp
//! ";
//!
//! let defs = compile(source, &registry).unwrap();
//! ```
//!
//! ## Compiling with Routing
//!
//! ```rust,ignore
//! use microsynth::dsl::{compile_with_routing, UGenRegistry};
//! use microsynth::ugens::register_builtins;
//!
//! let mut registry = UGenRegistry::new();
//! register_builtins(&mut registry);
//!
//! let source = "
//!   synthdef myFx cutoff=1000.0 q=1.0 =
//!     let sig = audioIn
//!     lpf sig cutoff q
//!
//!   bus synths 2
//!   route synths => myFx => main
//! ";
//!
//! let (defs, routing) = compile_with_routing(source, &registry).unwrap();
//! ```
//!
//! ## Error Handling
//!
//! All compilation functions return [`DslError`], which wraps:
//! - [`LexError`] — invalid tokens or characters
//! - [`ParseError`] — syntax errors (with line/column position)
//! - [`CompileError`] — semantic errors (unknown UGen, wrong argument count, etc.)

pub mod ast;
pub mod compiler;
pub mod lexer;
pub mod parser;

pub use ast::VoiceModeDecl;
pub use compiler::{
    CompileError, UGenEntry, UGenRegistry, compile_program, compile_routing, compile_synthdef,
    compile_voice_modes,
};
pub use lexer::LexError;
pub use parser::ParseError;

use crate::routing::RoutingGraph;
use crate::synthdef::SynthDef;
use alloc::vec::Vec;
use core::fmt;

/// Unified error type for the DSL pipeline.
#[derive(Debug, Clone)]
pub enum DslError {
    Lex(LexError),
    Parse(ParseError),
    Compile(CompileError),
}

impl fmt::Display for DslError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DslError::Lex(e) => write!(f, "{e}"),
            DslError::Parse(e) => write!(f, "{e}"),
            DslError::Compile(e) => write!(f, "{e}"),
        }
    }
}

impl From<LexError> for DslError {
    fn from(e: LexError) -> Self {
        DslError::Lex(e)
    }
}

impl From<ParseError> for DslError {
    fn from(e: ParseError) -> Self {
        DslError::Parse(e)
    }
}

impl From<CompileError> for DslError {
    fn from(e: CompileError) -> Self {
        DslError::Compile(e)
    }
}

/// Parse and compile DSL source into SynthDefs.
///
/// This is the main entry point: tokenize → parse → compile.
/// Bus and route declarations are ignored; use `compile_with_routing`
/// to also produce a routing graph.
pub fn compile(source: &str, registry: &UGenRegistry) -> Result<Vec<SynthDef>, DslError> {
    let tokens = lexer::tokenize(source)?;
    let mut parser = parser::Parser::new(tokens);
    let program = parser.parse_program()?;
    let defs = compile_program(&program, registry)?;
    Ok(defs)
}

/// Parse and compile DSL source into SynthDefs and a RoutingGraph.
///
/// Returns `(synthdefs, routing_graph)`. The routing graph contains
/// bus and route declarations from the source, with effect references
/// resolved against the compiled SynthDefs.
pub fn compile_with_routing(
    source: &str,
    registry: &UGenRegistry,
) -> Result<(Vec<SynthDef>, RoutingGraph), DslError> {
    let tokens = lexer::tokenize(source)?;
    let mut parser = parser::Parser::new(tokens);
    let program = parser.parse_program()?;
    let defs = compile_program(&program, registry)?;
    let routing = compile_routing(&program, &defs)?;
    Ok((defs, routing))
}

/// Parse and compile DSL source into SynthDefs and its voice-mode
/// declarations (`voice NAME mono legato PITCH_PARAM PORTAMENTO_SECS`).
///
/// Returns `(synthdefs, voice_modes)`, with each declaration validated
/// against the compiled SynthDefs (see [`compile_voice_modes`]).
pub fn compile_with_voice_modes(
    source: &str,
    registry: &UGenRegistry,
) -> Result<(Vec<SynthDef>, Vec<VoiceModeDecl>), DslError> {
    let tokens = lexer::tokenize(source)?;
    let mut parser = parser::Parser::new(tokens);
    let program = parser.parse_program()?;
    let defs = compile_program(&program, registry)?;
    let voice_modes = compile_voice_modes(&program, &defs)?;
    Ok((defs, voice_modes))
}
