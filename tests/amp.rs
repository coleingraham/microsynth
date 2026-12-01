//! The amplifier stages through the DSL and the engine: the documented
//! examples compile and sound, a voice through an amplifier chain is freed
//! when its envelope ends (the stages pass silence), and the stages run in
//! stereo with independent channels. The DSP itself is tested in
//! `src/ugens/amp/tests.rs`.

use microsynth::dsl;
use microsynth::*;

mod common;
use common::builtin_registry;

const SR: f32 = 48000.0;
const BLOCK: usize = 128;

fn compile_one(src: &str) -> SynthDef {
    dsl::compile(src, &builtin_registry())
        .unwrap_or_else(|e| panic!("compile failed: {e:?}\n{src}"))
        .remove(0)
}

/// Render a def as the sink, reaping done synths after every block.
/// Returns the samples and the block at which the synth was freed.
fn render(src: &str, secs: f32) -> (Vec<f32>, Option<usize>) {
    let def = compile_one(src);
    let mut engine = Engine::new(EngineConfig {
        sample_rate: SR,
        block_size: BLOCK,
    });
    let synth = engine.instantiate_synthdef(&def);
    engine.graph_mut().set_sink(synth.output_node());
    engine.prepare();
    let mut out = vec![];
    let mut freed = None;
    for b in 0..(secs * SR / BLOCK as f32) as usize {
        match engine.render() {
            Some(buf) => out.extend_from_slice(buf.channel(0).samples()),
            None => break,
        }
        if freed.is_none() && engine.free_done_synths() > 0 {
            freed = Some(b);
            break;
        }
    }
    (out, freed)
}

#[test]
fn documented_examples_compile_and_sound() {
    for src in [
        "synthdef a freq=196.0 =\n  let sig = sinOsc freq 0.0 * 0.3\n  cabinet (tubeStage sig 12.0) 1.0\n",
        "synthdef cleanAmp freq=196.0 gate=1.0 =\n  let sig = blSaw freq * asr gate 0.005 0.3 * 0.3\n  let pre = tubeStage sig 8.0 0.15 0.1 20.0 14000.0 0.0 6.0 0.1\n  let ts = toneStack pre 0.45 0.5 0.65 2.0\n  cabinet (powerAmp ts 0.0 0.0 0.05 0.15) 1.0\n",
    ] {
        let (y, _) = render(src, 0.3);
        let peak = y.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        assert!(y.iter().all(|v| v.is_finite()));
        assert!(peak > 0.01, "silent: {src}");
    }
}

/// A percussive voice through every stage is freed once its envelope ends:
/// the four stages are on the done rule's pass-through list.
#[test]
fn a_voice_through_the_chain_is_freed_when_its_envelope_ends() {
    let src = "synthdef p freq=110.0 =\n  let sig = blSaw freq * perc 0.002 0.2 * 0.5\n  cabinet (powerAmp (toneStack (tubeStage sig 12.0) 0.5 0.5 0.5) 6.0) 0.0\n";
    let (y, freed) = render(src, 2.0);
    assert!(freed.is_some(), "the voice was never freed");
    let peak = y.iter().fold(0.0f32, |a, v| a.max(v.abs()));
    assert!(peak > 0.01);
}

/// Different signals on two channels stay independent through a chain
/// built in the DSL (a mono sine panned hard left).
#[test]
fn a_panned_voice_keeps_the_far_channel_silent() {
    let src = "synthdef s freq=220.0 =\n  let sig = pan2 (sinOsc freq 0.0 * 0.5) (0.0 - 1.0)\n  cabinet (powerAmp (toneStack (tubeStage sig 18.0) 0.5 0.5 0.5) 6.0) 1.0\n";
    let def = compile_one(src);
    let mut engine = Engine::new(EngineConfig {
        sample_rate: SR,
        block_size: BLOCK,
    });
    let synth = engine.instantiate_synthdef(&def);
    engine.graph_mut().set_sink(synth.output_node());
    engine.prepare();
    let mut l = 0.0f32;
    for _ in 0..100 {
        let buf = engine.render().expect("a sink is set");
        assert_eq!(buf.num_channels(), 2);
        assert!(buf.channel(1).samples().iter().all(|v| v.abs() < 1e-6));
        l = l.max(
            buf.channel(0)
                .samples()
                .iter()
                .fold(0.0f32, |a, v| a.max(v.abs())),
        );
    }
    assert!(l > 0.01);
}

/// A voice that ends in a lone `tubeStage` leaves no DC: the stage's output
/// coupling removes the rectified DC, and the grid-conduction shift leaves no
/// static offset. Rendered without freeing, the output is under −80 dBFS
/// from 150 ms after the note's end; at the free (which comes as the envelope
/// ends) what is cut off is the end of the note itself, amplified by the
/// drive, plus the output coupling's tail of the note's rectified DC (the
/// tail dominates only at the extreme setting): under −60 dBFS at the
/// defaults for this 110 Hz note and under −25 dBFS at the
/// most blocking a stage can do (`block` 1, `recover` 1 s, drive 24 dB),
/// where a held DC of about −1.2 (+1.6 dBFS) was cut before.
#[test]
fn a_voice_ending_in_a_tube_stage_is_freed_without_dc() {
    for (label, tube, bound) in [
        ("defaults", "tubeStage sig 12.0", -60.0),
        (
            "block 1, recover 1, drive 24",
            "tubeStage sig 24.0 0.2 0.2 20.0 12000.0 0.0 6.0 1.0 1.0",
            -25.0,
        ),
    ] {
        let src = format!(
            "synthdef t freq=110.0 =\n  let sig = blSaw freq * perc 0.002 0.2 * 0.5\n  {tube}\n"
        );
        let (y, freed) = render(&src, 3.0);
        let b = freed.unwrap_or_else(|| panic!("{label}: the voice was never freed"));
        let step = 20.0 * (y[(b + 1) * BLOCK - 1].abs().max(1e-12) as f64).log10();
        let held = render_unfreed(&src, 0.6);
        let after = held[(0.35 * SR) as usize..]
            .iter()
            .fold(0.0f32, |a, v| a.max(v.abs()));
        let after_db = 20.0 * (after.max(1e-12) as f64).log10();
        println!(
            "{label}: freed after block {b}; step at the free {step:.1} dBFS; unfreed, from 0.35 s: {after_db:.1} dBFS"
        );
        assert!(step < bound, "{label}: step at the free {step:.1} dBFS");
        assert!(
            after_db < -80.0,
            "{label}: {after_db:.1} dBFS after the note"
        );
    }
}

/// Render a def as the sink without reaping done synths.
fn render_unfreed(src: &str, secs: f32) -> Vec<f32> {
    let def = compile_one(src);
    let mut engine = Engine::new(EngineConfig {
        sample_rate: SR,
        block_size: BLOCK,
    });
    let synth = engine.instantiate_synthdef(&def);
    engine.graph_mut().set_sink(synth.output_node());
    engine.prepare();
    let mut out = vec![];
    for _ in 0..(secs * SR / BLOCK as f32) as usize {
        out.extend_from_slice(engine.render().expect("a sink is set").channel(0).samples());
    }
    out
}
