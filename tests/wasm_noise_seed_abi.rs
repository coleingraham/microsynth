//! `ms_set_next_noise_seed`, driven through the raw C-ABI the way a host drives
//! it (process-global statics, one lock; see `tests/wasm_spawn_at_abi.rs`).

use microsynth::web;
use std::sync::Mutex;

static TEST_LOCK: Mutex<()> = Mutex::new(());

fn with_str<T>(s: &str, f: impl FnOnce(*const u8, usize) -> T) -> T {
    let len = s.len();
    let ptr = web::ms_alloc(len);
    unsafe { core::ptr::copy_nonoverlapping(s.as_ptr(), ptr, len) };
    let out = f(ptr, len);
    unsafe { web::ms_free(ptr, len) };
    out
}

fn def(name: &str, src: &str) {
    with_str(name, |np, nl| {
        with_str(src, |sp, sl| unsafe {
            assert_eq!(web::ms_register_def(np, nl, sp, sl), 0)
        })
    });
}

/// A fresh routing session with a noisy def `n` and a silent noisy def `q`
/// (it still draws from the spawn counter).
fn session() {
    web::ms_routing_init(44100.0);
    assert_eq!(web::ms_routing_build(), 0);
    def("n", "synthdef n amp=0.25 = whiteNoise * amp");
    def("q", "synthdef q amp=0.25 = whiteNoise * 0.0");
}

fn spawn(name: &str, seed: Option<u32>) -> u64 {
    if let Some(s) = seed {
        assert_eq!(web::ms_set_next_noise_seed(s), 0);
    }
    with_str(name, |dp, dl| {
        with_str("main", |bp, bl| unsafe {
            web::ms_spawn_voice_on_routing_bus_named(dp, dl, bp, bl)
        })
    })
}

fn block() -> Vec<f32> {
    let mut left = [0f32; 128];
    let mut right = [0f32; 128];
    unsafe { web::ms_render(left.as_mut_ptr(), right.as_mut_ptr()) };
    left.to_vec()
}

/// The first block of a session in which `setup` runs before one `n` voice
/// spawned with `seed`.
fn first_block(setup: impl FnOnce(), seed: Option<u32>) -> Vec<f32> {
    session();
    setup();
    assert!(spawn("n", seed) > 0);
    block()
}

#[test]
fn the_same_seed_gives_the_same_noise_whatever_was_spawned_before() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let alone = first_block(|| {}, Some(77));
    assert!(alone.iter().any(|&x| x != 0.0));
    let after_others = first_block(
        || {
            for _ in 0..3 {
                assert!(spawn("q", None) > 0);
            }
            assert!(spawn("n", Some(5)) > 0);
        },
        Some(77),
    );
    // the earlier `n` voice (seed 5) is on the bus too: take it out by comparing
    // against the same setup without the seed-77 voice
    session();
    for _ in 0..3 {
        assert!(spawn("q", None) > 0);
    }
    assert!(spawn("n", Some(5)) > 0);
    let others_only = block();
    let diff: Vec<f32> = after_others
        .iter()
        .zip(&others_only)
        .map(|(a, b)| a - b)
        .collect();
    for (d, a) in diff.iter().zip(&alone) {
        assert!(
            (d - a).abs() < 1e-6,
            "seed 77 noise moved with the spawn history"
        );
    }
}

#[test]
fn the_same_seed_twice_is_identical_and_different_seeds_differ() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let a = first_block(|| {}, Some(1234));
    let b = first_block(|| {}, Some(1234));
    let c = first_block(|| {}, Some(1235));
    assert_eq!(a, b);
    assert_ne!(a, c);
}

#[test]
fn no_seed_is_the_counter_and_a_seeded_spawn_does_not_advance_it() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let plain = first_block(|| {}, None);
    // a seeded silent voice first: the next unseeded voice is still counter 0
    let after_seeded = first_block(|| assert!(spawn("q", Some(99)) > 0), None);
    assert_eq!(plain, after_seeded);
    // an unseeded silent voice first moves the counter, as it always did
    let after_plain = first_block(|| assert!(spawn("q", None) > 0), None);
    assert_ne!(plain, after_plain);
}

#[test]
fn a_seed_covers_one_spawn_only() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let plain = first_block(|| {}, None);
    // a seed set before a spawn that fails (no such def) must not reach the next voice
    let after_failed = first_block(
        || {
            assert_eq!(web::ms_set_next_noise_seed(42), 0);
            assert_eq!(spawn("missing", None), 0);
        },
        None,
    );
    assert_eq!(plain, after_failed);
    // and a seed used by one voice does not reach the following one
    session();
    assert!(spawn("q", Some(42)) > 0);
    assert!(spawn("n", None) > 0);
    let following = block();
    assert_eq!(plain, following);
}

#[test]
fn a_def_without_noise_ignores_the_seed() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    def_session_dc();
    let a = dc_block(Some(1));
    def_session_dc();
    let b = dc_block(Some(2));
    assert_eq!(a, b);
}

fn def_session_dc() {
    web::ms_routing_init(44100.0);
    assert_eq!(web::ms_routing_build(), 0);
    def("dc", "synthdef dc amp=0.25 = amp");
}

fn dc_block(seed: Option<u32>) -> Vec<f32> {
    assert!(spawn("dc", seed) > 0);
    block()
}

// ---- spawn exports other than the routing-bus pair ----

/// A plain (non-routing) session: `n` is noisy, `lead` is a noisy legato def.
fn plain_session() {
    web::ms_init_with_bus(44100.0);
    def("n", "synthdef n amp=0.25 = whiteNoise * amp");
    def(
        "lead",
        "synthdef lead freq=440.0 gate=0.0 = whiteNoise * asr gate 0.005 0.02\n\nvoice lead mono legato freq 0.01",
    );
}

fn spawn_named(name: &str) -> u64 {
    with_str(name, |np, nl| unsafe { web::ms_spawn_voice_named(np, nl) })
}

fn legato(pitch: f32) -> u64 {
    with_str("lead", |np, nl| unsafe {
        web::ms_legato_note_on(np, nl, pitch)
    })
}

#[test]
fn a_failed_named_spawn_does_not_leak_its_seed() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    plain_session();
    assert!(spawn_named("n") > 0);
    let plain = block();
    plain_session();
    assert_eq!(web::ms_set_next_noise_seed(42), 0);
    assert_eq!(spawn_named("missing"), 0);
    assert!(spawn_named("n") > 0);
    assert_eq!(plain, block());
}

#[test]
fn a_legato_re_glide_does_not_leak_its_seed() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let run = |seed: Option<u32>| {
        plain_session();
        let v = legato(440.0);
        assert!(v > 0);
        if let Some(s) = seed {
            assert_eq!(web::ms_set_next_noise_seed(s), 0);
        }
        assert_eq!(legato(660.0), v, "the tie re-glides the same voice");
        assert!(spawn_named("n") > 0);
        block()
    };
    assert_eq!(run(None), run(Some(42)));
}

#[test]
fn routing_effects_do_not_move_a_seeded_voice() {
    let _g = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let on_bus = |effects: bool, seed: Option<u32>| {
        web::ms_routing_init(44100.0);
        if effects {
            with_str("group", |bp, bl| unsafe {
                assert_eq!(web::ms_routing_add_bus(bp, bl, 2), 0)
            });
            def_effect("fx", "synthdef fx = audioIn * 1.0");
            with_str("group", |sp, sl| {
                with_str("fx", |fp, fl| {
                    with_str("main", |dp, dl| unsafe {
                        assert_eq!(web::ms_routing_add_effect(sp, sl, fp, fl, dp, dl), 0)
                    })
                })
            });
        }
        assert_eq!(web::ms_routing_build(), 0);
        def("n", "synthdef n amp=0.25 = whiteNoise * amp");
        if let Some(s) = seed {
            assert_eq!(web::ms_set_next_noise_seed(s), 0);
        }
        let bus = if effects { "group" } else { "main" };
        let id = with_str("n", |dp, dl| {
            with_str(bus, |bp, bl| unsafe {
                web::ms_spawn_voice_on_routing_bus_named(dp, dl, bp, bl)
            })
        });
        assert!(id > 0);
        block()
    };
    assert_eq!(on_bus(false, Some(9)), on_bus(true, Some(9)));
    // the counter does move with the effects, which is what the seed removes
    assert_ne!(on_bus(false, None), on_bus(true, None));
}

fn def_effect(name: &str, src: &str) {
    with_str(name, |np, nl| {
        with_str(src, |sp, sl| unsafe {
            assert_eq!(web::ms_register_effect_def(np, nl, sp, sl), 0)
        })
    });
}
