//! WebAudio backend — WASM bindings for running microsynth in the browser.
//!
//! Provides two APIs:
//!
//! ## 1. Raw C exports (for AudioWorklet — runs in worklet thread)
//!
//! These `#[no_mangle] extern "C"` functions work without wasm-bindgen,
//! avoiding the TextEncoder/TextDecoder limitation in AudioWorkletGlobalScope.
//! The worklet processor loads the raw WASM module and calls these directly.
//!
//! ## 2. wasm-bindgen exports (for main thread — setup and fallback)
//!
//! The `WebSynth` class is used from the main thread for:
//! - A ScriptProcessorNode fallback (if AudioWorklet is unavailable)
//! - DSL compilation feedback (error messages)
//!
//! # Glide shape/space ABI encoding
//!
//! A handful of raw exports (`ms_voice_param_glide`, `ms_schedule_musical_glides`)
//! carry a [`crate::curve::GlideShape`] and [`crate::curve::GlideSpace`] across
//! the C boundary. Both cross as plain integers plus one float, decoded by
//! [`decode_glide_shape`] / [`decode_glide_space`]:
//!
//! - `shape_kind: u32` — `0` = `Hold`, `1` = `Linear`, `2` = `Sine`,
//!   `3` = `Exponential` (any other value falls back to `Linear`).
//! - `tension: f32` — only meaningful when `shape_kind == 3`; ignored
//!   otherwise.
//! - `space_kind: u32` — `0` = `Raw`, `1` = `Pitch` (any other value falls
//!   back to `Raw`).
//!
//! This encoding is the one place these enums are represented as integers;
//! callers on the JS side should treat it as a stable contract, not
//! reimplement the shape/space vocabulary itself (see [`crate::curve`]).
//!
//! # Contract vs. diagnostic exports
//!
//! `ms_voice_param_glide`, `ms_legato_note_on`, `ms_legato_note_off`, and
//! `ms_schedule_musical_glides` are the stable contract: downstream
//! consumers build against these signatures. `ms_legato_slot_for` is not —
//! it's a read-only diagnostic accessor over internal bus-slot bookkeeping,
//! added only to make that bookkeeping testable, and may change or be
//! removed independently of the contract above.
//!
//! # Architecture
//!
//! ```text
//! Main Thread                          AudioWorklet Thread
//! ┌──────────────────┐                ┌─────────────────────┐
//! │  index.html       │   postMessage │  processor.js       │
//! │  - editor UI      │──────────────>│  - loads WASM raw   │
//! │  - compile button │  (DSL source) │  - calls ms_compile │
//! │  - scope display  │               │  - calls ms_render  │
//! │                   │               │  - fills outputs    │
//! └──────────────────┘                └─────────────────────┘
//! ```

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::String as AllocString;
#[cfg(feature = "web")]
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::coeff_table::{CoeffTable, CoeffTableBank, TableId};
use crate::curve::{GlideShape, GlideSpace};
use crate::dsl::{self, UGenRegistry};
use crate::engine::{Engine, EngineConfig};
use crate::musical_sequence::schedule_musical_glides;
use crate::musical_time::{MusicalGlideSegment, MusicalPosition, TimeConfig};
use crate::sampler::{
    PcmId, ProgramId, SamplePcm, SamplePcmBank, SampleProgram, SampleProgramBank,
};
use crate::ugens::{register_builtins, register_table_bound_builtins};
use crate::voice::LegatoVoice;

#[cfg(feature = "ir")]
use crate::ir::IrSynthDef;

#[cfg(feature = "web")]
use wasm_bindgen::prelude::*;

/// Decode a [`GlideShape`] crossing the C-ABI — see the module docs for the
/// full encoding table. Unrecognized `kind` values fall back to `Linear`
/// rather than failing, since a raw export has no error channel for this
/// argument (it always returns void, following the shape of `ms_voice_param`).
fn decode_glide_shape(kind: u32, tension: f32) -> GlideShape {
    match kind {
        0 => GlideShape::Hold,
        2 => GlideShape::Sine,
        3 => GlideShape::Exponential(tension),
        _ => GlideShape::Linear,
    }
}

/// Decode a [`GlideSpace`] crossing the C-ABI — see the module docs for the
/// full encoding table. Unrecognized `kind` values fall back to `Raw`.
fn decode_glide_space(kind: u32) -> GlideSpace {
    match kind {
        1 => GlideSpace::Pitch,
        _ => GlideSpace::Raw,
    }
}

// ============================================================================
// Raw C exports for AudioWorklet (no wasm-bindgen needed in worklet scope)
// ============================================================================

/// Single-threaded global cell for WASM. WASM has no threads by default,
/// so this is safe in the AudioWorklet context.
struct WasmCell<T>(core::cell::UnsafeCell<T>);
unsafe impl<T> Sync for WasmCell<T> {}

impl<T> WasmCell<T> {
    const fn new(val: T) -> Self {
        WasmCell(core::cell::UnsafeCell::new(val))
    }
    /// SAFETY: Caller must ensure no concurrent access (guaranteed in single-threaded WASM).
    #[allow(clippy::mut_from_ref)]
    unsafe fn get_mut(&self) -> &mut T {
        unsafe { &mut *self.0.get() }
    }
}

/// Global engine state for the worklet.
static ENGINE: WasmCell<Option<Engine>> = WasmCell::new(None);
static REGISTRY: WasmCell<Option<UGenRegistry>> = WasmCell::new(None);
/// Compiled SynthDefs available for spawning voices.
static DEFS: WasmCell<Option<Vec<crate::synthdef::SynthDef>>> = WasmCell::new(None);
/// Bus node for multi-voice mixing.
static BUS_NODE: WasmCell<Option<crate::node::NodeId>> = WasmCell::new(None);

/// Named SynthDef registry for multi-timbral playback.
static DEF_REGISTRY: WasmCell<Option<BTreeMap<AllocString, crate::synthdef::SynthDef>>> =
    WasmCell::new(None);

/// Master effect synth (inserted between bus and graph sink).
static MASTER_SYNTH: WasmCell<Option<crate::synthdef::Synth>> = WasmCell::new(None);

/// The runtime coefficient-table bank (MOT-634) — see `crate::coeff_table`'s
/// module doc for the wire-format contract and `docs/coeff-table-bank-format.md`
/// for the full reference. Reset alongside the other session state by every
/// `ms_init*`/`ms_routing_init` export below, same as `DEF_REGISTRY` etc.;
/// unlike those, it holds no live graph references, so nothing about this
/// reset is safety-load-bearing the way `BUS_NODE`'s is (see `ms_init`'s doc
/// comment) — it's purely "a fresh session starts with an empty bank."
static COEFF_TABLE_BANK: WasmCell<Option<CoeffTableBank>> = WasmCell::new(None);

/// The session's uploaded sample audio (`docs/sample-bank-format.md`), reset
/// with the coefficient-table bank by every session-start export.
static SAMPLE_PCM_BANK: WasmCell<Option<SamplePcmBank>> = WasmCell::new(None);

/// The session's registered sample programs (`docs/sample-program-format.md`),
/// each bound to samples in `SAMPLE_PCM_BANK`; reset with it.
static SAMPLE_PROGRAM_BANK: WasmCell<Option<SampleProgramBank>> = WasmCell::new(None);

/// A multi-bus routing topology under construction/live, for the
/// `ms_routing_*` export family below (see that section's doc comment). A
/// sibling to `BUS_NODE`'s single flat bus, not a replacement: a session
/// uses one model or the other, chosen by which init export it calls
/// (`ms_init_with_bus`/`ms_compile_def` vs. `ms_routing_init`).
static ROUTING: WasmCell<Option<crate::routing::RoutingGraph>> = WasmCell::new(None);

/// Effect SynthDefs registered for the routing topology (`ms_routing_*`),
/// keyed by name. Separate from `DEF_REGISTRY` (voice/instrument defs)
/// because `Engine::build_routing` needs owned `SynthDef`s at build time and
/// `SynthDef` is not `Clone` (its node factories are boxed closures) — this
/// map's contents are moved into that call by `ms_routing_build`, which
/// drains it.
static EFFECT_DEF_REGISTRY: WasmCell<Option<BTreeMap<AllocString, crate::synthdef::SynthDef>>> =
    WasmCell::new(None);

/// A registered SynthDef's mono/legato voice mode: (pitch parameter name,
/// portamento seconds, tie-portamento shape, tie-portamento space — the
/// last two default to `Linear`/`Pitch` when the declaration omits them,
/// see `VoiceModeDecl`'s doc comment).
type LegatoModeEntry = (AllocString, f32, GlideShape, GlideSpace);

/// Mono/legato voice-mode metadata parsed from each registered SynthDef's
/// `voice` declaration (see `src/dsl`), keyed by SynthDef name. Populated by
/// `ms_register_def`; absent for any name whose DSL source had no `voice`
/// declaration.
static LEGATO_MODES: WasmCell<Option<BTreeMap<AllocString, LegatoModeEntry>>> = WasmCell::new(None);

/// One [`LegatoVoice`] track per SynthDef name that has been played legato at
/// least once via `ms_legato_note_on`, keyed by that name.
static LEGATO_VOICES: WasmCell<Option<BTreeMap<AllocString, LegatoVoice>>> = WasmCell::new(None);

/// The bus input slot reserved for each legato track's output, assigned once
/// on first use. Slots are handed out counting down from the bus's last
/// input index so they never collide with the low-to-high slots
/// `ms_spawn_voice_named` (via `Engine::spawn_voice_on_bus`) hands out for
/// ordinary polyphonic voices sharing the same bus.
static LEGATO_SLOTS: WasmCell<Option<BTreeMap<AllocString, usize>>> = WasmCell::new(None);

/// Initialize the engine with a Bus node as the graph sink.
/// Call once before `ms_register_def` / `ms_spawn_voice_named`.
#[unsafe(no_mangle)]
pub extern "C" fn ms_init_with_bus(sample_rate: f32) {
    let mut registry = UGenRegistry::new();
    register_builtins(&mut registry);
    register_table_bound_builtins(&mut registry);

    let config = EngineConfig {
        sample_rate,
        block_size: 128,
    };
    let mut engine = Engine::new(config);

    // Create a stereo bus node as the graph sink. The input-slot count (voice
    // capacity) is fixed at MAX_BUS_INPUTS regardless of this channel count —
    // see `ugens::bus::ChannelCount`'s doc.
    let bus = crate::ugens::Bus::new(crate::ugens::ChannelCount::Stereo);
    let bus_id = engine.graph_mut().add_node(Box::new(bus));
    engine.graph_mut().set_sink(bus_id);
    engine.prepare();

    unsafe {
        *ENGINE.get_mut() = Some(engine);
        *REGISTRY.get_mut() = Some(registry);
        *BUS_NODE.get_mut() = Some(bus_id);
        *DEF_REGISTRY.get_mut() = Some(BTreeMap::new());
        *DEFS.get_mut() = None;
        *LEGATO_MODES.get_mut() = Some(BTreeMap::new());
        *LEGATO_VOICES.get_mut() = Some(BTreeMap::new());
        *LEGATO_SLOTS.get_mut() = Some(BTreeMap::new());
        *COEFF_TABLE_BANK.get_mut() = Some(CoeffTableBank::new());
        *SAMPLE_PCM_BANK.get_mut() = Some(SamplePcmBank::new());
        *SAMPLE_PROGRAM_BANK.get_mut() = Some(SampleProgramBank::new());
    }
}

/// Register a named SynthDef. Compiles the DSL source and stores the first
/// resulting SynthDef under the given name.
/// Returns 0 on success, 1 on error.
///
/// # Safety
/// `name_ptr`/`source_ptr` must each point to an initialized buffer of at
/// least `name_len`/`source_len` bytes that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_register_def(
    name_ptr: *const u8,
    name_len: usize,
    source_ptr: *const u8,
    source_len: usize,
) -> u32 {
    let name_bytes = unsafe { core::slice::from_raw_parts(name_ptr, name_len) };
    let name = match core::str::from_utf8(name_bytes) {
        Ok(s) => s,
        Err(_) => return 1,
    };
    let source_bytes = unsafe { core::slice::from_raw_parts(source_ptr, source_len) };
    let source = match core::str::from_utf8(source_bytes) {
        Ok(s) => s,
        Err(_) => return 1,
    };

    let ugen_registry = match unsafe { REGISTRY.get_mut() }.as_ref() {
        Some(r) => r,
        None => return 1,
    };

    // Also parses this source's `voice` declarations (if any); this is
    // additive over the plain `dsl::compile` used elsewhere in this file —
    // it doesn't change what gets registered as the def, only what else gets
    // recorded alongside it.
    let (defs, voice_modes) = match dsl::compile_with_voice_modes(source, ugen_registry) {
        Ok(result) => result,
        Err(_) => return 1,
    };

    if defs.is_empty() {
        return 1;
    }

    let def_registry = match unsafe { DEF_REGISTRY.get_mut() }.as_mut() {
        Some(r) => r,
        None => return 1,
    };

    def_registry.insert(AllocString::from(name), defs.into_iter().next().unwrap());

    // Record this name's mono/legato voice mode, if its source declared one.
    if let Some(mode) = voice_modes.iter().find(|m| m.synth_name == name)
        && let Some(modes) = unsafe { LEGATO_MODES.get_mut() }.as_mut()
    {
        modes.insert(
            AllocString::from(name),
            (
                mode.pitch_param.clone(),
                mode.portamento_secs,
                mode.portamento_shape,
                mode.portamento_space,
            ),
        );
    }

    0
}

/// Register a named SynthDef from its versioned IR JSON form — the
/// named-IR registration bridge for a def that arrives as
/// [`crate::ir::IrSynthDef`] JSON (`IrSynthDef::from_json`) rather than DSL
/// source text, e.g. a SynthDef fit/harvested externally and serialized as
/// IR JSON, with no DSL source ever written for it.
///
/// Mirrors [`ms_register_def`]'s shape exactly (decode → compile → insert
/// into the same `DEF_REGISTRY` under `name`), swapping the DSL compiler for
/// the IR path: `IrSynthDef::from_json` → `validate` → `compile_with_tables`.
/// `compile_with_tables` is used unconditionally rather than branching on
/// whether the def has any `table_bindings`: when `table_bindings` is empty,
/// `compile_with_tables` resolves nothing and builds from the same empty
/// `resolved` map `compile` itself uses (see `compile_with_tables`'s doc), so
/// the two produce identical output for a binding-free def and there is no
/// reason to carry two code paths here — one call always honors
/// `table_bindings` when present and is a no-op superset of `compile`
/// otherwise.
///
/// An IR def carries no `voice` declaration (that syntax is DSL-only — see
/// `dsl::compile_with_voice_modes`), so registering one through this export
/// never adds a `LEGATO_MODES` entry; a def registered this way is always an
/// ordinary polyphonic def, never mono/legato.
///
/// Returns 0 on success, 1 on any of the following, collapsed to the same
/// code deliberately — matching `ms_register_def`'s own 0/1 convention
/// rather than introducing a differently-shaped error surface for this one
/// export (same rationale as [`ms_compile_ir_with_tables`]'s doc comment):
///
/// 1. `name_ptr`/`json_ptr` bytes are not valid UTF-8.
/// 2. `json` fails to parse as `IrSynthDef` JSON (`IrSynthDef::from_json`).
/// 3. No `ms_init`/`ms_init_with_bus`/`ms_routing_init` (or equivalent) has
///    run yet, so the session has no `UGenRegistry` to validate/compile
///    against.
/// 4. The decoded document fails `validate()` — e.g. an unknown UGen kind or
///    an out-of-range edge/const port.
/// 5. No coefficient-table bank exists for the session (same
///    not-yet-initialized case as cause 3, checked separately because the
///    bank and the registry are distinct globals).
/// 6. `compile_with_tables` itself fails — e.g. a `table_bindings` entry
///    names a `table_id` that was never uploaded.
/// 7. No `DEF_REGISTRY` exists for the session (same not-yet-initialized
///    case as causes 3 and 5, checked separately for the same reason).
///
/// # Safety
/// `name_ptr`/`json_ptr` must each point to an initialized buffer of at
/// least `name_len`/`json_len` bytes that stays valid for the call.
#[cfg(feature = "ir")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_register_def_ir(
    name_ptr: *const u8,
    name_len: usize,
    json_ptr: *const u8,
    json_len: usize,
) -> u32 {
    let name_bytes = unsafe { core::slice::from_raw_parts(name_ptr, name_len) };
    let name = match core::str::from_utf8(name_bytes) {
        Ok(s) => s,
        Err(_) => return 1,
    };
    let json_bytes = unsafe { core::slice::from_raw_parts(json_ptr, json_len) };
    let json = match core::str::from_utf8(json_bytes) {
        Ok(s) => s,
        Err(_) => return 1,
    };

    let ir_def = match IrSynthDef::from_json(json) {
        Ok(def) => def,
        Err(_) => return 1,
    };

    let registry = match unsafe { REGISTRY.get_mut() }.as_ref() {
        Some(r) => r,
        None => return 1,
    };
    if ir_def.validate(registry).is_err() {
        return 1;
    }

    let bank = match unsafe { COEFF_TABLE_BANK.get_mut() }.as_ref() {
        Some(b) => b,
        None => return 1,
    };
    let programs = unsafe { SAMPLE_PROGRAM_BANK.get_mut() }.as_ref();
    let def = match ir_def.compile_with_banks(registry, bank, programs) {
        Ok(d) => d,
        Err(_) => return 1,
    };

    let def_registry = match unsafe { DEF_REGISTRY.get_mut() }.as_mut() {
        Some(r) => r,
        None => return 1,
    };

    def_registry.insert(AllocString::from(name), def);

    0
}

/// Set a parameter on the master effect synth.
///
/// # Safety
/// `param_ptr` must point to an initialized buffer of at least `param_len`
/// bytes that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_master_param(param_ptr: *const u8, param_len: usize, value: f32) {
    let param_bytes = unsafe { core::slice::from_raw_parts(param_ptr, param_len) };
    let param = match core::str::from_utf8(param_bytes) {
        Ok(s) => s,
        Err(_) => return,
    };

    let synth = match unsafe { MASTER_SYNTH.get_mut() }.as_ref() {
        Some(s) => s,
        None => return,
    };
    let node_id = match synth.param_node(param) {
        Some(id) => id,
        None => return,
    };
    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return,
    };
    engine.graph_mut().set_node_value(node_id, value);
}

/// Spawn a voice from a named SynthDef onto the bus.
/// Returns voice_id > 0, or 0 on failure.
///
/// # Safety
/// `name_ptr` must point to an initialized buffer of at least `name_len`
/// bytes that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_spawn_voice_named(name_ptr: *const u8, name_len: usize) -> u64 {
    let id = unsafe { spawn_voice_named_inner(name_ptr, name_len) };
    clear_unused_noise_seed();
    id
}

/// The body of [`ms_spawn_voice_named`].
unsafe fn spawn_voice_named_inner(name_ptr: *const u8, name_len: usize) -> u64 {
    let name_bytes = unsafe { core::slice::from_raw_parts(name_ptr, name_len) };
    let name = match core::str::from_utf8(name_bytes) {
        Ok(s) => s,
        Err(_) => return 0,
    };

    let def_registry = match unsafe { DEF_REGISTRY.get_mut() }.as_ref() {
        Some(r) => r,
        None => return 0,
    };
    let def = match def_registry.get(name) {
        Some(d) => d,
        None => return 0,
    };
    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return 0,
    };
    let bus_id = match unsafe { BUS_NODE.get_mut() } {
        Some(id) => *id,
        None => return 0,
    };

    match engine.spawn_voice_on_bus_managed(def, bus_id) {
        Some(voice_id) => {
            engine.prepare();
            voice_id.0
        }
        None => 0,
    }
}

/// Spawn a voice from a named SynthDef onto the bus at the given stereo pan
/// position. Same lookup/bus-slot behavior as [`ms_spawn_voice_named`]; the
/// only difference is the pan placement (see [`ms_spawn_voice_panned`]'s doc
/// for the pan value's range and the center-pan byte-identity guarantee).
///
/// This is the entry point a per-role/per-instrument render configuration
/// calls: same named-SynthDef lookup as `ms_spawn_voice_named`, plus a pan
/// value read from that configuration.
///
/// Returns voice_id > 0, or 0 on failure.
///
/// # Safety
/// `name_ptr` must point to an initialized buffer of at least `name_len`
/// bytes that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_spawn_voice_named_panned(
    name_ptr: *const u8,
    name_len: usize,
    pan: f32,
) -> u64 {
    let id = unsafe { spawn_voice_named_panned_inner(name_ptr, name_len, pan) };
    clear_unused_noise_seed();
    id
}

/// The body of [`ms_spawn_voice_named_panned`].
unsafe fn spawn_voice_named_panned_inner(name_ptr: *const u8, name_len: usize, pan: f32) -> u64 {
    let name_bytes = unsafe { core::slice::from_raw_parts(name_ptr, name_len) };
    let name = match core::str::from_utf8(name_bytes) {
        Ok(s) => s,
        Err(_) => return 0,
    };

    let def_registry = match unsafe { DEF_REGISTRY.get_mut() }.as_ref() {
        Some(r) => r,
        None => return 0,
    };
    let def = match def_registry.get(name) {
        Some(d) => d,
        None => return 0,
    };
    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return 0,
    };
    let bus_id = match unsafe { BUS_NODE.get_mut() } {
        Some(id) => *id,
        None => return 0,
    };

    match engine.spawn_voice_on_bus_panned_managed(def, bus_id, pan) {
        Some(voice_id) => {
            engine.prepare();
            voice_id.0
        }
        None => 0,
    }
}

/// Allocate `size` bytes in WASM linear memory. Returns a pointer.
/// Used by JS to write string data (DSL source) into WASM memory.
#[unsafe(no_mangle)]
pub extern "C" fn ms_alloc(size: usize) -> *mut u8 {
    let mut buf = Vec::with_capacity(size);
    let ptr = buf.as_mut_ptr();
    core::mem::forget(buf);
    ptr
}

/// Free a previously allocated buffer.
///
/// # Safety
/// `ptr`/`capacity` must come from a prior microsynth allocation that has not
/// already been freed; calling with any other value is undefined behavior.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_free(ptr: *mut u8, capacity: usize) {
    unsafe {
        let _ = Vec::from_raw_parts(ptr, 0, capacity);
    }
}

/// Initialize the engine with the given sample rate.
/// Block size is fixed at 128 (WebAudio render quantum).
///
/// Resets every piece of graph-dependent session state this file tracks —
/// the mono/legato bookkeeping (`LEGATO_MODES`/`LEGATO_VOICES`/`LEGATO_SLOTS`)
/// and `BUS_NODE` — the same way `ms_init_with_bus` does, so a re-init here
/// can't leave either a stale legato track whose held `VoiceId` happens to
/// alias one of the new engine's freshly-issued sequential ids, or a stale
/// `BUS_NODE` pointing at a `NodeId` in the just-destroyed engine's graph
/// (which `ms_spawn_voice_named` would otherwise feed to
/// `Engine::spawn_voice_on_bus` — safe today only because the new, empty
/// graph doesn't have that index yet; it becomes valid-and-wrong the moment
/// a later call repopulates the graph past it).
///
/// `DEF_REGISTRY`/`DEFS` are deliberately left alone: they're graph-
/// independent templates (compiled `SynthDef`s, not live node references),
/// so a name registered before this call is still validly registered after.
#[unsafe(no_mangle)]
pub extern "C" fn ms_init(sample_rate: f32) {
    let mut registry = UGenRegistry::new();
    register_builtins(&mut registry);
    register_table_bound_builtins(&mut registry);

    let config = EngineConfig {
        sample_rate,
        block_size: 128, // WebAudio render quantum
    };

    unsafe {
        *ENGINE.get_mut() = Some(Engine::new(config));
        *REGISTRY.get_mut() = Some(registry);
        *BUS_NODE.get_mut() = None;
        *LEGATO_MODES.get_mut() = Some(BTreeMap::new());
        *LEGATO_VOICES.get_mut() = Some(BTreeMap::new());
        *LEGATO_SLOTS.get_mut() = Some(BTreeMap::new());
        *COEFF_TABLE_BANK.get_mut() = Some(CoeffTableBank::new());
        *SAMPLE_PCM_BANK.get_mut() = Some(SamplePcmBank::new());
        *SAMPLE_PROGRAM_BANK.get_mut() = Some(SampleProgramBank::new());
    }
}

/// Compile DSL source and load it into the engine.
///
/// `source_ptr` and `source_len` point to a UTF-8 string in WASM memory
/// (previously written via `ms_alloc`).
///
/// Returns 0 on success, 1 on error.
///
/// # Safety
/// `source_ptr` must point to an initialized buffer of at least `source_len`
/// bytes that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_compile(source_ptr: *const u8, source_len: usize) -> u32 {
    let source_bytes = unsafe { core::slice::from_raw_parts(source_ptr, source_len) };
    let source = match core::str::from_utf8(source_bytes) {
        Ok(s) => s,
        Err(_) => return 1,
    };

    let registry = match unsafe { REGISTRY.get_mut() }.as_ref() {
        Some(r) => r,
        None => return 1,
    };

    let defs = match dsl::compile(source, registry) {
        Ok(d) => d,
        Err(_) => return 1,
    };

    if defs.is_empty() {
        return 1;
    }

    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return 1,
    };

    // Reset engine
    let sr = engine.context().sample_rate;
    *engine = Engine::new(EngineConfig {
        sample_rate: sr,
        block_size: 128,
    });

    let synth = engine.instantiate_synthdef(&defs[0]);
    engine.graph_mut().set_sink(synth.output_node());
    engine.prepare();

    0
}

/// Render 128 samples of stereo audio.
///
/// `out_left` and `out_right` must each point to 128 f32s of writable memory.
///
/// # Safety
/// `out_left` and `out_right` must each point to a writable buffer of at least
/// 128 `f32`s that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_render(out_left: *mut f32, out_right: *mut f32) {
    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return,
    };

    let left = unsafe { core::slice::from_raw_parts_mut(out_left, 128) };
    let right = unsafe { core::slice::from_raw_parts_mut(out_right, 128) };

    if let Some(output) = engine.render() {
        let nc = output.num_channels();
        let src_l = output.channel(0).samples();
        let copy_len = 128.min(src_l.len());
        left[..copy_len].copy_from_slice(&src_l[..copy_len]);

        if nc >= 2 {
            let src_r = output.channel(1).samples();
            let copy_len_r = 128.min(src_r.len());
            right[..copy_len_r].copy_from_slice(&src_r[..copy_len_r]);
        } else {
            right[..copy_len].copy_from_slice(&src_l[..copy_len]);
        }
    } else {
        left.fill(0.0);
        right.fill(0.0);
    }
}

/// Compile DSL source and store the SynthDef(s) for voice spawning.
/// Also sets up a Bus as the graph sink for multi-voice mixing.
/// Returns 0 on success, 1 on error.
///
/// # Safety
/// `source_ptr` must point to an initialized buffer of at least `source_len`
/// bytes that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_compile_def(source_ptr: *const u8, source_len: usize) -> u32 {
    let source_bytes = unsafe { core::slice::from_raw_parts(source_ptr, source_len) };
    let source = match core::str::from_utf8(source_bytes) {
        Ok(s) => s,
        Err(_) => return 1,
    };

    let registry = match unsafe { REGISTRY.get_mut() }.as_ref() {
        Some(r) => r,
        None => return 1,
    };

    let defs = match dsl::compile(source, registry) {
        Ok(d) => d,
        Err(_) => return 1,
    };

    if defs.is_empty() {
        return 1;
    }

    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return 1,
    };

    // Reset engine for fresh voice management
    let sr = engine.context().sample_rate;
    *engine = Engine::new(EngineConfig {
        sample_rate: sr,
        block_size: 128,
    });

    // Create a stereo bus node as the graph sink. The input-slot count (voice
    // capacity) is fixed at MAX_BUS_INPUTS regardless of this channel count —
    // see `ugens::bus::ChannelCount`'s doc.
    let bus = crate::ugens::Bus::new(crate::ugens::ChannelCount::Stereo);
    let bus_id = engine.graph_mut().add_node(Box::new(bus));
    engine.graph_mut().set_sink(bus_id);
    engine.prepare();

    unsafe {
        *BUS_NODE.get_mut() = Some(bus_id);
        *DEFS.get_mut() = Some(defs);
    }

    0
}

/// Compile a table-bound SynthDef from a serialized [`crate::ir::IrSynthDef`]
/// (the `ir::serialize` binary wire format — `IrSynthDef::to_bytes`/
/// `from_bytes`) and load it as the render sink.
///
/// `ms_compile`/`ms_compile_def` take DSL source text through the plain
/// (table-unaware) DSL compiler — the DSL lexer has no string/id-literal
/// tokens, so a table reference cannot be written in DSL source at all (see
/// `docs/coeff-table-bank-format.md`). This export takes the IR's own binary
/// form instead, bypassing DSL text entirely, and resolves the IR's
/// `table_bindings` against the session's coefficient-table bank (populated
/// via `ms_coeff_table_register`/`ms_coeff_table_replace`) through
/// [`crate::ir::IrSynthDef::compile_with_tables`] — the wasm-ABI
/// reachability path for table-bound nodes (e.g. `partialsNoise`, MOT-640).
///
/// `ir_ptr`/`ir_len` must point to bytes produced by `IrSynthDef::to_bytes`
/// (or an equivalent producer of the same wire format). Returns 0 on
/// success, 1 on any of six distinct failure causes, collapsed to the same
/// code deliberately — matching `ms_compile`/`ms_compile_def`'s own 0/1
/// convention rather than introducing a differently-shaped error surface
/// for this one export:
///
/// 1. `ir_bytes` fail to decode as an `IrSynthDef` (malformed or
///    unsupported-version bytes, `IrSynthDef::from_bytes`).
/// 2. No `ms_init`/`ms_init_with_bus`/`ms_routing_init` (or equivalent) has
///    run yet, so the session has no `UGenRegistry` to validate/compile
///    against.
/// 3. The decoded document fails `validate()` — e.g. a `table_bindings`
///    entry names a node whose kind isn't registered table-bound.
/// 4. No coefficient-table bank exists for the session (same
///    not-yet-initialized case as cause 2, checked separately because the
///    bank and the registry are distinct globals).
/// 5. `compile_with_tables` itself fails — e.g. a `table_bindings` entry
///    names a `table_id` that was never uploaded via
///    `ms_coeff_table_register`/`ms_coeff_table_replace`.
/// 6. No engine exists for the session (same not-yet-initialized case as
///    causes 2 and 4, checked separately for the same reason).
///
/// # Safety
/// `ir_ptr` must point to an initialized buffer of at least `ir_len` bytes
/// that stays valid for the call.
#[cfg(feature = "ir")]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_compile_ir_with_tables(ir_ptr: *const u8, ir_len: usize) -> u32 {
    let ir_bytes = unsafe { core::slice::from_raw_parts(ir_ptr, ir_len) };
    let ir_def = match IrSynthDef::from_bytes(ir_bytes) {
        Ok(def) => def,
        Err(_) => return 1,
    };

    let registry = match unsafe { REGISTRY.get_mut() }.as_ref() {
        Some(r) => r,
        None => return 1,
    };
    if ir_def.validate(registry).is_err() {
        return 1;
    }

    let bank = match unsafe { COEFF_TABLE_BANK.get_mut() }.as_ref() {
        Some(b) => b,
        None => return 1,
    };
    let programs = unsafe { SAMPLE_PROGRAM_BANK.get_mut() }.as_ref();
    let def = match ir_def.compile_with_banks(registry, bank, programs) {
        Ok(d) => d,
        Err(_) => return 1,
    };

    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return 1,
    };

    let sr = engine.context().sample_rate;
    *engine = Engine::new(EngineConfig {
        sample_rate: sr,
        block_size: 128,
    });

    let synth = engine.instantiate_synthdef(&def);
    engine.graph_mut().set_sink(synth.output_node());
    engine.prepare();

    0
}

/// Spawn a voice from the first compiled SynthDef, connected to the bus.
/// Returns the voice ID (> 0), or 0 on failure.
#[unsafe(no_mangle)]
pub extern "C" fn ms_spawn_voice() -> u64 {
    let id = spawn_voice_inner();
    clear_unused_noise_seed();
    id
}

/// The body of [`ms_spawn_voice`].
fn spawn_voice_inner() -> u64 {
    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return 0,
    };
    let defs = match unsafe { DEFS.get_mut() }.as_ref() {
        Some(d) => d,
        None => return 0,
    };
    let bus_id = match unsafe { BUS_NODE.get_mut() } {
        Some(id) => *id,
        None => return 0,
    };

    if defs.is_empty() {
        return 0;
    }

    match engine.spawn_voice_on_bus_managed(&defs[0], bus_id) {
        Some(voice_id) => {
            engine.prepare();
            voice_id.0
        }
        None => 0,
    }
}

/// Spawn a voice from the first compiled SynthDef, connected to the bus at
/// the given stereo pan position.
///
/// `pan` ranges -1.0 (left) to +1.0 (right); 0.0 is center. Out-of-range
/// values are clamped by the underlying `Pan2` UGen. Passing `0.0` is
/// equivalent to [`ms_spawn_voice`] — both take the same direct
/// voice-to-bus connection, with no `Pan2` node inserted, so existing
/// center-pan callers see byte-identical output whether they call this or
/// `ms_spawn_voice`.
///
/// This is the config-driven entry point for per-role/per-instrument pan:
/// callers select the pan value from their own render configuration (e.g.
/// a per-role pan table) rather than this crate hardcoding any position.
///
/// Returns the voice ID (> 0), or 0 on failure.
#[unsafe(no_mangle)]
pub extern "C" fn ms_spawn_voice_panned(pan: f32) -> u64 {
    let id = spawn_voice_panned_inner(pan);
    clear_unused_noise_seed();
    id
}

/// The body of [`ms_spawn_voice_panned`].
fn spawn_voice_panned_inner(pan: f32) -> u64 {
    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return 0,
    };
    let defs = match unsafe { DEFS.get_mut() }.as_ref() {
        Some(d) => d,
        None => return 0,
    };
    let bus_id = match unsafe { BUS_NODE.get_mut() } {
        Some(id) => *id,
        None => return 0,
    };

    if defs.is_empty() {
        return 0;
    }

    match engine.spawn_voice_on_bus_panned_managed(&defs[0], bus_id, pan) {
        Some(voice_id) => {
            engine.prepare();
            voice_id.0
        }
        None => 0,
    }
}

/// Set the gate parameter on a voice. gate > 0 = note on, gate = 0 = note off.
#[unsafe(no_mangle)]
pub extern "C" fn ms_voice_gate(voice_id: u64, value: f32) {
    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return,
    };
    engine.set_voice_param(crate::scheduler::VoiceId(voice_id), "gate", value);
}

/// Set a named parameter on a voice.
///
/// # Safety
/// `param_ptr` must point to an initialized buffer of at least `param_len`
/// bytes that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_voice_param(
    voice_id: u64,
    param_ptr: *const u8,
    param_len: usize,
    value: f32,
) {
    let param_bytes = unsafe { core::slice::from_raw_parts(param_ptr, param_len) };
    let param = match core::str::from_utf8(param_bytes) {
        Ok(s) => s,
        Err(_) => return,
    };

    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return,
    };
    engine.set_voice_param(crate::scheduler::VoiceId(voice_id), param, value);
}

/// Set a named parameter on a voice with a shaped glide to `target` over
/// `glide_secs` seconds, instead of jumping instantly like `ms_voice_param`.
/// `shape_kind`/`tension`/`space_kind` encode the glide's interpolation
/// shape and space — see the module docs for the exact encoding.
///
/// # Safety
/// `param_ptr` must point to an initialized buffer of at least `param_len`
/// bytes that stays valid for the call.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)] // Voice, param, target, glide, and shape/space are each meaningful and independent.
pub unsafe extern "C" fn ms_voice_param_glide(
    voice_id: u64,
    param_ptr: *const u8,
    param_len: usize,
    target: f32,
    glide_secs: f32,
    shape_kind: u32,
    tension: f32,
    space_kind: u32,
) {
    let param_bytes = unsafe { core::slice::from_raw_parts(param_ptr, param_len) };
    let param = match core::str::from_utf8(param_bytes) {
        Ok(s) => s,
        Err(_) => return,
    };

    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return,
    };
    let shape = decode_glide_shape(shape_kind, tension);
    let space = decode_glide_space(space_kind);
    engine.set_voice_param_glide(
        crate::scheduler::VoiceId(voice_id),
        param,
        target,
        glide_secs,
        shape,
        space,
    );
}

/// Free a voice by ID.
#[unsafe(no_mangle)]
pub extern "C" fn ms_free_voice(voice_id: u64) {
    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return,
    };
    engine.free_voice(crate::scheduler::VoiceId(voice_id));
    engine.prepare();
}

/// Free all voices that have finished: a done-reporting node on the voice's
/// output path (e.g. its amp envelope) has completed. A one-shot on a side
/// chain (an excitation burst into a delay line, a pitch envelope) does not
/// free the voice. See `Engine::free_done_synths` for the rule.
/// Returns the number of voices freed.
#[unsafe(no_mangle)]
pub extern "C" fn ms_free_done() -> u32 {
    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return 0,
    };
    let count = engine.free_done_synths();
    if count > 0 {
        engine.prepare();
    }
    count as u32
}

// ============================================================================
// Voice budget and stealing
// ============================================================================
//
// Every spawn export (`ms_spawn_voice`, `ms_spawn_voice_panned`,
// `ms_spawn_voice_named`, `ms_spawn_voice_named_panned`,
// `ms_spawn_voice_on_routing_bus_named`) goes through the engine's managed
// spawn path. With no budget set (the default, and after every session
// init) that path is exactly the unmanaged one: a voice that finds its bus
// full is refused (the export returns 0). `ms_set_voice_budget` gives each
// bus a budget of sounding voices; past it, a new voice steals one chosen by
// the policy, and the victim fades out over 5 ms in its slot before it is
// freed (by `ms_free_done`). See `Engine::spawn_voice_on_bus_managed`.

/// Set every bus's voice budget and steal policy for this session, or
/// detach it with `budget == 0` (the default state). Call after the session
/// init export and before spawning; live voices are counted from then on.
///
/// `policy`: `0` = reject (refuse the new voice, as with no budget), `1` =
/// oldest, `2` = newest, `3` = quietest (lowest output RMS over its last
/// rendered block; see `StealPolicy::Quietest`). Leave `budget` below
/// `ms_bus_max_inputs()` so stolen voices have slots to fade out in; when a
/// bus is full anyway, the spawn cuts a fading voice (or, failing that, one
/// the policy picks) without a fade, counted by `ms_voice_cuts`.
///
/// Returns 0 on success, 1 if no session is initialized, 2 for an unknown
/// policy code.
#[unsafe(no_mangle)]
pub extern "C" fn ms_set_voice_budget(budget: u32, policy: u32) -> u32 {
    let policy = match policy {
        0 => crate::voice::StealPolicy::Reject,
        1 => crate::voice::StealPolicy::Oldest,
        2 => crate::voice::StealPolicy::Newest,
        3 => crate::voice::StealPolicy::Quietest,
        _ => return 2,
    };
    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return 1,
    };
    engine.set_voice_budget(budget as usize, policy);
    0
}

/// How many voices this session has stolen (faded or cut). 0 with no
/// session.
#[unsafe(no_mangle)]
pub extern "C" fn ms_voice_steals() -> u32 {
    match unsafe { ENGINE.get_mut() }.as_ref() {
        Some(e) => e.steals().len() as u32,
        None => 0,
    }
}

/// How many of `ms_voice_steals` were cut without a fade: the victim had no
/// bus slot to fade through, or its bus was full and the slot was needed at
/// once. 0 with no session.
#[unsafe(no_mangle)]
pub extern "C" fn ms_voice_cuts() -> u32 {
    match unsafe { ENGINE.get_mut() }.as_ref() {
        Some(e) => e.steals().iter().filter(|r| r.cut).count() as u32,
        None => 0,
    }
}

/// The level of steal number `index` (0-based, in steal order): the
/// victim's output RMS over its last rendered block, linear. NaN if there
/// is no such steal or the victim had not rendered a block yet.
#[unsafe(no_mangle)]
pub extern "C" fn ms_voice_steal_level(index: u32) -> f32 {
    unsafe { ENGINE.get_mut() }
        .as_ref()
        .and_then(|e| e.steals().get(index as usize))
        .and_then(|r| r.level)
        .unwrap_or(f32::NAN)
}

/// The number of input slots on every bus (voices plus effect returns):
/// the most voices a bus can sound at once. A host sizes its voice budget
/// from this.
#[unsafe(no_mangle)]
pub extern "C" fn ms_bus_max_inputs() -> u32 {
    crate::ugens::MAX_BUS_INPUTS as u32
}

// ============================================================================
// Multi-bus routing exports
// ============================================================================
//
// A named-bus / insert-effect topology reachable from the wasm ABI — the
// live-performance counterpart of the offline `ir::IrRoutingContainer` path
// (`ir::build_routed_engine`, `microsynth-cli render-routed`). Both bottom
// out in the same `RoutingGraph` + `Engine::build_routing` (`src/routing.rs`,
// `src/engine.rs`), so a topology built either way behaves identically; only
// how it gets described differs.
//
// They deliberately do **not** decode `IrRoutingContainer`'s serialized
// bytes: the `ir` crate feature is off in both wasm build profiles
// (`web/build.sh` passes `--no-default-features` to each), a standing
// decision (see `ir::from_decl`'s doc comment on `IrBuilder::compile_expr`)
// that keeps the `opt-level = "s"` + LTO wasm bundle free of the IR crate's
// code. Reversing that is out of this ticket's scope. Instead, these
// exports build the *same* `RoutingGraph` a decoded container would, one
// declaration at a time — mirroring `RoutingGraph::add_bus`/`add_effect`'s
// own Rust API — so a JS caller (which already has the topology as data on
// its side, e.g. from the same JSON a container's `to_json` would produce)
// drives it declaratively without an in-wasm byte-container parser.
//
// Call sequence: `ms_routing_init` once, then any number of
// `ms_routing_add_bus` / `ms_register_effect_def` / `ms_routing_add_effect`
// (or `ms_routing_add_effect_sidechain`) calls, then exactly one `ms_routing_build` (which also calls
// `engine.prepare()`), then `ms_spawn_voice_on_routing_bus_named` per voice
// and `ms_render`/`ms_free_voice`/etc. as usual. The bus named `"main"`
// always exists (the graph's sink) without an explicit `ms_routing_add_bus`
// call — see `IrRoutingContainer`'s "Bus identity" docs (`src/ir/container.rs`)
// for why `"main"` is reserved and why a bus's *name* (not any numeric
// index) is its identity everywhere in this crate's routing story.

/// Start a fresh multi-bus routing session: a new engine and an empty
/// `RoutingGraph` (with its implicit `"main"` bus). Call once before any
/// other `ms_routing_*`/`ms_register_effect_def` export.
#[unsafe(no_mangle)]
pub extern "C" fn ms_routing_init(sample_rate: f32) {
    let mut registry = UGenRegistry::new();
    register_builtins(&mut registry);
    register_table_bound_builtins(&mut registry);

    let config = EngineConfig {
        sample_rate,
        block_size: 128,
    };

    unsafe {
        *ENGINE.get_mut() = Some(Engine::new(config));
        *REGISTRY.get_mut() = Some(registry);
        *ROUTING.get_mut() = Some(crate::routing::RoutingGraph::new());
        *EFFECT_DEF_REGISTRY.get_mut() = Some(BTreeMap::new());
        *DEF_REGISTRY.get_mut() = Some(BTreeMap::new());
        *BUS_NODE.get_mut() = None;
        *LEGATO_MODES.get_mut() = Some(BTreeMap::new());
        *LEGATO_VOICES.get_mut() = Some(BTreeMap::new());
        *LEGATO_SLOTS.get_mut() = Some(BTreeMap::new());
        *COEFF_TABLE_BANK.get_mut() = Some(CoeffTableBank::new());
        *SAMPLE_PCM_BANK.get_mut() = Some(SamplePcmBank::new());
        *SAMPLE_PROGRAM_BANK.get_mut() = Some(SampleProgramBank::new());
    }
}

/// Declare a named bus (see the section doc comment for `"main"`, which is
/// implicit and must not be redeclared here). Returns 0 on success, 1 if no
/// routing session is active or `name` is `"main"`.
///
/// # Safety
/// `name_ptr` must point to an initialized buffer of at least `name_len`
/// bytes that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_routing_add_bus(
    name_ptr: *const u8,
    name_len: usize,
    channels: u32,
) -> u32 {
    let name_bytes = unsafe { core::slice::from_raw_parts(name_ptr, name_len) };
    let name = match core::str::from_utf8(name_bytes) {
        Ok(s) => s,
        Err(_) => return 1,
    };
    if name == "main" {
        return 1;
    }
    let routing = match unsafe { ROUTING.get_mut() }.as_mut() {
        Some(r) => r,
        None => return 1,
    };
    routing.add_bus(name, channels.max(1) as usize);
    0
}

/// Compile a DSL source and register the first resulting SynthDef as a named
/// effect def, for later reference by `ms_routing_add_effect`. An effect def
/// uses `audioIn` to receive its source bus's audio (see the `dsl` module
/// docs' "Effects & Routing" section) — this export does not itself check
/// that; an effect def with no `audioIn` simply never receives its source
/// bus's signal, matching how the DSL/`RoutingGraph` path already behaves
/// (routing wiring is structural, not class-checked, at this layer — the
/// `SynthDefClass::Effect` shell check lives in the `ir` container path
/// instead, see `ir::IrRoutingContainer::to_routing_graph`).
/// Returns 0 on success, 1 on error.
///
/// # Safety
/// `name_ptr`/`source_ptr` must each point to an initialized buffer of at
/// least `name_len`/`source_len` bytes that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_register_effect_def(
    name_ptr: *const u8,
    name_len: usize,
    source_ptr: *const u8,
    source_len: usize,
) -> u32 {
    let name_bytes = unsafe { core::slice::from_raw_parts(name_ptr, name_len) };
    let name = match core::str::from_utf8(name_bytes) {
        Ok(s) => s,
        Err(_) => return 1,
    };
    let source_bytes = unsafe { core::slice::from_raw_parts(source_ptr, source_len) };
    let source = match core::str::from_utf8(source_bytes) {
        Ok(s) => s,
        Err(_) => return 1,
    };

    let ugen_registry = match unsafe { REGISTRY.get_mut() }.as_ref() {
        Some(r) => r,
        None => return 1,
    };
    let defs = match dsl::compile(source, ugen_registry) {
        Ok(d) => d,
        Err(_) => return 1,
    };
    if defs.is_empty() {
        return 1;
    }

    let effect_defs = match unsafe { EFFECT_DEF_REGISTRY.get_mut() }.as_mut() {
        Some(r) => r,
        None => return 1,
    };
    effect_defs.insert(AllocString::from(name), defs.into_iter().next().unwrap());
    0
}

/// Add a route: `source_bus`'s output through the named effect def to
/// `target_bus`. All three are bus/effect *names* — see the section doc
/// comment. `source_bus`/`target_bus` must already exist (via
/// `ms_routing_add_bus` or be `"main"`); `effect_name` must already be
/// registered via `ms_register_effect_def`. Returns 0 on success, 1 if any
/// name is unresolved or no routing session is active.
///
/// # Safety
/// Each `*_ptr`/`*_len` pair must describe an initialized, valid buffer for
/// the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_routing_add_effect(
    source_bus_ptr: *const u8,
    source_bus_len: usize,
    effect_name_ptr: *const u8,
    effect_name_len: usize,
    target_bus_ptr: *const u8,
    target_bus_len: usize,
) -> u32 {
    let source_bus = match core::str::from_utf8(unsafe {
        core::slice::from_raw_parts(source_bus_ptr, source_bus_len)
    }) {
        Ok(s) => s,
        Err(_) => return 1,
    };
    let effect_name = match core::str::from_utf8(unsafe {
        core::slice::from_raw_parts(effect_name_ptr, effect_name_len)
    }) {
        Ok(s) => s,
        Err(_) => return 1,
    };
    let target_bus = match core::str::from_utf8(unsafe {
        core::slice::from_raw_parts(target_bus_ptr, target_bus_len)
    }) {
        Ok(s) => s,
        Err(_) => return 1,
    };

    add_routed_effect(source_bus, effect_name, target_bus, None)
}

/// Add a route whose effect also reads a second bus: `source_bus`'s output
/// through the named effect def to `target_bus`, and `sidechain_bus`'s output
/// into the def's `sidechainIn` node (for a `compressor`, its `sidechain`
/// port: one bus's signal drives another bus's compressor). The sidechain bus
/// is read as the sum of its own inputs, before any effect that reads it, and
/// keeps its other routes. It must not receive audio from this effect, directly
/// or through other effects: `ms_routing_build` then returns 2 (a cycle).
/// Same name rules and return values as [`ms_routing_add_effect`]; an unknown
/// `sidechain_bus` returns 1. A def without `sidechainIn` ignores the
/// sidechain bus.
///
/// Detection is per channel, as in the `compressor` unit (channels are not
/// linked): a sidechain bus whose signal sits off-centre ducks the target's
/// channels unequally, and a one-channel target keyed by a two-channel bus
/// comes out as two channels with unequal ducking.
///
/// # Safety
/// Each `*_ptr`/`*_len` pair must describe an initialized, valid buffer for
/// the call.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)] // Four (pointer, length) name pairs, each meaningful and independent.
pub unsafe extern "C" fn ms_routing_add_effect_sidechain(
    source_bus_ptr: *const u8,
    source_bus_len: usize,
    effect_name_ptr: *const u8,
    effect_name_len: usize,
    target_bus_ptr: *const u8,
    target_bus_len: usize,
    sidechain_bus_ptr: *const u8,
    sidechain_bus_len: usize,
) -> u32 {
    let source_bus = match core::str::from_utf8(unsafe {
        core::slice::from_raw_parts(source_bus_ptr, source_bus_len)
    }) {
        Ok(s) => s,
        Err(_) => return 1,
    };
    let effect_name = match core::str::from_utf8(unsafe {
        core::slice::from_raw_parts(effect_name_ptr, effect_name_len)
    }) {
        Ok(s) => s,
        Err(_) => return 1,
    };
    let target_bus = match core::str::from_utf8(unsafe {
        core::slice::from_raw_parts(target_bus_ptr, target_bus_len)
    }) {
        Ok(s) => s,
        Err(_) => return 1,
    };
    let sidechain_bus = match core::str::from_utf8(unsafe {
        core::slice::from_raw_parts(sidechain_bus_ptr, sidechain_bus_len)
    }) {
        Ok(s) => s,
        Err(_) => return 1,
    };
    add_routed_effect(source_bus, effect_name, target_bus, Some(sidechain_bus))
}

/// Shared body of `ms_routing_add_effect` and `ms_routing_add_effect_sidechain`.
fn add_routed_effect(
    source_bus: &str,
    effect_name: &str,
    target_bus: &str,
    sidechain_bus: Option<&str>,
) -> u32 {
    let routing = match unsafe { ROUTING.get_mut() }.as_mut() {
        Some(r) => r,
        None => return 1,
    };
    let source_id = match routing.bus_by_name(source_bus) {
        Some(id) => id,
        None => return 1,
    };
    let target_id = match routing.bus_by_name(target_bus) {
        Some(id) => id,
        None => return 1,
    };
    let sidechain_id = match sidechain_bus {
        Some(name) => match routing.bus_by_name(name) {
            Some(id) => Some(id),
            None => return 1,
        },
        None => None,
    };
    let effect_defs = match unsafe { EFFECT_DEF_REGISTRY.get_mut() }.as_ref() {
        Some(r) => r,
        None => return 1,
    };
    let def = match effect_defs.get(effect_name) {
        Some(d) => d,
        None => return 1,
    };
    routing.add_effect_with_sidechain(source_id, def, target_id, sidechain_id);
    0
}

/// Materialize the declared topology into the live audio graph: creates each
/// bus's `Bus` UGen node, sets `"main"` as the graph sink, instantiates every
/// routed effect and wires it between its source and target buses, then
/// calls `engine.prepare()`. Call once after all `ms_routing_add_bus` /
/// `ms_register_effect_def` / `ms_routing_add_effect` calls and before any
/// `ms_spawn_voice_on_routing_bus_named`/`ms_render` call. Consumes the
/// effect-def registry (see `EFFECT_DEF_REGISTRY`'s doc comment) — a second
/// `ms_routing_build` call without intervening `ms_register_effect_def`
/// calls builds with zero effects. Returns 0 on success, 1 if no routing
/// session is active, 2 if the buses and effects form a cycle (an effect
/// whose output reaches one of its own inputs, a sidechain bus included).
/// Any cycle is refused, wherever it sits; one upstream of the main bus would
/// also leave the main bus out of the evaluation order and silence every
/// render. After a 2 the engine is built and prepared but must not be used
/// for audio.
#[unsafe(no_mangle)]
pub extern "C" fn ms_routing_build() -> u32 {
    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return 1,
    };
    let routing = match unsafe { ROUTING.get_mut() }.as_mut() {
        Some(r) => r,
        None => return 1,
    };
    let effect_defs: Vec<crate::synthdef::SynthDef> = unsafe { EFFECT_DEF_REGISTRY.get_mut() }
        .take()
        .map(|m| m.into_values().collect())
        .unwrap_or_default();
    unsafe {
        *EFFECT_DEF_REGISTRY.get_mut() = Some(BTreeMap::new());
    }

    match engine.build_routing_checked(routing, &effect_defs) {
        Ok(()) => 0,
        Err(crate::routing::RoutingError::Cycle) => 2,
    }
}

/// Spawn a voice (registered via `ms_register_def`) onto a named routing
/// bus. Returns voice_id > 0, or 0 on failure (unregistered def, unknown bus,
/// no routing session, or the graph not yet `ms_routing_build`-ed).
///
/// # Safety
/// Each `*_ptr`/`*_len` pair must describe an initialized, valid buffer for
/// the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_spawn_voice_on_routing_bus_named(
    name_ptr: *const u8,
    name_len: usize,
    bus_name_ptr: *const u8,
    bus_name_len: usize,
) -> u64 {
    let id = unsafe { spawn_on_routing_bus_named(name_ptr, name_len, bus_name_ptr, bus_name_len) };
    clear_unused_noise_seed();
    id
}

/// The spawn behind [`ms_spawn_voice_on_routing_bus_named`].
///
/// # Safety
/// As for [`ms_spawn_voice_on_routing_bus_named`].
unsafe fn spawn_on_routing_bus_named(
    name_ptr: *const u8,
    name_len: usize,
    bus_name_ptr: *const u8,
    bus_name_len: usize,
) -> u64 {
    let name =
        match core::str::from_utf8(unsafe { core::slice::from_raw_parts(name_ptr, name_len) }) {
            Ok(s) => s,
            Err(_) => return 0,
        };
    let bus_name = match core::str::from_utf8(unsafe {
        core::slice::from_raw_parts(bus_name_ptr, bus_name_len)
    }) {
        Ok(s) => s,
        Err(_) => return 0,
    };

    let def_registry = match unsafe { DEF_REGISTRY.get_mut() }.as_ref() {
        Some(r) => r,
        None => return 0,
    };
    let def = match def_registry.get(name) {
        Some(d) => d,
        None => return 0,
    };
    let routing = match unsafe { ROUTING.get_mut() }.as_ref() {
        Some(r) => r,
        None => return 0,
    };
    let bus_id = match routing.bus_by_name(bus_name) {
        Some(id) => id,
        None => return 0,
    };
    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return 0,
    };

    match engine.spawn_voice_on_routing_bus_managed(def, routing, bus_id) {
        Some(voice_id) => {
            engine.prepare();
            voice_id.0
        }
        None => 0,
    }
}

/// Drop a noise seed that the spawn call just made did not use.
fn clear_unused_noise_seed() {
    if let Some(engine) = unsafe { ENGINE.get_mut() }.as_mut() {
        engine.clear_next_noise_seed();
    }
}

/// Seed the noise of the NEXT voice spawned, by any spawn export
/// (`ms_spawn_voice*`, `ms_spawn_voice_named*`,
/// `ms_spawn_voice_on_routing_bus_named` and its `_at` form, and
/// `ms_legato_note_on` when it spawns), with `seed` instead of the engine's
/// spawn counter. The same def, seed and start sample give the same noise
/// whatever else the engine has spawned or built (routing effects included),
/// and a different seed gives different noise. The seed covers one spawn call:
/// every spawn export clears an unused seed when it returns, whether the spawn
/// failed, was refused, or re-glided a legato voice without instantiating. So a
/// voice spawned without a call to this export is seeded exactly as before, and
/// a seeded spawn does not advance the counter that unseeded voices use. A def
/// without a noise source ignores the seed. Returns 0, or 1 when no engine
/// exists.
#[unsafe(no_mangle)]
pub extern "C" fn ms_set_next_noise_seed(seed: u32) -> u32 {
    match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(engine) => {
            engine.set_next_noise_seed(seed);
            0
        }
        None => 1,
    }
}

/// [`ms_spawn_voice_on_routing_bus_named`] with the voice starting at absolute
/// sample `start_sample` instead of at the block about to render. The voice id
/// comes back at once, so parameters, glides and a gate can be set on it as
/// for any voice; none of its nodes runs before `start_sample`, and every
/// oscillator, envelope, delay and noise source then begins there. A
/// `start_sample` at or before the current block start spawns the voice as
/// `ms_spawn_voice_on_routing_bus_named` does, byte for byte. Returns voice_id
/// > 0, or 0 on failure.
///
/// # Safety
/// As for [`ms_spawn_voice_on_routing_bus_named`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_spawn_voice_on_routing_bus_named_at(
    name_ptr: *const u8,
    name_len: usize,
    bus_name_ptr: *const u8,
    bus_name_len: usize,
    start_sample: u64,
) -> u64 {
    let id = unsafe {
        ms_spawn_voice_on_routing_bus_named(name_ptr, name_len, bus_name_ptr, bus_name_len)
    };
    if id != 0 {
        ms_voice_start_at(id, start_sample);
    }
    id
}

/// Start a voice just spawned (by any spawn export) at absolute sample
/// `start_sample`: see [`ms_spawn_voice_on_routing_bus_named_at`]. Returns 1
/// if the start was deferred, 0 if the voice simply starts with the next block
/// (`start_sample` not after the current block start, or no such voice).
#[unsafe(no_mangle)]
pub extern "C" fn ms_voice_start_at(voice_id: u64, start_sample: u64) -> u32 {
    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return 0,
    };
    u32::from(engine.start_voice_at(crate::scheduler::VoiceId(voice_id), start_sample))
}

/// Read a named routing bus's summed output for the block `ms_render` just
/// produced (128 samples/channel) -- the bus's OWN signal, not the graph
/// sink's. `name` is the bus's `busId` per `ir::container`'s doc (the exact
/// bytes passed to `ms_routing_add_bus`, or the reserved literal `"main"`,
/// which `RoutingGraph::new()` seeds as `buses[0]` and is therefore always a
/// valid name here even though no explicit `ms_routing_add_bus("main", ..)`
/// call ever registers it).
///
/// Every stage is a stem: this is what makes a POST-bus wet stem possible
/// at all. Re-rendering a role subset through its group/master chain is NOT
/// the same signal as this tap, because compression is level-dependent --
/// the chain sees a different signal in the two cases. Reading every tier's
/// bus with this export in ONE render pass (instead of N re-renders, one per
/// tier) is the entire point: `AudioGraph::render` evaluates every node,
/// including buses that feed no further stage output, every block, so an
/// instrument/group/master tap costs nothing beyond the read itself.
///
/// Returns 0 on success. Returns 1 (and leaves `out_left`/`out_right`
/// untouched -- never zero-filled) for: malformed UTF-8 `name`, no routing
/// session (`ms_routing_init` not called), a `name` not seeded by
/// `ms_routing_add_bus` and not `"main"`, or `ms_routing_build` not yet
/// called (bus has no live node). Callers must not mistake an untouched
/// buffer for silence -- check the return value.
///
/// Must be called AFTER the `ms_render` call for the block being tapped:
/// like `ms_render`, this reads a node's output buffer as of the last
/// `AudioGraph::render()` pass, it does not render anything itself.
///
/// # Safety
/// `name_ptr`/`name_len` per the ABI's usual encoded-string contract.
/// `out_left` and `out_right` must each point to a writable buffer of at
/// least 128 `f32`s that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_routing_bus_output(
    name_ptr: *const u8,
    name_len: usize,
    out_left: *mut f32,
    out_right: *mut f32,
) -> u32 {
    let name =
        match core::str::from_utf8(unsafe { core::slice::from_raw_parts(name_ptr, name_len) }) {
            Ok(s) => s,
            Err(_) => return 1,
        };
    let routing = match unsafe { ROUTING.get_mut() }.as_ref() {
        Some(r) => r,
        None => return 1,
    };
    let bus_id = match routing.bus_by_name(name) {
        Some(id) => id,
        None => return 1,
    };
    let engine = match unsafe { ENGINE.get_mut() }.as_ref() {
        Some(e) => e,
        None => return 1,
    };
    let node_id = match routing.bus_node(bus_id) {
        Some(n) => n,
        None => return 1,
    };
    let buf = match engine.graph().node_output(node_id) {
        Some(b) => b,
        None => return 1,
    };

    let left = unsafe { core::slice::from_raw_parts_mut(out_left, 128) };
    let right = unsafe { core::slice::from_raw_parts_mut(out_right, 128) };
    let nc = buf.num_channels();
    let src_l = buf.channel(0).samples();
    let copy_len = 128.min(src_l.len());
    left[..copy_len].copy_from_slice(&src_l[..copy_len]);
    if nc >= 2 {
        let src_r = buf.channel(1).samples();
        let copy_len_r = 128.min(src_r.len());
        right[..copy_len_r].copy_from_slice(&src_r[..copy_len_r]);
    } else {
        right[..copy_len].copy_from_slice(&src_l[..copy_len]);
    }
    0
}

/// Read a named routing EFFECT's output for the block `ms_render` just
/// produced -- the effect SynthDef's OWN processed (wet) signal, as opposed
/// to [`ms_routing_bus_output`] which reads a bus's raw SUMMED input (the
/// dry signal feeding an effect, before that effect runs).
///
/// This distinction is why this export exists as a second one rather than
/// folding into `ms_routing_bus_output`: `installTopology`
/// (`bus_topology.mjs`) wires each group/master `ChainSpec` as an EFFECT
/// reading from a bus and writing to another bus's input slot -- the
/// processed signal never becomes a bus's own output, it becomes an INPUT
/// to the next bus. A caller wanting "this group's stem, with its own chain
/// applied" (RFC `2026-07-16-dsp-signal-chain-and-bus-architecture.md` S5,
/// "every stage is a stem") needs the effect's output specifically; reading
/// the group bus instead would silently report the group's DRY, pre-chain
/// signal.
///
/// `name` is the effect's registered name (`ms_register_effect_def`'s
/// `name_ptr`/`name_len` argument -- `bus_topology.mjs` names a group's
/// effect `group__<groupName>` and the master's `"master"`, but this export
/// takes whatever string was registered, verbatim, same as
/// `ms_routing_bus_output` does for bus names).
///
/// Returns 0 on success. Returns 1 (`out_left`/`out_right` left untouched,
/// never zero-filled) for: malformed UTF-8 `name`, no routing session, a
/// `name` not registered via `ms_register_effect_def`/wired via
/// `ms_routing_add_effect`, or `ms_routing_build` not yet called (effect has
/// no live synth instance).
///
/// Must be called AFTER the `ms_render` call for the block being tapped,
/// exactly like `ms_routing_bus_output`.
///
/// # Safety
/// `name_ptr`/`name_len` per the ABI's usual encoded-string contract.
/// `out_left` and `out_right` must each point to a writable buffer of at
/// least 128 `f32`s that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_routing_effect_output(
    name_ptr: *const u8,
    name_len: usize,
    out_left: *mut f32,
    out_right: *mut f32,
) -> u32 {
    let name =
        match core::str::from_utf8(unsafe { core::slice::from_raw_parts(name_ptr, name_len) }) {
            Ok(s) => s,
            Err(_) => return 1,
        };
    let routing = match unsafe { ROUTING.get_mut() }.as_ref() {
        Some(r) => r,
        None => return 1,
    };
    let effect_idx = match routing.effects().iter().position(|e| e.def_name == name) {
        Some(i) => i,
        None => return 1,
    };
    let engine = match unsafe { ENGINE.get_mut() }.as_ref() {
        Some(e) => e,
        None => return 1,
    };
    let synth = match routing.effect_synth(crate::routing::EffectId(effect_idx)) {
        Some(s) => s,
        None => return 1,
    };
    let buf = match engine.graph().node_output(synth.output_node()) {
        Some(b) => b,
        None => return 1,
    };

    let left = unsafe { core::slice::from_raw_parts_mut(out_left, 128) };
    let right = unsafe { core::slice::from_raw_parts_mut(out_right, 128) };
    let nc = buf.num_channels();
    let src_l = buf.channel(0).samples();
    let copy_len = 128.min(src_l.len());
    left[..copy_len].copy_from_slice(&src_l[..copy_len]);
    if nc >= 2 {
        let src_r = buf.channel(1).samples();
        let copy_len_r = 128.min(src_r.len());
        right[..copy_len_r].copy_from_slice(&src_r[..copy_len_r]);
    } else {
        right[..copy_len].copy_from_slice(&src_l[..copy_len]);
    }
    0
}

// ============================================================================
// Mono/legato voice-mode exports
// ============================================================================
//
// A SynthDef played legato needs its own single-voice track (see
// `crate::voice::LegatoVoice`) rather than the usual independent-voice-per-
// spawn model `ms_spawn_voice_named` uses. `ms_register_def` records which
// registered names asked for this (via a `voice` declaration in their DSL
// source); these exports drive the resulting track by that same name.

/// Start or continue a legato note at `pitch` on the named SynthDef's
/// mono/legato track, creating the track (and wiring its output to the bus)
/// on first use.
///
/// `name` must have been registered via `ms_register_def` with a `voice`
/// declaration in its DSL source (see `src/dsl` module docs). Returns the
/// voice ID (> 0), or 0 if `name` is unregistered or declared no voice mode.
///
/// # Safety
/// `name_ptr` must point to an initialized buffer of at least `name_len`
/// bytes that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_legato_note_on(
    name_ptr: *const u8,
    name_len: usize,
    pitch: f32,
) -> u64 {
    let id = unsafe { legato_note_on_inner(name_ptr, name_len, pitch) };
    clear_unused_noise_seed();
    id
}

/// The body of [`ms_legato_note_on`].
unsafe fn legato_note_on_inner(name_ptr: *const u8, name_len: usize, pitch: f32) -> u64 {
    let name_bytes = unsafe { core::slice::from_raw_parts(name_ptr, name_len) };
    let name = match core::str::from_utf8(name_bytes) {
        Ok(s) => s,
        Err(_) => return 0,
    };

    let def = match unsafe { DEF_REGISTRY.get_mut() }
        .as_ref()
        .and_then(|r| r.get(name))
    {
        Some(d) => d,
        None => return 0,
    };
    let (pitch_param, portamento_secs, portamento_shape, portamento_space) =
        match unsafe { LEGATO_MODES.get_mut() }
            .as_ref()
            .and_then(|m| m.get(name))
        {
            Some(mode) => mode.clone(),
            None => return 0,
        };
    let tracks = match unsafe { LEGATO_VOICES.get_mut() }.as_mut() {
        Some(t) => t,
        None => return 0,
    };
    let track = tracks.entry(AllocString::from(name)).or_insert_with(|| {
        LegatoVoice::new(pitch_param, portamento_secs)
            .with_glide(portamento_shape, portamento_space)
    });
    // Snapshot the voice held *before* the call, not just whether one was
    // held at all: `LegatoVoice::note_on` can silently spawn a replacement
    // voice for a track that still looks "held" from here, if the
    // previously-held voice was reaped out from under it (e.g. by
    // `Engine::free_done_synths` after a full release) — it clears its own
    // `held` state and spawns fresh internally, after this function has
    // already read it. A `track.voice().is_none()` check taken before the
    // call cannot see that case, so it must be a value comparison taken
    // after the call instead (see the comment below).
    let prev_voice = track.voice();

    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return 0,
    };
    let voice_id = track.note_on(engine, def, pitch);

    // A voice id changing from what was held before (including from "none
    // held yet") means a brand-new synth was just spawned into the graph
    // and needs wiring to the bus — this covers both the true first note
    // and a reap-then-respawn, since `Engine::spawn_voice` always hands out
    // a fresh, never-before-used id *within one engine's lifetime*
    // (`Scheduler::alloc_voice_id` is monotonic, never reused). That
    // monotonicity is what makes this comparison sound — but the counter
    // resets to 1 whenever `ms_init`/`ms_init_with_bus` replaces the engine,
    // so this is only correct because both of them also clear
    // `LEGATO_VOICES`. If a future edit trims that reset list, a track
    // surviving a re-init could hold a `prev_voice` that collides with a
    // fresh id in the *new* engine and this comparison would wrongly see
    // "unchanged," silently skipping wiring again.
    if prev_voice != Some(voice_id)
        && let Some(bus_id) = unsafe { BUS_NODE.get_mut() }
        && let Some(slots) = unsafe { LEGATO_SLOTS.get_mut() }.as_mut()
    {
        // Reuse this track's already-reserved slot if it has one (a
        // reap-then-respawn) rather than recomputing the counting-down
        // formula, which depends on how many *other* tracks have reserved a
        // slot since — recomputing now could collide with a slot a
        // different track already claimed.
        let slot = match slots.get(name).copied() {
            Some(slot) => Some(slot),
            None => engine
                .graph()
                .node_spec(*bus_id)
                .map(|spec| spec.inputs.len())
                .map(|bus_max| {
                    let slot = bus_max.saturating_sub(1).saturating_sub(slots.len());
                    slots.insert(AllocString::from(name), slot);
                    slot
                }),
        };
        if let Some(slot) = slot {
            if let Some(synth) = engine.voice_synth(voice_id) {
                let output_node = synth.output_node();
                engine.graph_mut().connect(output_node, *bus_id, slot);
            }
            engine.prepare();
        }
    }

    voice_id.0
}

/// Release the currently-held note on a legato track, if any (begins the
/// held voice's release stage; the voice stays held for a following
/// `ms_legato_note_on` call — see `LegatoVoice::note_off`).
///
/// A no-op if `name` has no legato track yet.
///
/// # Safety
/// `name_ptr` must point to an initialized buffer of at least `name_len`
/// bytes that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_legato_note_off(name_ptr: *const u8, name_len: usize) {
    let name_bytes = unsafe { core::slice::from_raw_parts(name_ptr, name_len) };
    let name = match core::str::from_utf8(name_bytes) {
        Ok(s) => s,
        Err(_) => return,
    };

    let track = match unsafe { LEGATO_VOICES.get_mut() }
        .as_mut()
        .and_then(|t| t.get_mut(name))
    {
        Some(t) => t,
        None => return,
    };
    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return,
    };
    track.note_off(engine);
}

/// The bus input slot reserved for the named legato track, or -1 if `name`
/// has none yet (never played legato, or no engine initialized).
///
/// Purely a diagnostic accessor over `LEGATO_SLOTS` — normal playback never
/// needs it. It exists so a caller (or a test) can confirm that a track's
/// slot stays stable across a reap-then-respawn instead of drifting to a
/// value that could collide with a different track's slot (see
/// `ms_legato_note_on`'s doc comment).
///
/// # Safety
/// `name_ptr` must point to an initialized buffer of at least `name_len`
/// bytes that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_legato_slot_for(name_ptr: *const u8, name_len: usize) -> i64 {
    let name_bytes = unsafe { core::slice::from_raw_parts(name_ptr, name_len) };
    let name = match core::str::from_utf8(name_bytes) {
        Ok(s) => s,
        Err(_) => return -1,
    };
    match unsafe { LEGATO_SLOTS.get_mut() }
        .as_ref()
        .and_then(|s| s.get(name))
    {
        Some(&slot) => slot as i64,
        None => -1,
    }
}

// ============================================================================
// Coefficient-table bank exports (MOT-634)
// ============================================================================
//
// The runtime-fillable, id-referenced coefficient-table bank: the mechanism
// that lets a ugen consuming per-pitch coefficient data (a later ticket's
// ugen, not this file) be built and shipped without any actual coefficient
// content compiled into this source tree — every table this bank ever holds
// arrives as bytes uploaded through these exports at runtime. See
// `crate::coeff_table`'s module doc and `docs/coeff-table-bank-format.md`
// for the wire format `data_ptr`/`data_len` below decodes.
//
// Upload follows the same pointer-plus-length-into-`ms_alloc`'d-memory
// pattern as `ms_register_def`'s DSL source, generalized from UTF-8 text to
// arbitrary bytes (the coefficient-table wire format is binary, not text).

/// Register a new coefficient table, decoding it from the bytes at
/// `data_ptr`/`data_len` (see `CoeffTable::from_bytes`). Returns the new
/// table's id (always `> 0`), or `0` on failure: malformed bytes, an
/// unsupported format version, or no session initialized
/// (`ms_init`/`ms_init_with_bus`/`ms_routing_init` not yet called).
///
/// # Safety
/// `data_ptr` must point to an initialized buffer of at least `data_len`
/// bytes that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_coeff_table_register(data_ptr: *const u8, data_len: usize) -> u32 {
    let bytes = unsafe { core::slice::from_raw_parts(data_ptr, data_len) };
    let table = match CoeffTable::from_bytes(bytes) {
        Ok(t) => t,
        Err(_) => return 0,
    };
    let bank = match unsafe { COEFF_TABLE_BANK.get_mut() }.as_mut() {
        Some(b) => b,
        None => return 0,
    };
    bank.register(table).0
}

/// Replace the content at an already-registered table id, in place — the id
/// (and every graph reference already resolved against it) is unchanged; see
/// `CoeffTableBank::replace`'s doc for why this is a distinct operation from
/// free-then-register. Returns 0 on success, 1 on failure: malformed bytes,
/// an unsupported format version, `id` not currently registered, or no
/// session initialized.
///
/// # Safety
/// `data_ptr` must point to an initialized buffer of at least `data_len`
/// bytes that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_coeff_table_replace(
    id: u32,
    data_ptr: *const u8,
    data_len: usize,
) -> u32 {
    let bytes = unsafe { core::slice::from_raw_parts(data_ptr, data_len) };
    let table = match CoeffTable::from_bytes(bytes) {
        Ok(t) => t,
        Err(_) => return 1,
    };
    let bank = match unsafe { COEFF_TABLE_BANK.get_mut() }.as_mut() {
        Some(b) => b,
        None => return 1,
    };
    match bank.replace(TableId(id), table) {
        Ok(()) => 0,
        Err(_) => 1,
    }
}

/// Free a coefficient table by id. A no-op if `id` is not registered or no
/// session is initialized.
#[unsafe(no_mangle)]
pub extern "C" fn ms_coeff_table_free(id: u32) {
    let bank = match unsafe { COEFF_TABLE_BANK.get_mut() }.as_mut() {
        Some(b) => b,
        None => return,
    };
    bank.free(TableId(id));
}

/// Resolve a table's id by the name it was registered/replaced under.
/// Returns the id (`> 0`), or `0` if `name` is malformed UTF-8, no table has
/// that name, or no session is initialized.
///
/// # Safety
/// `name_ptr` must point to an initialized buffer of at least `name_len`
/// bytes that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_coeff_table_id_for_name(name_ptr: *const u8, name_len: usize) -> u32 {
    let name_bytes = unsafe { core::slice::from_raw_parts(name_ptr, name_len) };
    let name = match core::str::from_utf8(name_bytes) {
        Ok(s) => s,
        Err(_) => return 0,
    };
    let bank = match unsafe { COEFF_TABLE_BANK.get_mut() }.as_ref() {
        Some(b) => b,
        None => return 0,
    };
    bank.id_for_name(name).map_or(0, |id| id.0)
}

// ============================================================================
// Sample bank and sample-program exports
// ============================================================================
//
// Sample audio and the programs that play it reach the engine the way
// coefficient tables do: bytes uploaded into `ms_alloc`'d memory, decoded
// and stored per session, referenced by id. The engine never decodes an
// audio file: the host decodes and uploads f32 PCM
// (`docs/sample-bank-format.md`), then compiles the instrument spec to a
// program (`docs/sample-program-format.md`) naming its samples by content
// hash. A `sampleVoice` node in an IR def is bound to a program through the
// def's `table_bindings` (the kind is program-bound, so the id names a
// program); `ms_register_def_ir` and `ms_compile_ir_with_tables` resolve it.

/// Register a sample, decoding it from the bytes at `data_ptr`/`data_len`
/// (`SamplePcm::from_bytes`). Returns its id (`> 0`; the existing id when a
/// sample with the same content hash is already registered), or `0` on
/// failure: malformed bytes, a newer format version, a non-finite value, or
/// no session.
///
/// # Safety
/// `data_ptr` must point to an initialized buffer of at least `data_len`
/// bytes that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_sample_register(data_ptr: *const u8, data_len: usize) -> u32 {
    let bytes = unsafe { core::slice::from_raw_parts(data_ptr, data_len) };
    let pcm = match SamplePcm::from_bytes(bytes) {
        Ok(p) => p,
        Err(_) => return 0,
    };
    match unsafe { SAMPLE_PCM_BANK.get_mut() }.as_mut() {
        Some(bank) => bank.register(pcm).0,
        None => 0,
    }
}

/// Drop the session's reference to a sample. A program already registered
/// with it keeps its own until the program is freed. A no-op for an unknown
/// id.
#[unsafe(no_mangle)]
pub extern "C" fn ms_sample_free(id: u32) {
    if let Some(bank) = unsafe { SAMPLE_PCM_BANK.get_mut() }.as_mut() {
        bank.free(PcmId(id));
    }
}

/// The id of the sample with this content hash: `hash_len` 32 (raw bytes) or
/// 64 (hex digits). Returns `0` when no such sample is registered, the hash
/// is malformed, or there is no session.
///
/// # Safety
/// `hash_ptr` must point to an initialized buffer of at least `hash_len`
/// bytes that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_sample_id_for_hash(hash_ptr: *const u8, hash_len: usize) -> u32 {
    let bytes = unsafe { core::slice::from_raw_parts(hash_ptr, hash_len) };
    let hash = match hash_len {
        32 => {
            let mut h = [0u8; 32];
            h.copy_from_slice(bytes);
            h
        }
        64 => match core::str::from_utf8(bytes)
            .ok()
            .and_then(crate::sampler::pcm::hash_from_hex)
        {
            Some(h) => h,
            None => return 0,
        },
        _ => return 0,
    };
    unsafe { SAMPLE_PCM_BANK.get_mut() }
        .as_ref()
        .and_then(|b| b.id_for_hash(&hash))
        .map_or(0, |id| id.0)
}

/// Bytes of sample audio the session's sample bank holds (padding
/// included), as an f64 so totals past 2 GiB read correctly in JavaScript.
/// `0` with no session.
#[unsafe(no_mangle)]
pub extern "C" fn ms_sample_bytes_total() -> f64 {
    unsafe { SAMPLE_PCM_BANK.get_mut() }
        .as_ref()
        .map_or(0.0, |b| b.bytes() as f64)
}

/// Register a sample program, decoding it from the bytes at
/// `data_ptr`/`data_len` (`SampleProgram::from_bytes`) and binding it to the
/// session's samples. Returns its id (`> 0`), or `0` on failure: malformed
/// bytes, a region that cannot play, a sample-table hash with no registered
/// sample, or no session.
///
/// # Safety
/// `data_ptr` must point to an initialized buffer of at least `data_len`
/// bytes that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_sample_program_register(data_ptr: *const u8, data_len: usize) -> u32 {
    let bytes = unsafe { core::slice::from_raw_parts(data_ptr, data_len) };
    let program = match SampleProgram::from_bytes(bytes) {
        Ok(p) => p,
        Err(_) => return 0,
    };
    let samples = match unsafe { SAMPLE_PCM_BANK.get_mut() }.as_ref() {
        Some(b) => b,
        None => return 0,
    };
    match unsafe { SAMPLE_PROGRAM_BANK.get_mut() }.as_mut() {
        Some(bank) => bank.register(program, samples).map_or(0, |id| id.0),
        None => 0,
    }
}

/// Drop the session's reference to a program (defs already compiled against
/// it keep theirs). A no-op for an unknown id.
#[unsafe(no_mangle)]
pub extern "C" fn ms_sample_program_free(id: u32) {
    if let Some(bank) = unsafe { SAMPLE_PROGRAM_BANK.get_mut() }.as_mut() {
        bank.free(ProgramId(id));
    }
}

/// The id of the program registered under `name` (the spec's program id),
/// or `0`.
///
/// # Safety
/// `name_ptr` must point to an initialized buffer of at least `name_len`
/// bytes that stays valid for the call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ms_sample_program_id_for_name(
    name_ptr: *const u8,
    name_len: usize,
) -> u32 {
    let bytes = unsafe { core::slice::from_raw_parts(name_ptr, name_len) };
    let Ok(name) = core::str::from_utf8(bytes) else {
        return 0;
    };
    unsafe { SAMPLE_PROGRAM_BANK.get_mut() }
        .as_ref()
        .and_then(|b| b.id_for_name(name))
        .map_or(0, |id| id.0)
}

/// Bytes of sample audio program `id` holds (each sample once), as an f64;
/// `-1` for an unknown id or no session.
#[unsafe(no_mangle)]
pub extern "C" fn ms_sample_program_bytes(id: u32) -> f64 {
    unsafe { SAMPLE_PROGRAM_BANK.get_mut() }
        .as_ref()
        .and_then(|b| b.get(ProgramId(id)))
        .map_or(-1.0, |p| p.sample_bytes() as f64)
}

/// Bytes one `sampleVoice` node holds besides the program's samples (its
/// struct, its preallocated region players and block scratch).
#[unsafe(no_mangle)]
pub extern "C" fn ms_sample_voice_bytes() -> u32 {
    crate::ugens::sample_voice::voice_bytes() as u32
}

// ============================================================================
// Musical-time sequenced glide export
// ============================================================================

/// Schedule a sequence of musical-time, shaped parameter glides on a voice in
/// one call — the raw-C-ABI counterpart of
/// [`crate::musical_sequence::schedule_musical_glides`]. Each segment `i` is
/// read from the parallel arrays at index `i`; all arrays must have at least
/// `count` elements.
///
/// `sample_rate` is **not** a parameter here, unlike the stateless
/// `ms_position_to_samples`/`ms_steps_to_samples` (which have no engine to
/// consult and so must take it): this export is engine-coupled — it
/// dispatches through the live engine's own scheduler — so it reads the
/// initialized engine's actual sample rate instead of taking a second,
/// independently-supplied one that could silently drift from it and
/// schedule everything at the wrong time with no error signal.
///
/// - `bars_ptr[i]`, `steps_ptr[i]`, `tick_offsets_ptr[i]`: the segment's
///   musical position (see `MusicalPosition`).
/// - `targets_ptr[i]`: the value `param` glides to.
/// - `glide_steps_ptr[i]`: glide length in grid steps (fractional allowed).
/// - `shape_kinds_ptr[i]`, `tensions_ptr[i]`, `space_kinds_ptr[i]`: the
///   glide's shape and space — see the module docs for the encoding.
///
/// Returns 0 on success, 1 if no engine is initialized. `count == 0` is a
/// valid no-op and returns 0 without touching any of the `*_ptr` arguments
/// (so they may be null in that case). `voice_id` is not validated against
/// currently-live voices either: if it names a voice that is gone by the
/// time a segment's event fires (freed directly, or reaped after a legato
/// track respawned under a new id), that segment is a silent no-op rather
/// than an error, matching every other scheduled or targeted export in this
/// file (`ms_voice_param`, `ms_voice_param_glide`, `ms_schedule_note`, …).
///
/// # Safety
/// `param_ptr` must point to an initialized buffer of at least `param_len`
/// bytes. If `count > 0`, each `*_ptr` array must point to at least `count`
/// initialized elements of its element type; all must stay valid for the
/// call.
#[unsafe(no_mangle)]
#[allow(clippy::too_many_arguments)] // Voice/param plus most of a musical TimeConfig (sample_rate comes from the engine) plus one array per segment field, all independently meaningful.
pub unsafe extern "C" fn ms_schedule_musical_glides(
    voice_id: u64,
    param_ptr: *const u8,
    param_len: usize,
    bpm: f32,
    numerator: u8,
    denominator: u8,
    grid_steps: u16,
    ppqn: u16,
    bars_ptr: *const u32,
    steps_ptr: *const u16,
    tick_offsets_ptr: *const i16,
    targets_ptr: *const f32,
    glide_steps_ptr: *const f32,
    shape_kinds_ptr: *const u32,
    tensions_ptr: *const f32,
    space_kinds_ptr: *const u32,
    count: usize,
) -> u32 {
    let param_bytes = unsafe { core::slice::from_raw_parts(param_ptr, param_len) };
    let param = match core::str::from_utf8(param_bytes) {
        Ok(s) => s,
        Err(_) => return 1,
    };

    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return 1,
    };

    // An empty segment list is a valid no-op — return before touching any of
    // the array pointers so a caller with nothing to schedule doesn't have
    // to pass non-null (if still aligned) pointers just to satisfy
    // `slice::from_raw_parts`'s never-null-even-when-empty requirement.
    if count == 0 {
        return 0;
    }

    let config = TimeConfig {
        bpm,
        numerator,
        denominator,
        grid_steps,
        ppqn,
        sample_rate: engine.context().sample_rate,
    };

    let bars = unsafe { core::slice::from_raw_parts(bars_ptr, count) };
    let steps = unsafe { core::slice::from_raw_parts(steps_ptr, count) };
    let tick_offsets = unsafe { core::slice::from_raw_parts(tick_offsets_ptr, count) };
    let targets = unsafe { core::slice::from_raw_parts(targets_ptr, count) };
    let glide_steps = unsafe { core::slice::from_raw_parts(glide_steps_ptr, count) };
    let shape_kinds = unsafe { core::slice::from_raw_parts(shape_kinds_ptr, count) };
    let tensions = unsafe { core::slice::from_raw_parts(tensions_ptr, count) };
    let space_kinds = unsafe { core::slice::from_raw_parts(space_kinds_ptr, count) };

    let segments: Vec<MusicalGlideSegment> = (0..count)
        .map(|i| {
            let shape = decode_glide_shape(shape_kinds[i], tensions[i]);
            let space = decode_glide_space(space_kinds[i]);
            let position = MusicalPosition::new(bars[i], steps[i], tick_offsets[i]);
            MusicalGlideSegment::new(position, targets[i], glide_steps[i], shape).with_space(space)
        })
        .collect();

    schedule_musical_glides(
        engine.scheduler_mut(),
        &config,
        crate::scheduler::VoiceId(voice_id),
        param,
        &segments,
    );
    0
}

// ============================================================================
// Musical time & tuning utility exports (stateless, no engine state needed)
// ============================================================================

/// Convert a MIDI note number to Hz using standard 12-TET.
#[unsafe(no_mangle)]
pub extern "C" fn ms_midi_to_hz(midi_note: f32, a4_freq: f32) -> f32 {
    crate::tuning::midi_to_hz_12tet(midi_note, a4_freq)
}

/// Convert Hz to MIDI note number using standard 12-TET.
#[unsafe(no_mangle)]
pub extern "C" fn ms_hz_to_midi(hz: f32, a4_freq: f32) -> f32 {
    crate::tuning::hz_to_midi_12tet(hz, a4_freq)
}

/// Apply a cent offset to a base frequency.
/// Returns `base_hz * 2^(cents / 1200)`.
#[unsafe(no_mangle)]
pub extern "C" fn ms_apply_cents(base_hz: f32, cents: f32) -> f32 {
    crate::tuning::apply_cents(base_hz, cents)
}

/// Convert a musical position (bar:step +tick_offset) to an absolute sample offset.
///
/// All time config parameters are passed as scalars (no structs over FFI).
#[unsafe(no_mangle)]
pub extern "C" fn ms_position_to_samples(
    bpm: f32,
    numerator: u8,
    denominator: u8,
    grid_steps: u16,
    ppqn: u16,
    sample_rate: f32,
    bar: u32,
    step: u16,
    tick_offset: i16,
) -> u64 {
    let config = crate::musical_time::TimeConfig {
        bpm,
        numerator,
        denominator,
        grid_steps,
        ppqn,
        sample_rate,
    };
    let pos = crate::musical_time::MusicalPosition::new(bar, step, tick_offset);
    config.position_to_samples(pos)
}

/// Convert a duration in grid steps to a duration in samples.
#[unsafe(no_mangle)]
pub extern "C" fn ms_steps_to_samples(
    bpm: f32,
    numerator: u8,
    denominator: u8,
    grid_steps: u16,
    sample_rate: f32,
    steps: f32,
) -> u64 {
    let config = crate::musical_time::TimeConfig {
        bpm,
        numerator,
        denominator,
        grid_steps,
        ppqn: 0,
        sample_rate,
    };
    config.steps_to_samples(steps)
}

/// Schedule a gate-on and auto gate-off for a voice.
/// `on_time` and `off_time` are absolute sample offsets.
#[unsafe(no_mangle)]
pub extern "C" fn ms_schedule_note(voice_id: u64, on_time: u64, off_time: u64) {
    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return,
    };
    engine.schedule_note_span(crate::scheduler::VoiceId(voice_id), on_time, off_time);
}

/// Schedule a note with attack-aligned pre-trigger.
///
/// `grid_time`: where the attack peak should align (absolute sample offset).
/// `attack_secs`: envelope attack time in seconds.
/// `duration_samples`: how long after `grid_time` before gate-off.
#[unsafe(no_mangle)]
pub extern "C" fn ms_schedule_note_aligned(
    voice_id: u64,
    grid_time: u64,
    attack_secs: f32,
    duration_samples: u64,
) {
    let engine = match unsafe { ENGINE.get_mut() }.as_mut() {
        Some(e) => e,
        None => return,
    };
    engine.schedule_note_aligned(
        crate::scheduler::VoiceId(voice_id),
        grid_time,
        attack_secs,
        duration_samples,
    );
}

// ============================================================================
// wasm-bindgen exports for main thread (ScriptProcessorNode fallback + UI)
// ============================================================================

/// A synthesis engine handle exposed to JavaScript (main thread).
///
/// Used for ScriptProcessorNode fallback and for compile-time error reporting.
#[cfg(feature = "web")]
#[wasm_bindgen]
pub struct WebSynth {
    engine: Engine,
    registry: UGenRegistry,
    num_channels: usize,
    /// Handle to the currently loaded synth, so parameters can be addressed
    /// by name after `compileAndLoad` (see `setParamGlide`). `None` before
    /// the first successful load.
    synth: Option<crate::synthdef::Synth>,
}

#[cfg(feature = "web")]
#[wasm_bindgen]
impl WebSynth {
    /// Create a new synthesizer.
    #[wasm_bindgen(constructor)]
    pub fn new(sample_rate: f32, block_size: usize) -> WebSynth {
        let mut registry = UGenRegistry::new();
        register_builtins(&mut registry);
        register_table_bound_builtins(&mut registry);

        let config = EngineConfig {
            sample_rate,
            block_size,
        };
        let engine = Engine::new(config);

        WebSynth {
            engine,
            registry,
            num_channels: 0,
            synth: None,
        }
    }

    /// Compile DSL source and load the first SynthDef.
    /// Returns an error string on failure.
    #[wasm_bindgen(js_name = "compileAndLoad")]
    pub fn compile_and_load(&mut self, source: &str) -> Result<(), JsError> {
        let defs =
            dsl::compile(source, &self.registry).map_err(|e| JsError::new(&e.to_string()))?;

        if defs.is_empty() {
            return Err(JsError::new("no synthdef found in source"));
        }

        let sr = self.engine.context().sample_rate;
        let bs = self.engine.context().block_size;

        self.engine = Engine::new(EngineConfig {
            sample_rate: sr,
            block_size: bs,
        });

        let synth = self.engine.instantiate_synthdef(&defs[0]);
        self.engine.graph_mut().set_sink(synth.output_node());
        self.engine.prepare();

        // Probe channel count
        if let Some(output) = self.engine.render() {
            self.num_channels = output.num_channels();
        } else {
            self.num_channels = 1;
        }

        // Reset after probe
        self.engine = Engine::new(EngineConfig {
            sample_rate: sr,
            block_size: bs,
        });
        let synth = self.engine.instantiate_synthdef(&defs[0]);
        self.engine.graph_mut().set_sink(synth.output_node());
        self.engine.prepare();
        self.synth = Some(synth);

        Ok(())
    }

    /// Set a named parameter on the loaded synth with a shaped glide to
    /// `target` over `glide_secs` seconds (see `ms_voice_param_glide`'s doc
    /// comment and the module docs for the `shape_kind`/`space_kind`
    /// encoding). Returns `false` if no synth is loaded or the name is
    /// unknown.
    #[wasm_bindgen(js_name = "setParamGlide")]
    #[allow(clippy::too_many_arguments)] // Param, target, glide, and shape/space are each meaningful and independent.
    pub fn set_param_glide(
        &mut self,
        name: &str,
        target: f32,
        glide_secs: f32,
        shape_kind: u32,
        tension: f32,
        space_kind: u32,
    ) -> bool {
        let Some(synth) = &self.synth else {
            return false;
        };
        let shape = decode_glide_shape(shape_kind, tension);
        let space = decode_glide_space(space_kind);
        self.engine
            .set_param_glide(synth, name, target, glide_secs, shape, space)
    }

    /// Render audio into stereo Float32Arrays (ScriptProcessorNode fallback).
    #[wasm_bindgen]
    pub fn render(&mut self, left: &mut [f32], right: &mut [f32]) {
        let js_len = left.len();
        let block_size = self.engine.context().block_size;
        let mut offset = 0;

        while offset < js_len {
            let chunk = (js_len - offset).min(block_size);

            if let Some(output) = self.engine.render() {
                let nc = output.num_channels();
                let src_l = output.channel(0).samples();
                let copy_len = chunk.min(src_l.len());
                left[offset..offset + copy_len].copy_from_slice(&src_l[..copy_len]);

                if nc >= 2 {
                    let src_r = output.channel(1).samples();
                    let copy_len_r = chunk.min(src_r.len());
                    right[offset..offset + copy_len_r].copy_from_slice(&src_r[..copy_len_r]);
                } else {
                    right[offset..offset + copy_len].copy_from_slice(&src_l[..copy_len]);
                }
            } else {
                left[offset..offset + chunk].fill(0.0);
                right[offset..offset + chunk].fill(0.0);
            }

            offset += chunk;
        }
    }

    #[wasm_bindgen(getter, js_name = "numChannels")]
    pub fn num_channels(&self) -> usize {
        self.num_channels
    }

    #[wasm_bindgen(getter, js_name = "currentTime")]
    pub fn current_time(&self) -> f64 {
        self.engine.time_secs()
    }

    #[wasm_bindgen(getter, js_name = "sampleRate")]
    pub fn sample_rate(&self) -> f32 {
        self.engine.context().sample_rate
    }
}

/// Validate DSL source and return error message (or empty string on success).
/// Used by the main thread UI for immediate feedback.
#[cfg(feature = "web")]
#[wasm_bindgen(js_name = "validateDSL")]
pub fn validate_dsl(source: &str) -> String {
    let mut registry = UGenRegistry::new();
    register_builtins(&mut registry);
    register_table_bound_builtins(&mut registry);
    match dsl::compile(source, &registry) {
        Ok(defs) if defs.is_empty() => String::from("no synthdef found"),
        Ok(_) => String::new(),
        Err(e) => e.to_string(),
    }
}

/// List all available built-in UGen names.
#[cfg(feature = "web")]
#[wasm_bindgen(js_name = "availableUGens")]
pub fn available_ugens() -> Vec<JsValue> {
    let names = [
        "sinOsc",
        "saw",
        "pulse",
        "tri",
        "phasor",
        "whiteNoise",
        "pinkNoise",
        "onePole",
        "lpf",
        "hpf",
        "bpf",
        "line",
        "perc",
        "asr",
        "adsr",
        "delay",
        "pan2",
        "mix",
        "sampleAndHold",
        "impulse",
        "lag",
        "clip",
        "waveTable",
        "sinTable",
        "sawTable",
        "triTable",
        "squareTable",
    ];
    names.iter().map(|&n| JsValue::from_str(n)).collect()
}
