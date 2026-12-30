//! The receiver's WebAssembly face, for decoder.js: plain functions over the
//! module's own memory, so that it needs nothing but a browser. A handle is a
//! Box<Receiver>. What a function returns in bytes is in `output` until the next call.

use std::cell::RefCell;

use code_smore_receiver::{Receiver, sim, spectrum};

thread_local! {
    static INPUT: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static OUTPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
    static SIM_OUT: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Keeps it for `output`, and returns its length.
fn give(bytes: Vec<u8>) -> usize {
    OUTPUT.with_borrow_mut(|out| {
        *out = bytes;
        out.len()
    })
}

/// # Safety
/// `handle` is from `open`, and not yet closed.
unsafe fn receiver<'a>(handle: *mut Receiver) -> &'a mut Receiver {
    unsafe { handle.as_mut() }.expect("a handle")
}

/// Bytes in a row of the waterfall.
#[unsafe(no_mangle)]
pub extern "C" fn columns() -> usize {
    spectrum::COLUMNS
}

/// Where to put the next `count` samples, for `push`.
#[unsafe(no_mangle)]
pub extern "C" fn input(count: usize) -> *mut f32 {
    INPUT.with_borrow_mut(|samples| {
        samples.resize(count, 0.0);
        samples.as_mut_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn output() -> *const u8 {
    OUTPUT.with_borrow(|out| out.as_ptr())
}

/// 0 if it failed: then the reason is in `output`, up to its first zero byte.
#[unsafe(no_mangle)]
pub extern "C" fn open(rate: u32) -> *mut Receiver {
    match Receiver::new(rate) {
        Ok(receiver) => Box::into_raw(Box::new(receiver)),
        Err(why) => {
            give((why + "\0").into_bytes());
            std::ptr::null_mut()
        }
    }
}

/// Decodes what is in `input`; gives the copy as JSON.
///
/// # Safety
/// `handle` is from `open`, and not yet closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn push(handle: *mut Receiver) -> usize {
    let receiver = unsafe { receiver(handle) };
    give(INPUT.with_borrow(|samples| receiver.push(samples)).json().into_bytes())
}

/// Gives the waterfall's new rows, oldest first.
///
/// # Safety
/// `handle` is from `open`, and not yet closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn waterfall(handle: *mut Receiver) -> usize {
    give(unsafe { receiver(handle) }.waterfall())
}

/// `hz` 0: no lock.
///
/// # Safety
/// `handle` is from `open`, and not yet closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn lock(handle: *mut Receiver, hz: f32, width: f32) {
    unsafe { receiver(handle) }.lock((hz > 0.0).then_some(hz), width);
}

/// Gives the last of the copy, as JSON.
///
/// # Safety
/// `handle` is from `open`, and not used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn close(handle: *mut Receiver) -> usize {
    assert!(!handle.is_null(), "a handle");
    give(unsafe { Box::from_raw(handle) }.finish().json().into_bytes())
}

/// # Safety
/// `handle` is from `sim_open`, and not yet closed.
unsafe fn band_sim<'a>(handle: *mut sim::BandSim) -> &'a mut sim::BandSim {
    unsafe { handle.as_mut() }.expect("a sim handle")
}

/// Opens a streaming CW band simulator sharing this WASM instance.
#[unsafe(no_mangle)]
pub extern "C" fn sim_open(
    rate: u32,
    preset: u8,
    seed_lo: u32,
    seed_hi: u32,
) -> *mut sim::BandSim {
    let seed = ((seed_hi as u64) << 32) | (seed_lo as u64);
    let preset = sim::SimPreset::from_u8(preset).unwrap_or_default();
    Box::into_raw(Box::new(sim::BandSim::new(rate, preset, seed)))
}

/// Pointer to the simulator's `f32` output buffer (call after `sim_next`).
#[unsafe(no_mangle)]
pub extern "C" fn sim_output() -> *const f32 {
    SIM_OUT.with_borrow(|buf| buf.as_ptr())
}

/// Fills `SIM_OUT` with `count` mono `f32` samples and returns its pointer.
///
/// # Safety
/// `handle` is from `sim_open`, and not yet closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_next(handle: *mut sim::BandSim, count: usize) -> *const f32 {
    let band = unsafe { band_sim(handle) };
    SIM_OUT.with_borrow_mut(|buf| {
        buf.resize(count, 0.0);
        band.fill_f32(buf);
        buf.as_ptr()
    })
}

/// Switches the band simulator preset with a smooth ~20 ms crossfade.
///
/// # Safety
/// `handle` is from `sim_open`, and not yet closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_set_preset(handle: *mut sim::BandSim, preset: u8) {
    let preset = sim::SimPreset::from_u8(preset).unwrap_or_default();
    unsafe { band_sim(handle) }.set_preset(preset);
}

/// Enables or disables the band simulator's receiver noise floor and QRN static
/// (smooth ~20 ms raised-cosine ramp mid-stream; immediate before sample 0).
///
/// # Safety
/// `handle` is from `sim_open`, and not yet closed.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_set_noise(handle: *mut sim::BandSim, enabled: u8) {
    unsafe { band_sim(handle) }.set_noise(enabled != 0);
}

/// Closes a band simulator handle. Null is a no-op.
///
/// # Safety
/// `handle` is null or from `sim_open`, and not used again.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sim_close(handle: *mut sim::BandSim) {
    if !handle.is_null() {
        drop(unsafe { Box::from_raw(handle) });
    }
}
