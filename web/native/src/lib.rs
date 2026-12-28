//! The receiver's WebAssembly face, for decoder.js: plain functions over the
//! module's own memory, so that it needs nothing but a browser. A handle is a
//! Box<Receiver>. What a function returns in bytes is in `output` until the next call.

use std::cell::RefCell;

use code_smore_receiver::{Receiver, spectrum};

thread_local! {
    static INPUT: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static OUTPUT: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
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
