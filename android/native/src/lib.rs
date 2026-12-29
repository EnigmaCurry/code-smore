//! The receiver's JNI face, for the Android app: class Decoder. A decoder
//! handle is a Box<Receiver> (used from one thread at a time); a simulator
//! handle is a Box<Mutex<SimState>> so the UI thread can switch presets live
//! while the capture thread generates chunks.

use std::sync::Mutex;

use code_smore_receiver::Receiver;
use code_smore_receiver::sim::{BandSim, SimPreset};
use jni::JNIEnv;
use jni::objects::{JClass, JShortArray};
use jni::sys::{jbyteArray, jfloat, jint, jlong, jstring};

struct SimState {
    sim: BandSim,
    buf: Vec<i16>,
}

/// Neither an error nor a panic must cross into Java, except as an exception.
fn guarded<T>(env: &mut JNIEnv, failed: T, f: impl FnOnce(&mut JNIEnv) -> Result<T, String>) -> T {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(env)));
    match result.unwrap_or_else(|_| Err("the decoder failed".into())) {
        Ok(value) => value,
        Err(why) => {
            let _ = env.throw_new("java/lang/IllegalStateException", why);
            failed
        }
    }
}

/// # Safety
/// `handle` is from `open`, and not yet closed.
unsafe fn receiver<'a>(handle: jlong) -> Result<&'a mut Receiver, String> {
    unsafe { (handle as *mut Receiver).as_mut() }.ok_or_else(|| "closed".into())
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_enigmacurry_code_1smore_Decoder_open(mut env: JNIEnv, _: JClass, rate: jint) -> jlong {
    guarded(&mut env, 0, |_| Ok(Box::into_raw(Box::new(Receiver::new(rate as u32)?)) as jlong))
}

/// # Safety
/// `handle` is from `open`, and not yet closed.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_enigmacurry_code_1smore_Decoder_push(
    mut env: JNIEnv, _: JClass, handle: jlong, pcm: JShortArray, count: jint,
) -> jstring {
    guarded(&mut env, std::ptr::null_mut(), |env| {
        let receiver = unsafe { receiver(handle) }?;
        let mut samples = vec![0i16; count.max(0) as usize];
        env.get_short_array_region(&pcm, 0, &mut samples).map_err(|e| e.to_string())?;
        let samples: Vec<f32> = samples.iter().map(|&s| s as f32 / 32768.0).collect();
        let copy = receiver.push(&samples).json();
        Ok(env.new_string(copy).map_err(|e| e.to_string())?.into_raw())
    })
}

/// # Safety
/// `handle` is from `open`, and not yet closed.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_enigmacurry_code_1smore_Decoder_waterfall(mut env: JNIEnv, _: JClass, handle: jlong) -> jbyteArray {
    guarded(&mut env, std::ptr::null_mut(), |env| {
        let rows = unsafe { receiver(handle) }?.waterfall();
        Ok(env.byte_array_from_slice(&rows).map_err(|e| e.to_string())?.into_raw())
    })
}

/// # Safety
/// `handle` is from `open`, and not yet closed. `hz` 0: no lock.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_enigmacurry_code_1smore_Decoder_lock(
    mut env: JNIEnv, _: JClass, handle: jlong, hz: jfloat, width: jfloat,
) {
    guarded(&mut env, (), |_| {
        unsafe { receiver(handle) }?.lock((hz > 0.0).then_some(hz), width);
        Ok(())
    })
}

/// # Safety
/// `handle` is from `open`, and not used again.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_enigmacurry_code_1smore_Decoder_close(mut env: JNIEnv, _: JClass, handle: jlong) -> jstring {
    guarded(&mut env, std::ptr::null_mut(), |env| {
        if handle == 0 {
            return Err("closed".into());
        }
        let copy = unsafe { Box::from_raw(handle as *mut Receiver) }.finish().json();
        Ok(env.new_string(copy).map_err(|e| e.to_string())?.into_raw())
    })
}

/// # Safety
/// `handle` is from `simOpen`, and not yet closed.
unsafe fn sim_state<'a>(handle: jlong) -> Result<&'a Mutex<SimState>, String> {
    unsafe { (handle as *const Mutex<SimState>).as_ref() }.ok_or_else(|| "closed".into())
}

fn parse_preset(preset: jint) -> SimPreset {
    u8::try_from(preset).ok().and_then(SimPreset::from_u8).unwrap_or_default()
}

#[unsafe(no_mangle)]
pub extern "system" fn Java_com_enigmacurry_code_1smore_Decoder_simOpen(
    mut env: JNIEnv, _: JClass, rate: jint, preset: jint, seed: jlong,
) -> jlong {
    guarded(&mut env, 0, |_| {
        let rate = rate.max(0) as u32;
        let sim = BandSim::new(rate, parse_preset(preset), seed as u64);
        let initial_cap = (sim.rate() / 10) as usize;
        let state = SimState { sim, buf: Vec::with_capacity(initial_cap) };
        Ok(Box::into_raw(Box::new(Mutex::new(state))) as jlong)
    })
}

/// # Safety
/// `handle` is from `simOpen`, and not yet closed.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_enigmacurry_code_1smore_Decoder_simNext(
    mut env: JNIEnv, _: JClass, handle: jlong, out: JShortArray, count: jint,
) {
    guarded(&mut env, (), |env| {
        let mutex = unsafe { sim_state(handle) }?;
        let len = env.get_array_length(&out).map_err(|e| e.to_string())?;
        let n = count.max(0).min(len.max(0)) as usize;
        if n == 0 {
            return Ok(());
        }
        let mut state = mutex.lock().map_err(|_| "simulator lock poisoned".to_string())?;
        if state.buf.len() < n {
            state.buf.resize(n, 0);
        }
        let SimState { sim, buf } = &mut *state;
        sim.fill_i16(&mut buf[..n]);
        env.set_short_array_region(&out, 0, &buf[..n]).map_err(|e| e.to_string())?;
        Ok(())
    })
}

/// # Safety
/// `handle` is from `simOpen`, and not yet closed.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_enigmacurry_code_1smore_Decoder_simSetPreset(
    mut env: JNIEnv, _: JClass, handle: jlong, preset: jint,
) {
    guarded(&mut env, (), |_| {
        let mutex = unsafe { sim_state(handle) }?;
        let mut state = mutex.lock().map_err(|_| "simulator lock poisoned".to_string())?;
        state.sim.set_preset(parse_preset(preset));
        Ok(())
    })
}

/// # Safety
/// `handle` is from `simOpen`, and not used again.
#[unsafe(no_mangle)]
pub unsafe extern "system" fn Java_com_enigmacurry_code_1smore_Decoder_simClose(
    mut env: JNIEnv, _: JClass, handle: jlong,
) {
    guarded(&mut env, (), |_| {
        if handle != 0 {
            drop(unsafe { Box::from_raw(handle as *mut Mutex<SimState>) });
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_preset_maps_discriminants_and_defaults_on_out_of_range() {
        assert_eq!(parse_preset(0), SimPreset::Quiet);
        assert_eq!(parse_preset(1), SimPreset::Normal);
        assert_eq!(parse_preset(2), SimPreset::Busy);
        assert_eq!(parse_preset(3), SimPreset::Dx);
        assert_eq!(parse_preset(-1), SimPreset::Normal);
        assert_eq!(parse_preset(4), SimPreset::Normal);
        assert_eq!(parse_preset(1000), SimPreset::Normal);
    }

    #[test]
    fn sim_state_reuses_scratch_buffer_without_reallocating() {
        let rate = 16_000u32;
        let sim = BandSim::new(rate, SimPreset::Normal, 42);
        let mut state = SimState { sim, buf: Vec::with_capacity((rate / 10) as usize) };
        state.buf.resize(1600, 0);
        let ptr = state.buf.as_ptr();
        let cap = state.buf.capacity();

        for _ in 0..10 {
            let SimState { sim, buf } = &mut state;
            sim.fill_i16(&mut buf[..1600]);
            assert_eq!(buf.as_ptr(), ptr);
            assert_eq!(buf.capacity(), cap);
        }

        state.sim.set_preset(SimPreset::Busy);
        let SimState { sim, buf } = &mut state;
        sim.fill_i16(&mut buf[..1600]);
        assert!(buf.iter().any(|&s| s != 0));
    }
}
