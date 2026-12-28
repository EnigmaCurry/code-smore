//! The receiver's JNI face, for the Android app: class Decoder. A handle is a
//! Box<Receiver>; the app uses it from one thread at a time.

use code_smore_receiver::Receiver;
use jni::JNIEnv;
use jni::objects::{JClass, JShortArray};
use jni::sys::{jbyteArray, jfloat, jint, jlong, jstring};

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
