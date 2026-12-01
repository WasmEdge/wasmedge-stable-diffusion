//! The only module that passes pointers to the host. All six calls are synchronous.

use crate::{error::check, ImageFormat, SDError, SDResult};
use std::ptr;

#[repr(C)]
struct Blob {
    ptr: *const u8,
    len: u32,
}

#[cfg(all(target_arch = "wasm32", target_os = "wasi"))]
mod raw {
    use super::Blob;
    const _: () = assert!(std::mem::size_of::<Blob>() == 8);

    #[link(wasm_import_module = "wasmedge_stablediffusion")]
    unsafe extern "C" {
        pub(super) fn abi_version() -> u32;
        pub(super) fn session_open(config: *const u8, len: u32, session: *mut u32) -> u32;
        pub(super) fn session_close(session: u32) -> u32;
        pub(super) fn generate(
            session: u32,
            request: *const u8,
            len: u32,
            blobs: *const Blob,
            blob_count: u32,
            count: *mut u32,
        ) -> u32;
        pub(super) fn result_info(session: u32, index: u32, format: u32, info: *mut u32) -> u32;
        pub(super) fn result_read(
            session: u32,
            index: u32,
            format: u32,
            buf: *mut u8,
            len: u32,
            written: *mut u32,
        ) -> u32;
    }
}

// Match WasmEdge's stand-in on targets without a WASI plug-in. Session::open
// checks the version before calling any of the other functions.
#[cfg(not(all(target_arch = "wasm32", target_os = "wasi")))]
mod raw {
    use super::Blob;
    pub(super) unsafe fn abi_version() -> u32 {
        0
    }
    pub(super) unsafe fn session_open(_: *const u8, _: u32, _: *mut u32) -> u32 {
        1
    }
    pub(super) unsafe fn session_close(_: u32) -> u32 {
        1
    }
    pub(super) unsafe fn generate(
        _: u32,
        _: *const u8,
        _: u32,
        _: *const Blob,
        _: u32,
        _: *mut u32,
    ) -> u32 {
        1
    }
    pub(super) unsafe fn result_info(_: u32, _: u32, _: u32, _: *mut u32) -> u32 {
        1
    }
    pub(super) unsafe fn result_read(
        _: u32,
        _: u32,
        _: u32,
        _: *mut u8,
        _: u32,
        _: *mut u32,
    ) -> u32 {
        1
    }
}

fn len32(len: usize) -> SDResult<u32> {
    u32::try_from(len).map_err(|_| SDError::InvalidInput("length does not fit the wasm32 ABI"))
}

pub(crate) fn version() -> u32 {
    // SAFETY: no guest memory is passed to this import.
    unsafe { raw::abi_version() }
}

pub(crate) fn open(json: &[u8]) -> SDResult<u32> {
    let mut id = 0;
    // SAFETY: json is borrowed and id is a separate writable u32 for the call.
    check("session_open", unsafe {
        raw::session_open(json.as_ptr(), len32(json.len())?, &mut id)
    })?;
    Ok(id)
}

pub(crate) fn close(id: u32) -> SDResult<()> {
    // SAFETY: this import takes an opaque integer handle.
    check("session_close", unsafe { raw::session_close(id) })
}

pub(crate) fn generate(id: u32, json: &[u8], images: &[&[u8]]) -> SDResult<u32> {
    let mut blobs = Vec::with_capacity(images.len());
    for image in images {
        if image.is_empty() || image.len() > i32::MAX as usize {
            return Err(SDError::InvalidInput(
                "encoded image must contain 1 to 2,147,483,647 bytes",
            ));
        }
        blobs.push(Blob {
            ptr: image.as_ptr(),
            len: len32(image.len())?,
        });
    }
    let table = if blobs.is_empty() {
        ptr::null()
    } else {
        blobs.as_ptr()
    };
    let mut count = 0;
    // SAFETY: json, every image slice and the table all outlive this call.
    // The table length counts entries. The host writes only the separate count.
    check("generate", unsafe {
        raw::generate(
            id,
            json.as_ptr(),
            len32(json.len())?,
            table,
            len32(blobs.len())?,
            &mut count,
        )
    })?;
    Ok(count)
}

pub(crate) fn info(id: u32, index: u32, format: ImageFormat) -> SDResult<[u32; 4]> {
    let mut words = [0; 4];
    // SAFETY: the ABI writes four little-endian u32s to this wasm32 array.
    check("result_info", unsafe {
        raw::result_info(id, index, format as u32, words.as_mut_ptr())
    })?;
    Ok(words)
}

pub(crate) fn read(id: u32, index: u32, format: ImageFormat, bytes: &mut [u8]) -> SDResult<()> {
    let mut written = 0;
    let len = len32(bytes.len())?;
    // SAFETY: bytes is exclusively borrowed, len is its actual initialized
    // length, and written is a distinct four-byte output.
    let status = unsafe {
        raw::result_read(
            id,
            index,
            format as u32,
            bytes.as_mut_ptr(),
            len,
            &mut written,
        )
    };
    if status == 6 {
        return Err(SDError::BufferTooSmall { required: written });
    }
    check("result_read", status)?;
    if written != len {
        return Err(SDError::InvalidResult(
            "written length differs from result_info",
        ));
    }
    Ok(())
}
