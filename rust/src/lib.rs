//! Rust guest bindings for version 2 of WasmEdge's Stable Diffusion ABI.
#![deny(unsafe_code)]

#[allow(unsafe_code)]
mod abi;
pub mod error;
mod request;

pub use error::{PluginError, SDError};
pub use request::{Embedding, GenerationRequest, ImageInputs, Lora, SessionConfig};

pub type SDResult<T> = Result<T, SDError>;
pub const ABI_VERSION: u32 = 2;
const MAX_SIDE: u32 = 8192;
const MAX_PIXELS: u64 = 1 << 25;
const MAX_BATCH: u32 = 16;

/// The installed plug-in's ABI version. WasmEdge's stand-in returns zero.
pub fn abi_version() -> u32 {
    abi::version()
}

/// Owns one model session. Closing it or dropping it releases its host resources.
#[derive(Debug)]
pub struct Session {
    id: u32,
    closed: bool,
}

impl Session {
    pub fn open(config: &SessionConfig) -> SDResult<Self> {
        let version = abi_version();
        if version != ABI_VERSION {
            return Err(SDError::UnsupportedAbi(version));
        }
        let id = abi::open(&request::encode_json(config)?)?;
        Ok(Self { id, closed: false })
    }

    /// A generation borrows the session until the last use of its results.
    /// Read any images you need before starting the next generation.
    ///
    /// ```compile_fail,E0499
    /// # use wasmedge_stable_diffusion::*;
    /// # fn reuse(session: &mut Session, request: &GenerationRequest) -> SDResult<()> {
    /// let first = session.generate(request, ImageInputs::default())?;
    /// let second = session.generate(request, ImageInputs::default())?;
    /// first.info(0, ImageFormat::Png)?;
    /// # Ok(()) }
    /// ```
    pub fn generate(
        &mut self,
        request: &GenerationRequest,
        images: ImageInputs<'_>,
    ) -> SDResult<Generation<'_>> {
        let (json, blobs) = images.encode(request)?;
        let count = abi::generate(self.id, &json, &blobs)?;
        if !(1..=MAX_BATCH).contains(&count) {
            return Err(SDError::InvalidResult(
                "image count must be between 1 and 16",
            ));
        }
        Ok(Generation {
            session: self,
            count,
        })
    }

    /// Close explicitly to receive the host's status. Drop closes implicitly.
    pub fn close(mut self) -> SDResult<()> {
        self.closed = true;
        abi::close(self.id)
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        if !self.closed {
            let _ = abi::close(self.id);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ImageFormat {
    Png = 0,
    Rgb8 = 1,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ImageInfo {
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub byte_len: u32,
}

impl ImageInfo {
    fn from_words(
        [width, height, channels, byte_len]: [u32; 4],
        format: ImageFormat,
    ) -> SDResult<Self> {
        let pixels = u64::from(width) * u64::from(height);
        if !(1..=MAX_SIDE).contains(&width)
            || !(1..=MAX_SIDE).contains(&height)
            || pixels > MAX_PIXELS
        {
            return Err(SDError::InvalidResult("image dimensions exceed ABI limits"));
        }
        if channels != 3 || byte_len == 0 {
            return Err(SDError::InvalidResult(
                "expected a nonempty three-channel image",
            ));
        }
        if format == ImageFormat::Rgb8 && u64::from(byte_len) != pixels * 3 {
            return Err(SDError::InvalidResult(
                "RGB byte length does not match its dimensions",
            ));
        }
        Ok(Self {
            width,
            height,
            channels,
            byte_len,
        })
    }
}

/// The host retains this batch. The borrow prevents another generation or a
/// close while results are still in use. Bytes copied by `read` are owned.
#[derive(Debug)]
pub struct Generation<'s> {
    session: &'s Session,
    count: u32,
}

impl Generation<'_> {
    pub fn count(&self) -> u32 {
        self.count
    }

    pub fn info(&self, index: u32, format: ImageFormat) -> SDResult<ImageInfo> {
        if index >= self.count {
            return Err(SDError::InvalidInput(
                "image index is outside the generated batch",
            ));
        }
        ImageInfo::from_words(abi::info(self.session.id, index, format)?, format)
    }

    /// Allocate at most `max_bytes` and copy one complete result out of the session.
    pub fn read(&self, index: u32, format: ImageFormat, max_bytes: usize) -> SDResult<Vec<u8>> {
        let size = self.info(index, format)?.byte_len;
        let len = size as usize;
        if len > max_bytes {
            return Err(SDError::OutputLimit {
                size,
                limit: max_bytes,
            });
        }
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(len)?;
        bytes.resize(len, 0);
        abi::read(self.session.id, index, format, &mut bytes)?;
        Ok(bytes)
    }

    /// Copy a result into reusable storage. Only the returned prefix is image data.
    pub fn read_into(&self, index: u32, format: ImageFormat, bytes: &mut [u8]) -> SDResult<usize> {
        let size = self.info(index, format)?.byte_len;
        let dest = bytes
            .get_mut(..size as usize)
            .ok_or(SDError::BufferTooSmall { required: size })?;
        abi::read(self.session.id, index, format, dest)?;
        Ok(dest.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_is_checked_before_allocation() {
        for fields in [
            [u32::MAX, u32::MAX, 3, 1],
            [8192, 8192, 3, 1],
            [0, 64, 3, 1],
            [64, 64, 4, 1],
            [64, 64, 3, 0],
        ] {
            assert!(matches!(
                ImageInfo::from_words(fields, ImageFormat::Png),
                Err(SDError::InvalidResult(_))
            ));
        }
        let fields = [8192, 4096, 3, 8192 * 4096 * 3];
        assert!(ImageInfo::from_words(fields, ImageFormat::Rgb8).is_ok());
        assert!(ImageInfo::from_words([64, 64, 3, 42], ImageFormat::Rgb8).is_err());
    }
}
