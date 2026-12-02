use thiserror::Error;

#[derive(Debug, Error)]
pub enum SDError {
    #[error("Stable Diffusion ABI v2 is required, got version {0} (0 means unavailable)")]
    UnsupportedAbi(u32),
    #[error("{0}")]
    InvalidInput(&'static str),
    #[error("invalid response from the Stable Diffusion plug-in: {0}")]
    InvalidResult(&'static str),
    #[error("{operation} failed: {code}")]
    Plugin {
        operation: &'static str,
        code: PluginError,
    },
    #[error("result_read requires a buffer of {required} bytes")]
    BufferTooSmall { required: u32 },
    #[error("image requires {size} bytes, exceeding the read limit of {limit} bytes")]
    OutputLimit { size: u32, limit: usize },
    #[error("could not allocate the guest buffer: {0}")]
    Allocation(#[from] std::collections::TryReserveError),
    #[error("could not encode the Stable Diffusion request: {0}")]
    Json(serde_json::Error),
}

#[derive(Debug, Error, PartialEq, Eq)]
pub enum PluginError {
    #[error("InvalidArgument")]
    InvalidArgument,
    #[error("InvalidEncoding")]
    InvalidEncoding,
    #[error("MissingMemory")]
    MissingMemory,
    #[error("Busy (all four session slots are in use)")]
    Busy,
    #[error("RuntimeError")]
    RuntimeError,
    #[error("BufferTooSmall")]
    BufferTooSmall,
    #[error("NotFound")]
    NotFound,
    #[error("LoadFailed (check the model and its guest path)")]
    LoadFailed,
    #[error("NotReadOnly (model files must be under a read-only preopen)")]
    NotReadOnly,
    #[error("unknown plug-in error {0}")]
    Unknown(u32),
}

pub(crate) fn check(operation: &'static str, status: u32) -> crate::SDResult<()> {
    let code = match status {
        0 => return Ok(()),
        1 => PluginError::InvalidArgument,
        2 => PluginError::InvalidEncoding,
        3 => PluginError::MissingMemory,
        4 => PluginError::Busy,
        5 => PluginError::RuntimeError,
        6 => PluginError::BufferTooSmall,
        7 => PluginError::NotFound,
        8 => PluginError::LoadFailed,
        9 => PluginError::NotReadOnly,
        other => PluginError::Unknown(other),
    };
    Err(SDError::Plugin { operation, code })
}
