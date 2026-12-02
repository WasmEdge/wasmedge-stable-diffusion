use crate::{SDError, SDResult, MAX_BATCH, MAX_PIXELS, MAX_SIDE};
use serde::Serialize;

/// Paths in a session configuration are WASI guest paths under read-only preopens.
/// Supply `model_path`, `diffusion_model_path`, or both. Omitted options use
/// the plug-in's defaults.
#[derive(Debug, Default, Serialize)]
pub struct SessionConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub diffusion_model_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_l_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_g_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub t5xxl_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub vae_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub taesd_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub control_net_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upscaler_model_path: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub embeddings: Vec<Embedding>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub n_threads: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rng: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub cpu_modules: Vec<String>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub flash_attention: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct Embedding {
    pub name: String,
    pub path: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct Lora {
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub multiplier: Option<f32>,
}

/// Parameters for one generation. An empty prompt is valid in ABI v2.
/// Floating-point options and LoRA multipliers must be finite.
#[derive(Debug, Default, Serialize)]
pub struct GenerationRequest {
    pub prompt: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    pub negative_prompt: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub width: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub height: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub steps: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cfg_scale: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub guidance: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub control_strength: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strength: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampler: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub scheduler: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip_skip: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub batch_count: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub upscale_repeats: Option<u32>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub vae_tiling: bool,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub loras: Vec<Lora>,
}

impl GenerationRequest {
    fn validate(&self) -> SDResult<()> {
        let width = self.width.unwrap_or(512);
        let height = self.height.unwrap_or(512);
        for side in [width, height] {
            if !(64..=MAX_SIDE).contains(&side) || side % 64 != 0 {
                return Err(SDError::InvalidInput(
                    "image sides must be multiples of 64 from 64 to 8192",
                ));
            }
        }
        if u64::from(width) * u64::from(height) > MAX_PIXELS {
            return Err(SDError::InvalidInput("image exceeds 33,554,432 pixels"));
        }
        if !(1..=MAX_BATCH).contains(&self.batch_count.unwrap_or(1)) {
            return Err(SDError::InvalidInput("batch count must be from 1 to 16"));
        }
        for (value, error) in [
            (self.cfg_scale, "cfg_scale must be finite"),
            (self.guidance, "guidance must be finite"),
            (self.control_strength, "control_strength must be finite"),
            (self.strength, "strength must be finite"),
        ] {
            if matches!(value, Some(v) if !v.is_finite()) {
                return Err(SDError::InvalidInput(error));
            }
        }
        if self
            .loras
            .iter()
            .filter_map(|lora| lora.multiplier)
            .any(|v| !v.is_finite())
        {
            return Err(SDError::InvalidInput("LoRA multiplier must be finite"));
        }
        Ok(())
    }
}

/// Encoded PNG or JPEG bytes, borrowed until the synchronous generation returns.
#[derive(Default)]
pub struct ImageInputs<'a> {
    pub init_image: Option<&'a [u8]>,
    pub mask_image: Option<&'a [u8]>,
    pub control_image: Option<&'a [u8]>,
}

#[derive(Serialize)]
struct BlobRef {
    blob: usize,
}

#[derive(Serialize)]
struct WireRequest<'a> {
    #[serde(flatten)]
    request: &'a GenerationRequest,
    #[serde(skip_serializing_if = "Option::is_none")]
    init_image: Option<BlobRef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mask_image: Option<BlobRef>,
    #[serde(skip_serializing_if = "Option::is_none")]
    control_image: Option<BlobRef>,
}

impl<'a> ImageInputs<'a> {
    pub(crate) fn encode(self, request: &GenerationRequest) -> SDResult<(Vec<u8>, Vec<&'a [u8]>)> {
        request.validate()?;
        if self.mask_image.is_some() && self.init_image.is_none() {
            return Err(SDError::InvalidInput("a mask requires an initial image"));
        }
        let mut blobs = Vec::new();
        let mut add = |image: Option<&'a [u8]>| {
            image.map(|bytes| {
                let blob = blobs.len();
                blobs.push(bytes);
                BlobRef { blob }
            })
        };
        let wire = WireRequest {
            request,
            init_image: add(self.init_image),
            mask_image: add(self.mask_image),
            control_image: add(self.control_image),
        };
        Ok((encode_json(&wire)?, blobs))
    }
}

pub(crate) fn encode_json(value: &impl Serialize) -> SDResult<Vec<u8>> {
    // Serialize directly into bounded storage, including JSON escaping overhead.
    const MAX_JSON_BYTES: usize = 65_536;
    let mut json = Vec::new();
    json.try_reserve_exact(MAX_JSON_BYTES)?;
    json.resize(MAX_JSON_BYTES, 0);
    let mut remaining = json.as_mut_slice();
    serde_json::to_writer(&mut remaining, value).map_err(|err| {
        if err.is_io() {
            SDError::InvalidInput("configuration or request exceeds 65,536 JSON bytes")
        } else {
            SDError::Json(err)
        }
    })?;
    let written = MAX_JSON_BYTES - remaining.len();
    json.truncate(written);
    Ok(json)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn optional_config_fields_are_omitted_and_strings_round_trip() {
        let config = SessionConfig {
            diffusion_model_path: Some("/models/split.safetensors".into()),
            embeddings: vec![Embedding {
                name: "a\"b".into(),
                path: "/models/星.safetensors".into(),
            }],
            ..Default::default()
        };
        let value: Value = serde_json::from_slice(&encode_json(&config).unwrap()).unwrap();
        let expected: Value = serde_json::from_str(
            r#"{
                "diffusion_model_path": "/models/split.safetensors",
                "embeddings": [{"name": "a\"b", "path": "/models/星.safetensors"}]
            }"#,
        )
        .unwrap();
        assert_eq!(value, expected);
    }

    #[test]
    fn json_limit_is_inclusive_and_counts_escaped_bytes() {
        assert_eq!(encode_json(&"a".repeat(65_534)).unwrap().len(), 65_536);
        assert!(matches!(
            encode_json(&"a".repeat(65_535)),
            Err(SDError::InvalidInput(_))
        ));
        assert!(matches!(
            encode_json(&"\"".repeat(32_768)),
            Err(SDError::InvalidInput(_))
        ));
    }

    #[test]
    fn unsupported_json_keys_report_a_serialization_error() {
        let value = std::collections::BTreeMap::from([([1, 2], true)]);
        assert!(matches!(encode_json(&value), Err(SDError::Json(_))));
    }

    #[test]
    fn sparse_inputs_use_contiguous_blob_indices() {
        let request = GenerationRequest {
            seed: Some(i64::MIN),
            ..Default::default()
        };
        let (encoded, blobs) = ImageInputs {
            control_image: Some(b"control"),
            ..Default::default()
        }
        .encode(&request)
        .unwrap();
        assert_eq!(blobs, [b"control".as_slice()]);
        let expected: Value = serde_json::from_str(
            r#"{"prompt":"","seed":-9223372036854775808,"control_image":{"blob":0}}"#,
        )
        .unwrap();
        assert_eq!(serde_json::from_slice::<Value>(&encoded).unwrap(), expected);
        assert!(ImageInputs {
            mask_image: Some(b"mask"),
            ..Default::default()
        }
        .encode(&request)
        .is_err());
    }

    #[test]
    fn request_dimensions_and_batch_follow_abi_limits() {
        let mut request = GenerationRequest {
            width: Some(8192),
            height: Some(4096),
            batch_count: Some(16),
            ..Default::default()
        };
        assert!(request.validate().is_ok());
        for height in [0, 63, 65, 4160, u32::MAX] {
            request.height = Some(height);
            assert!(request.validate().is_err());
        }
        request.height = None;
        for count in [0, 17, u32::MAX] {
            request.batch_count = Some(count);
            assert!(request.validate().is_err());
        }
    }
}
