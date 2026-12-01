//! Runs as a real wasm32-wasip1 guest against the six imports in mock-host.cjs.
#![cfg(all(target_arch = "wasm32", target_os = "wasi"))]

use wasmedge_stable_diffusion::{
    GenerationRequest, ImageFormat, ImageInputs, Lora, PluginError, SDError, Session, SessionConfig,
};

fn config() -> SessionConfig {
    SessionConfig {
        model_path: Some("/models/test".into()),
        ..Default::default()
    }
}

fn request(prompt: &str) -> GenerationRequest {
    GenerationRequest {
        prompt: prompt.into(),
        ..Default::default()
    }
}

#[test]
fn version_gate() {
    let expected: u32 = std::env::var("MOCK_VERSION").unwrap().parse().unwrap();
    assert!(matches!(Session::open(&config()), Err(SDError::UnsupportedAbi(v)) if v == expected));
}

#[test]
fn session_round_trip() {
    let mut session = Session::open(&config()).unwrap();
    let req = GenerationRequest {
        batch_count: Some(2),
        ..request("images")
    };
    let batch = session
        .generate(
            &req,
            ImageInputs {
                init_image: Some(b"init"),
                mask_image: Some(b"mask"),
                control_image: Some(b"control"),
            },
        )
        .unwrap();
    assert_eq!(batch.count(), 2);
    let expected = 1024 * 512 * 3;
    assert!(matches!(
        batch.read(1, ImageFormat::Rgb8, 10),
        Err(SDError::OutputLimit { .. })
    ));
    assert!(matches!(
        batch.info(2, ImageFormat::Png),
        Err(SDError::InvalidInput(_))
    ));
    let rgb = batch.read(1, ImageFormat::Rgb8, expected).unwrap();
    assert_eq!(rgb.len(), expected);
    assert!(rgb.iter().all(|b| *b == 42));
    let mut reused = [0xaa; 8];
    assert!(matches!(
        batch.read_into(0, ImageFormat::Png, &mut reused[..2]),
        Err(SDError::BufferTooSmall { required: 4 })
    ));
    assert_eq!(
        batch.read_into(0, ImageFormat::Png, &mut reused).unwrap(),
        4
    );
    assert_eq!(&reused, b"test\xaa\xaa\xaa\xaa");

    let result = session.generate(&request("fail"), ImageInputs::default());
    assert!(matches!(
        result,
        Err(SDError::Plugin {
            code: PluginError::Unknown(99),
            ..
        })
    ));
    let batch = session
        .generate(&request("again"), ImageInputs::default())
        .unwrap();
    assert_eq!(batch.read(0, ImageFormat::Png, 4).unwrap(), b"test");
    session.close().unwrap();
}

#[test]
fn rejects_non_finite_generation_options() {
    let mut session = Session::open(&config()).unwrap();
    let mut check = |field: &str, set: fn(&mut GenerationRequest, f32)| {
        let mut req = request("numeric options");
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            set(&mut req, value);
            let result = session.generate(&req, ImageInputs::default());
            assert!(
                matches!(result, Err(SDError::InvalidInput(message)) if message.contains(field)),
                "{field} = {value} returned {result:?}"
            );
        }
        set(&mut req, 0.5);
        session.generate(&req, ImageInputs::default()).unwrap();
    };
    check("cfg_scale", |req, v| req.cfg_scale = Some(v));
    check("guidance", |req, v| req.guidance = Some(v));
    check("control_strength", |req, v| req.control_strength = Some(v));
    check("strength", |req, v| req.strength = Some(v));
    check("LoRA multiplier", |req, v| {
        req.loras = vec![
            Lora {
                path: "/models/first".into(),
                multiplier: None,
            },
            Lora {
                path: "/models/second".into(),
                multiplier: Some(v),
            },
        ];
    });
}

#[test]
fn rejects_inconsistent_host_replies() {
    let mut session = Session::open(&config()).unwrap();
    for prompt in ["bad count", "empty batch"] {
        assert!(matches!(
            session.generate(&request(prompt), ImageInputs::default()),
            Err(SDError::InvalidResult(_))
        ));
    }
    for prompt in ["bad size", "short write", "long write"] {
        let batch = session
            .generate(&request(prompt), ImageInputs::default())
            .unwrap();
        assert!(matches!(
            batch.read(0, ImageFormat::Rgb8, 2_000_000),
            Err(SDError::InvalidResult(_))
        ));
    }
    let batch = session
        .generate(&request("small buffer"), ImageInputs::default())
        .unwrap();
    assert!(matches!(
        batch.read(0, ImageFormat::Png, 4),
        Err(SDError::BufferTooSmall { required: 5 })
    ));
    // Drop must also close sessions after errors.
}
