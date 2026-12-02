#![cfg(all(target_arch = "wasm32", target_os = "wasi"))]

use wasmedge_stable_diffusion::{
    GenerationRequest, ImageFormat, ImageInputs, SDError, SDResult, Session, SessionConfig,
};

#[test]
#[ignore = "requires the WasmEdge ABI v2 plug-in and an SD 1.5 model in SD_TEST_MODEL"]
fn reuse_session_for_text_and_image() -> SDResult<()> {
    let config = SessionConfig {
        model_path: Some(std::env::var("SD_TEST_MODEL").expect("set SD_TEST_MODEL in the guest")),
        device: Some("cpu".into()),
        n_threads: Some(2),
        ..Default::default()
    };
    let mut session = Session::open(&config)?;
    let mut request = GenerationRequest {
        prompt: "a lighthouse at dawn".into(),
        width: Some(128),
        height: Some(128),
        steps: Some(2),
        seed: Some(42),
        ..Default::default()
    };
    let first = session.generate(&request, ImageInputs::default())?;
    assert_eq!(first.count(), 1);
    let png = first.read(0, ImageFormat::Png, 1024 * 1024)?;
    assert!(png.starts_with(b"\x89PNG\r\n\x1a\n"));

    request.prompt = "the same lighthouse at night".into();
    request.strength = Some(0.6);
    request.width = Some(640);
    request.height = Some(576);
    let next = session.generate(
        &request,
        ImageInputs {
            init_image: Some(&png),
            ..Default::default()
        },
    )?;
    let info = next.info(0, ImageFormat::Rgb8)?;
    assert_eq!((info.width, info.height, info.channels), (640, 576, 3));
    assert!(matches!(
        next.read(0, ImageFormat::Rgb8, 1_000_000),
        Err(SDError::OutputLimit {
            size: 1_105_920,
            ..
        })
    ));
    let mut rgb = vec![0; 640 * 576 * 3];
    assert_eq!(next.read_into(0, ImageFormat::Rgb8, &mut rgb)?, rgb.len());
    assert!(rgb.iter().any(|&byte| byte != 0));
    session.close()?;

    // The host permits four live sessions. Reopening five times must keep
    // working when a caller relies on Drop to release each slot.
    for _ in 0..5 {
        drop(Session::open(&config)?);
    }
    Ok(())
}
