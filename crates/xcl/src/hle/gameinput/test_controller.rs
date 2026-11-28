//! Opt-in controller input for a benchmark launched with XCL_CONTROLLER_TEST_FILE.
//! Use a fresh file path for each run. Each command is `sequence action duration_ms`.
//! `CAPTURE_FRAME` requests one source-frame readback and sends no controller input.

use super::{button_named, GamepadState};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const MAX_COMMAND_BYTES: usize = 128;
const POLL_INTERVAL: Duration = Duration::from_millis(25);

struct Controller {
    path: PathBuf,
    sequence: u64,
    next_read: Instant,
    until: Instant,
    input: GamepadState,
    read_failure: Option<std::io::ErrorKind>,
}

fn read_command(path: &Path) -> std::io::Result<Option<(u64, String, Duration, GamepadState)>> {
    let mut text = String::new();
    std::fs::File::open(path)?.take((MAX_COMMAND_BYTES + 1) as u64).read_to_string(&mut text)?;
    Ok(parse_command(&text))
}

fn parse_command(text: &str) -> Option<(u64, String, Duration, GamepadState)> {
    if text.len() > MAX_COMMAND_BYTES { return None; }
    let mut fields = text.split_ascii_whitespace();
    let sequence = fields.next()?.parse().ok()?;
    let action = fields.next()?.to_ascii_uppercase();
    let millis = fields.next()?.parse().ok()?;
    if fields.next().is_some() || !(50..=5000).contains(&millis) { return None; }
    let mut input = GamepadState::default();
    match action.as_str() {
        "WALK_FORWARD" => input.left_y = 0.8,
        "WALK_BACK" => input.left_y = -0.8,
        "WALK_LEFT" => input.left_x = -0.8,
        "WALK_RIGHT" => input.left_x = 0.8,
        "LOOK_LEFT" => input.right_x = -0.65,
        "LOOK_RIGHT" => input.right_x = 0.65,
        "CAPTURE_FRAME" => {}
        _ => input.buttons = button_named(&action)?,
    }
    Some((sequence, action, Duration::from_millis(millis), input))
}

fn controller() -> Option<&'static Mutex<Controller>> {
    static TEST: OnceLock<Option<Mutex<Controller>>> = OnceLock::new();
    TEST.get_or_init(|| {
        let path = PathBuf::from(std::env::var_os("XCL_CONTROLLER_TEST_FILE").filter(|path| !path.is_empty())?);
        crate::xlog_info!("GameInput: test controller is monitoring {}", path.display());
        let now = Instant::now();
        Some(Mutex::new(Controller {
            path, sequence: 0, next_read: now, until: now, input: GamepadState::default(),
            read_failure: None,
        }))
    }).as_ref()
}

pub(crate) fn initialize() {
    let _ = controller();
}

pub(super) fn apply(pad: &mut GamepadState) {
    let Some(test) = controller() else { return };
    let mut test = test.lock().unwrap();
    let now = Instant::now();
    if now >= test.next_read {
        test.next_read = now + POLL_INTERVAL;
        match read_command(&test.path) {
            Ok(command) => {
                test.read_failure = None;
                if let Some((sequence, action, hold, input)) = command.filter(|(sequence, ..)| *sequence > test.sequence) {
                    test.sequence = sequence;
                    if action == "CAPTURE_FRAME" {
                        crate::hle::d3d12x::present::request_frame_dump();
                        crate::xlog_info!("GameInput: test command #{sequence} requested a source-frame capture");
                    } else {
                        test.until = now + hold;
                        test.input = input;
                        crate::xlog_info!("GameInput: test controller #{sequence} {action} for {} ms", hold.as_millis());
                    }
                }
            }
            Err(error) => {
                let kind = error.kind();
                if kind != std::io::ErrorKind::NotFound && test.read_failure != Some(kind) {
                    crate::xlog_warn!("GameInput: cannot read test controller command: {error}");
                }
                test.read_failure = Some(kind);
            }
        }
    }
    if now >= test.until { return; }
    pad.buttons |= test.input.buttons;
    if test.input.left_x != 0.0 || test.input.left_y != 0.0 {
        pad.left_x = test.input.left_x;
        pad.left_y = test.input.left_y;
    }
    if test.input.right_x != 0.0 {
        pad.right_x = test.input.right_x;
        pad.right_y = 0.0;
    }
}
