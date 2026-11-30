use sdl2::controller::{Axis, Button, GameController};
use std::cell::RefCell;
use std::time::{Duration, Instant};

pub const START: u16 = 0x800;
const BUTTONS: [(Button, u16); 14] = [
    (Button::LeftShoulder, 0x004),
    (Button::RightShoulder, 0x008),
    (Button::Y, 0x010),
    (Button::B, 0x020),
    (Button::A, 0x040),
    (Button::X, 0x080),
    (Button::Back, 0x100),
    (Button::LeftStick, 0x200),
    (Button::RightStick, 0x400),
    (Button::Start, START),
    (Button::DPadUp, 0x1000),
    (Button::DPadRight, 0x2000),
    (Button::DPadDown, 0x4000),
    (Button::DPadLeft, 0x8000),
];

pub struct State {
    pub buttons: u16,
    // DualShock 2 report order: right stick first, then left.
    pub sticks: [u8; 4],
}

// SDL stays on the window thread while the vblank callback itself has to be Send.
thread_local! {
    static GAMEPAD: RefCell<Option<Gamepads>> = RefCell::new(Gamepads::new().map_err(|error| {
        eprintln!("gamepad: SDL initialization failed: {error}");
    }).ok());
}

pub fn poll(focused: bool) -> Option<State> {
    GAMEPAD.with_borrow_mut(|pads| {
        let pad = pads.as_mut()?.update()?;
        focused.then(|| read(pad))
    })
}

struct Gamepads {
    current: Option<GameController>,
    events: sdl2::EventPump,
    controllers: sdl2::GameControllerSubsystem,
    next_scan: Instant,
    _sdl: sdl2::Sdl,
}

impl Gamepads {
    fn new() -> Result<Self, String> {
        // SDL owns no game window. Poll hardware regardless of SDL's focus state
        // and gate input on the actual minifb window.
        sdl2::hint::set_with_priority(
            "SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS",
            "1",
            &sdl2::hint::Hint::Override,
        );
        let sdl = sdl2::init()?;
        let controllers = sdl.game_controller()?;
        let events = sdl.event_pump()?;
        Ok(Self {
            current: None,
            events,
            controllers,
            next_scan: Instant::now(),
            _sdl: sdl,
        })
    }

    fn update(&mut self) -> Option<&GameController> {
        use sdl2::event::Event;

        let added = self.events.poll_iter().fold(false, |added, event| {
            added || matches!(event, Event::ControllerDeviceAdded { .. })
        });
        if self.current.as_ref().is_some_and(|pad| !pad.attached()) {
            self.current = None;
            self.next_scan = Instant::now();
            eprintln!("gamepad: player 1 disconnected");
        }
        let now = Instant::now();
        if self.current.is_none() && (added || now >= self.next_scan) {
            self.next_scan = now + Duration::from_secs(1);
            let count = self.controllers.num_joysticks().unwrap_or_default();
            self.current = (0..count)
                .filter(|&index| self.controllers.is_game_controller(index))
                .find_map(|index| self.controllers.open(index).ok());
            if let Some(pad) = &self.current {
                eprintln!("gamepad: player 1 connected ({})", pad.name());
            }
        }
        self.current.as_ref()
    }
}

fn read(pad: &GameController) -> State {
    let mut buttons = 0;
    for (button, mask) in BUTTONS {
        if pad.button(button) {
            buttons |= mask;
        }
    }
    for (trigger, mask) in [(Axis::TriggerLeft, 0x001), (Axis::TriggerRight, 0x002)] {
        if pad.axis(trigger) >= 4096 {
            buttons |= mask;
        }
    }
    let right = stick(pad.axis(Axis::RightX), pad.axis(Axis::RightY));
    let left = stick(pad.axis(Axis::LeftX), pad.axis(Axis::LeftY));
    State {
        buttons,
        sticks: [right[0], right[1], left[0], left[1]],
    }
}

fn stick(x: i16, y: i16) -> [u8; 2] {
    let x = i32::from(x);
    let y = i32::from(y);
    // Eliminate small drift without rescaling the game's own stick dead zone.
    if i64::from(x).pow(2) + i64::from(y).pow(2) <= 2048 * 2048 {
        return [0x80; 2];
    }
    [((x + 32768) >> 8) as u8, ((y + 32768) >> 8) as u8]
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdl2::sys;

    #[test]
    fn virtual_controller_produces_a_dualshock_report_and_disconnects() {
        let mut pads = Gamepads::new().unwrap();
        let index = unsafe {
            sys::SDL_JoystickAttachVirtual(
                sys::SDL_JoystickType::SDL_JOYSTICK_TYPE_GAMECONTROLLER,
                6,
                15,
                0,
            )
        };
        assert!(index >= 0);
        let virtual_pad = pads.controllers.open(index as u32).unwrap();
        let id = virtual_pad.instance_id();
        let joystick = unsafe { sys::SDL_JoystickFromInstanceID(id as i32) };
        assert!(!joystick.is_null());
        pads.current = Some(virtual_pad);

        unsafe {
            for (axis, value) in [
                (Axis::RightX, i16::MIN),
                (Axis::RightY, i16::MAX),
                (Axis::LeftX, 16384),
                (Axis::LeftY, -16384),
                (Axis::TriggerLeft, i16::MAX),
                (Axis::TriggerRight, i16::MIN),
            ] {
                assert_eq!(sys::SDL_JoystickSetVirtualAxis(joystick, axis as i32, value), 0);
            }
            for button in [Button::A, Button::Start, Button::DPadLeft] {
                assert_eq!(sys::SDL_JoystickSetVirtualButton(joystick, button as i32, 1), 0);
            }
        }

        let state = read(pads.update().unwrap());
        assert_eq!(state.buttons, 0x8841); // left, Start, Cross, L2
        let report = crate::pad_report(state.buttons, state.sticks);
        assert_eq!(&report[..6], &[0x77, 0xbe, 0x00, 0xff, 0xc0, 0x40]);
        assert_eq!(&report[6..], &[0, 255, 0, 0, 0, 0, 255, 0, 0, 0, 255, 0]);
        assert_eq!(stick(1024, -1024), [0x80; 2]);
        assert_eq!(stick(i16::MIN, i16::MIN), [0; 2]);

        assert_eq!(unsafe { sys::SDL_JoystickDetachVirtual(index) }, 0);
        assert!(pads.update().is_none_or(|pad| pad.instance_id() != id));
    }
}
