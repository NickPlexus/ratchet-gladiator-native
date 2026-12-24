use sdl2::controller::{Axis, Button, GameController};
use std::cell::RefCell;
use std::time::{Duration, Instant};

pub const START: u16 = 0x800;
const SLOTS: usize = 2; // guest ports 0 and 1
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

/// One field's controller state per guest port; None: no controller in that slot (or unfocused).
#[derive(Default)]
pub struct Pads {
    pub p1: Option<State>,
    pub p2: Option<State>,
}

// SDL stays on the window thread while the vblank callback itself has to be Send.
thread_local! {
    static GAMEPAD: RefCell<Option<Gamepads>> = RefCell::new(Gamepads::new().map_err(|error| {
        eprintln!("gamepad: SDL initialization failed: {error}");
    }).ok());
}

pub fn poll(focused: bool) -> Pads {
    GAMEPAD.with_borrow_mut(|pads| {
        let Some(pads) = pads.as_mut() else { return Pads::default() };
        pads.update();
        let mut out = Pads::default();
        for (i, slot) in pads.slots.iter_mut().enumerate() {
            // Taps are consumed even while unfocused, like the merged state was before.
            let taps = std::mem::take(&mut slot.taps);
            let state = focused.then(|| {
                let mut state = read(slot.pad.as_ref()?);
                state.buttons |= taps;
                Some(state)
            }).flatten();
            match i {
                0 => out.p1 = state,
                _ => out.p2 = state,
            }
        }
        out
    })
}

struct Slot {
    pad: Option<GameController>,
    /// SDL joystick instance id of `pad`; events and taps are matched on it.
    id: u32,
    /// buttons pressed in this slot since the last poll (a press and release between two polls is not in the state)
    taps: u16,
}

impl Slot {
    fn new() -> Self {
        Self { pad: None, id: 0, taps: 0 }
    }

    fn clear(&mut self) {
        self.pad = None;
        self.id = 0;
        self.taps = 0;
    }

    fn holds(&self, which: u32) -> bool {
        self.pad.is_some() && self.id == which
    }
}

struct Gamepads {
    slots: [Slot; SLOTS],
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
            slots: [Slot::new(), Slot::new()],
            events,
            controllers,
            next_scan: Instant::now(),
            _sdl: sdl,
        })
    }

    /// Handles one SDL event; returns true when a controller was added (scan now).
    fn handle_event(&mut self, event: sdl2::event::Event) -> bool {
        use sdl2::event::Event;
        match event {
            Event::ControllerButtonDown { which, button, .. } => {
                let mask = match crate::settings_ui::pad_map() {
                    Some(m) => {
                        let name = button.string();
                        m.buttons(|n| n == name)
                    }
                    None => BUTTONS.iter().find(|(b, _)| *b == button).map_or(0, |&(_, mask)| mask),
                };
                if let Some(slot) = self.slots.iter_mut().find(|slot| slot.holds(which)) {
                    slot.taps |= mask;
                }
                false
            }
            Event::ControllerDeviceRemoved { which, .. } => {
                if let Some(i) = self.slots.iter().position(|slot| slot.holds(which)) {
                    self.slots[i].clear();
                    self.next_scan = Instant::now();
                    eprintln!("gamepad: player {} disconnected", i + 1);
                }
                false
            }
            Event::ControllerDeviceAdded { .. } => true,
            _ => false,
        }
    }

    fn update(&mut self) {
        let mut scan_now = { let mut added = false; while let Some(event) = self.events.poll_event() { added |= self.handle_event(event); } added };
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if slot.pad.as_ref().is_some_and(|pad| !pad.attached()) {
                slot.clear();
                scan_now = true;
                eprintln!("gamepad: player {} disconnected", i + 1);
            }
        }
        let now = Instant::now();
        let free = self.slots.iter().any(|slot| slot.pad.is_none());
        if free && (scan_now || now >= self.next_scan) {
            self.next_scan = now + Duration::from_secs(1);
            let count = self.controllers.num_joysticks().unwrap_or_default();
            for index in 0..count {
                let Some(slot_index) = self.slots.iter().position(|slot| slot.pad.is_none()) else { break };
                if !self.controllers.is_game_controller(index) {
                    continue;
                }
                let Ok(pad) = self.controllers.open(index) else { continue };
                let id = pad.instance_id();
                if self.slots.iter().any(|slot| slot.holds(id)) {
                    continue; // already owned by the other slot
                }
                eprintln!("gamepad: player {} connected ({})", slot_index + 1, pad.name());
                let slot = &mut self.slots[slot_index];
                slot.id = id;
                slot.pad = Some(pad);
            }
        }
    }
}

/// P1's physical inputs held now, by input_map::PAD_INPUTS name (binding capture and the settings list's own keys).
pub fn p1_inputs() -> Vec<&'static str> {
    GAMEPAD.with_borrow(|pads| {
        let Some(pad) = pads.as_ref().and_then(|p| p.slots[0].pad.as_ref()) else { return Vec::new() };
        crate::input_map::PAD_INPUTS.iter().map(|p| p.0).filter(|n| input_down(pad, n)).collect()
    })
}

fn input_down(pad: &GameController, name: &str) -> bool {
    match name {
        "lefttrigger" => pad.axis(Axis::TriggerLeft) >= 4096,
        "righttrigger" => pad.axis(Axis::TriggerRight) >= 4096,
        _ => Button::from_string(name).is_some_and(|b| pad.button(b)),
    }
}

fn read(pad: &GameController) -> State {
    if let Some(m) = crate::settings_ui::pad_map() {
        let right = stick(pad.axis(Axis::RightX), pad.axis(Axis::RightY));
        let left = stick(pad.axis(Axis::LeftX), pad.axis(Axis::LeftY));
        return State { buttons: m.buttons(|n| input_down(pad, n)), sticks: m.sticks([right[0], right[1], left[0], left[1]]) };
    }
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
        pads.slots[0].id = id;
        pads.slots[0].pad = Some(virtual_pad);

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

        unsafe { sys::SDL_JoystickUpdate() };
        let state = read(pads.slots[0].pad.as_ref().unwrap());
        assert_eq!(state.buttons, 0x8841); // left, Start, Cross, L2
        let report = crate::pad_report(state.buttons, state.sticks);
        assert_eq!(&report[..6], &[0x77, 0xbe, 0x00, 0xff, 0xc0, 0x40]);
        assert_eq!(&report[6..], &[0, 255, 0, 0, 0, 0, 255, 0, 0, 0, 255, 0]);
        assert_eq!(stick(1024, -1024), [0x80; 2]);
        assert_eq!(stick(i16::MIN, i16::MIN), [0; 2]);

        assert_eq!(unsafe { sys::SDL_JoystickDetachVirtual(index) }, 0);
        pads.update();
        assert!(pads.slots[0].pad.is_none());
        assert!(!pads.slots[0].holds(id));
    }

    #[test]
    fn two_slots_are_independent_and_taps_follow_the_instance_id() {
        let mut pads = Gamepads::new().unwrap();
        let mut attached = Vec::new();
        for _ in 0..2 {
            let index = unsafe {
                sys::SDL_JoystickAttachVirtual(
                    sys::SDL_JoystickType::SDL_JOYSTICK_TYPE_GAMECONTROLLER,
                    6,
                    15,
                    0,
                )
            };
            assert!(index >= 0);
            attached.push(index);
            let pad = pads.controllers.open(index as u32).unwrap();
            let slot = pads.slots.iter_mut().find(|slot| slot.pad.is_none()).unwrap();
            slot.id = pad.instance_id();
            slot.pad = Some(pad);
        }
        let (id0, id1) = (pads.slots[0].id, pads.slots[1].id);
        assert_ne!(id0, id1);
        let js = |id: u32| unsafe { sys::SDL_JoystickFromInstanceID(id as i32) };
        unsafe {
            assert_eq!(sys::SDL_JoystickSetVirtualButton(js(id0), Button::A as i32, 1), 0);
            assert_eq!(sys::SDL_JoystickSetVirtualButton(js(id1), Button::B as i32, 1), 0);
        }
        // Release before the read: only the per-slot tap keeps the press.
        unsafe {
            assert_eq!(sys::SDL_JoystickSetVirtualButton(js(id0), Button::A as i32, 0), 0);
            assert_eq!(sys::SDL_JoystickSetVirtualButton(js(id1), Button::B as i32, 0), 0);
        }
        pads.handle_event(sdl2::event::Event::ControllerButtonDown { timestamp: 0, which: id1 as u32, button: Button::Start });
        assert_eq!(pads.slots[0].pad.as_ref().map(read).map(|s| s.buttons), Some(0));
        assert_eq!(pads.slots[1].pad.as_ref().map(read).map(|s| s.buttons), Some(0));
        assert_eq!(pads.slots[0].taps, 0);
        assert_eq!(pads.slots[1].taps, START);

        // Removing player 1 frees only that slot; player 2 keeps its instance id.
        pads.handle_event(sdl2::event::Event::ControllerDeviceRemoved { timestamp: 0, which: id0 as u32 });
        assert!(pads.slots[0].pad.is_none());
        assert!(pads.slots[1].holds(id1));
        for index in attached {
            unsafe { sys::SDL_JoystickDetachVirtual(index) };
        }
    }
}
