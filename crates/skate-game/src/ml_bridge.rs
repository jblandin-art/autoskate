//! Optional fixed-tick bridge for recording demonstrations and testing an
//! external policy. The game remains usable without either environment variable.
use crate::{
    app::SimulationSet,
    input::PublishedTickInput,
    map_transition::CurrentMap,
    physics::{PlayerControls, SkaterRuntime},
};
use bevy::prelude::*;
use serde::{Deserialize, Serialize};
use skate_core::graph::intents::IntentMap;
use std::{
    fs::{create_dir_all, File, OpenOptions},
    io::{BufWriter, Write},
    net::{SocketAddr, UdpSocket},
    path::Path,
};

pub const FEATURE_NAMES: [&str; 15] = [
    "velocity_x",
    "velocity_y",
    "velocity_z",
    "heading_yaw",
    "airborne",
    "time_in_air",
    "spin_angle",
    "spin_velocity",
    "state_category",
    "body_flipping",
    "l2",
    "dpad_up",
    "l1",
    "right_stick_x",
    "right_stick_y",
];

const TRICK_NAMES: &[&str] = &[
    "Kickflip",
    "Heelflip",
    "VarialKickflip",
    "VarialHeelflip",
    "Hardflip",
    "InwardHeelflip",
    "360Flip",
    "Laserflip",
    "360Hardflip",
    "360InwardHeelflip",
    "N_Kickflip",
    "N_Heelflip",
    "N_VarialKickflip",
    "N_VarialHeelflip",
    "N_Hardflip",
    "N_InwardHeelflip",
    "N_360Flip",
    "N_Laserflip",
    "N_360Hardflip",
    "N_360InwardHeelflip",
    "90_Kickflip",
    "90_Heelflip",
    "90_VarialKickflip",
    "90_VarialHeelflip",
    "90_Hardflip",
    "90_InwardHeelflip",
    "90_360Flip",
    "90_Laserflip",
    "90_360Hardflip",
    "90_360InwardHeelflip",
    "N90_Kickflip",
    "N90_Heelflip",
    "N90_VarialKickflip",
    "N90_VarialHeelflip",
    "N90_Hardflip",
    "N90_InwardHeelflip",
    "N90_360Flip",
    "N90_Laserflip",
    "N90_360Hardflip",
    "N90_360InwardHeelflip",
    "90_N_Kickflip",
    "90_N_Heelflip",
    "90_N_VarialKickflip",
    "90_N_VarialHeelflip",
    "90_N_Hardflip",
    "90_N_InwardHeelflip",
    "90_N_360Flip",
    "90_N_Laserflip",
    "90_N_360Hardflip",
    "90_N_360InwardHeelflip",
    "N90_N_Kickflip",
    "N90_N_Heelflip",
    "N90_N_VarialKickflip",
    "N90_N_VarialHeelflip",
    "N90_N_Hardflip",
    "N90_N_InwardHeelflip",
    "N90_N_360Flip",
    "N90_N_Laserflip",
    "N90_N_360Hardflip",
    "N90_N_360InwardHeelflip",
    "L_F_Heelflip",
];
const DARK_CATCH_LATCH_TICKS: u8 = 40;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub(crate) struct ActionLabel {
    pub left_stick_x: f32,
    pub left_stick_y: f32,
    pub x: f32,
    pub l2: f32,
    pub dpad_up: f32,
    pub l1: f32,
    pub right_stick_x: f32,
    pub right_stick_y: f32,
    pub execute_trick: String,
}

#[derive(Serialize)]
struct Observation {
    schema: u32,
    map: String,
    tick: u64,
    features: [f32; FEATURE_NAMES.len()],
    actions: ActionLabel,
}

#[derive(Deserialize)]
struct AgentAction {
    schema: u32,
    tick: u64,
    left_stick_x: f32,
    left_stick_y: f32,
    x: f32,
    l2: f32,
    dpad_up: f32,
    l1: f32,
    right_stick_x: f32,
    right_stick_y: f32,
    execute_trick: Option<String>,
}

#[derive(Resource, Default)]
pub(crate) struct MlBridge {
    record: Option<BufWriter<File>>,
    trace: Option<BufWriter<File>>,
    socket: Option<UdpSocket>,
    peer: Option<SocketAddr>,
    pending: Option<AgentAction>,
    records_since_flush: u32,
    last_trace_tick: u64,
    last_recorded_trick: Option<(String, u64)>,
    dark_catch_ticks: u8,
    recording_enabled: bool,
    agent_enabled: bool,
}

impl MlBridge {
    fn configure() -> Self {
        let record = std::env::var_os("SKATE_ML_RECORD").and_then(|value| {
            let path = Path::new(&value);
            if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                if let Err(error) = create_dir_all(parent) {
                    error!("ML recorder cannot create {}: {error}", parent.display());
                    return None;
                }
            }
            match OpenOptions::new().create(true).append(true).open(path) {
                Ok(file) => Some(BufWriter::new(file)),
                Err(error) => {
                    error!("ML recorder cannot open {}: {error}", path.display());
                    None
                }
            }
        });
        let trace = std::env::var_os("SKATE_ML_TRACE").and_then(|value| {
            let path = Path::new(&value);
            if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
                if let Err(error) = create_dir_all(parent) {
                    error!("ML trace cannot create {}: {error}", parent.display());
                    return None;
                }
            }
            match OpenOptions::new().create(true).append(true).open(path) {
                Ok(file) => Some(BufWriter::new(file)),
                Err(error) => {
                    error!("ML trace cannot open {}: {error}", path.display());
                    None
                }
            }
        });

        let peer: Option<SocketAddr> =
            std::env::var("SKATE_ML_AGENT_ADDR")
                .ok()
                .and_then(|value| match value.parse() {
                    Ok(peer) => Some(peer),
                    Err(error) => {
                        error!("Invalid SKATE_ML_AGENT_ADDR {value:?}: {error}");
                        None
                    }
                });
        let socket = peer.and_then(|_| match UdpSocket::bind("0.0.0.0:0") {
            Ok(socket) => {
                if let Err(error) = socket.set_nonblocking(true) {
                    error!("ML agent socket cannot become nonblocking: {error}");
                    None
                } else {
                    Some(socket)
                }
            }
            Err(error) => {
                error!("ML agent socket cannot bind: {error}");
                None
            }
        });
        if record.is_some() || peer.is_some() {
            info!(
                "ML bridge enabled: recording={}, agent={}",
                record.is_some(),
                peer.map_or_else(|| "off".into(), |address| address.to_string())
            );
        }
        Self {
            record,
            trace,
            socket,
            peer,
            ..default()
        }
    }

    fn trace_line(&mut self, line: String) {
        if let Some(trace) = &mut self.trace {
            if let Err(error) = writeln!(trace, "{line}").and_then(|_| trace.flush()) {
                error!("ML trace write failed: {error}");
                self.trace = None;
            }
        }
    }

    fn take_action(&mut self, values: &mut [f32; 18], tick: u64, controls: &mut PlayerControls) {
        if !self.agent_enabled {
            return;
        }
        controls.ml_dark_catch = self.dark_catch_ticks > 0;
        self.dark_catch_ticks = self.dark_catch_ticks.saturating_sub(1);
        let Some(socket) = &self.socket else { return };
        let mut bytes = [0; 4096];
        let mut latest = None;
        loop {
            match socket.recv(&mut bytes) {
                Ok(length) => match serde_json::from_slice::<AgentAction>(&bytes[..length]) {
                    Ok(action) if action.schema == 5 => latest = Some(action),
                    Ok(_) => warn!("ML agent sent an invalid action packet"),
                    Err(error) => warn!("ML agent packet decode failed: {error}"),
                },
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(error) => {
                    warn!("ML agent receive failed: {error}");
                    break;
                }
            }
        }
        if latest.is_some() {
            self.pending = latest;
        }
        if self.pending.is_none() {
            return;
        }
        let Some(action) = self.pending.take() else {
            return;
        };
        if [
            action.left_stick_x,
            action.left_stick_y,
            action.x,
        ]
        .iter()
        .any(|value| !value.is_finite())
        {
            warn!("ML agent sent non-finite actions at tick {}", action.tick);
            return;
        }
        let action_tick = action.tick;
        values.fill(0.0);
        values[0] = action.left_stick_x.clamp(-1.0, 1.0);
        values[1] = action.left_stick_y.clamp(-1.0, 1.0);
        values[14] = action.x.clamp(0.0, 1.0);
        values[6] = action.l2.clamp(0.0, 1.0);
        values[10] = action.dpad_up.clamp(0.0, 1.0);
        values[8] = action.l1.clamp(0.0, 1.0);
        values[3] = action.right_stick_x.clamp(-1.0, 1.0);
        values[4] = action.right_stick_y.clamp(-1.0, 1.0);
        controls.ml_trick = action.execute_trick.filter(|name| name != "none");
        if controls.ml_trick.as_deref().is_some_and(|name| {
            name == "dark_late_heelflip" || name.starts_with("darkcatch:")
        }) {
            self.dark_catch_ticks = self.dark_catch_ticks.max(DARK_CATCH_LATCH_TICKS);
            controls.ml_dark_catch = true;
        }
        let trick = controls.ml_trick.as_deref().unwrap_or("none");
        self.trace_line(format!(
            "ML_TRACE action tick={} action_tick={} x={:.3} trick={} controller={:?}",
            tick, action_tick, values[14], trick, values
        ));
        if action_tick + 120 < tick {
            warn!(
                "ML agent action is stale: action tick {}, game tick {}",
                action_tick, tick
            );
        }
    }

    fn publish(
        &mut self,
        map: &CurrentMap,
        skater: &SkaterRuntime,
        controls: &PlayerControls,
        input: &PublishedTickInput,
    ) {
        let root = skater.animated_skeleton.roots.animation_to_world;
        let velocity = skater.player_input.processed.vectors_400_416[0].map(f32::from_bits);
        let category = skater.player_input.physical.state.category_12;
        let features = [
            velocity[0],
            velocity[1],
            velocity[2],
            root[2][0].atan2(root[2][2]),
            if category != 100 && category != 500 { 1.0 } else { 0.0 },
            skater.known_air.state.time_in_state_180,
            skater.air_reckoning.state.spin_angle,
            skater.air_reckoning.state.spin_speed,
            category as f32,
            if skater.known_air.state.body_flipping_211 { 1.0 } else { 0.0 },
            input.0.actions().values()[6],
            input.0.actions().values()[10],
            input.0.actions().values()[8],
            input.0.actions().values()[3],
            input.0.actions().values()[4],
        ];
        if self.agent_enabled && input.0.tick() >= self.last_trace_tick + 60 {
            self.last_trace_tick = input.0.tick();
            self.trace_line(format!(
                "ML_TRACE state tick={} airborne={} category={} stick=({:.3},{:.3}) x={:.3} rb={:.3}",
                input.0.tick(),
                features[4],
                category,
                input.0.actions().values()[0],
                input.0.actions().values()[1],
                input.0.actions().values()[14],
                input.0.actions().values()[9],
            ));
        }
        let mut observation = Observation {
            schema: 5,
            map: map.name.clone(),
            tick: input.0.tick(),
            features,
            actions: self.action_label(
                &controls.named_intents,
                input.0.actions().values(),
                input.0.tick(),
            ),
        };
        let mut recorder_failed = false;
        if self.recording_enabled {
            if let Some(record) = &mut self.record {
                let write_result = serde_json::to_writer(&mut *record, &observation)
                    .map_err(|error| std::io::Error::new(std::io::ErrorKind::Other, error))
                    .and_then(|_| record.write_all(b"\n"));
                if let Err(error) = write_result {
                    error!("ML recorder write failed: {error}");
                    recorder_failed = true;
                } else {
                    self.records_since_flush += 1;
                    if self.records_since_flush >= 60 {
                        if let Err(error) = record.flush() {
                            error!("ML recorder flush failed: {error}");
                            recorder_failed = true;
                        }
                        self.records_since_flush = 0;
                    }
                }
            }
        }
        if recorder_failed {
            self.record = None;
        }
        if self.agent_enabled {
            if let (Some(socket), Some(peer)) = (&self.socket, self.peer) {
                observation.actions = ActionLabel::default();
                match serde_json::to_vec(&observation) {
                    Ok(mut packet) => {
                        packet.push(b'\n');
                        if let Err(error) = socket.send_to(&packet, peer) {
                            if error.kind() != std::io::ErrorKind::WouldBlock {
                                warn!("ML observation send failed: {error}");
                            }
                        }
                    }
                    Err(error) => error!("ML observation encode failed: {error}"),
                }
            }
        }
    }

    fn toggle_recording(&mut self) {
        if self.record.is_none() {
            warn!("Recording trigger ignored: SKATE_ML_RECORD is not configured");
            return;
        }
        self.recording_enabled = !self.recording_enabled;
        info!(
            "ML demonstration recording {}",
            if self.recording_enabled {
                "started"
            } else {
                "stopped"
            }
        );
    }

    fn toggle_agent(&mut self) {
        if self.socket.is_none() {
            warn!("AI trigger ignored: SKATE_ML_AGENT_ADDR is not configured");
            return;
        }
        self.agent_enabled = !self.agent_enabled;
        info!(
            "ML agent control {}",
            if self.agent_enabled {
                "started"
            } else {
                "stopped"
            }
        );
    }
}

impl MlBridge {
    fn action_label(
        &mut self,
        intents: &std::collections::BTreeMap<String, f32>,
        values: &[f32; 18],
        tick: u64,
    ) -> ActionLabel {
        let current = trick_label(intents);
        let trick = if values[9] > 0.5 {
            self.last_recorded_trick
                .as_ref()
                .filter(|(_, previous_tick)| tick.saturating_sub(*previous_tick) <= 30)
                .map(|(name, _)| format!("darkcatch:{name}"))
                .or(current.clone())
        } else {
            current.clone()
        }
        .unwrap_or_else(|| "none".into());
        if let Some(name) = current {
            if !name.starts_with("darkcatch:") {
                self.last_recorded_trick = Some((name, tick));
            }
        }
        ActionLabel {
            left_stick_x: values[0],
            left_stick_y: values[1],
            x: values[14],
            l2: values[6],
            dpad_up: values[10],
            l1: values[8],
            right_stick_x: values[3],
            right_stick_y: values[4],
            execute_trick: trick,
        }
    }
}

fn trick_label(intents: &std::collections::BTreeMap<String, f32>) -> Option<String> {
    let name = TRICK_NAMES
        .iter()
        .find(|name| intents.contains_key(**name))
        .copied()?;
    Some(if name == "L_F_Heelflip" {
        "dark_late_heelflip".to_owned()
    } else if intents.contains_key("DarkCatch") {
        format!("darkcatch:{name}")
    } else {
        name.to_owned()
    })
}

pub(crate) fn apply_trick_command(command: &str, intents: &mut IntentMap) {
    let dark_late_heelflip = command == "dark_late_heelflip";
    let (dark_catch, trick) = command
        .strip_prefix("darkcatch:")
        .map_or((false, command), |name| (true, name));
    let trick = if trick == "dark_late_heelflip" || trick == "Heelflip" {
        "Heelflip"
    } else {
        trick
    };
    if trick == "none" || !TRICK_NAMES.contains(&trick) {
        return;
    }
    if dark_catch || dark_late_heelflip || trick == "L_F_Heelflip" {
        intents.insert("DarkCatch", 1.0);
    }
    intents.insert("Trick", 1.0);
    intents.insert(trick, 1.0);
}

pub(crate) fn install(app: &mut App) {
    app.insert_resource(MlBridge::configure())
        .add_systems(Update, handle_triggers)
        .add_systems(
            FixedUpdate,
            apply_agent_action
                .after(crate::input::publish_actions)
                .in_set(SimulationSet::Input),
        )
        .add_systems(
            FixedUpdate,
            record_observation.after(SimulationSet::Physics),
        );
}

fn handle_triggers(keys: Res<ButtonInput<KeyCode>>, mut bridge: ResMut<MlBridge>) {
    if keys.just_pressed(KeyCode::F8) {
        bridge.toggle_recording();
    }
    if keys.just_pressed(KeyCode::F11) {
        bridge.toggle_agent();
    }
}

fn apply_agent_action(
    mut bridge: ResMut<MlBridge>,
    mut published: ResMut<PublishedTickInput>,
    mut controls: ResMut<PlayerControls>,
) {
    let tick = published.0.tick();
    let mut values = *published.0.actions().values();
    bridge.take_action(&mut values, tick, &mut controls);
    published.0 = skate_core::input::tick::TickInput::new(
        tick,
        skate_core::input::gameplay_map::GameplayActions::from_values(values),
        published.0.controller_available(),
    );
}

fn record_observation(
    mut bridge: ResMut<MlBridge>,
    map: Res<CurrentMap>,
    skater: Res<SkaterRuntime>,
    controls: Res<PlayerControls>,
    input: Res<PublishedTickInput>,
) {
    bridge.publish(&map, &skater, &controls, &input);
}
