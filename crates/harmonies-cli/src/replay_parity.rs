use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use harmonies_core::{
    coord_to_idx, get_card, legal_cube_hexes_mask, Action, ActiveCard, BoardSide, Color,
    GameConfig, GameState, Phase, NO_COLOR,
};
use serde_json::Value;

#[derive(Clone, Debug)]
struct CardInst {
    type_arg: u8,
    is_spirit: bool,
    is_whisper: bool,
    is_sanctuary: bool,
}

#[derive(Default, Debug)]
pub struct ParityCounters {
    pub replays: usize,
    pub boards: usize,
    pub token_hex_checks: usize,
    pub token_hex_exact: usize,
    pub cube_hex_checks: usize,
    pub cube_hex_exact: usize,
    pub draft_animal_checks: usize,
    pub draft_animal_exact: usize,
    pub draft_sanc_checks: usize,
    pub draft_sanc_exact: usize,
    pub store_sanc_checks: usize,
    pub store_sanc_exact: usize,
    pub score_boards_checked: usize,
    pub score_boards_exact: usize,
    pub score_aux_checked: usize,
    pub score_aux_exact: usize,
    pub mismatches: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct ReplayDecision {
    pub state: GameState,
    pub action: u16,
}

#[derive(Clone, Debug)]
pub struct ReplayAfterstate {
    pub state: GameState,
}

#[derive(Clone, Debug, Default)]
pub struct ReplayTrace {
    pub table_id: String,
    pub num_players: usize,
    pub decisions: Vec<ReplayDecision>,
    pub afterstates: Vec<ReplayAfterstate>,
    pub final_scores: [f32; 4],
    pub final_win_targets: [f32; 4],
    pub unmapped_actions: usize,
    pub illegal_actions: usize,
    pub unmapped_samples: Vec<String>,
}

fn parse_cell_id(s: &str) -> Option<(String, u8, u8)> {
    let rest = s.strip_prefix("cell_")?;
    let mut parts = rest.split('_');
    let pid = parts.next()?.to_string();
    let col: u8 = parts.next()?.parse().ok()?;
    let row: u8 = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((pid, col, row))
}

fn val_to_u64(v: &Value) -> Option<u64> {
    if let Some(n) = v.as_u64() {
        Some(n)
    } else if let Some(s) = v.as_str() {
        s.parse::<u64>().ok()
    } else {
        None
    }
}

fn val_to_i64(v: &Value) -> Option<i64> {
    if let Some(n) = v.as_i64() {
        Some(n)
    } else if let Some(s) = v.as_str() {
        s.parse::<i64>().ok()
    } else {
        None
    }
}

fn val_to_bool(v: &Value) -> bool {
    match v {
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_i64().unwrap_or(0) != 0,
        Value::String(s) => s == "1" || s.eq_ignore_ascii_case("true"),
        _ => false,
    }
}

fn val_to_string(v: &Value) -> Option<String> {
    if let Some(s) = v.as_str() {
        Some(s.to_string())
    } else if let Some(n) = v.as_u64() {
        Some(n.to_string())
    } else {
        v.as_i64().map(|n| n.to_string())
    }
}

fn parse_side(meta: &Value, gd: &Value) -> Result<BoardSide, String> {
    let raw = meta
        .get("boardSide")
        .and_then(|v| v.as_str())
        .or_else(|| {
            gd.get("tableOptionsData")
                .and_then(|o| o.get("boardSide"))
                .and_then(|v| v.as_str())
        })
        .unwrap_or("A");
    let ch = raw.chars().last().unwrap_or('A').to_ascii_uppercase();
    match ch {
        'A' => Ok(BoardSide::SideA),
        'B' => Ok(BoardSide::SideB),
        'C' => Ok(BoardSide::SideC),
        'D' => Ok(BoardSide::SideD),
        _ => Err(format!("unknown boardSide '{raw}'")),
    }
}

fn register_card_inst(c: &Value, map: &mut HashMap<u64, CardInst>) {
    let Some(obj) = c.as_object() else { return };
    let Some(id) = obj.get("id").and_then(val_to_u64) else {
        return;
    };
    let Some(ta) = obj.get("type_arg").and_then(val_to_u64) else {
        return;
    };
    if ta == 0 || ta > 72 {
        return;
    }
    let ta_u8 = ta as u8;
    let def = get_card(ta_u8);
    let is_spirit = obj.get("isSpirit").map(val_to_bool).unwrap_or(def.is_spirit);
    let is_whisper = obj
        .get("isWhisper")
        .map(val_to_bool)
        .unwrap_or(def.is_whisper);
    let is_sanctuary = obj
        .get("isSanctuary")
        .map(val_to_bool)
        .unwrap_or(def.is_sanctuary);
    map.insert(
        id,
        CardInst {
            type_arg: ta_u8,
            is_spirit,
            is_whisper,
            is_sanctuary,
        },
    );
}

fn collect_tokens(v: &Value, token_color_by_id: &mut HashMap<u64, Color>) {
    match v {
        Value::Array(arr) => {
            for item in arr {
                if let Some(obj) = item.as_object() {
                    if let (Some(id), Some(ta)) = (
                        obj.get("id").and_then(val_to_u64),
                        obj.get("type_arg").and_then(val_to_u64),
                    ) {
                        if let Some(c) = Color::from_bga_type_arg(ta as u8) {
                            token_color_by_id.insert(id, c);
                        }
                    }
                }
            }
        }
        Value::Object(map) => {
            for val in map.values() {
                collect_tokens(val, token_color_by_id);
            }
        }
        _ => {}
    }
}

fn populate_central_holes_from_value(v: &Value, st: &mut GameState, dec_bag: bool) {
    let Some(map) = v.as_object() else { return };
    for (k, arr_val) in map {
        let Ok(hole_1) = k.parse::<usize>() else {
            continue;
        };
        if hole_1 == 0 || hole_1 > 5 {
            continue;
        }
        let h_idx = hole_1 - 1;
        let Some(arr) = arr_val.as_array() else {
            continue;
        };
        let mut slot_cols = [NO_COLOR; 3];
        for (i, tok) in arr.iter().take(3).enumerate() {
            if let Some(ta) = tok.get("type_arg").and_then(val_to_u64) {
                if let Some(c) = Color::from_bga_type_arg(ta as u8) {
                    slot_cols[i] = c as u8;
                    if dec_bag {
                        st.bag[c as usize] = st.bag[c as usize].saturating_sub(1);
                    }
                }
            }
        }
        st.central_holes[h_idx] = slot_cols;
    }
}

fn record_decision(
    capture_trace: bool,
    trace: &mut ReplayTrace,
    st: &GameState,
    action: Action,
    ctx: &str,
) {
    if !capture_trace {
        return;
    }
    let code = action.encode();
    let legal = st.legal_actions();
    if legal.contains(code) {
        trace.decisions.push(ReplayDecision {
            state: *st,
            action: code,
        });
    } else {
        trace.illegal_actions += 1;
        if trace.unmapped_samples.len() < 16 {
            trace.unmapped_samples.push(format!(
                "[{}] illegal {:?} (code={}) phase={:?} ap={} picked={} hand={:?} ({})",
                trace.table_id, action, code, st.phase, st.active_player, st.picked_group, st.hand_tokens, ctx
            ));
        }
    }
}

pub fn parse_and_step_replay(
    path: &Path,
    mut counters: Option<&mut ParityCounters>,
    capture_trace: bool,
) -> Result<ReplayTrace, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let root: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?;

    let meta = root.get("meta").unwrap_or(&Value::Null);
    let tmeta = root.get("tableMeta").unwrap_or(&Value::Null);
    let gd = root.get("gamedatas").unwrap_or(&Value::Null);
    let logs = root
        .get("g_gamelogs")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("missing g_gamelogs in {}", path.display()))?;

    let tid = meta
        .get("tableId")
        .and_then(val_to_string)
        .unwrap_or_else(|| {
            path.file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
                .to_string()
        });

    let side = parse_side(meta, gd)?;
    let players_obj = gd
        .get("players")
        .and_then(|v| v.as_object())
        .ok_or_else(|| format!("missing gamedatas.players in {tid}"))?;
    let mut player_ids: Vec<String> = players_obj.keys().cloned().collect();
    player_ids.sort();
    let mut pid_to_idx: HashMap<String, usize> = HashMap::new();
    for (i, pid) in player_ids.iter().enumerate() {
        pid_to_idx.insert(pid.clone(), i);
    }
    let pc = player_ids.len() as u8;
    if pc == 0 || pc > 4 {
        return Err(format!("invalid player count {pc} in {tid}"));
    }

    let opts = gd.get("tableOptionsData").unwrap_or(&Value::Null);
    let sp = meta.get("spirit").map(val_to_bool).unwrap_or(false)
        || opts.get("isSpiritCardsOn").map(val_to_bool).unwrap_or(false);
    let pu = meta.get("pulse").map(val_to_bool).unwrap_or(false)
        || opts
            .get("expansion")
            .and_then(val_to_u64)
            .map(|e| e == 1)
            .unwrap_or(false);
    let wh = meta.get("whispers").map(val_to_bool).unwrap_or(false)
        || opts.get("isWhispersOn").map(val_to_bool).unwrap_or(false);
    let sa = meta.get("sanctuaries").map(val_to_bool).unwrap_or(false)
        || opts
            .get("isSanctuariesOn")
            .map(val_to_bool)
            .unwrap_or(false);

    let cfg = GameConfig::with_expansions(pc, side, sp, pu, wh, sa);
    let mut st = GameState::new_empty(cfg);
    st.phase = Phase::TurnPlay;
    st.round = 1;

    let mut trace = ReplayTrace {
        table_id: tid.clone(),
        num_players: pc as usize,
        ..ReplayTrace::default()
    };

    // Check whether pkt 0 contains the initial deal (standard BGA replay format).
    // In BGA replays, `gamedatas` reflects end-of-game state, whereas pkt 0 deals the true opening state.
    let mut has_setup_holes = false;
    let mut has_setup_river = false;
    let mut has_setup_sriver = false;
    let mut has_setup_spirits = false;
    if let Some(first_data) = logs.first().and_then(|e| e.get("data")).and_then(|v| v.as_array()) {
        for item in first_data {
            if item.get("type").and_then(|v| v.as_str()) == Some("materialMove") {
                let a = item.get("args").unwrap_or(&Value::Null);
                let mt = a.get("type").and_then(|v| v.as_str()).unwrap_or("");
                let mf = a.get("from").and_then(|v| v.as_str()).unwrap_or("");
                let mto = a.get("to").and_then(|v| v.as_str()).unwrap_or("");
                if mt == "TOKEN" && mf == "DECK" && mto == "HOLE" {
                    has_setup_holes = true;
                } else if mt == "CARD" && mf == "DECK" && mto == "RIVER" {
                    has_setup_river = true;
                } else if mt == "CARD" && mf == "DECK" && mto == "SANCTUARY_RIVER" {
                    has_setup_sriver = true;
                } else if mt == "CARD" && mf == "DECK" && mto == "SPIRITS" {
                    has_setup_spirits = true;
                }
            }
        }
    }

    let mut token_color_by_id: HashMap<u64, Color> = HashMap::new();
    if let Some(tocb) = gd.get("tokensOnCentralBoard") {
        collect_tokens(tocb, &mut token_color_by_id);
        if !has_setup_holes {
            populate_central_holes_from_value(tocb, &mut st, true);
        }
    }

    let mut card_instances: HashMap<u64, CardInst> = HashMap::new();
    if let Some(river) = gd.get("river").and_then(|v| v.as_array()) {
        for (i, c) in river.iter().enumerate() {
            register_card_inst(c, &mut card_instances);
            if !has_setup_river && i < 5 {
                if let Some(ta) = c.get("type_arg").and_then(val_to_u64) {
                    st.river[i] = ta as u8;
                }
            }
        }
    }
    if let Some(sriver) = gd.get("sanctuaryRiver").and_then(|v| v.as_array()) {
        for (i, c) in sriver.iter().enumerate() {
            register_card_inst(c, &mut card_instances);
            if !has_setup_sriver && i < 3 {
                if let Some(ta) = c.get("type_arg").and_then(val_to_u64) {
                    st.sanctuary_river[i] = ta as u8;
                }
            }
        }
    }
    if let Some(spirits) = gd.get("spiritsCards").and_then(|v| v.as_array()) {
        let mut spirit_opts: [Vec<u8>; 4] = Default::default();
        for c in spirits {
            register_card_inst(c, &mut card_instances);
            if !has_setup_spirits {
                if let (Some(ta), Some(loc_arg)) = (
                    c.get("type_arg").and_then(val_to_u64),
                    c.get("location_arg").and_then(val_to_string),
                ) {
                    if let Some(&p_idx) = pid_to_idx.get(&loc_arg) {
                        if spirit_opts[p_idx].len() < 2 {
                            spirit_opts[p_idx].push(ta as u8);
                        }
                    }
                }
            }
        }
        if !has_setup_spirits {
            for p_idx in 0..(pc as usize) {
                if spirit_opts[p_idx].len() == 2 {
                    st.players[p_idx].spirit_options = [spirit_opts[p_idx][0], spirit_opts[p_idx][1]];
                }
            }
        }
    }

    let mut slot_inst_ids = [[0u64; 4]; 4];
    let mut cur_turn_pid: Option<String> = None;
    let mut turns_completed: u32 = 0;

    let mut bga_scores: Vec<HashMap<String, i64>> = vec![HashMap::new(); pc as usize];
    let mut bga_score_aux: Vec<Option<i64>> = vec![None; pc as usize];
    let mut has_end_score = vec![false; pc as usize];

    for (pkt_idx, entry) in logs.iter().enumerate() {
        let Some(data_list) = entry.get("data").and_then(|v| v.as_array()) else {
            continue;
        };
        for item in data_list {
            let Some(obj) = item.as_object() else { continue };
            let ntype = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
            let args = obj.get("args").unwrap_or(&Value::Null);

            match ntype {
                "holeEmptied" => {
                    if let Some(toks) = args.get("tokens") {
                        collect_tokens(toks, &mut token_color_by_id);
                        if let Some(arr) = toks.as_array() {
                            if let Some(hole_1) = args.get("hole").and_then(val_to_u64) {
                                if (1..=5).contains(&hole_1) {
                                    let h_idx = (hole_1 - 1) as usize;
                                    if st.central_holes[h_idx][0] == NO_COLOR {
                                        let mut cols = [NO_COLOR; 3];
                                        for (i, t) in arr.iter().take(3).enumerate() {
                                            if let Some(ta) = t.get("type_arg").and_then(val_to_u64) {
                                                if let Some(c) = Color::from_bga_type_arg(ta as u8) {
                                                    cols[i] = c as u8;
                                                }
                                            }
                                        }
                                        st.central_holes[h_idx] = cols;
                                    }
                                    st.phase = Phase::TurnPlay;
                                    record_decision(
                                        capture_trace,
                                        &mut trace,
                                        &st,
                                        Action::PickGroup(h_idx as u8),
                                        &format!("pkt {pkt_idx} holeEmptied"),
                                    );
                                    st.central_holes[h_idx] = [NO_COLOR; 3];
                                    st.emptied_hole = h_idx as u8;
                                } else if capture_trace {
                                    trace.unmapped_actions += 1;
                                    trace.unmapped_samples.push(format!("[{tid} pkt {pkt_idx}] holeEmptied bad hole={hole_1}"));
                                }
                            }
                            st.picked_group = true;
                            st.hand_tokens = [0; 6];
                            for t in arr {
                                if let Some(ta) = t.get("type_arg").and_then(val_to_u64) {
                                    if let Some(c) = Color::from_bga_type_arg(ta as u8) {
                                        st.hand_tokens[c as usize] += 1;
                                    }
                                }
                            }
                        }
                    }
                }
                "sanctuaryColors" => {
                    if let Some(pid) = args.get("playerId").and_then(val_to_string) {
                        if let Some(&p_idx) = pid_to_idx.get(&pid) {
                            if let Some(cols) = args.get("colors").and_then(|v| v.as_array()) {
                                for c in cols {
                                    if let Some(ta) = val_to_u64(c) {
                                        if let Some(col) = Color::from_bga_type_arg(ta as u8) {
                                            st.players[p_idx].completed_sanctuary_colors_mask |=
                                                1u8 << (col as u8);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                "sanctuaryCubeMove" => {
                    let pid = args.get("player_id").and_then(val_to_string).unwrap_or_default();
                    let from_inst = args.get("fromArg").and_then(val_to_u64).unwrap_or(0);
                    if let Some(&p_idx) = pid_to_idx.get(&pid) {
                        if let Some(slot) = slot_inst_ids[p_idx].iter().position(|&id| id == from_inst)
                        {
                            st.active_player = p_idx as u8;
                            st.phase = Phase::TurnPlay;
                            record_decision(
                                capture_trace,
                                &mut trace,
                                &st,
                                Action::StoreSanctuaryCube { slot: slot as u8 },
                                &format!("pkt {pkt_idx} sanctuaryCubeMove"),
                            );
                            let ac = &mut st.players[p_idx].active_cards[slot];
                            if ac.remaining_cubes > 0 {
                                ac.remaining_cubes -= 1;
                            }
                            st.players[p_idx].sanctuary_cubes_stored += 1;
                            if ac.remaining_cubes == 0 {
                                let def = get_card(ac.card_id);
                                if !def.is_whisper && !def.is_sanctuary && def.point_len > 0 {
                                    st.players[p_idx].completed_animal_points +=
                                        def.point_locations[(def.point_len - 1) as usize] as u16;
                                    st.players[p_idx].completed_animal_count += 1;
                                }
                                *ac = ActiveCard::default();
                                slot_inst_ids[p_idx][slot] = 0;
                            }
                        } else if capture_trace {
                            trace.unmapped_actions += 1;
                            trace.unmapped_samples.push(format!("[{tid} pkt {pkt_idx}] sanctuaryCubeMove unmapped from_inst={from_inst}"));
                        }
                    }
                }
                "materialMove" => {
                    let mtype = args.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    let mfrom = args.get("from").and_then(|v| v.as_str()).unwrap_or("");
                    let mto = args.get("to").and_then(|v| v.as_str()).unwrap_or("");
                    let mats = args
                        .get("material")
                        .and_then(|v| v.as_array())
                        .map(|a| a.as_slice())
                        .unwrap_or(&[]);

                    if mtype == "TOKEN" && mfrom == "DECK" && mto == "HOLE" {
                        if let Some(mval) = args.get("material") {
                            collect_tokens(mval, &mut token_color_by_id);
                        }
                        if let Some(hole_1) = args.get("toArg").and_then(val_to_u64) {
                            if (1..=5).contains(&hole_1) {
                                let h_idx = (hole_1 - 1) as usize;
                                let mut cols = [NO_COLOR; 3];
                                for (i, tok) in mats.iter().take(3).enumerate() {
                                    if let Some(ta) = tok.get("type_arg").and_then(val_to_u64) {
                                        if let Some(c) = Color::from_bga_type_arg(ta as u8) {
                                            cols[i] = c as u8;
                                            st.bag[c as usize] =
                                                st.bag[c as usize].saturating_sub(1);
                                        }
                                    }
                                }
                                st.central_holes[h_idx] = cols;
                            }
                        }
                    } else if mtype == "CARD" && mfrom == "DECK" && mto == "RIVER" {
                        for c in mats {
                            register_card_inst(c, &mut card_instances);
                            if let Some(ta) = c.get("type_arg").and_then(val_to_u64) {
                                let is_sanc = c.get("isSanctuary").map(val_to_bool).unwrap_or(false)
                                    || ta >= 63;
                                if is_sanc {
                                    if let Some(slot) =
                                        st.sanctuary_river.iter().position(|&x| x == 0)
                                    {
                                        st.sanctuary_river[slot] = ta as u8;
                                    }
                                } else if let Some(slot) = st.river.iter().position(|&x| x == 0) {
                                    st.river[slot] = ta as u8;
                                }
                            }
                        }
                    } else if mtype == "CARD" && mfrom == "DECK" && mto == "SANCTUARY_RIVER" {
                        for c in mats {
                            register_card_inst(c, &mut card_instances);
                            if let Some(ta) = c.get("type_arg").and_then(val_to_u64) {
                                if let Some(slot) = st.sanctuary_river.iter().position(|&x| x == 0) {
                                    st.sanctuary_river[slot] = ta as u8;
                                }
                            }
                        }
                    } else if mtype == "CARD" && mfrom == "DECK" && mto == "SPIRITS" {
                        for c in mats {
                            register_card_inst(c, &mut card_instances);
                            if let (Some(ta), Some(pid)) = (
                                c.get("type_arg").and_then(val_to_u64),
                                args.get("toArg")
                                    .and_then(val_to_string)
                                    .or_else(|| c.get("location_arg").and_then(val_to_string)),
                            ) {
                                if let Some(&p_idx) = pid_to_idx.get(&pid) {
                                    let opts_p = &mut st.players[p_idx].spirit_options;
                                    if opts_p[0] == 0 {
                                        opts_p[0] = ta as u8;
                                    } else if opts_p[1] == 0 && opts_p[0] != ta as u8 {
                                        opts_p[1] = ta as u8;
                                    }
                                }
                            }
                        }
                    } else if mtype == "CARD" && mto == "HAND" {
                        let pid = args
                            .get("toArg")
                            .and_then(val_to_string)
                            .or_else(|| args.get("playerId").and_then(val_to_string))
                            .unwrap_or_default();
                        if let Some(&p_idx) = pid_to_idx.get(&pid) {
                            for c in mats {
                                register_card_inst(c, &mut card_instances);
                                let Some(cid_inst) = c.get("id").and_then(val_to_u64) else {
                                    continue;
                                };
                                let Some(inst) = card_instances.get(&cid_inst).cloned() else {
                                    continue;
                                };
                                let def = get_card(inst.type_arg);
                                if inst.is_spirit {
                                    let opts_p = st.players[p_idx].spirit_options;
                                    if let Some(opt_idx) =
                                        opts_p.iter().position(|&x| x == inst.type_arg)
                                    {
                                        let mut sp_st = st;
                                        sp_st.active_player = p_idx as u8;
                                        sp_st.phase = Phase::ChooseSpirit;
                                        record_decision(
                                            capture_trace,
                                            &mut trace,
                                            &sp_st,
                                            Action::ChooseSpirit(opt_idx as u8),
                                            &format!("pkt {pkt_idx} ChooseSpirit"),
                                        );
                                    } else if capture_trace && opts_p != [0, 0] {
                                        trace.unmapped_actions += 1;
                                        trace.unmapped_samples.push(format!("[{tid} pkt {pkt_idx}] ChooseSpirit ta={} not in opts={:?}", inst.type_arg, opts_p));
                                    }
                                    st.players[p_idx].spirit_card = inst.type_arg;
                                    st.players[p_idx].spirit_settled = false;
                                } else if inst.is_sanctuary {
                                    if let Some(sslot) = st
                                        .sanctuary_river
                                        .iter()
                                        .position(|&x| x == inst.type_arg)
                                    {
                                        st.active_player = p_idx as u8;
                                        st.phase = Phase::TurnPlay;
                                        record_decision(
                                            capture_trace,
                                            &mut trace,
                                            &st,
                                            Action::DraftSanctuary(sslot as u8),
                                            &format!("pkt {pkt_idx} DraftSanctuary"),
                                        );
                                        st.sanctuary_river[sslot] = 0;
                                    } else if capture_trace {
                                        trace.unmapped_actions += 1;
                                        trace.unmapped_samples.push(format!("[{tid} pkt {pkt_idx}] DraftSanctuary ta={} not in sriver={:?}", inst.type_arg, st.sanctuary_river));
                                    }
                                    st.drafted_sanctuary_this_turn = true;
                                } else {
                                    if let Some(rslot) =
                                        st.river.iter().position(|&x| x == inst.type_arg)
                                    {
                                        st.active_player = p_idx as u8;
                                        st.phase = Phase::TurnPlay;
                                        record_decision(
                                            capture_trace,
                                            &mut trace,
                                            &st,
                                            Action::DraftRiver(rslot as u8),
                                            &format!("pkt {pkt_idx} DraftRiver"),
                                        );
                                        st.river[rslot] = 0;
                                    } else if capture_trace {
                                        trace.unmapped_actions += 1;
                                        trace.unmapped_samples.push(format!("[{tid} pkt {pkt_idx}] DraftRiver ta={} not in river={:?} mfrom={mfrom}", inst.type_arg, st.river));
                                    }
                                    st.drafted_this_turn = true;
                                }
                                let rem = if inst.is_sanctuary {
                                    0
                                } else if inst.is_spirit {
                                    1
                                } else {
                                    def.point_len
                                };
                                if let Some(slot) = st.players[p_idx]
                                    .active_cards
                                    .iter()
                                    .position(|ac| ac.card_id == 0)
                                {
                                    st.players[p_idx].active_cards[slot] = ActiveCard {
                                        card_id: inst.type_arg,
                                        remaining_cubes: rem,
                                    };
                                    slot_inst_ids[p_idx][slot] = cid_inst;
                                }
                            }
                        }
                    } else if mtype == "CARD" && mfrom == "HAND" && mto == "DONE" {
                        let pid = args
                            .get("toArg")
                            .and_then(val_to_string)
                            .or_else(|| args.get("playerId").and_then(val_to_string))
                            .unwrap_or_default();
                        if let Some(&p_idx) = pid_to_idx.get(&pid) {
                            for c in mats {
                                register_card_inst(c, &mut card_instances);
                                let Some(cid_inst) = c.get("id").and_then(val_to_u64) else {
                                    continue;
                                };
                                let Some(inst) = card_instances.get(&cid_inst).cloned() else {
                                    continue;
                                };
                                if let Some(slot) =
                                    slot_inst_ids[p_idx].iter().position(|&id| id == cid_inst)
                                {
                                    let ac = st.players[p_idx].active_cards[slot];
                                    let def = get_card(ac.card_id);
                                    if inst.is_spirit {
                                        st.players[p_idx].spirit_settled = true;
                                    } else if inst.is_sanctuary {
                                        st.players[p_idx].completed_sanctuary_colors_mask |=
                                            def.colors_mask;
                                    } else if !inst.is_whisper && def.point_len > 0 {
                                        st.players[p_idx].completed_animal_points +=
                                            def.point_locations[(def.point_len - 1) as usize] as u16;
                                        st.players[p_idx].completed_animal_count += 1;
                                    }
                                    st.players[p_idx].active_cards[slot] = ActiveCard::default();
                                    slot_inst_ids[p_idx][slot] = 0;
                                } else if inst.is_spirit {
                                    st.players[p_idx].spirit_settled = true;
                                }
                            }
                        }
                    } else if mtype == "TOKEN" && mto == "HEX" {
                        let pid = args
                            .get("toArg")
                            .and_then(val_to_string)
                            .or_else(|| args.get("player_id").and_then(val_to_string))
                            .unwrap_or_default();
                        if let Some(&p_idx) = pid_to_idx.get(&pid) {
                            for tok in mats {
                                let loc = tok.get("location").and_then(|v| v.as_str()).unwrap_or("");
                                let Some((_, col, row)) = parse_cell_id(loc) else {
                                    continue;
                                };
                                let Some(hex) = coord_to_idx(side, col, row) else {
                                    if let Some(c) = counters.as_deref_mut() {
                                        c.mismatches.push(format!(
                                            "[{tid} pkt {pkt_idx}] TOKEN->HEX out-of-board ({col},{row}) on {side:?}"
                                        ));
                                    }
                                    continue;
                                };
                                let Some(ta) = tok.get("type_arg").and_then(val_to_u64) else {
                                    continue;
                                };
                                let Some(color) = Color::from_bga_type_arg(ta as u8) else {
                                    continue;
                                };
                                st.active_player = p_idx as u8;
                                st.phase = Phase::TurnPlay;
                                record_decision(
                                    capture_trace,
                                    &mut trace,
                                    &st,
                                    Action::PlaceToken { color, hex },
                                    &format!("pkt {pkt_idx} PlaceToken"),
                                );
                                let held_sanc = st.players[p_idx].held_sanctuary_mask();
                                let res = st.players[p_idx]
                                    .board
                                    .place_token_with_sanctuaries(hex, color, held_sanc);
                                if res.is_none() {
                                    if let Some(c) = counters.as_deref_mut() {
                                        c.mismatches.push(format!(
                                            "[{tid} pkt {pkt_idx}] ILLEGAL token placement color={color:?} at ({col},{row}) state={} held_sanc={held_sanc:#x}",
                                            st.players[p_idx].board.state_raw(hex)
                                        ));
                                    }
                                }
                                st.hand_tokens[color as usize] =
                                    st.hand_tokens[color as usize].saturating_sub(1);
                            }
                        }
                    } else if mtype == "CUBE" && mfrom == "CARD" && mto == "HEX" {
                        let pid = args
                            .get("toArg")
                            .and_then(val_to_string)
                            .or_else(|| args.get("player_id").and_then(val_to_string))
                            .unwrap_or_default();
                        let from_inst = args.get("fromArg").and_then(val_to_u64).unwrap_or(0);
                        if let Some(&p_idx) = pid_to_idx.get(&pid) {
                            for cb in mats {
                                let loc = cb.get("location").and_then(|v| v.as_str()).unwrap_or("");
                                let ctype = cb.get("type_arg").and_then(val_to_u64).unwrap_or(1);
                                let Some((_, col, row)) = parse_cell_id(loc) else {
                                    continue;
                                };
                                let Some(hex) = coord_to_idx(side, col, row) else {
                                    continue;
                                };
                                if let Some(slot) =
                                    slot_inst_ids[p_idx].iter().position(|&id| id == from_inst)
                                {
                                    st.active_player = p_idx as u8;
                                    st.phase = Phase::TurnPlay;
                                    record_decision(
                                        capture_trace,
                                        &mut trace,
                                        &st,
                                        Action::SettleCube {
                                            slot: slot as u8,
                                            hex,
                                        },
                                        &format!("pkt {pkt_idx} SettleCube"),
                                    );
                                } else if capture_trace {
                                    trace.unmapped_actions += 1;
                                    trace.unmapped_samples.push(format!("[{tid} pkt {pkt_idx}] SettleCube from_inst={from_inst} not in slots={:?}", slot_inst_ids[p_idx]));
                                }
                                if ctype == 3 {
                                    st.players[p_idx].board.place_whisper_cube(hex);
                                } else {
                                    st.players[p_idx].board.place_cube(hex);
                                }
                                st.players[p_idx].animal_cubes_placed += 1;
                                if let Some(slot) =
                                    slot_inst_ids[p_idx].iter().position(|&id| id == from_inst)
                                {
                                    let ac = &mut st.players[p_idx].active_cards[slot];
                                    let def = get_card(ac.card_id);
                                    if ac.remaining_cubes > 0 {
                                        ac.remaining_cubes -= 1;
                                    }
                                    if ac.remaining_cubes == 0 {
                                        if def.is_spirit {
                                            st.players[p_idx].spirit_settled = true;
                                        } else if !def.is_whisper && !def.is_sanctuary && def.point_len > 0 {
                                            st.players[p_idx].completed_animal_points +=
                                                def.point_locations[(def.point_len - 1) as usize]
                                                    as u16;
                                            st.players[p_idx].completed_animal_count += 1;
                                        }
                                        *ac = ActiveCard::default();
                                        slot_inst_ids[p_idx][slot] = 0;
                                    }
                                }
                            }
                        }
                    }
                }
                "points" => {
                    if let Some(pid) = args.get("playerId").and_then(val_to_string) {
                        if let Some(&p_idx) = pid_to_idx.get(&pid) {
                            let stype = args
                                .get("scoreType")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            let delta = args.get("delta").and_then(val_to_i64).unwrap_or(0);
                            let pts = args.get("points").and_then(val_to_i64).unwrap_or(0);
                            has_end_score[p_idx] = true;
                            if stype.starts_with("score-total-3-") {
                                bga_scores[p_idx].insert(stype, pts);
                            } else {
                                bga_scores[p_idx].insert(stype, delta);
                            }
                        }
                    }
                }
                "setPlayerCounter" => {
                    if args.get("name").and_then(|v| v.as_str()) == Some("player_score_aux") {
                        if let (Some(pid), Some(val)) = (
                            args.get("playerId").and_then(val_to_string),
                            args.get("value").and_then(val_to_i64),
                        ) {
                            if let Some(&p_idx) = pid_to_idx.get(&pid) {
                                bga_score_aux[p_idx] = Some(val);
                            }
                        }
                    }
                }
                "gameStateChange" => {
                    let gs_id = args.get("id").and_then(val_to_u64).unwrap_or(0);
                    if gs_id == 80 {
                        if capture_trace && st.picked_group && st.hand_remaining() == 0 {
                            st.phase = Phase::TurnPlay;
                            record_decision(
                                capture_trace,
                                &mut trace,
                                &st,
                                Action::EndTurn,
                                &format!("pkt {pkt_idx} EndTurn"),
                            );
                            let mut after_st = st;
                            after_st.phase = Phase::AwaitingRefill;
                            trace.afterstates.push(ReplayAfterstate { state: after_st });
                        }
                        if st.picked_group {
                            turns_completed += 1;
                            st.round = (turns_completed / (pc as u32) + 1).min(255) as u8;
                            let ap = st.active_player as usize;
                            if st.players[ap].board.empty_count() <= 2
                                || st.bag.iter().map(|&x| x as u16).sum::<u16>() < 3
                            {
                                st.last_round_triggered = true;
                            }
                        }
                        st.picked_group = false;
                        st.hand_tokens = [0; 6];
                        st.drafted_this_turn = false;
                        st.drafted_sanctuary_this_turn = false;
                        cur_turn_pid = None;
                        continue;
                    }
                    if gs_id != 30 {
                        continue;
                    }
                    let Some(active_pid) = args.get("active_player").and_then(val_to_string) else {
                        continue;
                    };
                    if cur_turn_pid.as_deref() != Some(active_pid.as_str()) {
                        st.picked_group = false;
                        st.hand_tokens = [0; 6];
                        st.drafted_this_turn = false;
                        st.drafted_sanctuary_this_turn = false;
                        cur_turn_pid = Some(active_pid.clone());
                    }
                    let Some(&p_idx) = pid_to_idx.get(&active_pid) else {
                        continue;
                    };
                    let Some(gargs) = args.get("args").and_then(|v| v.as_object()) else {
                        continue;
                    };

                    st.active_player = p_idx as u8;
                    st.phase = Phase::TurnPlay;

                    if let Some(tocb) = gargs.get("tokensOnCentralBoard") {
                        collect_tokens(tocb, &mut token_color_by_id);
                        if !st.picked_group {
                            populate_central_holes_from_value(tocb, &mut st, false);
                        }
                    }
                    if let Some(ttp) = gargs.get("tokensToPlace") {
                        collect_tokens(ttp, &mut token_color_by_id);
                    }

                    if let Some(c) = counters.as_deref_mut() {
                        // 1. possibleHexesByToken
                        if let Some(phbt) = gargs
                            .get("possibleHexesByToken")
                            .and_then(|v| v.as_object())
                        {
                            let held_sanc = st.players[p_idx].held_sanctuary_mask();
                            for (tok_id_str, hex_list_val) in phbt {
                                let Ok(tok_id) = tok_id_str.parse::<u64>() else {
                                    continue;
                                };
                                let Some(&color) = token_color_by_id.get(&tok_id) else {
                                    continue;
                                };
                                let mut bga_mask = 0u32;
                                if let Some(arr) = hex_list_val.as_array() {
                                    for hval in arr {
                                        if let Some(hs) = hval.as_str() {
                                            if let Some((_, col, row)) = parse_cell_id(hs) {
                                                if let Some(idx) = coord_to_idx(side, col, row) {
                                                    bga_mask |= 1u32 << idx;
                                                }
                                            }
                                        }
                                    }
                                }
                                let core_mask = st.players[p_idx]
                                    .board
                                    .legal_placement_mask_with_sanctuaries(side, color, held_sanc);
                                c.token_hex_checks += 1;
                                if core_mask == bga_mask {
                                    c.token_hex_exact += 1;
                                } else if c.mismatches.len() < 30 {
                                    c.mismatches.push(format!(
                                        "[{tid} pkt {pkt_idx}] possibleHexesByToken mismatch color={color:?} core={core_mask:#010x} bga={bga_mask:#010x} held_sanc={held_sanc:#x}"
                                    ));
                                }
                            }
                        }

                        // 2. placeAnimalCubeArgs
                        if let Some(pac) = gargs
                            .get("placeAnimalCubeArgs")
                            .and_then(|v| v.as_object())
                        {
                            for (c_inst_str, hex_list_val) in pac {
                                let Ok(c_inst) = c_inst_str.parse::<u64>() else {
                                    continue;
                                };
                                let Some(inst) = card_instances.get(&c_inst) else {
                                    continue;
                                };
                                if inst.is_sanctuary {
                                    continue;
                                }
                                let mut bga_mask = 0u32;
                                if let Some(arr) = hex_list_val.as_array() {
                                    for hval in arr {
                                        if let Some(hs) = hval.as_str() {
                                            if let Some((_, col, row)) = parse_cell_id(hs) {
                                                if let Some(idx) = coord_to_idx(side, col, row) {
                                                    bga_mask |= 1u32 << idx;
                                                }
                                            }
                                        }
                                    }
                                }
                                let core_mask = legal_cube_hexes_mask(
                                    &st.players[p_idx].board,
                                    side,
                                    inst.type_arg,
                                );
                                c.cube_hex_checks += 1;
                                if core_mask == bga_mask {
                                    c.cube_hex_exact += 1;
                                } else if c.mismatches.len() < 30 {
                                    c.mismatches.push(format!(
                                        "[{tid} pkt {pkt_idx}] placeAnimalCubeArgs mismatch card={} core={core_mask:#010x} bga={bga_mask:#010x}",
                                        inst.type_arg
                                    ));
                                }
                            }
                        }

                        // 3. canTakeAnimalCard / canTakeSanctuaryCard / canPlaceSanctuaryCube
                        let legal = st.legal_actions();

                        if let Some(can_anim_v) = gargs.get("canTakeAnimalCard") {
                            let bga_can = val_to_bool(can_anim_v);
                            let core_can = (0..cfg.num_river() as u8)
                                .any(|slot| legal.contains(Action::DraftRiver(slot).encode()));
                            c.draft_animal_checks += 1;
                            if core_can == bga_can {
                                c.draft_animal_exact += 1;
                            } else if c.mismatches.len() < 30 {
                                c.mismatches.push(format!(
                                    "[{tid} pkt {pkt_idx}] canTakeAnimalCard mismatch core={core_can} bga={bga_can} drafted={} unfinished={} river={:?}",
                                    st.drafted_this_turn,
                                    st.players[p_idx].unfinished_cards(),
                                    st.river
                                ));
                            }
                        }

                        if sa {
                            if let Some(can_sanc_v) = gargs.get("canTakeSanctuaryCard") {
                                let bga_can = val_to_bool(can_sanc_v);
                                let core_can = (0..3u8).any(|slot| {
                                    legal.contains(Action::DraftSanctuary(slot).encode())
                                });
                                c.draft_sanc_checks += 1;
                                if core_can == bga_can {
                                    c.draft_sanc_exact += 1;
                                } else if c.mismatches.len() < 30 {
                                    c.mismatches.push(format!(
                                        "[{tid} pkt {pkt_idx}] canTakeSanctuaryCard mismatch core={core_can} bga={bga_can} drafted_sanc={} unfinished={} sriver={:?}",
                                        st.drafted_sanctuary_this_turn,
                                        st.players[p_idx].unfinished_cards(),
                                        st.sanctuary_river
                                    ));
                                }
                            }

                            if let Some(can_store_v) = gargs.get("canPlaceSanctuaryCube") {
                                let bga_can = val_to_bool(can_store_v);
                                let mut core_cards: Vec<u8> = (0..4u8)
                                    .filter(|&slot| {
                                        legal.contains(Action::StoreSanctuaryCube { slot }.encode())
                                    })
                                    .map(|slot| st.players[p_idx].active_cards[slot as usize].card_id)
                                    .collect();
                                core_cards.sort_unstable();
                                let core_can = !core_cards.is_empty();
                                let mut bga_cards: Vec<u8> = gargs
                                    .get("sanctuaryCubeArgs")
                                    .and_then(|v| v.get("selectableAnimalCards"))
                                    .and_then(|v| v.as_array())
                                    .map(|arr| {
                                        arr.iter()
                                            .filter_map(|card| {
                                                card.get("type_arg")
                                                    .and_then(val_to_u64)
                                                    .map(|x| x as u8)
                                            })
                                            .collect()
                                    })
                                    .unwrap_or_default();
                                bga_cards.sort_unstable();
                                c.store_sanc_checks += 1;
                                if core_can == bga_can && (!bga_can || core_cards == bga_cards) {
                                    c.store_sanc_exact += 1;
                                } else if c.mismatches.len() < 30 {
                                    c.mismatches.push(format!(
                                        "[{tid} pkt {pkt_idx}] canPlaceSanctuaryCube mismatch core=({core_can},{core_cards:?}) bga=({bga_can},{bga_cards:?}) picked={} sanc_colors={:#x}",
                                        st.picked_group,
                                        st.players[p_idx].completed_sanctuary_colors_mask
                                    ));
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // Compute final scores and tie-split win targets
    let mut totals = [0u16; 4];
    let mut cubes = [0u16; 4];
    for p_idx in 0..(pc as usize) {
        let sb = st.score_player(p_idx);
        totals[p_idx] = sb.total;
        cubes[p_idx] = sb.cubes_placed as u16;
        trace.final_scores[p_idx] = sb.total as f32;
    }
    let mut best_key = (0u16, 0u16);
    for p_idx in 0..(pc as usize) {
        let k = (totals[p_idx], cubes[p_idx]);
        if k > best_key {
            best_key = k;
        }
    }
    let mut n_winners = 0usize;
    for p_idx in 0..(pc as usize) {
        if (totals[p_idx], cubes[p_idx]) == best_key {
            n_winners += 1;
        }
    }
    let win_share = if n_winners > 0 {
        1.0 / (n_winners as f32)
    } else {
        0.0
    };
    for p_idx in 0..(pc as usize) {
        if (totals[p_idx], cubes[p_idx]) == best_key {
            trace.final_win_targets[p_idx] = win_share;
        }
    }

    if let Some(c) = counters.as_deref_mut() {
        c.replays += 1;
        for (p_idx, pid) in player_ids.iter().enumerate() {
            if !has_end_score[p_idx] {
                continue;
            }
            c.boards += 1;
            c.score_boards_checked += 1;
            let sb = st.score_player(p_idx);
            let sc = &bga_scores[p_idx];

            let bga_trees = sc.get(&format!("score-land-4-{pid}")).copied();
            let bga_mtn = sc.get(&format!("score-land-2-{pid}")).copied();
            let bga_fields = sc.get(&format!("score-land-5-{pid}")).copied();
            let bga_bldg = sc.get(&format!("score-land-6-{pid}")).copied();
            let bga_water = sc.get(&format!("score-land-1-{pid}")).copied();
            let bga_whisp = sc.get(&format!("score-whisper-{pid}")).copied();
            let bga_cards = sc.get(&format!("score-total-2-{pid}")).copied();
            let bga_total = sc.get(&format!("score-total-3-{pid}")).copied();
            let bga_sanc: i64 = sc
                .iter()
                .filter(|(k, _)| {
                    k.starts_with("score-sanctuary-") && k.ends_with(&format!("-{pid}"))
                })
                .map(|(_, &v)| v)
                .sum();

            let mut ok = true;
            if let Some(v) = bga_trees {
                if sb.trees as i64 != v {
                    ok = false;
                }
            }
            if let Some(v) = bga_mtn {
                if sb.mountains as i64 != v {
                    ok = false;
                }
            }
            if let Some(v) = bga_fields {
                if sb.fields as i64 != v {
                    ok = false;
                }
            }
            if let Some(v) = bga_bldg {
                if sb.buildings as i64 != v {
                    ok = false;
                }
            }
            if let Some(v) = bga_water {
                if sb.water as i64 != v {
                    ok = false;
                }
            }
            if let Some(v) = bga_whisp {
                if sb.whispers as i64 != v {
                    ok = false;
                }
            }
            if sa && sb.sanctuaries as i64 != bga_sanc {
                ok = false;
            }
            if let Some(v) = bga_cards {
                if (sb.animals + sb.spirit) as i64 != v {
                    ok = false;
                }
            }
            if let Some(v) = bga_total {
                if sb.total as i64 != v {
                    ok = false;
                }
            }

            if ok {
                c.score_boards_exact += 1;
            } else if c.mismatches.len() < 30 {
                c.mismatches.push(format!(
                    "[{tid} pid={pid} side={side:?}] endScore mismatch core=(T={} M={} F={} B={} W={} A+S={} Wh={} Sa={} Tot={}) bga=(T={:?} M={:?} F={:?} B={:?} W={:?} A+S={:?} Wh={:?} Sa={} Tot={:?})",
                    sb.trees, sb.mountains, sb.fields, sb.buildings, sb.water,
                    sb.animals + sb.spirit, sb.whispers, sb.sanctuaries, sb.total,
                    bga_trees, bga_mtn, bga_fields, bga_bldg, bga_water,
                    bga_cards, bga_whisp, bga_sanc, bga_total
                ));
            }

            let mut aux_opt = bga_score_aux[p_idx];
            if aux_opt.is_none() {
                if let Some(arr) = tmeta.get("players").and_then(|v| v.as_array()) {
                    for p in arr {
                        if p.get("playerId").and_then(val_to_string).as_deref() == Some(pid.as_str()) {
                            aux_opt = p.get("auxScore").and_then(val_to_i64);
                        }
                    }
                }
            }
            if let Some(aux) = aux_opt {
                c.score_aux_checked += 1;
                if sb.cubes_placed as i64 == aux {
                    c.score_aux_exact += 1;
                } else if c.mismatches.len() < 30 {
                    c.mismatches.push(format!(
                        "[{tid} pid={pid}] score_aux mismatch core={} bga={aux}",
                        sb.cubes_placed
                    ));
                }
            }
        }
    }

    Ok(trace)
}

pub fn collect_replay_files(target: &str) -> Result<Vec<PathBuf>, String> {
    let path = Path::new(target);
    let mut files: Vec<PathBuf> = Vec::new();
    if path.is_file() {
        files.push(path.to_path_buf());
    } else if path.is_dir() {
        for entry in fs::read_dir(path)
            .map_err(|e| format!("failed to read directory {}: {e}", path.display()))?
        {
            let p = entry.map_err(|e| e.to_string())?.path();
            let fname = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if p.extension().and_then(|e| e.to_str()) == Some("json") && !fname.starts_with('_') {
                files.push(p);
            }
        }
        files.sort();
    } else {
        return Err(format!("replay path not found: {target}"));
    }

    if files.is_empty() {
        return Err(format!("no .json replay files found in {target}"));
    }
    Ok(files)
}

pub fn run_replay_parity(target: &str) -> Result<(), String> {
    let files = collect_replay_files(target)?;
    let mut c = ParityCounters::default();
    for f in &files {
        let _ = parse_and_step_replay(f, Some(&mut c), false)?;
    }

    println!("replay-parity summary ({} replays, {} player-boards):", c.replays, c.boards);
    println!("  possibleHexesByToken : {}/{}", c.token_hex_exact, c.token_hex_checks);
    println!("  placeAnimalCubeArgs  : {}/{}", c.cube_hex_exact, c.cube_hex_checks);
    println!("  canTakeAnimalCard    : {}/{}", c.draft_animal_exact, c.draft_animal_checks);
    println!("  canTakeSanctuaryCard : {}/{}", c.draft_sanc_exact, c.draft_sanc_checks);
    println!("  canPlaceSanctuaryCube: {}/{}", c.store_sanc_exact, c.store_sanc_checks);
    println!("  endScore (9-cat+tot) : {}/{}", c.score_boards_exact, c.score_boards_checked);
    println!("  score_aux tiebreaker : {}/{}", c.score_aux_exact, c.score_aux_checked);

    if !c.mismatches.is_empty() {
        for m in &c.mismatches {
            eprintln!("  MISMATCH: {m}");
        }
        return Err(format!(
            "replay-parity failed with {} mismatches",
            c.mismatches.len()
        ));
    }

    println!("replay-parity: OK (100.0% exact parity)");
    Ok(())
}
