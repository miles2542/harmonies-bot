use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use harmonies_core::endgame::solve_final_turn;
use harmonies_core::{
    coord_to_idx, get_card, Action, ActiveCard, BoardSide, Bot, Color, GameConfig, GameState,
    Phase, Rng, ScoreBreakdown, FIRST_SANCTUARY_CARD_ID, MAX_SANCTUARY_RIVER, NO_COLOR, NO_HOLE,
    NUM_COLORS, SIDE_A_HEX_COUNT, SIDE_B_HEX_COUNT, SIDE_C_HEX_COUNT, SIDE_D_HEX_COUNT,
};
use serde::Serialize;
use serde_json::Value;

use crate::replay_parity::collect_replay_files;
use crate::{instantiate_bot, parse_bot_spec, ParsedBotSpec};

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum MatchMode {
    FinalTurn,
    PairedDeals,
    Fork,
}

impl MatchMode {
    fn as_str(self) -> &'static str {
        match self {
            Self::FinalTurn => "final-turn",
            Self::PairedDeals => "paired-deals",
            Self::Fork => "fork",
        }
    }
}

#[derive(Clone, Debug)]
struct CardInst {
    type_arg: u8,
    is_spirit: bool,
    is_whisper: bool,
    is_sanctuary: bool,
}

#[derive(Clone, Debug)]
struct TurnSnapshot {
    turn_index: usize,
    player_idx: usize,
    state: GameState,
    tok_cursor: usize,
    card_cursor: usize,
    sanc_cursor: usize,
}

#[derive(Clone, Debug)]
struct ReplayEpisode {
    table_id: String,
    side: BoardSide,
    config: GameConfig,
    player_names: Vec<String>,
    player_elos: Vec<Option<f64>>,
    max_elo: Option<f64>,
    initial_state: GameState,
    token_draws: Vec<u8>,
    card_draws: Vec<u8>,
    sanc_draws: Vec<u8>,
    turn_snapshots: Vec<TurnSnapshot>,
    final_state: GameState,
    final_breakdowns: Vec<ScoreBreakdown>,
    winner_indices: Vec<usize>,
    total_turns: usize,
    pattern_hex_demand: [u32; 4],
}

#[derive(Clone, Debug)]
struct DealStream<'a> {
    tokens: &'a [u8],
    tok_pos: usize,
    cards: &'a [u8],
    card_pos: usize,
    sancs: &'a [u8],
    sanc_pos: usize,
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

fn val_to_f64(v: &Value) -> Option<f64> {
    if let Some(n) = v.as_f64() {
        Some(n)
    } else if let Some(s) = v.as_str() {
        s.parse::<f64>().ok()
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

fn parse_side_str(raw: &str) -> Result<BoardSide, String> {
    let ch = raw.chars().last().unwrap_or('A').to_ascii_uppercase();
    match ch {
        'A' => Ok(BoardSide::SideA),
        'B' => Ok(BoardSide::SideB),
        'C' => Ok(BoardSide::SideC),
        'D' => Ok(BoardSide::SideD),
        _ => Err(format!("unknown board side '{raw}' (expected A | B | C | D)")),
    }
}

fn side_hex_count(side: BoardSide) -> usize {
    match side {
        BoardSide::SideA => SIDE_A_HEX_COUNT,
        BoardSide::SideB => SIDE_B_HEX_COUNT,
        BoardSide::SideC => SIDE_C_HEX_COUNT,
        BoardSide::SideD => SIDE_D_HEX_COUNT,
    }
}

fn side_label(side: BoardSide) -> &'static str {
    match side {
        BoardSide::SideA => "A",
        BoardSide::SideB => "B",
        BoardSide::SideC => "C",
        BoardSide::SideD => "D",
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
    let ta_u8 = ta as u8;
    let is_spirit = obj.get("isSpirit").map(val_to_bool).unwrap_or(false)
        || (33..=42).contains(&ta_u8);
    let is_whisper = obj.get("isWhisper").map(val_to_bool).unwrap_or(false)
        || (53..=62).contains(&ta_u8);
    let is_sanctuary = obj.get("isSanctuary").map(val_to_bool).unwrap_or(false)
        || (63..=72).contains(&ta_u8);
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

fn clear_deck_card(st: &mut GameState, cid: u8) {
    if (1..=62).contains(&cid) {
        st.deck_mask &= !(1u64 << (cid - 1));
    } else if cid >= FIRST_SANCTUARY_CARD_ID {
        let bit = cid - FIRST_SANCTUARY_CARD_ID;
        if bit < 16 {
            st.sanctuary_deck_mask &= !(1u16 << bit);
        }
    }
}

fn extract_replay_episode(path: &Path) -> Result<ReplayEpisode, String> {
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

    let raw_side = meta
        .get("boardSide")
        .and_then(|v| v.as_str())
        .or_else(|| {
            gd.get("tableOptionsData")
                .and_then(|o| o.get("boardSide"))
                .and_then(|v| v.as_str())
        })
        .unwrap_or("A");
    let side = parse_side_str(raw_side)?;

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

    let mut player_names: Vec<String> = player_ids
        .iter()
        .map(|pid| {
            players_obj
                .get(pid)
                .and_then(|p| p.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or(pid)
                .to_string()
        })
        .collect();
    let mut player_elos: Vec<Option<f64>> = vec![None; pc as usize];
    if let Some(arr) = tmeta.get("players").and_then(|v| v.as_array()) {
        for p in arr {
            if let Some(pid) = p.get("playerId").and_then(val_to_string) {
                if let Some(&idx) = pid_to_idx.get(&pid) {
                    if let Some(name) = p.get("name").and_then(|v| v.as_str()) {
                        player_names[idx] = name.to_string();
                    }
                    let elo = p
                        .get("eloBefore")
                        .and_then(val_to_f64)
                        .or_else(|| p.get("eloAfter").and_then(val_to_f64))
                        .or_else(|| p.get("arenaBefore").and_then(val_to_f64))
                        .or_else(|| p.get("arenaAfter").and_then(val_to_f64));
                    player_elos[idx] = elo;
                }
            }
        }
    }
    let mut max_elo: Option<f64> = None;
    for &e in &player_elos {
        if let Some(v) = e {
            max_elo = Some(max_elo.map_or(v, |cur| cur.max(v)));
        }
    }
    if max_elo.is_none() {
        max_elo = meta
            .get("maxElo")
            .and_then(val_to_f64)
            .or_else(|| tmeta.get("maxElo").and_then(val_to_f64));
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

    let mut has_setup_holes = false;
    let mut has_setup_river = false;
    let mut has_setup_sriver = false;
    let mut has_setup_spirits = false;
    if let Some(first_data) = logs
        .first()
        .and_then(|e| e.get("data"))
        .and_then(|v| v.as_array())
    {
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

    if let Some(tocb) = gd.get("tokensOnCentralBoard") {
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
                    clear_deck_card(&mut st, ta as u8);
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
                    clear_deck_card(&mut st, ta as u8);
                }
            }
        }
    }
    if let Some(scards) = gd.get("spiritsCards").and_then(|v| v.as_object()) {
        for (pid, arr_v) in scards {
            if let Some(arr) = arr_v.as_array() {
                for c in arr {
                    register_card_inst(c, &mut card_instances);
                    if !has_setup_spirits {
                        if let (Some(&p_idx), Some(ta)) = (
                            pid_to_idx.get(pid),
                            c.get("type_arg").and_then(val_to_u64),
                        ) {
                            let opts_p = &mut st.players[p_idx].spirit_options;
                            if opts_p[0] == 0 {
                                opts_p[0] = ta as u8;
                            } else if opts_p[1] == 0 && opts_p[0] != ta as u8 {
                                opts_p[1] = ta as u8;
                            }
                        }
                    }
                }
            }
        }
    }

    let mut slot_inst_ids = [[0u64; 4]; 4];
    let mut cur_turn_pid: Option<String> = None;
    let mut turns_completed: u32 = 0;

    let mut initial_state: Option<GameState> = None;
    let mut token_draws: Vec<u8> = Vec::new();
    let mut card_draws: Vec<u8> = Vec::new();
    let mut sanc_draws: Vec<u8> = Vec::new();
    let mut turn_snapshots: Vec<TurnSnapshot> = Vec::new();
    let mut pattern_hex_demand = [0u32; 4];

    for (pkt_idx, pkt) in logs.iter().enumerate() {
        let Some(data) = pkt.get("data").and_then(|v| v.as_array()) else {
            continue;
        };
        let is_setup_pkt = pkt_idx == 0 && (has_setup_holes || has_setup_river || has_setup_sriver);

        for ev in data {
            let etype = ev.get("type").and_then(|v| v.as_str()).unwrap_or("");
            let args = ev.get("args").unwrap_or(&Value::Null);

            match etype {
                "holeEmptied" => {
                    if let Some(hole_1) = args.get("hole").and_then(val_to_u64) {
                        if let Some(arr) = args.get("tokens").and_then(|v| v.as_array()) {
                            if (1..=5).contains(&hole_1) {
                                let h_idx = (hole_1 - 1) as usize;
                                st.emptied_hole = h_idx as u8;
                                st.central_holes[h_idx] = [NO_COLOR; 3];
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
                    let pid = args
                        .get("player_id")
                        .and_then(val_to_string)
                        .unwrap_or_default();
                    let from_inst = args.get("fromArg").and_then(val_to_u64).unwrap_or(0);
                    if let Some(&p_idx) = pid_to_idx.get(&pid) {
                        if let Some(slot) =
                            slot_inst_ids[p_idx].iter().position(|&id| id == from_inst)
                        {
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
                                            if !is_setup_pkt && initial_state.is_some() {
                                                token_draws.push(c as u8);
                                            }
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
                                let ta_u8 = ta as u8;
                                let is_sanc =
                                    c.get("isSanctuary").map(val_to_bool).unwrap_or(false)
                                        || ta >= 63;
                                clear_deck_card(&mut st, ta_u8);
                                if is_sanc {
                                    if let Some(slot) =
                                        st.sanctuary_river.iter().position(|&x| x == 0)
                                    {
                                        st.sanctuary_river[slot] = ta_u8;
                                    }
                                    if !is_setup_pkt && initial_state.is_some() {
                                        sanc_draws.push(ta_u8);
                                    }
                                } else {
                                    if let Some(slot) = st.river.iter().position(|&x| x == 0) {
                                        st.river[slot] = ta_u8;
                                    }
                                    if !is_setup_pkt && initial_state.is_some() {
                                        card_draws.push(ta_u8);
                                    }
                                }
                            }
                        }
                    } else if mtype == "CARD" && mfrom == "DECK" && mto == "SANCTUARY_RIVER" {
                        for c in mats {
                            register_card_inst(c, &mut card_instances);
                            if let Some(ta) = c.get("type_arg").and_then(val_to_u64) {
                                let ta_u8 = ta as u8;
                                clear_deck_card(&mut st, ta_u8);
                                if let Some(slot) =
                                    st.sanctuary_river.iter().position(|&x| x == 0)
                                {
                                    st.sanctuary_river[slot] = ta_u8;
                                }
                                if !is_setup_pkt && initial_state.is_some() {
                                    sanc_draws.push(ta_u8);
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
                                    if initial_state.is_none() {
                                        let mut init = st;
                                        init.starting_player = p_idx as u8;
                                        init.active_player = p_idx as u8;
                                        init.phase = Phase::ChooseSpirit;
                                        init.round = 1;
                                        initial_state = Some(init);
                                    }
                                    st.players[p_idx].spirit_card = inst.type_arg;
                                    st.players[p_idx].spirit_settled = false;
                                } else if inst.is_sanctuary {
                                    if let Some(sslot) = st
                                        .sanctuary_river
                                        .iter()
                                        .position(|&x| x == inst.type_arg)
                                    {
                                        st.sanctuary_river[sslot] = 0;
                                    }
                                    st.drafted_sanctuary_this_turn = true;
                                } else {
                                    if let Some(rslot) =
                                        st.river.iter().position(|&x| x == inst.type_arg)
                                    {
                                        st.river[rslot] = 0;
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
                                            def.point_locations[(def.point_len - 1) as usize]
                                                as u16;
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
                                let loc =
                                    tok.get("location").and_then(|v| v.as_str()).unwrap_or("");
                                let Some((_, col, row)) = parse_cell_id(loc) else {
                                    continue;
                                };
                                let Some(hex) = coord_to_idx(side, col, row) else {
                                    continue;
                                };
                                let Some(ta) = tok.get("type_arg").and_then(val_to_u64) else {
                                    continue;
                                };
                                let Some(color) = Color::from_bga_type_arg(ta as u8) else {
                                    continue;
                                };
                                let held_sanc = st.players[p_idx].held_sanctuary_mask();
                                let _ = st.players[p_idx]
                                    .board
                                    .place_token_with_sanctuaries(hex, color, held_sanc);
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
                                let loc =
                                    cb.get("location").and_then(|v| v.as_str()).unwrap_or("");
                                let ctype = cb.get("type_arg").and_then(val_to_u64).unwrap_or(1);
                                let Some((_, col, row)) = parse_cell_id(loc) else {
                                    continue;
                                };
                                let Some(hex) = coord_to_idx(side, col, row) else {
                                    continue;
                                };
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
                                    pattern_hex_demand[p_idx] += def.pattern_len as u32;
                                    if ac.remaining_cubes > 0 {
                                        ac.remaining_cubes -= 1;
                                    }
                                    if ac.remaining_cubes == 0 {
                                        if def.is_spirit {
                                            st.players[p_idx].spirit_settled = true;
                                        } else if !def.is_whisper
                                            && !def.is_sanctuary
                                            && def.point_len > 0
                                        {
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
                "gameStateChange" => {
                    let gs_id = args.get("id").and_then(val_to_u64).unwrap_or(0);
                    if gs_id == 80 {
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
                        st.emptied_hole = NO_HOLE;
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
                    let Some(&p_idx) = pid_to_idx.get(&active_pid) else {
                        continue;
                    };
                    let is_new_turn = cur_turn_pid.as_deref() != Some(active_pid.as_str());
                    if is_new_turn {
                        st.picked_group = false;
                        st.emptied_hole = NO_HOLE;
                        st.hand_tokens = [0; 6];
                        st.drafted_this_turn = false;
                        st.drafted_sanctuary_this_turn = false;
                        cur_turn_pid = Some(active_pid);
                    }
                    st.active_player = p_idx as u8;
                    st.phase = Phase::TurnPlay;

                    if let Some(gargs) = args.get("args").and_then(|v| v.as_object()) {
                        if let Some(tocb) = gargs.get("tokensOnCentralBoard") {
                            if !st.picked_group {
                                populate_central_holes_from_value(tocb, &mut st, false);
                            }
                        }
                    }

                    if initial_state.is_none() {
                        let mut init = st;
                        init.starting_player = p_idx as u8;
                        init.active_player = p_idx as u8;
                        init.phase = if cfg.nature_spirit && init.players[p_idx].spirit_card == 0 {
                            Phase::ChooseSpirit
                        } else {
                            Phase::TurnPlay
                        };
                        init.round = 1;
                        initial_state = Some(init);
                    }
                    if st.starting_player != initial_state.unwrap().starting_player {
                        st.starting_player = initial_state.unwrap().starting_player;
                    }

                    if is_new_turn && !st.picked_group {
                        turn_snapshots.push(TurnSnapshot {
                            turn_index: turn_snapshots.len(),
                            player_idx: p_idx,
                            state: st,
                            tok_cursor: token_draws.len(),
                            card_cursor: card_draws.len(),
                            sanc_cursor: sanc_draws.len(),
                        });
                    }
                }
                _ => {}
            }
        }
    }

    let initial_state = initial_state.unwrap_or(st);
    let mut final_breakdowns = Vec::with_capacity(pc as usize);
    let mut best_key = (0u16, 0u8);
    for p_idx in 0..(pc as usize) {
        let sb = st.score_player(p_idx);
        let k = (sb.total, sb.cubes_placed);
        if k > best_key {
            best_key = k;
        }
        final_breakdowns.push(sb);
    }
    let mut winner_indices = Vec::new();
    for (p_idx, sb) in final_breakdowns.iter().enumerate() {
        if (sb.total, sb.cubes_placed) == best_key {
            winner_indices.push(p_idx);
        }
    }

    Ok(ReplayEpisode {
        table_id: tid,
        side,
        config: cfg,
        player_names,
        player_elos,
        max_elo,
        initial_state,
        token_draws,
        card_draws,
        sanc_draws,
        turn_snapshots,
        final_state: st,
        final_breakdowns,
        winner_indices,
        total_turns: turns_completed as usize,
        pattern_hex_demand,
    })
}

fn apply_deal_refill(state: &mut GameState, stream: &mut DealStream<'_>, fallback_rng: &mut Rng) {
    debug_assert_eq!(state.phase, Phase::AwaitingRefill);
    let tok_start = stream.tok_pos;
    let card_start = stream.card_pos;
    let sanc_start = stream.sanc_pos;

    // Advance stream cursors by the exact number of entries `apply_crn_refill` will scan.
    let needed_tokens: usize = if state.is_solo() {
        3 * harmonies_core::SOLO_HOLES
    } else if state.emptied_hole != NO_HOLE {
        3
    } else {
        0
    };
    let mut bag_sim = state.bag;
    let mut drawn_toks = 0usize;
    while drawn_toks < needed_tokens && stream.tok_pos < stream.tokens.len() {
        let c = stream.tokens[stream.tok_pos] as usize;
        stream.tok_pos += 1;
        if c < NUM_COLORS && bag_sim[c] > 0 {
            bag_sim[c] -= 1;
            drawn_toks += 1;
        }
    }

    let nr = state.config.num_river();
    let needed_cards = (0..nr).filter(|&r| state.river[r] == 0).count();
    let mut deck_sim = state.deck_mask;
    let mut drawn_cards = 0usize;
    while drawn_cards < needed_cards && stream.card_pos < stream.cards.len() {
        let cid = stream.cards[stream.card_pos];
        stream.card_pos += 1;
        if (1..=62).contains(&cid) {
            let bit = 1u64 << (cid - 1);
            if (deck_sim & bit) != 0 {
                deck_sim &= !bit;
                drawn_cards += 1;
            }
        }
    }

    if state.config.sanctuaries {
        let needed_sancs = (0..MAX_SANCTUARY_RIVER)
            .filter(|&s| state.sanctuary_river[s] == 0)
            .count();
        let mut sanc_sim = state.sanctuary_deck_mask;
        let mut drawn_sancs = 0usize;
        while drawn_sancs < needed_sancs && stream.sanc_pos < stream.sancs.len() {
            let cid = stream.sancs[stream.sanc_pos];
            stream.sanc_pos += 1;
            if cid >= FIRST_SANCTUARY_CARD_ID {
                let bit = 1u16 << (cid - FIRST_SANCTUARY_CARD_ID);
                if (sanc_sim & bit) != 0 {
                    sanc_sim &= !bit;
                    drawn_sancs += 1;
                }
            }
        }
    }

    state.apply_crn_refill(
        &stream.tokens[tok_start..],
        &stream.cards[card_start..],
        &stream.sancs[sanc_start..],
        fallback_rng,
    );
}

fn play_episode_from_state(
    mut state: GameState,
    mut stream: DealStream<'_>,
    hero_spec: &ParsedBotSpec,
    opp_spec: Option<&ParsedBotSpec>,
    hero_seat: usize,
    seed: u64,
    initial_turns: usize,
    initial_pattern_demand: [u32; 4],
) -> (GameState, usize, [u32; 4]) {
    let pc = state.config.num_players as usize;
    let mut bots = Vec::with_capacity(pc);
    for seat in 0..pc {
        let spec = if seat == hero_seat {
            hero_spec
        } else {
            opp_spec.unwrap_or(hero_spec)
        };
        bots.push(instantiate_bot(spec));
    }
    let mut rng = Rng::new(seed);
    let mut turns = initial_turns;
    let mut pattern_demand = initial_pattern_demand;
    let mut guard = 0usize;

    while state.phase != Phase::GameOver && guard < 2000 {
        guard += 1;
        match state.phase {
            Phase::AwaitingRefill => {
                turns += 1;
                apply_deal_refill(&mut state, &mut stream, &mut rng);
            }
            Phase::ChooseSpirit | Phase::TurnPlay => {
                let ap = state.active_player as usize;
                let action_code = bots[ap].select_action(&state, &mut rng);
                if let Some(Action::SettleCube { slot, .. }) = Action::decode(action_code) {
                    let cid = state.players[ap].active_cards[slot as usize].card_id;
                    if cid != 0 {
                        pattern_demand[ap] += get_card(cid).pattern_len as u32;
                    }
                }
                state.apply_action(action_code);
            }
            Phase::GameOver => break,
        }
    }

    (state, turns, pattern_demand)
}

fn play_single_turn_with_bot(
    mut state: GameState,
    bot_spec: &ParsedBotSpec,
    seed: u64,
) -> ScoreBreakdown {
    let hero = state.active_player as usize;
    let mut bot = instantiate_bot(bot_spec);
    let mut rng = Rng::new(seed);
    let mut guard = 0usize;
    while state.phase == Phase::TurnPlay && state.active_player as usize == hero && guard < 64 {
        guard += 1;
        let a = bot.select_action(&state, &mut rng);
        state.apply_action(a);
    }
    state.score_player(hero)
}

fn worker_thread_count() -> usize {
    if let Ok(raw) = std::env::var("RAYON_NUM_THREADS") {
        if let Ok(n) = raw.trim().parse::<usize>() {
            return n.clamp(1, 64);
        }
    }
    std::thread::available_parallelism()
        .map(|n| n.get().min(4))
        .unwrap_or(1)
        .max(1)
}

fn load_manifest_split(manifest_path: &str, split_name: &str) -> Result<HashSet<String>, String> {
    let raw = fs::read_to_string(manifest_path)
        .map_err(|e| format!("failed to read manifest '{manifest_path}': {e}"))?;
    let root: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("invalid manifest JSON '{manifest_path}': {e}"))?;
    let arr = root
        .get("splits")
        .and_then(|s| s.get(split_name))
        .and_then(|v| v.as_array())
        .ok_or_else(|| {
            format!("split '{split_name}' not found under 'splits' in '{manifest_path}'")
        })?;
    let mut ids = HashSet::with_capacity(arr.len());
    for v in arr {
        if let Some(s) = val_to_string(v) {
            ids.insert(s);
        }
    }
    Ok(ids)
}

#[derive(Clone, Debug, Serialize)]
struct FinalTurnBoardAudit {
    table_id: String,
    player_idx: usize,
    player_name: String,
    player_elo: Option<f64>,
    is_winner: bool,
    turns_after_hero: usize,
    last_round_already_triggered: bool,
    human_score: u16,
    human_cubes: u8,
    solver_score: u16,
    solver_cubes: u8,
    point_lift: i32,
    cube_lift: i32,
    matched_or_beaten: bool,
    strictly_better: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    hero_score: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hero_cubes: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    hero_point_lift: Option<i32>,
}

#[derive(Clone, Debug, Serialize)]
struct FinalTurnSubsetSummary {
    boards: usize,
    matched_or_beaten_pct: f64,
    strictly_better_pct: f64,
    human_mean_score: f64,
    solver_mean_score: f64,
    mean_point_lift: f64,
    mean_cube_lift: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    hero_mean_point_lift: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
struct FinalTurnReport {
    mode: String,
    replays_scanned: usize,
    replays_eligible: usize,
    filters: FilterSummary,
    all_boards: FinalTurnSubsetSummary,
    winners_only: FinalTurnSubsetSummary,
    top_5_human_misses: Vec<FinalTurnBoardAudit>,
    elapsed_sec: f64,
}

#[derive(Clone, Debug, Serialize)]
struct FilterSummary {
    manifest: Option<String>,
    split: Option<String>,
    min_elo: Option<f64>,
    side: Option<String>,
    players: Option<u8>,
    limit: Option<usize>,
}

#[derive(Clone, Debug)]
struct BoardMetricSample {
    total: u16,
    landscape: u16,
    animals: u16,
    cubes: u8,
    habitat_reuse_ratio: f64,
    is_winner: bool,
    total_turns: usize,
}

#[derive(Clone, Debug, Serialize)]
struct LengthBucketSummary {
    games: usize,
    boards: usize,
    losers_mean: f64,
    median: f64,
    all_boards_mean: f64,
    winners_mean: f64,
}

#[derive(Clone, Debug, Serialize)]
struct LengthStratification {
    le_18t: LengthBucketSummary,
    eq_20t: LengthBucketSummary,
    ge_22t: LengthBucketSummary,
}

#[derive(Clone, Debug, Serialize)]
struct DistributionSummary {
    games: usize,
    boards: usize,
    losers_mean: f64,
    p10: f64,
    p25: f64,
    median: f64,
    all_boards_mean: f64,
    winners_mean: f64,
    p90: f64,
    max: u16,
    landscape_mean: f64,
    animals_mean: f64,
    cubes_mean: f64,
    pts_per_cube: f64,
    habitat_reuse_ratio: f64,
    by_game_length: LengthStratification,
}

#[derive(Clone, Debug, Serialize)]
struct PairedDealsReport {
    mode: String,
    hero: String,
    opp: String,
    replays_scanned: usize,
    replays_eligible: usize,
    filters: FilterSummary,
    hero_boards: DistributionSummary,
    all_bot_boards: DistributionSummary,
    bga_human_boards: DistributionSummary,
    hero_win_rate: f64,
    elapsed_sec: f64,
}

#[derive(Clone, Debug, Serialize)]
struct ForkReport {
    mode: String,
    hero: String,
    opp: String,
    fork_turn: usize,
    replays_scanned: usize,
    replays_eligible: usize,
    replays_forked: usize,
    forks_played: usize,
    filters: FilterSummary,
    overall_win_rate: f64,
    tied_or_trailing_forks: usize,
    tied_or_trailing_win_rate: f64,
    strictly_trailing_forks: usize,
    strictly_trailing_win_rate: f64,
    hero_mean_score: f64,
    human_winner_mean_score: f64,
    mean_lift_vs_human_winner: f64,
    mean_lift_vs_own_human: f64,
    elapsed_sec: f64,
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let idx = p.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = idx.floor() as usize;
    let hi = idx.ceil() as usize;
    let frac = idx - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

fn summarize_bucket(samples: &[&BoardMetricSample], games: usize) -> LengthBucketSummary {
    if samples.is_empty() {
        return LengthBucketSummary {
            games: 0,
            boards: 0,
            losers_mean: 0.0,
            median: 0.0,
            all_boards_mean: 0.0,
            winners_mean: 0.0,
        };
    }
    let mut totals: Vec<f64> = samples.iter().map(|s| s.total as f64).collect();
    totals.sort_by(|a, b| a.total_cmp(b));
    let winners: Vec<f64> = samples
        .iter()
        .filter(|s| s.is_winner)
        .map(|s| s.total as f64)
        .collect();
    let losers: Vec<f64> = samples
        .iter()
        .filter(|s| !s.is_winner)
        .map(|s| s.total as f64)
        .collect();
    let mean = |xs: &[f64]| {
        if xs.is_empty() {
            0.0
        } else {
            xs.iter().sum::<f64>() / xs.len() as f64
        }
    };
    LengthBucketSummary {
        games,
        boards: samples.len(),
        losers_mean: mean(&losers),
        median: percentile_sorted(&totals, 0.50),
        all_boards_mean: mean(&totals),
        winners_mean: mean(&winners),
    }
}

fn summarize_distribution(
    samples: &[BoardMetricSample],
    game_lengths: &[usize],
) -> DistributionSummary {
    let n = samples.len();
    if n == 0 {
        let empty = LengthBucketSummary {
            games: 0,
            boards: 0,
            losers_mean: 0.0,
            median: 0.0,
            all_boards_mean: 0.0,
            winners_mean: 0.0,
        };
        return DistributionSummary {
            games: 0,
            boards: 0,
            losers_mean: 0.0,
            p10: 0.0,
            p25: 0.0,
            median: 0.0,
            all_boards_mean: 0.0,
            winners_mean: 0.0,
            p90: 0.0,
            max: 0,
            landscape_mean: 0.0,
            animals_mean: 0.0,
            cubes_mean: 0.0,
            pts_per_cube: 0.0,
            habitat_reuse_ratio: 0.0,
            by_game_length: LengthStratification {
                le_18t: empty.clone(),
                eq_20t: empty.clone(),
                ge_22t: empty,
            },
        };
    }

    let mut totals: Vec<f64> = samples.iter().map(|s| s.total as f64).collect();
    totals.sort_by(|a, b| a.total_cmp(b));
    let winners: Vec<f64> = samples
        .iter()
        .filter(|s| s.is_winner)
        .map(|s| s.total as f64)
        .collect();
    let losers: Vec<f64> = samples
        .iter()
        .filter(|s| !s.is_winner)
        .map(|s| s.total as f64)
        .collect();
    let mean = |xs: &[f64]| {
        if xs.is_empty() {
            0.0
        } else {
            xs.iter().sum::<f64>() / xs.len() as f64
        }
    };

    let total_land: f64 = samples.iter().map(|s| s.landscape as f64).sum();
    let total_anim: f64 = samples.iter().map(|s| s.animals as f64).sum();
    let total_cubes: f64 = samples.iter().map(|s| s.cubes as f64).sum();
    let total_reuse: f64 = samples.iter().map(|s| s.habitat_reuse_ratio).sum();

    let le_18: Vec<&BoardMetricSample> = samples.iter().filter(|s| s.total_turns <= 18).collect();
    let eq_20: Vec<&BoardMetricSample> = samples
        .iter()
        .filter(|s| (19..=21).contains(&s.total_turns))
        .collect();
    let ge_22: Vec<&BoardMetricSample> = samples.iter().filter(|s| s.total_turns >= 22).collect();

    let g_le_18 = game_lengths.iter().filter(|&&t| t <= 18).count();
    let g_eq_20 = game_lengths.iter().filter(|&&t| (19..=21).contains(&t)).count();
    let g_ge_22 = game_lengths.iter().filter(|&&t| t >= 22).count();

    DistributionSummary {
        games: game_lengths.len(),
        boards: n,
        losers_mean: mean(&losers),
        p10: percentile_sorted(&totals, 0.10),
        p25: percentile_sorted(&totals, 0.25),
        median: percentile_sorted(&totals, 0.50),
        all_boards_mean: mean(&totals),
        winners_mean: mean(&winners),
        p90: percentile_sorted(&totals, 0.90),
        max: samples.iter().map(|s| s.total).max().unwrap_or(0),
        landscape_mean: total_land / n as f64,
        animals_mean: total_anim / n as f64,
        cubes_mean: total_cubes / n as f64,
        pts_per_cube: if total_cubes > 0.0 {
            total_anim / total_cubes
        } else {
            0.0
        },
        habitat_reuse_ratio: total_reuse / n as f64,
        by_game_length: LengthStratification {
            le_18t: summarize_bucket(&le_18, g_le_18),
            eq_20t: summarize_bucket(&eq_20, g_eq_20),
            ge_22t: summarize_bucket(&ge_22, g_ge_22),
        },
    }
}

fn board_sample_from_state(
    state: &GameState,
    p_idx: usize,
    is_winner: bool,
    total_turns: usize,
    pattern_hex_demand: u32,
) -> BoardMetricSample {
    let sb = state.score_player(p_idx);
    let landscape = sb.trees + sb.mountains + sb.fields + sb.buildings + sb.water;
    let animals = sb.animals + sb.spirit + sb.whispers + sb.sanctuaries;
    let total_hexes = side_hex_count(state.config.side);
    let occupied = total_hexes.saturating_sub(state.players[p_idx].board.empty_count() as usize);
    let habitat_reuse_ratio = if occupied > 0 {
        pattern_hex_demand as f64 / occupied as f64
    } else {
        0.0
    };
    BoardMetricSample {
        total: sb.total,
        landscape,
        animals,
        cubes: sb.cubes_placed,
        habitat_reuse_ratio,
        is_winner,
        total_turns,
    }
}

fn summarize_final_turn_subset(audits: &[&FinalTurnBoardAudit]) -> FinalTurnSubsetSummary {
    let n = audits.len();
    if n == 0 {
        return FinalTurnSubsetSummary {
            boards: 0,
            matched_or_beaten_pct: 0.0,
            strictly_better_pct: 0.0,
            human_mean_score: 0.0,
            solver_mean_score: 0.0,
            mean_point_lift: 0.0,
            mean_cube_lift: 0.0,
            hero_mean_point_lift: None,
        };
    }
    let matched = audits.iter().filter(|a| a.matched_or_beaten).count();
    let better = audits.iter().filter(|a| a.strictly_better).count();
    let human_sum: f64 = audits.iter().map(|a| a.human_score as f64).sum();
    let solver_sum: f64 = audits.iter().map(|a| a.solver_score as f64).sum();
    let pt_lift: f64 = audits.iter().map(|a| a.point_lift as f64).sum();
    let cb_lift: f64 = audits.iter().map(|a| a.cube_lift as f64).sum();
    let hero_lifts: Vec<f64> = audits
        .iter()
        .filter_map(|a| a.hero_point_lift.map(|v| v as f64))
        .collect();
    let hero_mean_point_lift = if hero_lifts.is_empty() {
        None
    } else {
        Some(hero_lifts.iter().sum::<f64>() / hero_lifts.len() as f64)
    };
    FinalTurnSubsetSummary {
        boards: n,
        matched_or_beaten_pct: 100.0 * matched as f64 / n as f64,
        strictly_better_pct: 100.0 * better as f64 / n as f64,
        human_mean_score: human_sum / n as f64,
        solver_mean_score: solver_sum / n as f64,
        mean_point_lift: pt_lift / n as f64,
        mean_cube_lift: cb_lift / n as f64,
        hero_mean_point_lift,
    }
}

fn run_protocol_final_turn(
    episodes: &[ReplayEpisode],
    replays_scanned: usize,
    filters: FilterSummary,
    hero_spec: Option<&ParsedBotSpec>,
    max_nodes: u32,
    seed: u64,
    threads: usize,
) -> FinalTurnReport {
    let t0 = Instant::now();
    let next_idx = AtomicUsize::new(0);
    let mut per_thread_results: Vec<Vec<FinalTurnBoardAudit>> = vec![Vec::new(); threads];

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for (tid, slot) in per_thread_results.iter_mut().enumerate() {
            let next_ref = &next_idx;
            handles.push(scope.spawn(move || {
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= episodes.len() {
                        break;
                    }
                    let ep = &episodes[idx];
                    let pc = ep.config.num_players as usize;
                    for p_idx in 0..pc {
                        let Some(snap) = ep
                            .turn_snapshots
                            .iter()
                            .rev()
                            .find(|s| s.player_idx == p_idx)
                        else {
                            continue;
                        };
                        let human_sb = ep.final_breakdowns[p_idx];
                        let is_winner = ep.winner_indices.contains(&p_idx);
                        let turns_after_hero = ep.total_turns.saturating_sub(1 + snap.turn_index);
                        let require_close = !snap.state.last_round_triggered
                            && turns_after_hero > 0
                            && ep.final_state.players[p_idx].board.empty_count() <= 2;
                        let mut solved = solve_final_turn(&snap.state, 8, max_nodes, require_close);
                        if solved.is_empty() && require_close {
                            solved = solve_final_turn(&snap.state, 8, max_nodes, false);
                        }
                        let (solver_score, solver_cubes) = match solved.first() {
                            Some(best) => (best.total, best.cubes),
                            None => (human_sb.total, human_sb.cubes_placed),
                        };
                        let point_lift = solver_score as i32 - human_sb.total as i32;
                        let cube_lift = solver_cubes as i32 - human_sb.cubes_placed as i32;
                        let matched_or_beaten =
                            (solver_score, solver_cubes) >= (human_sb.total, human_sb.cubes_placed);
                        let strictly_better =
                            (solver_score, solver_cubes) > (human_sb.total, human_sb.cubes_placed);

                        let (hero_score, hero_cubes, hero_point_lift) = match hero_spec {
                            Some(spec) => {
                                let sb = play_single_turn_with_bot(
                                    snap.state,
                                    spec,
                                    seed.wrapping_add((idx as u64) * 31 + p_idx as u64 + tid as u64),
                                );
                                (
                                    Some(sb.total),
                                    Some(sb.cubes_placed),
                                    Some(sb.total as i32 - human_sb.total as i32),
                                )
                            }
                            None => (None, None, None),
                        };

                        slot.push(FinalTurnBoardAudit {
                            table_id: ep.table_id.clone(),
                            player_idx: p_idx,
                            player_name: ep.player_names[p_idx].clone(),
                            player_elo: ep.player_elos[p_idx],
                            is_winner,
                            turns_after_hero,
                            last_round_already_triggered: snap.state.last_round_triggered,
                            human_score: human_sb.total,
                            human_cubes: human_sb.cubes_placed,
                            solver_score,
                            solver_cubes,
                            point_lift,
                            cube_lift,
                            matched_or_beaten,
                            strictly_better,
                            hero_score,
                            hero_cubes,
                            hero_point_lift,
                        });
                    }
                }
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    });

    let mut all: Vec<FinalTurnBoardAudit> = per_thread_results.into_iter().flatten().collect();
    all.sort_by(|a, b| {
        (b.point_lift, b.cube_lift, b.solver_score)
            .cmp(&(a.point_lift, a.cube_lift, a.solver_score))
            .then_with(|| a.table_id.cmp(&b.table_id))
    });

    let all_refs: Vec<&FinalTurnBoardAudit> = all.iter().collect();
    let winner_refs: Vec<&FinalTurnBoardAudit> = all.iter().filter(|a| a.is_winner).collect();
    let all_summary = summarize_final_turn_subset(&all_refs);
    let winner_summary = summarize_final_turn_subset(&winner_refs);
    let top_5 = all.into_iter().take(5).collect();

    FinalTurnReport {
        mode: MatchMode::FinalTurn.as_str().to_string(),
        replays_scanned,
        replays_eligible: episodes.len(),
        filters,
        all_boards: all_summary,
        winners_only: winner_summary,
        top_5_human_misses: top_5,
        elapsed_sec: t0.elapsed().as_secs_f64(),
    }
}

fn run_protocol_paired_deals(
    episodes: &[ReplayEpisode],
    replays_scanned: usize,
    filters: FilterSummary,
    hero_label: String,
    opp_label: String,
    hero_spec: &ParsedBotSpec,
    opp_spec: Option<&ParsedBotSpec>,
    seed: u64,
    threads: usize,
) -> PairedDealsReport {
    let t0 = Instant::now();
    let next_idx = AtomicUsize::new(0);

    struct ThreadAcc {
        hero_samples: Vec<BoardMetricSample>,
        all_bot_samples: Vec<BoardMetricSample>,
        bot_game_lengths: Vec<usize>,
        hero_win_credits: f64,
        hero_games: usize,
    }
    let mut accs: Vec<ThreadAcc> = (0..threads)
        .map(|_| ThreadAcc {
            hero_samples: Vec::new(),
            all_bot_samples: Vec::new(),
            bot_game_lengths: Vec::new(),
            hero_win_credits: 0.0,
            hero_games: 0,
        })
        .collect();

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for acc in &mut accs {
            let next_ref = &next_idx;
            handles.push(scope.spawn(move || {
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= episodes.len() {
                        break;
                    }
                    let ep = &episodes[idx];
                    let pc = ep.config.num_players as usize;
                    for hero_seat in 0..pc {
                        let stream = DealStream {
                            tokens: &ep.token_draws,
                            tok_pos: 0,
                            cards: &ep.card_draws,
                            card_pos: 0,
                            sancs: &ep.sanc_draws,
                            sanc_pos: 0,
                        };
                        let gseed = seed.wrapping_add((idx as u64) * 1009 + hero_seat as u64 * 37);
                        let (end_st, turns, pat_demand) = play_episode_from_state(
                            ep.initial_state,
                            stream,
                            hero_spec,
                            opp_spec,
                            hero_seat,
                            gseed,
                            0,
                            [0; 4],
                        );
                        let mut best_key = (0u16, 0u8);
                        let mut keys = [(0u16, 0u8); 4];
                        for p in 0..pc {
                            let sb = end_st.score_player(p);
                            keys[p] = (sb.total, sb.cubes_placed);
                            if keys[p] > best_key {
                                best_key = keys[p];
                            }
                        }
                        let n_winners = (0..pc).filter(|&p| keys[p] == best_key).count().max(1);
                        if keys[hero_seat] == best_key {
                            acc.hero_win_credits += 1.0 / n_winners as f64;
                        }
                        acc.hero_games += 1;
                        acc.bot_game_lengths.push(turns);
                        for p in 0..pc {
                            let sample = board_sample_from_state(
                                &end_st,
                                p,
                                keys[p] == best_key,
                                turns,
                                pat_demand[p],
                            );
                            if p == hero_seat {
                                acc.hero_samples.push(sample.clone());
                            }
                            acc.all_bot_samples.push(sample);
                        }
                    }
                }
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    });

    let mut hero_samples = Vec::new();
    let mut all_bot_samples = Vec::new();
    let mut bot_game_lengths = Vec::new();
    let mut hero_win_credits = 0.0;
    let mut hero_games = 0usize;
    for a in accs {
        hero_samples.extend(a.hero_samples);
        all_bot_samples.extend(a.all_bot_samples);
        bot_game_lengths.extend(a.bot_game_lengths);
        hero_win_credits += a.hero_win_credits;
        hero_games += a.hero_games;
    }

    let mut human_samples = Vec::new();
    let mut human_game_lengths = Vec::new();
    for ep in episodes {
        let pc = ep.config.num_players as usize;
        human_game_lengths.push(ep.total_turns);
        for p in 0..pc {
            human_samples.push(board_sample_from_state(
                &ep.final_state,
                p,
                ep.winner_indices.contains(&p),
                ep.total_turns,
                ep.pattern_hex_demand[p],
            ));
        }
    }

    PairedDealsReport {
        mode: MatchMode::PairedDeals.as_str().to_string(),
        hero: hero_label,
        opp: opp_label,
        replays_scanned,
        replays_eligible: episodes.len(),
        filters,
        hero_boards: summarize_distribution(&hero_samples, &bot_game_lengths),
        all_bot_boards: summarize_distribution(&all_bot_samples, &bot_game_lengths),
        bga_human_boards: summarize_distribution(&human_samples, &human_game_lengths),
        hero_win_rate: if hero_games > 0 {
            hero_win_credits / hero_games as f64
        } else {
            0.0
        },
        elapsed_sec: t0.elapsed().as_secs_f64(),
    }
}

fn run_protocol_fork(
    episodes: &[ReplayEpisode],
    replays_scanned: usize,
    filters: FilterSummary,
    hero_label: String,
    opp_label: String,
    hero_spec: &ParsedBotSpec,
    opp_spec: Option<&ParsedBotSpec>,
    fork_turn: usize,
    seed: u64,
    threads: usize,
) -> ForkReport {
    let t0 = Instant::now();
    let forkable: Vec<&ReplayEpisode> = episodes
        .iter()
        .filter(|ep| ep.turn_snapshots.len() > fork_turn)
        .collect();
    let next_idx = AtomicUsize::new(0);

    #[derive(Default)]
    struct ForkAcc {
        forks_played: usize,
        win_credits: f64,
        tied_or_trailing_forks: usize,
        tied_or_trailing_wins: f64,
        strictly_trailing_forks: usize,
        strictly_trailing_wins: f64,
        hero_score_sum: f64,
        human_winner_score_sum: f64,
        own_human_score_sum: f64,
    }
    let mut accs: Vec<ForkAcc> = (0..threads).map(|_| ForkAcc::default()).collect();

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(threads);
        for acc in &mut accs {
            let next_ref = &next_idx;
            let forkable_ref = &forkable;
            handles.push(scope.spawn(move || {
                loop {
                    let idx = next_ref.fetch_add(1, Ordering::Relaxed);
                    if idx >= forkable_ref.len() {
                        break;
                    }
                    let ep = forkable_ref[idx];
                    let snap = &ep.turn_snapshots[fork_turn];
                    let pc = ep.config.num_players as usize;
                    let human_winner_score = ep
                        .winner_indices
                        .first()
                        .map(|&w| ep.final_breakdowns[w].total)
                        .unwrap_or(0);

                    let mut mid_scores = [0u16; 4];
                    for p in 0..pc {
                        mid_scores[p] = snap.state.score_player(p).total;
                    }

                    for hero_seat in 0..pc {
                        let max_opp_mid = (0..pc)
                            .filter(|&p| p != hero_seat)
                            .map(|p| mid_scores[p])
                            .max()
                            .unwrap_or(0);
                        let tied_or_trailing = mid_scores[hero_seat] <= max_opp_mid;
                        let strictly_trailing = mid_scores[hero_seat] < max_opp_mid;

                        let stream = DealStream {
                            tokens: &ep.token_draws,
                            tok_pos: snap.tok_cursor,
                            cards: &ep.card_draws,
                            card_pos: snap.card_cursor,
                            sancs: &ep.sanc_draws,
                            sanc_pos: snap.sanc_cursor,
                        };
                        let gseed = seed.wrapping_add((idx as u64) * 2027 + hero_seat as u64 * 53);
                        let (end_st, _, _) = play_episode_from_state(
                            snap.state,
                            stream,
                            hero_spec,
                            opp_spec,
                            hero_seat,
                            gseed,
                            fork_turn,
                            [0; 4],
                        );
                        let mut best_key = (0u16, 0u8);
                        let mut keys = [(0u16, 0u8); 4];
                        for p in 0..pc {
                            let sb = end_st.score_player(p);
                            keys[p] = (sb.total, sb.cubes_placed);
                            if keys[p] > best_key {
                                best_key = keys[p];
                            }
                        }
                        let n_winners = (0..pc).filter(|&p| keys[p] == best_key).count().max(1);
                        let win_credit = if keys[hero_seat] == best_key {
                            1.0 / n_winners as f64
                        } else {
                            0.0
                        };

                        acc.forks_played += 1;
                        acc.win_credits += win_credit;
                        if tied_or_trailing {
                            acc.tied_or_trailing_forks += 1;
                            acc.tied_or_trailing_wins += win_credit;
                        }
                        if strictly_trailing {
                            acc.strictly_trailing_forks += 1;
                            acc.strictly_trailing_wins += win_credit;
                        }
                        acc.hero_score_sum += keys[hero_seat].0 as f64;
                        acc.human_winner_score_sum += human_winner_score as f64;
                        acc.own_human_score_sum += ep.final_breakdowns[hero_seat].total as f64;
                    }
                }
            }));
        }
        for h in handles {
            let _ = h.join();
        }
    });

    let mut tot = ForkAcc::default();
    for a in accs {
        tot.forks_played += a.forks_played;
        tot.win_credits += a.win_credits;
        tot.tied_or_trailing_forks += a.tied_or_trailing_forks;
        tot.tied_or_trailing_wins += a.tied_or_trailing_wins;
        tot.strictly_trailing_forks += a.strictly_trailing_forks;
        tot.strictly_trailing_wins += a.strictly_trailing_wins;
        tot.hero_score_sum += a.hero_score_sum;
        tot.human_winner_score_sum += a.human_winner_score_sum;
        tot.own_human_score_sum += a.own_human_score_sum;
    }

    let n = tot.forks_played.max(1) as f64;
    let hero_mean = if tot.forks_played > 0 {
        tot.hero_score_sum / n
    } else {
        0.0
    };
    let hw_mean = if tot.forks_played > 0 {
        tot.human_winner_score_sum / n
    } else {
        0.0
    };
    let own_mean = if tot.forks_played > 0 {
        tot.own_human_score_sum / n
    } else {
        0.0
    };

    ForkReport {
        mode: MatchMode::Fork.as_str().to_string(),
        hero: hero_label,
        opp: opp_label,
        fork_turn,
        replays_scanned,
        replays_eligible: episodes.len(),
        replays_forked: forkable.len(),
        forks_played: tot.forks_played,
        filters,
        overall_win_rate: if tot.forks_played > 0 {
            tot.win_credits / n
        } else {
            0.0
        },
        tied_or_trailing_forks: tot.tied_or_trailing_forks,
        tied_or_trailing_win_rate: if tot.tied_or_trailing_forks > 0 {
            tot.tied_or_trailing_wins / tot.tied_or_trailing_forks as f64
        } else {
            0.0
        },
        strictly_trailing_forks: tot.strictly_trailing_forks,
        strictly_trailing_win_rate: if tot.strictly_trailing_forks > 0 {
            tot.strictly_trailing_wins / tot.strictly_trailing_forks as f64
        } else {
            0.0
        },
        hero_mean_score: hero_mean,
        human_winner_mean_score: hw_mean,
        mean_lift_vs_human_winner: hero_mean - hw_mean,
        mean_lift_vs_own_human: hero_mean - own_mean,
        elapsed_sec: t0.elapsed().as_secs_f64(),
    }
}

fn write_json_report<T: Serialize>(path: &str, report: &T) -> Result<(), String> {
    if let Some(parent) = Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create directory {}: {e}", parent.display()))?;
        }
    }
    let json = serde_json::to_string_pretty(report)
        .map_err(|e| format!("failed to serialize JSON report: {e}"))?;
    fs::write(path, json).map_err(|e| format!("failed to write '{path}': {e}"))
}

fn print_dist_row(label: &str, d: &DistributionSummary) {
    println!(
        "  {:<12} | n={:<4} | Losers={:6.2} | p10={:5.1} p25={:5.1} Med={:5.1} All={:6.2} Win={:6.2} p90={:5.1} Max={:<3} | Land={:5.1} Anim={:5.1} Cubes={:4.1} pts/c={:4.2} reuse={:4.2}",
        label,
        d.boards,
        d.losers_mean,
        d.p10,
        d.p25,
        d.median,
        d.all_boards_mean,
        d.winners_mean,
        d.p90,
        d.max,
        d.landscape_mean,
        d.animals_mean,
        d.cubes_mean,
        d.pts_per_cube,
        d.habitat_reuse_ratio
    );
    println!(
        "               | len <=18t: n={:<3} Los={:5.1} Med={:5.1} Win={:5.1} | 20t: n={:<3} Los={:5.1} Med={:5.1} Win={:5.1} | >=22t: n={:<3} Los={:5.1} Med={:5.1} Win={:5.1}",
        d.by_game_length.le_18t.boards,
        d.by_game_length.le_18t.losers_mean,
        d.by_game_length.le_18t.median,
        d.by_game_length.le_18t.winners_mean,
        d.by_game_length.eq_20t.boards,
        d.by_game_length.eq_20t.losers_mean,
        d.by_game_length.eq_20t.median,
        d.by_game_length.eq_20t.winners_mean,
        d.by_game_length.ge_22t.boards,
        d.by_game_length.ge_22t.losers_mean,
        d.by_game_length.ge_22t.median,
        d.by_game_length.ge_22t.winners_mean,
    );
}

pub fn run_human_match(args: &[String]) -> Result<(), String> {
    if args.is_empty() || args.iter().any(|a| a == "--help" || a == "-h") {
        println!("usage: harmonies-cli human-match <replays_dir> [options]");
        println!("  --mode <final-turn|paired-deals|fork>  Protocol to run (default: final-turn)");
        println!("  --fork-turn <T>                        Turn index for fork mode (default: 12)");
        println!("  --hero <bot_spec>                      Hero bot spec (optional in final-turn; default greedy in paired-deals/fork)");
        println!("  --opp <bot_spec>                       Opponent bot spec (default: mirror of --hero)");
        println!("  --manifest <splits.json>               Replay split manifest path");
        println!("  --split <name>                         Split name inside manifest (e.g. heldout_test)");
        println!("  --min-elo <E>                          Minimum max player Elo filter");
        println!("  --side <A|B|C|D>                       Board side filter");
        println!("  --players <N>                          Player count filter (1..=4)");
        println!("  --limit <N>                            Max eligible replays to process");
        println!("  --max-nodes <N>                        Exact final-turn solver node budget (default: 8000)");
        println!("  --seed <N>                             Deterministic PRNG seed (default: 2026)");
        println!("  --json-out <path>                      Write machine-readable JSON report");
        return Ok(());
    }

    let mut replays_target: Option<String> = None;
    let mut mode = MatchMode::FinalTurn;
    let mut fork_turn: usize = 12;
    let mut hero_raw: Option<String> = None;
    let mut opp_raw: Option<String> = None;
    let mut manifest_path: Option<String> = None;
    let mut split_name: Option<String> = None;
    let mut min_elo: Option<f64> = None;
    let mut side_filter: Option<BoardSide> = None;
    let mut players_filter: Option<u8> = None;
    let mut limit: Option<usize> = None;
    let mut max_nodes: u32 = 8000;
    let mut seed: u64 = 2026;
    let mut json_out: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                let v = args.get(i + 1).ok_or("missing value for --mode")?;
                mode = match v.as_str() {
                    "final-turn" => MatchMode::FinalTurn,
                    "paired-deals" => MatchMode::PairedDeals,
                    "fork" => MatchMode::Fork,
                    other => {
                        return Err(format!(
                            "invalid --mode '{other}' (expected final-turn | paired-deals | fork)"
                        ))
                    }
                };
                i += 2;
            }
            "--fork-turn" => {
                let v = args.get(i + 1).ok_or("missing value for --fork-turn")?;
                fork_turn = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --fork-turn '{v}'"))?;
                i += 2;
            }
            "--hero" => {
                hero_raw = Some(args.get(i + 1).ok_or("missing value for --hero")?.clone());
                i += 2;
            }
            "--opp" => {
                opp_raw = Some(args.get(i + 1).ok_or("missing value for --opp")?.clone());
                i += 2;
            }
            "--manifest" => {
                manifest_path = Some(
                    args.get(i + 1)
                        .ok_or("missing value for --manifest")?
                        .clone(),
                );
                i += 2;
            }
            "--split" => {
                split_name = Some(args.get(i + 1).ok_or("missing value for --split")?.clone());
                i += 2;
            }
            "--min-elo" => {
                let v = args.get(i + 1).ok_or("missing value for --min-elo")?;
                min_elo = Some(
                    v.parse::<f64>()
                        .map_err(|_| format!("invalid --min-elo '{v}'"))?,
                );
                i += 2;
            }
            "--side" => {
                let v = args.get(i + 1).ok_or("missing value for --side")?;
                side_filter = Some(parse_side_str(v)?);
                i += 2;
            }
            "--players" => {
                let v = args.get(i + 1).ok_or("missing value for --players")?;
                let n = v
                    .parse::<u8>()
                    .map_err(|_| format!("invalid --players '{v}'"))?;
                if !(1..=4).contains(&n) {
                    return Err(format!("--players must be in 1..=4 (got {n})"));
                }
                players_filter = Some(n);
                i += 2;
            }
            "--limit" => {
                let v = args.get(i + 1).ok_or("missing value for --limit")?;
                limit = Some(
                    v.parse::<usize>()
                        .map_err(|_| format!("invalid --limit '{v}'"))?,
                );
                i += 2;
            }
            "--max-nodes" => {
                let v = args.get(i + 1).ok_or("missing value for --max-nodes")?;
                max_nodes = v
                    .parse::<u32>()
                    .map_err(|_| format!("invalid --max-nodes '{v}'"))?;
                i += 2;
            }
            "--seed" => {
                let v = args.get(i + 1).ok_or("missing value for --seed")?;
                seed = v
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --seed '{v}'"))?;
                i += 2;
            }
            "--json-out" => {
                json_out = Some(
                    args.get(i + 1)
                        .ok_or("missing value for --json-out")?
                        .clone(),
                );
                i += 2;
            }
            other if !other.starts_with('-') && replays_target.is_none() => {
                replays_target = Some(other.to_string());
                i += 1;
            }
            other => return Err(format!("unknown argument '{other}' for human-match")),
        }
    }

    let replays_target =
        replays_target.ok_or("missing <replays_dir> argument for human-match")?;
    let split_ids: Option<HashSet<String>> = match (&manifest_path, &split_name) {
        (Some(m), Some(s)) => Some(load_manifest_split(m, s)?),
        (Some(_), None) => return Err("--manifest requires --split <name>".to_string()),
        (None, Some(_)) => return Err("--split requires --manifest <splits.json>".to_string()),
        (None, None) => None,
    };

    let files: Vec<PathBuf> = collect_replay_files(&replays_target)?;
    let replays_scanned = files.len();

    let mut episodes: Vec<ReplayEpisode> = Vec::new();
    for f in &files {
        let ep = match extract_replay_episode(f) {
            Ok(ep) => ep,
            Err(_) => continue,
        };
        if let Some(ref ids) = split_ids {
            if !ids.contains(&ep.table_id) {
                continue;
            }
        }
        if let Some(req_elo) = min_elo {
            if ep.max_elo.unwrap_or(0.0) < req_elo {
                continue;
            }
        }
        if let Some(req_side) = side_filter {
            if ep.side != req_side {
                continue;
            }
        }
        if let Some(req_players) = players_filter {
            if ep.config.num_players != req_players {
                continue;
            }
        }
        if ep.turn_snapshots.is_empty() {
            continue;
        }
        episodes.push(ep);
        if let Some(cap) = limit {
            if episodes.len() >= cap {
                break;
            }
        }
    }

    if episodes.is_empty() {
        return Err(format!(
            "no eligible replays matched filters (scanned {replays_scanned} files in '{replays_target}')"
        ));
    }

    let filters = FilterSummary {
        manifest: manifest_path,
        split: split_name,
        min_elo,
        side: side_filter.map(|s| side_label(s).to_string()),
        players: players_filter,
        limit,
    };
    let threads = worker_thread_count();

    match mode {
        MatchMode::FinalTurn => {
            let hero_spec = match &hero_raw {
                Some(s) => Some(parse_bot_spec(s)?),
                None => None,
            };
            let report = run_protocol_final_turn(
                &episodes,
                replays_scanned,
                filters,
                hero_spec.as_ref(),
                max_nodes,
                seed,
                threads,
            );
            println!(
                "human-match final-turn (eligible={}/{} replays, threads={}, {:.2}s):",
                report.replays_eligible, report.replays_scanned, threads, report.elapsed_sec
            );
            println!(
                "  All boards   (n={:<4}): matched/beaten={:5.1}% | strictly_better={:5.1}% | human={:6.2} solver={:6.2} | lift={:+.2} pts ({:+.2} cubes)",
                report.all_boards.boards,
                report.all_boards.matched_or_beaten_pct,
                report.all_boards.strictly_better_pct,
                report.all_boards.human_mean_score,
                report.all_boards.solver_mean_score,
                report.all_boards.mean_point_lift,
                report.all_boards.mean_cube_lift,
            );
            println!(
                "  Winners only (n={:<4}): matched/beaten={:5.1}% | strictly_better={:5.1}% | human={:6.2} solver={:6.2} | lift={:+.2} pts ({:+.2} cubes)",
                report.winners_only.boards,
                report.winners_only.matched_or_beaten_pct,
                report.winners_only.strictly_better_pct,
                report.winners_only.human_mean_score,
                report.winners_only.solver_mean_score,
                report.winners_only.mean_point_lift,
                report.winners_only.mean_cube_lift,
            );
            println!("  Top-5 human misses vs exact solver:");
            for (rank, m) in report.top_5_human_misses.iter().enumerate() {
                let elo_s = m
                    .player_elo
                    .map(|e| format!("{e:.0}"))
                    .unwrap_or_else(|| "?".to_string());
                println!(
                    "    #{}: table={} {} (elo={}, winner={}) human={} ({}c) -> solver={} ({}c) | {:+} pts ({:+}c)",
                    rank + 1,
                    m.table_id,
                    m.player_name,
                    elo_s,
                    m.is_winner,
                    m.human_score,
                    m.human_cubes,
                    m.solver_score,
                    m.solver_cubes,
                    m.point_lift,
                    m.cube_lift,
                );
            }
            if let Some(ref out_path) = json_out {
                write_json_report(out_path, &report)?;
                println!("  wrote JSON report -> {out_path}");
            }
        }
        MatchMode::PairedDeals => {
            let hero_label = hero_raw.unwrap_or_else(|| "greedy".to_string());
            let opp_label = opp_raw
                .clone()
                .unwrap_or_else(|| format!("mirror({hero_label})"));
            let hero_spec = parse_bot_spec(&hero_label)?;
            let opp_spec = match &opp_raw {
                Some(s) => Some(parse_bot_spec(s)?),
                None => None,
            };
            let report = run_protocol_paired_deals(
                &episodes,
                replays_scanned,
                filters,
                hero_label,
                opp_label,
                &hero_spec,
                opp_spec.as_ref(),
                seed,
                threads,
            );
            println!(
                "human-match paired-deals (eligible={}/{} replays, hero_wr={:.1}%, threads={}, {:.2}s):",
                report.replays_eligible,
                report.replays_scanned,
                100.0 * report.hero_win_rate,
                threads,
                report.elapsed_sec
            );
            print_dist_row("Hero", &report.hero_boards);
            print_dist_row("Bot All", &report.all_bot_boards);
            print_dist_row("BGA Humans", &report.bga_human_boards);
            if let Some(ref out_path) = json_out {
                write_json_report(out_path, &report)?;
                println!("  wrote JSON report -> {out_path}");
            }
        }
        MatchMode::Fork => {
            let hero_label = hero_raw.unwrap_or_else(|| "greedy".to_string());
            let opp_label = opp_raw
                .clone()
                .unwrap_or_else(|| format!("mirror({hero_label})"));
            let hero_spec = parse_bot_spec(&hero_label)?;
            let opp_spec = match &opp_raw {
                Some(s) => Some(parse_bot_spec(s)?),
                None => None,
            };
            let report = run_protocol_fork(
                &episodes,
                replays_scanned,
                filters,
                hero_label,
                opp_label,
                &hero_spec,
                opp_spec.as_ref(),
                fork_turn,
                seed,
                threads,
            );
            println!(
                "human-match fork (turn={}, forked={}/{} replays, forks={}, threads={}, {:.2}s):",
                report.fork_turn,
                report.replays_forked,
                report.replays_eligible,
                report.forks_played,
                threads,
                report.elapsed_sec
            );
            println!(
                "  Win rate: overall={:.1}% | tied/trailing={:.1}% (n={}) | strictly_trailing={:.1}% (n={})",
                100.0 * report.overall_win_rate,
                100.0 * report.tied_or_trailing_win_rate,
                report.tied_or_trailing_forks,
                100.0 * report.strictly_trailing_win_rate,
                report.strictly_trailing_forks,
            );
            println!(
                "  Scores  : hero={:.2} vs human_winner={:.2} (lift={:+.2} pts, vs_own_human={:+.2} pts)",
                report.hero_mean_score,
                report.human_winner_mean_score,
                report.mean_lift_vs_human_winner,
                report.mean_lift_vs_own_human,
            );
            if let Some(ref out_path) = json_out {
                write_json_report(out_path, &report)?;
                println!("  wrote JSON report -> {out_path}");
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn write_synthetic_replay(dir: &Path, table_id: &str, side: &str, elo: f64) -> PathBuf {
        // Minimal 2-player replay with 4 turns (2 per player) where tokens are placed on
        // valid Side B hexes and the bag/holes/river follow exact BGA materialMove packets.
        let p0 = "1001";
        let p1 = "1002";
        let replay = json!({
            "meta": {
                "tableId": table_id,
                "playerCount": 2,
                "boardSide": side,
                "spirit": false,
                "pulse": false,
                "whispers": false,
                "sanctuaries": false
            },
            "tableMeta": {
                "players": [
                    {"playerId": p0, "name": "Alice", "rank": 1, "eloBefore": elo},
                    {"playerId": p1, "name": "Bob", "rank": 2, "eloBefore": elo - 120.0}
                ]
            },
            "gamedatas": {
                "players": {
                    p0: {"name": "Alice"},
                    p1: {"name": "Bob"}
                },
                "tableOptionsData": {
                    "boardSide": side,
                    "isSpiritCardsOn": false,
                    "expansion": 0,
                    "isWhispersOn": false,
                    "isSanctuariesOn": false
                }
            },
            "g_gamelogs": [
                {
                    "data": [
                        {
                            "type": "materialMove",
                            "args": {
                                "type": "TOKEN", "from": "DECK", "to": "HOLE", "toArg": 1,
                                "material": [{"id": 1, "type_arg": 4}, {"id": 2, "type_arg": 4}, {"id": 3, "type_arg": 3}]
                            }
                        },
                        {
                            "type": "materialMove",
                            "args": {
                                "type": "TOKEN", "from": "DECK", "to": "HOLE", "toArg": 2,
                                "material": [{"id": 4, "type_arg": 2}, {"id": 5, "type_arg": 2}, {"id": 6, "type_arg": 2}]
                            }
                        },
                        {
                            "type": "materialMove",
                            "args": {
                                "type": "TOKEN", "from": "DECK", "to": "HOLE", "toArg": 3,
                                "material": [{"id": 7, "type_arg": 5}, {"id": 8, "type_arg": 5}, {"id": 9, "type_arg": 1}]
                            }
                        },
                        {
                            "type": "materialMove",
                            "args": {
                                "type": "CARD", "from": "DECK", "to": "RIVER",
                                "material": [
                                    {"id": 101, "type_arg": 1},
                                    {"id": 102, "type_arg": 2},
                                    {"id": 103, "type_arg": 3},
                                    {"id": 104, "type_arg": 4},
                                    {"id": 105, "type_arg": 5}
                                ]
                            }
                        }
                    ]
                },
                {
                    "data": [
                        {"type": "gameStateChange", "args": {"id": 30, "active_player": p0, "args": {}}},
                        {"type": "holeEmptied", "args": {"hole": 1, "tokens": [{"id": 1, "type_arg": 4}, {"id": 2, "type_arg": 4}, {"id": 3, "type_arg": 3}]}},
                        {"type": "materialMove", "args": {"type": "TOKEN", "from": "HAND", "to": "HEX", "toArg": p0, "material": [{"id": 3, "type_arg": 3, "location": format!("cell_{p0}_0_1")}]}},
                        {"type": "materialMove", "args": {"type": "TOKEN", "from": "HAND", "to": "HEX", "toArg": p0, "material": [{"id": 1, "type_arg": 4, "location": format!("cell_{p0}_0_1")}]}},
                        {"type": "materialMove", "args": {"type": "TOKEN", "from": "HAND", "to": "HEX", "toArg": p0, "material": [{"id": 2, "type_arg": 4, "location": format!("cell_{p0}_0_2")}]}},
                        {"type": "gameStateChange", "args": {"id": 80, "active_player": p0, "args": {}}},
                        {"type": "materialMove", "args": {"type": "TOKEN", "from": "DECK", "to": "HOLE", "toArg": 1, "material": [{"id": 10, "type_arg": 5}, {"id": 11, "type_arg": 5}, {"id": 12, "type_arg": 1}]}}
                    ]
                },
                {
                    "data": [
                        {"type": "gameStateChange", "args": {"id": 30, "active_player": p1, "args": {}}},
                        {"type": "holeEmptied", "args": {"hole": 2, "tokens": [{"id": 4, "type_arg": 2}, {"id": 5, "type_arg": 2}, {"id": 6, "type_arg": 2}]}},
                        {"type": "materialMove", "args": {"type": "TOKEN", "from": "HAND", "to": "HEX", "toArg": p1, "material": [{"id": 4, "type_arg": 2, "location": format!("cell_{p1}_0_1")}]}},
                        {"type": "materialMove", "args": {"type": "TOKEN", "from": "HAND", "to": "HEX", "toArg": p1, "material": [{"id": 5, "type_arg": 2, "location": format!("cell_{p1}_0_2")}]}},
                        {"type": "materialMove", "args": {"type": "TOKEN", "from": "HAND", "to": "HEX", "toArg": p1, "material": [{"id": 6, "type_arg": 2, "location": format!("cell_{p1}_1_0")}]}},
                        {"type": "gameStateChange", "args": {"id": 80, "active_player": p1, "args": {}}},
                        {"type": "materialMove", "args": {"type": "TOKEN", "from": "DECK", "to": "HOLE", "toArg": 2, "material": [{"id": 13, "type_arg": 3}, {"id": 14, "type_arg": 4}, {"id": 15, "type_arg": 6}]}}
                    ]
                },
                {
                    "data": [
                        {"type": "gameStateChange", "args": {"id": 30, "active_player": p0, "args": {}}},
                        {"type": "holeEmptied", "args": {"hole": 3, "tokens": [{"id": 7, "type_arg": 5}, {"id": 8, "type_arg": 5}, {"id": 9, "type_arg": 1}]}},
                        {"type": "materialMove", "args": {"type": "TOKEN", "from": "HAND", "to": "HEX", "toArg": p0, "material": [{"id": 7, "type_arg": 5, "location": format!("cell_{p0}_1_0")}]}},
                        {"type": "materialMove", "args": {"type": "TOKEN", "from": "HAND", "to": "HEX", "toArg": p0, "material": [{"id": 8, "type_arg": 5, "location": format!("cell_{p0}_2_1")}]}},
                        {"type": "materialMove", "args": {"type": "TOKEN", "from": "HAND", "to": "HEX", "toArg": p0, "material": [{"id": 9, "type_arg": 1, "location": format!("cell_{p0}_1_1")}]}},
                        {"type": "gameStateChange", "args": {"id": 80, "active_player": p0, "args": {}}},
                        {"type": "materialMove", "args": {"type": "TOKEN", "from": "DECK", "to": "HOLE", "toArg": 3, "material": [{"id": 16, "type_arg": 1}, {"id": 17, "type_arg": 1}, {"id": 18, "type_arg": 2}]}}
                    ]
                },
                {
                    "data": [
                        {"type": "gameStateChange", "args": {"id": 30, "active_player": p1, "args": {}}},
                        {"type": "holeEmptied", "args": {"hole": 1, "tokens": [{"id": 10, "type_arg": 5}, {"id": 11, "type_arg": 5}, {"id": 12, "type_arg": 1}]}},
                        {"type": "materialMove", "args": {"type": "TOKEN", "from": "HAND", "to": "HEX", "toArg": p1, "material": [{"id": 10, "type_arg": 5, "location": format!("cell_{p1}_2_0")}]}},
                        {"type": "materialMove", "args": {"type": "TOKEN", "from": "HAND", "to": "HEX", "toArg": p1, "material": [{"id": 11, "type_arg": 5, "location": format!("cell_{p1}_4_0")}]}},
                        {"type": "materialMove", "args": {"type": "TOKEN", "from": "HAND", "to": "HEX", "toArg": p1, "material": [{"id": 12, "type_arg": 1, "location": format!("cell_{p1}_1_1")}]}},
                        {"type": "gameStateChange", "args": {"id": 80, "active_player": p1, "args": {}}}
                    ]
                }
            ]
        });
        let path = dir.join(format!("harmonies_replay_{table_id}.json"));
        fs::write(&path, serde_json::to_string(&replay).unwrap()).unwrap();
        path
    }

    fn temp_test_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "harmonies_human_match_{tag}_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_protocol1_final_turn_and_json_report() {
        let dir = temp_test_dir("p1");
        let _ = write_synthetic_replay(&dir, "900001", "B", 2050.0);
        let out_json = dir.join("p1_out.json");
        let args = vec![
            dir.to_string_lossy().into_owned(),
            "--mode".into(),
            "final-turn".into(),
            "--min-elo".into(),
            "1900".into(),
            "--side".into(),
            "B".into(),
            "--players".into(),
            "2".into(),
            "--max-nodes".into(),
            "512".into(),
            "--json-out".into(),
            out_json.to_string_lossy().into_owned(),
        ];
        run_human_match(&args).expect("final-turn run failed");
        let parsed: Value =
            serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
        assert_eq!(parsed["mode"], "final-turn");
        assert_eq!(parsed["replays_eligible"], 1);
        assert_eq!(parsed["all_boards"]["boards"], 2);
        // Bob placed two yellow fields far apart (0 pts) when placing them adjacent gives +5 pts,
        // so the exact solver must strictly beat Bob's final turn.
        assert!(parsed["all_boards"]["mean_point_lift"].as_f64().unwrap() > 0.0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_protocol2_paired_deals_deterministic_and_manifest_filter() {
        let dir = temp_test_dir("p2");
        let _ = write_synthetic_replay(&dir, "900002", "B", 2010.0);
        let _ = write_synthetic_replay(&dir, "900003", "A", 1700.0);
        let manifest = dir.join("_splits.json");
        fs::write(
            &manifest,
            serde_json::to_string(&json!({"splits": {"heldout_test": ["900002"]}})).unwrap(),
        )
        .unwrap();
        let out_json = dir.join("p2_out.json");
        let args = vec![
            dir.to_string_lossy().into_owned(),
            "--mode".into(),
            "paired-deals".into(),
            "--hero".into(),
            "greedy".into(),
            "--opp".into(),
            "random".into(),
            "--manifest".into(),
            manifest.to_string_lossy().into_owned(),
            "--split".into(),
            "heldout_test".into(),
            "--json-out".into(),
            out_json.to_string_lossy().into_owned(),
        ];
        run_human_match(&args).expect("paired-deals run failed");
        let parsed: Value =
            serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
        assert_eq!(parsed["mode"], "paired-deals");
        assert_eq!(parsed["replays_eligible"], 1);
        assert_eq!(parsed["hero_boards"]["games"], 2);
        assert_eq!(parsed["hero_boards"]["boards"], 2);
        assert_eq!(parsed["all_bot_boards"]["boards"], 4);
        assert!(parsed["hero_boards"]["all_boards_mean"].as_f64().unwrap() > 0.0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_protocol3_fork_midgame_playout() {
        let dir = temp_test_dir("p3");
        let _ = write_synthetic_replay(&dir, "900004", "B", 1980.0);
        let out_json = dir.join("p3_out.json");
        let args = vec![
            dir.to_string_lossy().into_owned(),
            "--mode".into(),
            "fork".into(),
            "--fork-turn".into(),
            "2".into(),
            "--hero".into(),
            "greedy".into(),
            "--opp".into(),
            "random".into(),
            "--json-out".into(),
            out_json.to_string_lossy().into_owned(),
        ];
        run_human_match(&args).expect("fork run failed");
        let parsed: Value =
            serde_json::from_str(&fs::read_to_string(&out_json).unwrap()).unwrap();
        assert_eq!(parsed["mode"], "fork");
        assert_eq!(parsed["replays_forked"], 1);
        assert_eq!(parsed["forks_played"], 2);
        assert!(parsed["hero_mean_score"].as_f64().unwrap() > 0.0);
        let _ = fs::remove_dir_all(&dir);
    }
}
