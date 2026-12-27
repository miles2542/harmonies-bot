use crate::action::{
    ActionMask, CHOOSE_SPIRIT_BASE, DRAFT_RIVER_BASE, DRAFT_SANCTUARY_BASE, NUM_ACTIONS,
    PICK_GROUP_BASE, PLACE_TOKEN_BASE, SETTLE_CUBE_BASE, STORE_SANCTUARY_CUBE_BASE,
};
use crate::board::{
    Board, Color, ALL_COLORS, FIRST_SANCTUARY_CARD_ID, FIRST_SANCTUARY_DONE_STATE, NO_COLOR,
    NUM_BASE_STACK_STATES, NUM_COLORS, PREFIX_OWNER_SANCTUARY_BIT, SANCTUARY_STEPS, STACK_HEIGHT,
    TOP_COLOR,
};
use crate::cards::{
    card_placements_for_hex, get_card, legal_cube_hexes_mask, CardKind, CARDS, NUM_CARDS,
};
use crate::geometry::{BoardSide, COORDS, MAX_HEXES, NEIGHBOR_MASK, SIDE_D_NON_ARID_MASK};
use crate::scoring::score_animal_card;
use crate::state::{GameState, Phase, MAX_HOLES, MAX_RIVER, MAX_SANCTUARY_RIVER};

pub const OBS_HEX_COUNT: usize = MAX_HEXES;
pub const OBS_HEX_DIM: usize = 40;
pub const OBS_CARD_SLOTS: usize = 14;
pub const OBS_CARD_DIM: usize = 16;
pub const OBS_OPP_COUNT: usize = 3;
pub const OBS_OPP_ACTIVE_CARDS: usize = 4;
pub const OBS_OPP_DIM: usize = 48;
pub const OBS_HOLE_COUNT: usize = MAX_HOLES;
pub const OBS_HOLE_DIM: usize = 8;
pub const OBS_GLOBAL_DIM: usize = 64;
pub const OBS_MODE_DIM: usize = 12;
pub const OBS_CARD_VOCAB: usize = NUM_CARDS + 1;
pub const OBS_STATIC_CARD_PROP_DIM: usize = 22;

// Hero hex feature offsets (40 channels).
pub const HEX_IS_ACTIVE: usize = 0;
pub const HEX_IS_IRRIGATED: usize = 1;
pub const HEX_IS_FIXED_NON_ARID: usize = 2;
pub const HEX_TOP_COLOR_BASE: usize = 3; // 3..9
pub const HEX_HEIGHT_BASE: usize = 9; // 9..13
pub const HEX_IS_BASE_STACK: usize = 13;
pub const HEX_IS_SANCTUARY_PREFIX: usize = 14;
pub const HEX_IS_SANCTUARY_DONE: usize = 15;
pub const HEX_HAS_ANIMAL_CUBE: usize = 16;
pub const HEX_HAS_WHISPER_CUBE: usize = 17;
pub const HEX_IS_BUILDING_COMPLETE: usize = 18;
pub const HEX_IS_LINKED_MOUNTAIN: usize = 19;
pub const HEX_FIELD_COMP_SIZE_NORM: usize = 20;
pub const HEX_ADJ_DISTINCT_COLORS_NORM: usize = 21;
pub const HEX_LEGAL_PLACE_BASE: usize = 22; // 22..28
pub const HEX_LEGAL_CUBE_BASE: usize = 28; // 28..32
pub const HEX_PATTERN_PROGRESS_BASE: usize = 32; // 32..36
pub const HEX_SANCTUARY_ADJ_MATCH_NORM: usize = 36;
pub const HEX_COORD_COL_NORM: usize = 37;
pub const HEX_COORD_ROW_NORM: usize = 38;
pub const HEX_EMPTY_NEIGHBORS_NORM: usize = 39;

// Card slot feature offsets (16 channels).
pub const CARD_ZONE_BASE: usize = 0; // 0..4
pub const CARD_IS_PRESENT: usize = 4;
pub const CARD_REM_CUBES_NORM: usize = 5;
pub const CARD_NEXT_GAIN_NORM: usize = 6;
pub const CARD_MAX_POINTS_NORM: usize = 7;
pub const CARD_CUR_POINTS_NORM: usize = 8;
pub const CARD_IS_LEGAL_ACTION: usize = 9;
pub const CARD_CAN_STORE_SANCTUARY: usize = 10;
pub const CARD_LEGAL_CUBE_COUNT_NORM: usize = 11;
pub const CARD_BEST_PROGRESS: usize = 12;
pub const CARD_IS_SANCTUARY_STARTED: usize = 13;
pub const CARD_IS_SPIRIT: usize = 14;
pub const CARD_WHISPER_OR_SANCTUARY_SIGN: usize = 15;

// Global feature offsets (64 channels).
pub const GLOB_PLAYERS_BASE: usize = 0; // 0..4
pub const GLOB_SIDE_BASE: usize = 4; // 4..8
pub const GLOB_NATURE_SPIRIT: usize = 8;
pub const GLOB_PULSE: usize = 9;
pub const GLOB_WHISPERS: usize = 10;
pub const GLOB_SANCTUARIES: usize = 11;
pub const GLOB_IS_CHOOSE_SPIRIT: usize = 12;
pub const GLOB_IS_TURN_PLAY: usize = 13;
pub const GLOB_IS_AFTERSTATE: usize = 14;
pub const GLOB_PICKED_GROUP: usize = 15;
pub const GLOB_DRAFTED_THIS_TURN: usize = 16;
pub const GLOB_DRAFTED_SANCTUARY_THIS_TURN: usize = 17;
pub const GLOB_LAST_ROUND: usize = 18;
pub const GLOB_ROUND_NORM: usize = 19;
pub const GLOB_BAG_REM_NORM: usize = 20;
pub const GLOB_HAND_REM_NORM: usize = 21;
pub const GLOB_HERO_EMPTY_NORM: usize = 22;
pub const GLOB_MIN_EMPTY_NORM: usize = 23;
pub const GLOB_DECK_REM_NORM: usize = 24;
pub const GLOB_SANCTUARY_DECK_REM_NORM: usize = 25;
pub const GLOB_BAG_COLORS_BASE: usize = 26; // 26..32
pub const GLOB_HAND_COLORS_BASE: usize = 32; // 32..38
pub const GLOB_HERO_CAT_SCORES_BASE: usize = 38; // 38..47
pub const GLOB_HERO_TOTAL_NORM: usize = 47;
pub const GLOB_HERO_CUBES_NORM: usize = 48;
pub const GLOB_HERO_COMPLETED_ANIMAL_PTS_NORM: usize = 49;
pub const GLOB_HERO_SANC_COLORS_BASE: usize = 50; // 50..56
pub const GLOB_DISCARDED_COLORS_BASE: usize = 56; // 56..62
pub const GLOB_TURNS_AFTER_HERO_NORM: usize = 62;
pub const GLOB_IS_CANONICAL_UNRESTRICTED: usize = 63;

/// Fixed-size, zero-allocation player-relative observation (`seat 0` = active player).
#[derive(Clone, Debug)]
pub struct ObsV1 {
    pub hero_hex: [[f32; OBS_HEX_DIM]; OBS_HEX_COUNT],
    pub card_ids: [u8; OBS_CARD_SLOTS],
    pub card_feats: [[f32; OBS_CARD_DIM]; OBS_CARD_SLOTS],
    pub opp_card_ids: [[u8; OBS_OPP_ACTIVE_CARDS]; OBS_OPP_COUNT],
    pub opp_feats: [[f32; OBS_OPP_DIM]; OBS_OPP_COUNT],
    pub holes: [[f32; OBS_HOLE_DIM]; OBS_HOLE_COUNT],
    pub global_feats: [f32; OBS_GLOBAL_DIM],
    pub side_idx: u8,
    pub active_seats: u8,
    pub action_mask: [u8; NUM_ACTIONS],
}

impl Default for ObsV1 {
    fn default() -> Self {
        Self::zeroed()
    }
}

impl ObsV1 {
    pub const fn zeroed() -> Self {
        Self {
            hero_hex: [[0.0; OBS_HEX_DIM]; OBS_HEX_COUNT],
            card_ids: [0; OBS_CARD_SLOTS],
            card_feats: [[0.0; OBS_CARD_DIM]; OBS_CARD_SLOTS],
            opp_card_ids: [[0; OBS_OPP_ACTIVE_CARDS]; OBS_OPP_COUNT],
            opp_feats: [[0.0; OBS_OPP_DIM]; OBS_OPP_COUNT],
            holes: [[0.0; OBS_HOLE_DIM]; OBS_HOLE_COUNT],
            global_feats: [0.0; OBS_GLOBAL_DIM],
            side_idx: 0,
            active_seats: 0,
            action_mask: [0; NUM_ACTIONS],
        }
    }
}

/// Compile-time static card properties `[73, 22]` (row `0` = all zeros for empty slot).
pub const STATIC_CARD_PROPS_V1: [[f32; OBS_STATIC_CARD_PROP_DIM]; OBS_CARD_VOCAB] = {
    let mut table = [[0.0f32; OBS_STATIC_CARD_PROP_DIM]; OBS_CARD_VOCAB];
    let mut idx = 0usize;
    while idx < NUM_CARDS {
        let card = &CARDS[idx];
        let row = &mut table[idx + 1];
        row[card.kind as usize] = 1.0;

        let mut c = 0usize;
        while c < NUM_COLORS {
            if (card.colors_mask & (1u8 << c)) != 0 {
                row[5 + c] = 1.0;
            }
            c += 1;
        }

        row[11] = card.point_len as f32 / 5.0;
        let max_pts = if card.point_len > 0 && matches!(card.kind, CardKind::Animal | CardKind::Pulse) {
            card.point_locations[(card.point_len - 1) as usize] as f32
        } else {
            0.0
        };
        row[12] = max_pts / 20.0;
        row[13] = card.pattern_len as f32 / 4.0;
        row[14] = if card.has_transient_state { 1.0 } else { 0.0 };
        row[15] = if card.spirit_is_group { 1.0 } else { 0.0 };

        let mut hist = [0u8; NUM_COLORS];
        let mut s = 0usize;
        while s < card.pattern_len as usize {
            let step = card.pattern[s];
            let mut k = 0usize;
            while k < step.color_len as usize {
                let bga_c = step.colors[k];
                if bga_c >= 1 && bga_c <= 6 {
                    hist[(bga_c - 1) as usize] += 1;
                }
                k += 1;
            }
            s += 1;
        }
        let mut ci = 0usize;
        while ci < NUM_COLORS {
            row[16 + ci] = hist[ci] as f32 / 4.0;
            ci += 1;
        }
        idx += 1;
    }
    table
};

/// Returns the static `[73, 22]` card property table (`row 0` = empty).
#[inline]
pub const fn static_card_props_v1() -> &'static [[f32; OBS_STATIC_CARD_PROP_DIM]; OBS_CARD_VOCAB] {
    &STATIC_CARD_PROPS_V1
}

/// Computes per-hex pattern progress for a pattern card (`1..=62`) on `board`, returning the
/// maximum progress over all active hexes. Optionally writes per-hex progress into `out_hex`.
#[inline]
fn pattern_card_progress(
    board: &Board,
    side: BoardSide,
    card_id: u8,
    mut out_hex: Option<&mut [f32; OBS_HEX_COUNT]>,
) -> f32 {
    let card = get_card(card_id);
    if card.is_sanctuary || card.pattern_len == 0 {
        return 0.0;
    }
    let hex_count = side.hex_count();
    let inv_len = 1.0f32 / (card.pattern_len as f32);
    let blocking_cubes = if card.is_whisper {
        board.whisper_cube_mask()
    } else {
        board.animal_cube_mask()
    };
    let blocked_or_done = blocking_cubes | board.sanctuary_done_mask();
    let cube_mask = card.cube_state_mask;
    let other_masks = card.other_state_masks;
    let other_len = card.other_len as usize;

    // Fast path: if the board is completely empty, no pattern step can match.
    if board.occupied_mask() == 0 {
        return 0.0;
    }

    let mut global_best = 0.0f32;
    let mut h = 0usize;
    while h < hex_count {
        if (blocked_or_done & (1u32 << h)) != 0 {
            h += 1;
            continue;
        }
        let h_st = board.state_raw(h as u8);
        let anchor_match =
            u32::from((h_st as usize) < NUM_BASE_STACK_STATES && (cube_mask & (1u16 << h_st)) != 0);
        let placements = card_placements_for_hex(side, card_id, h as u8);
        let mut best_matched = 0u32;
        for p in placements {
            let mut m = anchor_match;
            let mut k = 0usize;
            while k < other_len {
                let os = board.state_raw(p[k]);
                if (os as usize) < NUM_BASE_STACK_STATES && (other_masks[k] & (1u16 << os)) != 0 {
                    m += 1;
                }
                k += 1;
            }
            if m > best_matched {
                best_matched = m;
                if best_matched == card.pattern_len as u32 {
                    break;
                }
            }
        }
        let prog = best_matched as f32 * inv_len;
        if let Some(dst) = out_hex.as_deref_mut() {
            dst[h] = prog;
        }
        if prog > global_best {
            global_best = prog;
        }
        h += 1;
    }
    global_best
}

/// Computes per-hex Sanctuary prefix progress (`L / 4.0`) for Sanctuary card `63..=72`, returning
/// the maximum progress across active hexes.
#[inline]
fn sanctuary_card_progress(
    board: &Board,
    side: BoardSide,
    card_id: u8,
    started_sanc_mask: u16,
    mut out_hex: Option<&mut [f32; OBS_HEX_COUNT]>,
) -> f32 {
    if card_id < FIRST_SANCTUARY_CARD_ID {
        return 0.0;
    }
    let s = (card_id - FIRST_SANCTUARY_CARD_ID) as usize;
    let s_bit = 1u16 << s;
    let is_started = (started_sanc_mask & s_bit) != 0;
    let steps = SANCTUARY_STEPS[s];

    let mut best = 0.0f32;
    let mut occ =
        board.occupied_mask() & !board.any_cube_mask() & !board.sanctuary_done_mask() & side.active_mask();
    while occ != 0 {
        let h = occ.trailing_zeros() as usize;
        occ &= occ - 1;
        let st = board.state_raw(h as u8);
        let prog = if is_started && (PREFIX_OWNER_SANCTUARY_BIT[st as usize] & s_bit) == 0 {
            0.0
        } else if st == steps[2].0 {
            0.75
        } else if st == steps[1].0 {
            0.50
        } else if st == steps[0].0 {
            0.25
        } else {
            0.0
        };
        if prog > 0.0 {
            if let Some(dst) = out_hex.as_deref_mut() {
                dst[h] = prog;
            }
            if prog > best {
                best = prog;
            }
        }
    }
    best
}

/// Encodes `state` into caller-owned `out` with zero heap allocations.
pub fn encode_obs_v1_into(
    state: &GameState,
    use_canonical_mask: bool,
    is_afterstate: bool,
    out: &mut ObsV1,
) {
    *out = ObsV1::zeroed();

    let side = state.config.side;
    let side_idx = side.index();
    let hex_count = side.hex_count();
    let active_mask = side.active_mask();
    let num_players = state.config.num_players as usize;
    let hero_seat = state.active_player as usize;
    let hero = &state.players[hero_seat];

    out.side_idx = side_idx as u8;
    out.active_seats = state.config.num_players;

    let mask: ActionMask = if is_afterstate || matches!(state.phase, Phase::AwaitingRefill | Phase::GameOver) {
        ActionMask::empty()
    } else if use_canonical_mask {
        state.canonical_actions()
    } else {
        state.legal_actions()
    };

    for a in mask.iter() {
        out.action_mask[a as usize] = 1;
    }

    // ------------------------------------------------------------------------
    // 1. Hero board hex masks & derived spatial features
    // ------------------------------------------------------------------------
    let sanc_done = hero.board.sanctuary_done_mask() & active_mask;
    let occ_all = hero.board.occupied_mask() & active_mask;
    let non_sanc_occ = occ_all & !sanc_done;

    let mut water_mask = 0u32;
    let mut mountain_mask = 0u32;
    let mut field_mask = 0u32;
    {
        let mut it = non_sanc_occ;
        while it != 0 {
            let h = it.trailing_zeros() as usize;
            it &= it - 1;
            let tc = TOP_COLOR[hero.board.state_raw(h as u8) as usize];
            if tc == Color::Blue as u8 {
                water_mask |= 1u32 << h;
            } else if tc == Color::Grey as u8 {
                mountain_mask |= 1u32 << h;
            } else if tc == Color::Yellow as u8 {
                field_mask |= 1u32 << h;
            }
        }
    }

    let irrigated_mask = if side == BoardSide::SideD {
        let mut irr = SIDE_D_NON_ARID_MASK;
        let mut w_it = water_mask;
        while w_it != 0 {
            let w = w_it.trailing_zeros() as usize;
            w_it &= w_it - 1;
            irr |= NEIGHBOR_MASK[side_idx][w];
        }
        irr & active_mask
    } else {
        active_mask
    };

    // Field connected component sizes per hex.
    let mut field_comp_size = [0u8; OBS_HEX_COUNT];
    {
        let mut rem = field_mask;
        while rem != 0 {
            let seed = rem.trailing_zeros() as usize;
            let mut comp = 1u32 << seed;
            let mut frontier = comp;
            rem ^= comp;
            while frontier != 0 {
                let u = frontier.trailing_zeros() as usize;
                frontier &= frontier - 1;
                let next = NEIGHBOR_MASK[side_idx][u] & rem;
                rem ^= next;
                comp |= next;
                frontier |= next;
            }
            let sz = comp.count_ones().min(4) as u8;
            let mut c_it = comp;
            while c_it != 0 {
                let h = c_it.trailing_zeros() as usize;
                c_it &= c_it - 1;
                field_comp_size[h] = sz;
            }
        }
    }

    let hand_rem = state.hand_remaining();
    let held_sanc = hero.held_sanctuary_mask();
    let started_sanc = hero.board.started_sanctuary_mask();
    let mut legal_place_masks = [0u32; NUM_COLORS];
    if hand_rem == 0 {
        for c_idx in 0..NUM_COLORS {
            legal_place_masks[c_idx] = hero.board.legal_placement_mask_with_sanctuaries(
                side,
                ALL_COLORS[c_idx],
                held_sanc,
            );
        }
    } else {
        for c_idx in 0..NUM_COLORS {
            let base = PLACE_TOKEN_BASE + c_idx * MAX_HEXES;
            let mut m = 0u32;
            for h in 0..hex_count {
                if mask.contains((base + h) as u16) {
                    m |= 1u32 << h;
                }
            }
            legal_place_masks[c_idx] = m;
        }
    }

    // Active card per-hex pattern progress (also reused for card_feats[slot][12]).
    let mut active_slot_hex_prog = [[0.0f32; OBS_HEX_COUNT]; 4];
    let mut active_slot_best_prog = [0.0f32; 4];
    for slot in 0..4usize {
        let cid = hero.active_cards[slot].card_id;
        if cid == 0 {
            continue;
        }
        active_slot_best_prog[slot] = if cid >= FIRST_SANCTUARY_CARD_ID {
            sanctuary_card_progress(
                &hero.board,
                side,
                cid,
                started_sanc,
                Some(&mut active_slot_hex_prog[slot]),
            )
        } else {
            pattern_card_progress(
                &hero.board,
                side,
                cid,
                Some(&mut active_slot_hex_prog[slot]),
            )
        };
    }

    let coords = &COORDS[side_idx];
    for h in 0..hex_count {
        let bit = 1u32 << h;
        let row = &mut out.hero_hex[h];
        row[HEX_IS_ACTIVE] = 1.0;
        if (irrigated_mask & bit) != 0 {
            row[HEX_IS_IRRIGATED] = 1.0;
        }
        if side == BoardSide::SideD && (SIDE_D_NON_ARID_MASK & bit) != 0 {
            row[HEX_IS_FIXED_NON_ARID] = 1.0;
        }

        let st = hero.board.state_raw(h as u8);
        if st != 0 {
            let tc = TOP_COLOR[st as usize];
            if tc < NUM_COLORS as u8 {
                row[HEX_TOP_COLOR_BASE + tc as usize] = 1.0;
            }
            let ht = STACK_HEIGHT[st as usize];
            if (1..=4).contains(&ht) {
                row[HEX_HEIGHT_BASE + (ht - 1) as usize] = 1.0;
            }
            if (st as usize) < NUM_BASE_STACK_STATES {
                row[HEX_IS_BASE_STACK] = 1.0;
            } else if st < FIRST_SANCTUARY_DONE_STATE {
                row[HEX_IS_SANCTUARY_PREFIX] = 1.0;
            } else {
                row[HEX_IS_SANCTUARY_DONE] = 1.0;
            }
            if hero.board.has_animal_cube(h as u8) {
                row[HEX_HAS_ANIMAL_CUBE] = 1.0;
            }
            if hero.board.has_whisper_cube(h as u8) {
                row[HEX_HAS_WHISPER_CUBE] = 1.0;
            }
            if st < FIRST_SANCTUARY_DONE_STATE {
                if tc == Color::Red as u8 && ht >= 2 {
                    row[HEX_IS_BUILDING_COMPLETE] = 1.0;
                }
                if (mountain_mask & bit) != 0 && (NEIGHBOR_MASK[side_idx][h] & mountain_mask) != 0 {
                    row[HEX_IS_LINKED_MOUNTAIN] = 1.0;
                }
                if field_comp_size[h] > 0 {
                    row[HEX_FIELD_COMP_SIZE_NORM] = field_comp_size[h] as f32 / 4.0;
                }
            } else {
                let sanc_cid = FIRST_SANCTUARY_CARD_ID + (st - FIRST_SANCTUARY_DONE_STATE);
                let target_colors = get_card(sanc_cid).colors_mask;
                let mut matched = 0u32;
                let mut nb = NEIGHBOR_MASK[side_idx][h] & occ_all;
                while nb != 0 {
                    let ni = nb.trailing_zeros() as usize;
                    nb &= nb - 1;
                    let ntc = TOP_COLOR[hero.board.state_raw(ni as u8) as usize];
                    if ntc < 6 && (target_colors & (1u8 << ntc)) != 0 {
                        matched += 1;
                    }
                }
                row[HEX_SANCTUARY_ADJ_MATCH_NORM] = matched as f32 / 6.0;
            }
        }

        // Distinct occupied neighbor top colors.
        let mut adj_colors = 0u8;
        let mut nb = NEIGHBOR_MASK[side_idx][h] & occ_all;
        while nb != 0 {
            let ni = nb.trailing_zeros() as usize;
            nb &= nb - 1;
            let ntc = TOP_COLOR[hero.board.state_raw(ni as u8) as usize];
            if ntc < 6 {
                adj_colors |= 1u8 << ntc;
            }
        }
        row[HEX_ADJ_DISTINCT_COLORS_NORM] = adj_colors.count_ones() as f32 / 6.0;

        for c_idx in 0..NUM_COLORS {
            if (legal_place_masks[c_idx] & bit) != 0 {
                row[HEX_LEGAL_PLACE_BASE + c_idx] = 1.0;
            }
        }
        for slot in 0..4usize {
            if mask.contains((SETTLE_CUBE_BASE + slot * MAX_HEXES + h) as u16) {
                row[HEX_LEGAL_CUBE_BASE + slot] = 1.0;
            }
            row[HEX_PATTERN_PROGRESS_BASE + slot] = active_slot_hex_prog[slot][h];
        }

        row[HEX_COORD_COL_NORM] = coords[h].0 as f32 / 7.0;
        row[HEX_COORD_ROW_NORM] = coords[h].1 as f32 / 4.0;
        let empty_nbs = (NEIGHBOR_MASK[side_idx][h] & !occ_all).count_ones();
        row[HEX_EMPTY_NEIGHBORS_NORM] = empty_nbs as f32 / 6.0;
    }

    // ------------------------------------------------------------------------
    // 2. Card slots (14 slots: 0..4 hero active, 4..9 river, 9..12 sanc river, 12..14 spirit opts)
    // ------------------------------------------------------------------------
    let mut fill_card = |slot_idx: usize,
                         zone: usize,
                         cid: u8,
                         rem_cubes: u8,
                         is_active: bool,
                         is_legal_action: bool,
                         can_store: bool,
                         precomputed_best: Option<f32>| {
        if cid == 0 {
            return;
        }
        out.card_ids[slot_idx] = cid;
        let card = get_card(cid);
        let f = &mut out.card_feats[slot_idx];
        f[CARD_ZONE_BASE + zone] = 1.0;
        f[CARD_IS_PRESENT] = 1.0;
        f[CARD_REM_CUBES_NORM] = if card.is_sanctuary {
            0.0
        } else {
            rem_cubes as f32 / 5.0
        };
        if matches!(card.kind, CardKind::Animal | CardKind::Pulse) {
            if rem_cubes > 0 {
                let cur_pts = score_animal_card(cid, rem_cubes);
                let next_pts = score_animal_card(cid, rem_cubes - 1);
                f[CARD_NEXT_GAIN_NORM] = (next_pts - cur_pts) as f32 / 10.0;
            }
            if card.point_len > 0 {
                f[CARD_MAX_POINTS_NORM] =
                    card.point_locations[(card.point_len - 1) as usize] as f32 / 20.0;
            }
            if is_active {
                f[CARD_CUR_POINTS_NORM] = score_animal_card(cid, rem_cubes) as f32 / 20.0;
            }
        }
        if is_legal_action {
            f[CARD_IS_LEGAL_ACTION] = 1.0;
        }
        if can_store {
            f[CARD_CAN_STORE_SANCTUARY] = 1.0;
        }
        if !card.is_sanctuary {
            let cube_cnt = legal_cube_hexes_mask(&hero.board, side, cid).count_ones().min(6);
            f[CARD_LEGAL_CUBE_COUNT_NORM] = cube_cnt as f32 / 6.0;
        }
        f[CARD_BEST_PROGRESS] = match precomputed_best {
            Some(p) => p,
            None => {
                if card.is_sanctuary {
                    sanctuary_card_progress(&hero.board, side, cid, started_sanc, None)
                } else {
                    pattern_card_progress(&hero.board, side, cid, None)
                }
            }
        };
        if card.is_sanctuary && (started_sanc & (1u16 << (cid - FIRST_SANCTUARY_CARD_ID))) != 0 {
            f[CARD_IS_SANCTUARY_STARTED] = 1.0;
        }
        if card.is_spirit {
            f[CARD_IS_SPIRIT] = 1.0;
        }
        f[CARD_WHISPER_OR_SANCTUARY_SIGN] = if card.is_whisper {
            1.0
        } else if card.is_sanctuary {
            -1.0
        } else {
            0.0
        };
    };

    for s in 0..4usize {
        let ac = hero.active_cards[s];
        let can_store = mask.contains((STORE_SANCTUARY_CUBE_BASE + s) as u16);
        fill_card(
            s,
            0,
            ac.card_id,
            ac.remaining_cubes,
            true,
            false,
            can_store,
            Some(active_slot_best_prog[s]),
        );
    }
    for r in 0..MAX_RIVER {
        let cid = state.river[r];
        let rem = if cid != 0 { get_card(cid).point_len } else { 0 };
        let is_legal = mask.contains((DRAFT_RIVER_BASE + r) as u16);
        fill_card(4 + r, 1, cid, rem, false, is_legal, false, None);
    }
    for s in 0..MAX_SANCTUARY_RIVER {
        let cid = state.sanctuary_river[s];
        let is_legal = mask.contains((DRAFT_SANCTUARY_BASE + s) as u16);
        fill_card(9 + s, 2, cid, 0, false, is_legal, false, None);
    }
    if state.phase == Phase::ChooseSpirit {
        for opt in 0..2usize {
            let cid = hero.spirit_options[opt];
            let rem = if cid != 0 { get_card(cid).point_len } else { 0 };
            let is_legal = mask.contains((CHOOSE_SPIRIT_BASE + opt) as u16);
            fill_card(12 + opt, 3, cid, rem, false, is_legal, false, None);
        }
    }

    // ------------------------------------------------------------------------
    // 3. Opponent features (3 relative seats)
    // ------------------------------------------------------------------------
    let hero_sb = state.score_player(hero_seat);
    let start = state.starting_player as usize;
    let hero_turn_pos = (hero_seat + num_players - start) % num_players;
    let mut min_empty_all = hero.board.empty_count();

    for k in 0..OBS_OPP_COUNT {
        if k + 1 >= num_players {
            continue;
        }
        let opp_seat = (hero_seat + k + 1) % num_players;
        let opp = &state.players[opp_seat];
        let opp_sb = state.score_player(opp_seat);
        min_empty_all = min_empty_all.min(opp.board.empty_count());

        for s in 0..OBS_OPP_ACTIVE_CARDS {
            out.opp_card_ids[k][s] = opp.active_cards[s].card_id;
        }

        let of = &mut out.opp_feats[k];
        of[0] = 1.0;
        of[1] = opp_sb.trees as f32 / 50.0;
        of[2] = opp_sb.mountains as f32 / 50.0;
        of[3] = opp_sb.fields as f32 / 50.0;
        of[4] = opp_sb.buildings as f32 / 50.0;
        of[5] = opp_sb.water as f32 / 50.0;
        of[6] = opp_sb.animals as f32 / 50.0;
        of[7] = opp_sb.spirit as f32 / 50.0;
        of[8] = opp_sb.whispers as f32 / 50.0;
        of[9] = opp_sb.sanctuaries as f32 / 50.0;
        of[10] = opp_sb.total as f32 / 150.0;
        of[11] = ((opp_sb.total as f32 - hero_sb.total as f32) / 50.0).clamp(-3.0, 3.0);
        of[12] = opp_sb.cubes_placed as f32 / 20.0;
        of[13] = opp.board.empty_count() as f32 / 26.0;
        of[14] = opp.unfinished_cards() as f32 / 4.0;
        of[15] = opp.completed_animal_count as f32 / 10.0;
        of[16] = opp.completed_animal_points as f32 / 80.0;
        of[17] = opp.sanctuary_cubes_stored as f32 / 6.0;
        for c in 0..NUM_COLORS {
            if (opp.completed_sanctuary_colors_mask & (1u8 << c)) != 0 {
                of[18 + c] = 1.0;
            }
        }
        of[24] = if opp.spirit_settled { 1.0 } else { 0.0 };
        of[25] = if opp.has_unbuilt_sanctuary() { 1.0 } else { 0.0 };

        let mut tc_counts = [0u8; NUM_COLORS];
        let mut ht_counts = [0u8; 4];
        let mut opp_occ = opp.board.occupied_mask() & active_mask;
        while opp_occ != 0 {
            let h = opp_occ.trailing_zeros() as usize;
            opp_occ &= opp_occ - 1;
            let st = opp.board.state_raw(h as u8) as usize;
            let tc = TOP_COLOR[st];
            if tc < NUM_COLORS as u8 {
                tc_counts[tc as usize] += 1;
            }
            let ht = STACK_HEIGHT[st];
            if (1..=4).contains(&ht) {
                ht_counts[(ht - 1) as usize] += 1;
            }
        }
        for c in 0..NUM_COLORS {
            of[26 + c] = tc_counts[c] as f32 / 10.0;
        }
        for h_i in 0..4usize {
            of[32 + h_i] = ht_counts[h_i] as f32 / 10.0;
        }

        // Opponent active-card required-color histogram `[0..6] / 4.0`.
        for s in 0..4usize {
            let cid = opp.active_cards[s].card_id as usize;
            if cid != 0 {
                let props = &STATIC_CARD_PROPS_V1[cid];
                for c in 0..NUM_COLORS {
                    of[36 + c] += props[16 + c];
                }
            }
        }

        of[42] = (opp.board.animal_cube_mask() & active_mask).count_ones() as f32 / 15.0;
        of[43] = (opp.board.whisper_cube_mask() & active_mask).count_ones() as f32 / 6.0;
        let opp_turn_pos = (opp_seat + num_players - start) % num_players;
        of[44] = if opp_turn_pos < hero_turn_pos { 1.0 } else { 0.0 };
        of[45 + k] = 1.0;
    }

    // ------------------------------------------------------------------------
    // 4. Central holes (5 x 8)
    // ------------------------------------------------------------------------
    for g in 0..MAX_HOLES {
        let mut total = 0u8;
        let mut counts = [0u8; NUM_COLORS];
        for s in 0..3usize {
            let c = state.central_holes[g][s];
            if c != NO_COLOR && (c as usize) < NUM_COLORS {
                counts[c as usize] += 1;
                total += 1;
            }
        }
        let hf = &mut out.holes[g];
        for c in 0..NUM_COLORS {
            hf[c] = counts[c] as f32 / 3.0;
        }
        hf[6] = if total > 0 { 1.0 } else { 0.0 };
        hf[7] = if mask.contains((PICK_GROUP_BASE + g) as u16) {
            1.0
        } else {
            0.0
        };
    }

    // ------------------------------------------------------------------------
    // 5. Global features (64)
    // ------------------------------------------------------------------------
    let gf = &mut out.global_feats;
    if (1..=4).contains(&num_players) {
        gf[GLOB_PLAYERS_BASE + (num_players - 1)] = 1.0;
    }
    gf[GLOB_SIDE_BASE + side_idx] = 1.0;
    gf[GLOB_NATURE_SPIRIT] = if state.config.nature_spirit { 1.0 } else { 0.0 };
    gf[GLOB_PULSE] = if state.config.pulse { 1.0 } else { 0.0 };
    gf[GLOB_WHISPERS] = if state.config.whispers { 1.0 } else { 0.0 };
    gf[GLOB_SANCTUARIES] = if state.config.sanctuaries { 1.0 } else { 0.0 };

    gf[GLOB_IS_CHOOSE_SPIRIT] = if state.phase == Phase::ChooseSpirit {
        1.0
    } else {
        0.0
    };
    gf[GLOB_IS_TURN_PLAY] = if state.phase == Phase::TurnPlay {
        1.0
    } else {
        0.0
    };
    gf[GLOB_IS_AFTERSTATE] = if is_afterstate { 1.0 } else { 0.0 };
    gf[GLOB_PICKED_GROUP] = if state.picked_group { 1.0 } else { 0.0 };
    gf[GLOB_DRAFTED_THIS_TURN] = if state.drafted_this_turn { 1.0 } else { 0.0 };
    gf[GLOB_DRAFTED_SANCTUARY_THIS_TURN] = if state.drafted_sanctuary_this_turn {
        1.0
    } else {
        0.0
    };
    gf[GLOB_LAST_ROUND] = if state.last_round_triggered { 1.0 } else { 0.0 };
    gf[GLOB_ROUND_NORM] = state.round as f32 / 20.0;
    gf[GLOB_BAG_REM_NORM] = state.bag_remaining() as f32 / 120.0;
    gf[GLOB_HAND_REM_NORM] = hand_rem as f32 / 3.0;
    gf[GLOB_HERO_EMPTY_NORM] = hero.board.empty_count() as f32 / 26.0;
    gf[GLOB_MIN_EMPTY_NORM] = min_empty_all as f32 / 26.0;
    gf[GLOB_DECK_REM_NORM] = state.deck_mask.count_ones() as f32 / 52.0;
    gf[GLOB_SANCTUARY_DECK_REM_NORM] = state.sanctuary_deck_mask.count_ones() as f32 / 10.0;

    for c in 0..NUM_COLORS {
        gf[GLOB_BAG_COLORS_BASE + c] = state.bag[c] as f32 / 25.0;
        gf[GLOB_HAND_COLORS_BASE + c] = state.hand_tokens[c] as f32 / 3.0;
        if (hero.completed_sanctuary_colors_mask & (1u8 << c)) != 0 {
            gf[GLOB_HERO_SANC_COLORS_BASE + c] = 1.0;
        }
        gf[GLOB_DISCARDED_COLORS_BASE + c] = state.discarded_tokens[c] as f32 / 20.0;
    }

    gf[GLOB_HERO_CAT_SCORES_BASE] = hero_sb.trees as f32 / 50.0;
    gf[GLOB_HERO_CAT_SCORES_BASE + 1] = hero_sb.mountains as f32 / 50.0;
    gf[GLOB_HERO_CAT_SCORES_BASE + 2] = hero_sb.fields as f32 / 50.0;
    gf[GLOB_HERO_CAT_SCORES_BASE + 3] = hero_sb.buildings as f32 / 50.0;
    gf[GLOB_HERO_CAT_SCORES_BASE + 4] = hero_sb.water as f32 / 50.0;
    gf[GLOB_HERO_CAT_SCORES_BASE + 5] = hero_sb.animals as f32 / 50.0;
    gf[GLOB_HERO_CAT_SCORES_BASE + 6] = hero_sb.spirit as f32 / 50.0;
    gf[GLOB_HERO_CAT_SCORES_BASE + 7] = hero_sb.whispers as f32 / 50.0;
    gf[GLOB_HERO_CAT_SCORES_BASE + 8] = hero_sb.sanctuaries as f32 / 50.0;

    gf[GLOB_HERO_TOTAL_NORM] = hero_sb.total as f32 / 150.0;
    gf[GLOB_HERO_CUBES_NORM] = hero_sb.cubes_placed as f32 / 20.0;
    gf[GLOB_HERO_COMPLETED_ANIMAL_PTS_NORM] = hero.completed_animal_points as f32 / 80.0;

    let turns_after_hero = num_players.saturating_sub(1 + hero_turn_pos);
    gf[GLOB_TURNS_AFTER_HERO_NORM] = turns_after_hero as f32 / 3.0;
    gf[GLOB_IS_CANONICAL_UNRESTRICTED] =
        if state.has_cube_interleave_risk() || hero.has_unbuilt_sanctuary() {
            1.0
        } else {
            0.0
        };
}

/// Convenience wrapper returning an owned `ObsV1`.
pub fn encode_obs_v1(state: &GameState, use_canonical_mask: bool, is_afterstate: bool) -> ObsV1 {
    let mut out = ObsV1::zeroed();
    encode_obs_v1_into(state, use_canonical_mask, is_afterstate, &mut out);
    out
}
