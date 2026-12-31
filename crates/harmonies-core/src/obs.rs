use crate::action::{
    ActionMask, CHOOSE_SPIRIT_BASE, DRAFT_RIVER_BASE, DRAFT_SANCTUARY_BASE, NUM_ACTIONS,
    PICK_GROUP_BASE, PLACE_TOKEN_BASE, SETTLE_CUBE_BASE, STORE_SANCTUARY_CUBE_BASE,
};
use crate::board::{
    step_reach_with_req, Board, Color, ALL_COLORS, FIRST_SANCTUARY_CARD_ID,
    FIRST_SANCTUARY_DONE_STATE, NO_COLOR, NUM_BASE_STACK_STATES, NUM_COLORS,
    PREFIX_OWNER_SANCTUARY_BIT, REACH_UNREACHABLE, SANCTUARY_STEPS, STACK_HEIGHT, TOP_COLOR,
};
use crate::cards::{
    card_placements_for_hex, get_card, legal_cube_hexes_mask, CardKind, CARDS, NUM_CARDS,
};
use crate::geometry::{BoardSide, COORDS, MAX_HEXES, NEIGHBOR_MASK, SIDE_D_NON_ARID_MASK};
use crate::scoring::score_animal_card;
use crate::state::{GameState, Phase, MAX_HOLES, MAX_RIVER, MAX_SANCTUARY_RIVER};

pub const OBS_VERSION_V1: u8 = 1;
pub const OBS_VERSION_V2: u8 = 2;

pub const OBS_HEX_COUNT: usize = MAX_HEXES;
pub const OBS_HEX_DIM_V1: usize = 40;
pub const OBS_HEX_DIM: usize = 56;
pub const OBS_CARD_SLOTS: usize = 14;
pub const OBS_CARD_DIM_V1: usize = 16;
pub const OBS_CARD_DIM: usize = 24;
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
// ObsV2 hero hex feature offsets (40..56).
pub const HEX_TOKEN_COMPLETES_ACTIVE_GAIN_BASE: usize = 40; // 40..46
pub const HEX_TOKEN_ADVANCES_ACTIVE_VAL_BASE: usize = 46; // 46..52
pub const HEX_ACTIVE_CARD_URGENCY_BASE: usize = 52; // 52..56

// Card slot feature offsets (16 channels in v1, 24 channels in v2).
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
// ObsV2 card slot feature offsets (16..24).
pub const CARD_FEASIBLE_PLACEMENTS_NORM: usize = 16;
pub const CARD_MIN_TOKENS_TO_CUBE_NORM: usize = 17;
pub const CARD_COMPLETABLE_FROM_HOLES: usize = 18;
pub const CARD_ACTIVE_TERRAIN_OVERLAP: usize = 19;
pub const CARD_PTS_PER_TOKEN_EFF: usize = 20;
pub const CARD_FEASIBLE_ANCHORS_CAP_NORM: usize = 21;
pub const CARD_OPP_CONTEST_SYNERGY: usize = 22;
pub const CARD_MAX_STACK_HEIGHT_NORM: usize = 23;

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

/// Compile-time base stack-state bitmask required by each card (`row 0` = 0).
/// For pattern cards (`1..=62`), union of all step `state_mask`s.
/// For Sanctuary cards (`63..=72`), base stack states whose top color matches `card.colors_mask`.
const CARD_REQ_STATE_MASK: [u16; OBS_CARD_VOCAB] = {
    let mut table = [0u16; OBS_CARD_VOCAB];
    let mut idx = 0usize;
    while idx < NUM_CARDS {
        let card = &CARDS[idx];
        let mut mask = 0u16;
        if card.is_sanctuary {
            let mut st = 1usize;
            while st < NUM_BASE_STACK_STATES {
                let tc = TOP_COLOR[st];
                if tc < 6 && (card.colors_mask & (1u8 << tc)) != 0 {
                    mask |= 1u16 << st;
                }
                st += 1;
            }
        } else {
            let mut s = 0usize;
            while s < card.pattern_len as usize {
                mask |= card.pattern[s].state_mask;
                s += 1;
            }
        }
        table[idx + 1] = mask;
        idx += 1;
    }
    table
};

/// Compile-time normalized max required stack height (`1..=4` divided by `4.0`) per card.
const CARD_MAX_HEIGHT_NORM_TABLE: [f32; OBS_CARD_VOCAB] = {
    let mut table = [0.0f32; OBS_CARD_VOCAB];
    let mut idx = 0usize;
    while idx < NUM_CARDS {
        let card = &CARDS[idx];
        let max_h = if card.is_sanctuary {
            4u8
        } else {
            let mut mh = 0u8;
            let mut s = 0usize;
            while s < card.pattern_len as usize {
                let cl = card.pattern[s].color_len;
                if cl > mh {
                    mh = cl;
                }
                s += 1;
            }
            mh
        };
        table[idx + 1] = max_h as f32 / 4.0;
        idx += 1;
    }
    table
};

#[derive(Copy, Clone, Default)]
struct CardSpatialSummary {
    best_progress: f32,
    feasible_placements: u32,
    distinct_feasible_anchors: u32,
    min_tokens_needed: u8,
    completable_from_holes: bool,
}

#[inline]
fn pack_color_counts(counts: &[u8; NUM_COLORS]) -> u32 {
    (counts[0] as u32)
        | ((counts[1] as u32) << 4)
        | ((counts[2] as u32) << 8)
        | ((counts[3] as u32) << 12)
        | ((counts[4] as u32) << 16)
        | ((counts[5] as u32) << 20)
}

#[inline]
fn packed_covers(avail: u32, req: u32) -> bool {
    // Each nibble is <= 12, so check all 6 nibbles without carry borrow.
    ((avail & 0xF) >= (req & 0xF))
        && (((avail >> 4) & 0xF) >= ((req >> 4) & 0xF))
        && (((avail >> 8) & 0xF) >= ((req >> 8) & 0xF))
        && (((avail >> 12) & 0xF) >= ((req >> 12) & 0xF))
        && (((avail >> 16) & 0xF) >= ((req >> 16) & 0xF))
        && (((avail >> 20) & 0xF) >= ((req >> 20) & 0xF))
}

#[inline]
fn any_source_covers(
    avail_sources: &[u32; 6],
    n_avail: usize,
    req_packed: u32,
    has_empty_building: bool,
) -> bool {
    if !has_empty_building {
        for &src in &avail_sources[..n_avail] {
            if packed_covers(src, req_packed) {
                return true;
            }
        }
        return false;
    }
    // Empty -> BUILDING_STATE_MASK requires 1 Red + 1 of {Grey, Brown, Red}.
    const BLD_GR: u32 = (1u32 << (Color::Grey as usize * 4)) | (1u32 << (Color::Red as usize * 4));
    const BLD_BR: u32 = (1u32 << (Color::Brown as usize * 4)) | (1u32 << (Color::Red as usize * 4));
    const BLD_RR: u32 = 2u32 << (Color::Red as usize * 4);
    let r1 = req_packed + BLD_GR;
    let r2 = req_packed + BLD_BR;
    let r3 = req_packed + BLD_RR;
    for &src in &avail_sources[..n_avail] {
        if packed_covers(src, r1) || packed_covers(src, r2) || packed_covers(src, r3) {
            return true;
        }
    }
    false
}

#[inline]
fn jaccard_u16(a: u16, b: u16) -> f32 {
    if a == 0 || b == 0 {
        return 0.0;
    }
    let inter = (a & b).count_ones();
    if inter == 0 {
        return 0.0;
    }
    let union = (a | b).count_ones();
    inter as f32 / union as f32
}

#[inline]
fn card_next_gain_norm(cid: u8, rem_cubes: u8) -> f32 {
    let card = get_card(cid);
    match card.kind {
        CardKind::Animal | CardKind::Pulse => {
            if rem_cubes > 0 {
                let cur_pts = score_animal_card(cid, rem_cubes);
                let next_pts = score_animal_card(cid, rem_cubes - 1);
                (next_pts - cur_pts) as f32 / 10.0
            } else {
                0.0
            }
        }
        CardKind::Spirit => {
            if rem_cubes > 0 {
                0.6
            } else {
                0.0
            }
        }
        CardKind::Whisper => {
            if rem_cubes > 0 {
                0.3
            } else {
                0.0
            }
        }
        CardKind::Sanctuary => 0.6,
    }
}

/// Computes ObsV2 feasible-only spatial summary for a pattern card (`1..=62`).
/// When `active_out` is `Some((slot, gain_norm, legal_place_masks, hero_hex))`, also populates
/// `HEX_PATTERN_PROGRESS_BASE + slot`, `HEX_TOKEN_COMPLETES_ACTIVE_GAIN_BASE`,
/// `HEX_TOKEN_ADVANCES_ACTIVE_VAL_BASE`, and `HEX_ACTIVE_CARD_URGENCY_BASE + slot`.
#[inline]
fn pattern_card_v2(
    board: &Board,
    side: BoardSide,
    card_id: u8,
    avail_sources: &[u32; 6],
    n_avail: usize,
    active_out: Option<(usize, f32, &[u32; NUM_COLORS], &mut [[f32; OBS_HEX_DIM]; OBS_HEX_COUNT])>,
) -> CardSpatialSummary {
    let mut sum = CardSpatialSummary {
        min_tokens_needed: REACH_UNREACHABLE,
        ..CardSpatialSummary::default()
    };
    let card = get_card(card_id);
    if card.is_sanctuary || card.pattern_len == 0 {
        return sum;
    }
    let hex_count = side.hex_count();
    let inv_len = 1.0f32 / (card.pattern_len as f32);
    let blocking_cubes = if card.is_whisper {
        board.whisper_cube_mask()
    } else {
        board.animal_cube_mask()
    };
    let any_cubes = board.any_cube_mask();
    let blocked_or_done = blocking_cubes | board.sanctuary_done_mask();
    let cube_mask = card.cube_state_mask;
    let other_masks = card.other_state_masks;
    let other_len = card.other_len as usize;

    let collect_hex = active_out.is_some();
    let mut hex_prog = [0.0f32; OBS_HEX_COUNT];
    let mut hex_complete_mask = [0u8; OBS_HEX_COUNT];
    let mut hex_adv = [[0.0f32; NUM_COLORS]; OBS_HEX_COUNT];
    let mut hex_min_tok = [REACH_UNREACHABLE; OBS_HEX_COUNT];

    let gain_norm = active_out.as_ref().map_or(0.0, |t| t.1);
    let legal_place = active_out.as_ref().map(|t| t.2);

    let mut h = 0usize;
    while h < hex_count {
        let h_bit = 1u32 << h;
        if (blocked_or_done & h_bit) != 0 {
            h += 1;
            continue;
        }
        let h_st = board.state_raw(h as u8);
        let h_has_cube = (any_cubes & h_bit) != 0;
        let (a_dist, a_cmask, a_req, a_empty_bld) =
            step_reach_with_req(h_st, h_has_cube, cube_mask);
        if a_dist == REACH_UNREACHABLE {
            h += 1;
            continue;
        }
        let anchor_match = u32::from(a_dist == 0);
        let placements = card_placements_for_hex(side, card_id, h as u8);
        let mut best_matched = 0u32;
        let mut anchor_feasible = false;

        for p in placements {
            let mut total_dist = a_dist as u32;
            let mut matched = anchor_match;
            let mut req_packed = a_req;
            let mut has_empty_bld = a_empty_bld;
            let mut feasible = true;

            let mut o_dists = [0u8; 3];
            let mut o_cmasks = [0u8; 3];
            let mut k = 0usize;
            while k < other_len {
                let oh = p[k] as usize;
                let ost = board.state_raw(oh as u8);
                let o_has_cube = (any_cubes & (1u32 << oh)) != 0;
                let (od, ocm, oreq, obld) =
                    step_reach_with_req(ost, o_has_cube, other_masks[k]);
                if od == REACH_UNREACHABLE {
                    feasible = false;
                    break;
                }
                total_dist += od as u32;
                if od == 0 {
                    matched += 1;
                }
                req_packed += oreq;
                has_empty_bld |= obld;
                o_dists[k] = od;
                o_cmasks[k] = ocm;
                k += 1;
            }
            if !feasible {
                continue;
            }

            anchor_feasible = true;
            sum.feasible_placements += 1;
            let td_u8 = total_dist.min(254) as u8;
            if td_u8 < sum.min_tokens_needed {
                sum.min_tokens_needed = td_u8;
            }
            if matched > best_matched {
                best_matched = matched;
            }
            if !sum.completable_from_holes {
                if total_dist == 0 {
                    sum.completable_from_holes = true;
                } else if total_dist <= 3
                    && any_source_covers(avail_sources, n_avail, req_packed, has_empty_bld)
                {
                    sum.completable_from_holes = true;
                }
            }

            if collect_hex && total_dist > 0 {
                // Record urgency min_tokens on every unmet build hex.
                if a_dist > 0 && td_u8 < hex_min_tok[h] {
                    hex_min_tok[h] = td_u8;
                }
                let mut k2 = 0usize;
                while k2 < other_len {
                    if o_dists[k2] > 0 {
                        let oh = p[k2] as usize;
                        if td_u8 < hex_min_tok[oh] {
                            hex_min_tok[oh] = td_u8;
                        }
                    }
                    k2 += 1;
                }

                if total_dist == 1 && gain_norm > 0.0 {
                    if a_dist == 1 {
                        hex_complete_mask[h] |= a_cmask;
                    } else {
                        let mut k3 = 0usize;
                        while k3 < other_len {
                            if o_dists[k3] == 1 {
                                hex_complete_mask[p[k3] as usize] |= o_cmasks[k3];
                                break;
                            }
                            k3 += 1;
                        }
                    }
                } else if (2..=4).contains(&total_dist) && gain_norm > 0.0 {
                    let adv_val = gain_norm / (total_dist as f32);
                    if a_dist > 0 {
                        let mut cm = a_cmask;
                        while cm != 0 {
                            let c = cm.trailing_zeros() as usize;
                            cm &= cm - 1;
                            if adv_val > hex_adv[h][c] {
                                hex_adv[h][c] = adv_val;
                            }
                        }
                    }
                    let mut k3 = 0usize;
                    while k3 < other_len {
                        if o_dists[k3] > 0 {
                            let oh = p[k3] as usize;
                            let mut cm = o_cmasks[k3];
                            while cm != 0 {
                                let c = cm.trailing_zeros() as usize;
                                cm &= cm - 1;
                                if adv_val > hex_adv[oh][c] {
                                    hex_adv[oh][c] = adv_val;
                                }
                            }
                        }
                        k3 += 1;
                    }
                }
            }
        }

        if anchor_feasible {
            sum.distinct_feasible_anchors += 1;
            let prog = best_matched as f32 * inv_len;
            hex_prog[h] = prog;
            if prog > sum.best_progress {
                sum.best_progress = prog;
            }
        }
        h += 1;
    }

    if let Some((slot, gain_norm, lpm, hero_hex)) = active_out {
        let _ = legal_place;
        let urg_cap = sum.min_tokens_needed.saturating_add(1);
        for hx in 0..hex_count {
            let bit = 1u32 << hx;
            hero_hex[hx][HEX_PATTERN_PROGRESS_BASE + slot] = hex_prog[hx];
            let mut cm = hex_complete_mask[hx];
            while cm != 0 {
                let c = cm.trailing_zeros() as usize;
                cm &= cm - 1;
                if (lpm[c] & bit) != 0 {
                    let idx = HEX_TOKEN_COMPLETES_ACTIVE_GAIN_BASE + c;
                    hero_hex[hx][idx] = (hero_hex[hx][idx] + gain_norm).min(3.0);
                }
            }
            for c in 0..NUM_COLORS {
                let v = hex_adv[hx][c];
                if v > 0.0 && (lpm[c] & bit) != 0 {
                    let idx = HEX_TOKEN_ADVANCES_ACTIVE_VAL_BASE + c;
                    hero_hex[hx][idx] = (hero_hex[hx][idx] + v).min(3.0);
                }
            }
            if sum.min_tokens_needed < REACH_UNREACHABLE && hex_min_tok[hx] <= urg_cap {
                hero_hex[hx][HEX_ACTIVE_CARD_URGENCY_BASE + slot] =
                    1.0 / (1.0 + hex_min_tok[hx] as f32);
            }
        }
    }

    sum
}

/// Computes ObsV2 feasible-only spatial summary for a Sanctuary card (`63..=72`).
#[inline]
fn sanctuary_card_v2(
    board: &Board,
    side: BoardSide,
    card_id: u8,
    started_sanc_mask: u16,
    avail_sources: &[u32; 6],
    n_avail: usize,
    active_out: Option<(usize, &[u32; NUM_COLORS], &mut [[f32; OBS_HEX_DIM]; OBS_HEX_COUNT])>,
) -> CardSpatialSummary {
    let mut sum = CardSpatialSummary {
        min_tokens_needed: REACH_UNREACHABLE,
        ..CardSpatialSummary::default()
    };
    if card_id < FIRST_SANCTUARY_CARD_ID {
        return sum;
    }
    let hex_count = side.hex_count();
    let s = (card_id - FIRST_SANCTUARY_CARD_ID) as usize;
    let s_bit = 1u16 << s;
    let is_started = (started_sanc_mask & s_bit) != 0;
    let steps = SANCTUARY_STEPS[s];
    let base_color = TOP_COLOR[steps[0].0 as usize];

    let blocked = board.any_cube_mask() | board.sanctuary_done_mask();
    let mut hex_prog = [0.0f32; OBS_HEX_COUNT];
    let mut hex_tok_needed = [REACH_UNREACHABLE; OBS_HEX_COUNT];
    let mut hex_next_color = [NO_COLOR; OBS_HEX_COUNT];

    for h in 0..hex_count {
        if (blocked & (1u32 << h)) != 0 {
            continue;
        }
        let st = board.state_raw(h as u8);
        let (tok_needed, next_c, prog, req_packed) =
            if is_started && (PREFIX_OWNER_SANCTUARY_BIT[st as usize] & s_bit) == 0 {
                continue;
            } else if st == steps[2].0 {
                (1u8, steps[2].1, 0.75f32, 1u32 << (steps[2].1 as usize * 4))
            } else if st == steps[1].0 {
                (
                    2u8,
                    steps[1].1,
                    0.50f32,
                    (1u32 << (steps[1].1 as usize * 4)) + (1u32 << (steps[2].1 as usize * 4)),
                )
            } else if st == steps[0].0 {
                (
                    3u8,
                    steps[0].1,
                    0.25f32,
                    (1u32 << (steps[0].1 as usize * 4))
                        + (1u32 << (steps[1].1 as usize * 4))
                        + (1u32 << (steps[2].1 as usize * 4)),
                )
            } else if st == 0 {
                (4u8, base_color, 0.0f32, 0u32)
            } else {
                continue;
            };

        sum.feasible_placements += 1;
        sum.distinct_feasible_anchors += 1;
        if tok_needed < sum.min_tokens_needed {
            sum.min_tokens_needed = tok_needed;
        }
        if prog > sum.best_progress {
            sum.best_progress = prog;
        }
        if !sum.completable_from_holes
            && tok_needed <= 3
            && any_source_covers(avail_sources, n_avail, req_packed, false)
        {
            sum.completable_from_holes = true;
        }
        hex_prog[h] = prog;
        hex_tok_needed[h] = tok_needed;
        hex_next_color[h] = next_c;
    }

    if let Some((slot, lpm, hero_hex)) = active_out {
        let urg_cap = sum.min_tokens_needed.saturating_add(1);
        for hx in 0..hex_count {
            let tn = hex_tok_needed[hx];
            if tn == REACH_UNREACHABLE {
                continue;
            }
            let bit = 1u32 << hx;
            hero_hex[hx][HEX_PATTERN_PROGRESS_BASE + slot] = hex_prog[hx];
            let nc = hex_next_color[hx] as usize;
            if nc < NUM_COLORS && (lpm[nc] & bit) != 0 {
                if tn == 1 {
                    let idx = HEX_TOKEN_COMPLETES_ACTIVE_GAIN_BASE + nc;
                    hero_hex[hx][idx] = (hero_hex[hx][idx] + 0.6).min(3.0);
                } else if (2..=4).contains(&tn) {
                    let idx = HEX_TOKEN_ADVANCES_ACTIVE_VAL_BASE + nc;
                    hero_hex[hx][idx] = (hero_hex[hx][idx] + 0.6 / (tn as f32)).min(3.0);
                }
            }
            if tn <= urg_cap {
                hero_hex[hx][HEX_ACTIVE_CARD_URGENCY_BASE + slot] = 1.0 / (1.0 + tn as f32);
            }
        }
    }

    sum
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

/// Encodes `state` into caller-owned `out` with zero heap allocations using `obs_version` (`1` or `2`).
/// When `obs_version == 1`, channels `0..40` and `0..16` are bit-identical to legacy `ObsV1` and
/// extended channels `40..56` / `16..24` are left zeroed.
pub fn encode_obs_into_version(
    state: &GameState,
    use_canonical_mask: bool,
    is_afterstate: bool,
    obs_version: u8,
    out: &mut ObsV1,
) {
    *out = ObsV1::zeroed();
    let is_v2 = obs_version >= OBS_VERSION_V2;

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
            let st = hero.board.state_raw(h as u8) as usize;
            let tc = TOP_COLOR[st];
            let sh = STACK_HEIGHT[st];
            if tc == Color::Blue as u8 && sh == 1 {
                water_mask |= 1u32 << h;
            } else if tc == Color::Grey as u8 {
                mountain_mask |= 1u32 << h;
            } else if tc == Color::Yellow as u8 && sh == 1 {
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

    // Precompute available hole/hand color multisets and opponent/hero active terrain masks (v2).
    let mut avail_sources = [0u32; 6];
    let mut n_avail_sources = 0usize;
    let mut hero_active_masks = [0u16; 4];
    let mut opp_active_unions = [0u16; OBS_OPP_COUNT];
    if is_v2 {
        for g in 0..MAX_HOLES {
            let mut counts = [0u8; NUM_COLORS];
            let mut total = 0u8;
            for s in 0..3usize {
                let c = state.central_holes[g][s];
                if c != NO_COLOR && (c as usize) < NUM_COLORS {
                    counts[c as usize] += 1;
                    total += 1;
                }
            }
            if total > 0 {
                avail_sources[n_avail_sources] = pack_color_counts(&counts);
                n_avail_sources += 1;
            }
        }
        if hand_rem > 0 {
            avail_sources[n_avail_sources] = pack_color_counts(&state.hand_tokens);
            n_avail_sources += 1;
        }
        for s in 0..4usize {
            let cid = hero.active_cards[s].card_id as usize;
            if cid != 0 {
                hero_active_masks[s] = CARD_REQ_STATE_MASK[cid];
            }
        }
        for k in 0..OBS_OPP_COUNT {
            if k + 1 >= num_players {
                continue;
            }
            let opp_seat = (hero_seat + k + 1) % num_players;
            let opp = &state.players[opp_seat];
            let mut u = 0u16;
            for s in 0..OBS_OPP_ACTIVE_CARDS {
                let cid = opp.active_cards[s].card_id as usize;
                if cid != 0 {
                    u |= CARD_REQ_STATE_MASK[cid];
                }
            }
            opp_active_unions[k] = u;
        }
    }

    // Active card per-hex pattern progress (also reused for card_feats[slot][12..24]).
    let mut active_slot_hex_prog = [[0.0f32; OBS_HEX_COUNT]; 4];
    let mut active_slot_best_prog = [0.0f32; 4];
    let mut active_slot_v2 = [CardSpatialSummary::default(); 4];
    if is_v2 {
        for slot in 0..4usize {
            let ac = hero.active_cards[slot];
            let cid = ac.card_id;
            if cid == 0 {
                continue;
            }
            active_slot_v2[slot] = if cid >= FIRST_SANCTUARY_CARD_ID {
                sanctuary_card_v2(
                    &hero.board,
                    side,
                    cid,
                    started_sanc,
                    &avail_sources,
                    n_avail_sources,
                    Some((slot, &legal_place_masks, &mut out.hero_hex)),
                )
            } else {
                let gain_norm = card_next_gain_norm(cid, ac.remaining_cubes);
                pattern_card_v2(
                    &hero.board,
                    side,
                    cid,
                    &avail_sources,
                    n_avail_sources,
                    Some((slot, gain_norm, &legal_place_masks, &mut out.hero_hex)),
                )
            };
            active_slot_best_prog[slot] = active_slot_v2[slot].best_progress;
        }
    } else {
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
            if !is_v2 {
                row[HEX_PATTERN_PROGRESS_BASE + slot] = active_slot_hex_prog[slot][h];
            }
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
                         precomputed_best: Option<f32>,
                         precomputed_v2: Option<CardSpatialSummary>| {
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
        if is_v2 {
            let sum = match precomputed_v2 {
                Some(s) => s,
                None => {
                    if card.is_sanctuary {
                        sanctuary_card_v2(
                            &hero.board,
                            side,
                            cid,
                            started_sanc,
                            &avail_sources,
                            n_avail_sources,
                            None,
                        )
                    } else {
                        pattern_card_v2(
                            &hero.board,
                            side,
                            cid,
                            &avail_sources,
                            n_avail_sources,
                            None,
                        )
                    }
                }
            };
            f[CARD_BEST_PROGRESS] = sum.best_progress;
            f[CARD_FEASIBLE_PLACEMENTS_NORM] = sum.feasible_placements.min(16) as f32 / 16.0;
            if sum.min_tokens_needed < REACH_UNREACHABLE {
                let inv_tok = 1.0f32 / (1.0 + sum.min_tokens_needed as f32);
                f[CARD_MIN_TOKENS_TO_CUBE_NORM] = inv_tok;
                let eff_gain = if card.is_sanctuary {
                    0.4
                } else {
                    card_next_gain_norm(cid, rem_cubes)
                };
                f[CARD_PTS_PER_TOKEN_EFF] = eff_gain * inv_tok;
            }
            if sum.completable_from_holes {
                f[CARD_COMPLETABLE_FROM_HOLES] = 1.0;
            }
            let my_mask = CARD_REQ_STATE_MASK[cid as usize];
            let mut other_active_union = 0u16;
            for s in 0..4usize {
                if !is_active || s != slot_idx {
                    other_active_union |= hero_active_masks[s];
                }
            }
            f[CARD_ACTIVE_TERRAIN_OVERLAP] = jaccard_u16(my_mask, other_active_union);
            let cap = if card.is_sanctuary {
                1u32
            } else {
                rem_cubes.max(1) as u32
            };
            f[CARD_FEASIBLE_ANCHORS_CAP_NORM] = sum.distinct_feasible_anchors.min(cap) as f32 / 5.0;
            let mut max_opp_ov = 0.0f32;
            for k in 0..OBS_OPP_COUNT {
                if opp_active_unions[k] != 0 {
                    let ov = jaccard_u16(my_mask, opp_active_unions[k]);
                    if ov > max_opp_ov {
                        max_opp_ov = ov;
                    }
                }
            }
            f[CARD_OPP_CONTEST_SYNERGY] = max_opp_ov;
            f[CARD_MAX_STACK_HEIGHT_NORM] = CARD_MAX_HEIGHT_NORM_TABLE[cid as usize];
        } else {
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
        }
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
            Some(active_slot_v2[s]),
        );
    }
    for r in 0..MAX_RIVER {
        let cid = state.river[r];
        let rem = if cid != 0 { get_card(cid).point_len } else { 0 };
        let is_legal = mask.contains((DRAFT_RIVER_BASE + r) as u16);
        fill_card(4 + r, 1, cid, rem, false, is_legal, false, None, None);
    }
    for s in 0..MAX_SANCTUARY_RIVER {
        let cid = state.sanctuary_river[s];
        let is_legal = mask.contains((DRAFT_SANCTUARY_BASE + s) as u16);
        fill_card(9 + s, 2, cid, 0, false, is_legal, false, None, None);
    }
    if state.phase == Phase::ChooseSpirit {
        for opt in 0..2usize {
            let cid = hero.spirit_options[opt];
            let rem = if cid != 0 { get_card(cid).point_len } else { 0 };
            let is_legal = mask.contains((CHOOSE_SPIRIT_BASE + opt) as u16);
            fill_card(12 + opt, 3, cid, rem, false, is_legal, false, None, None);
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

/// Encodes `state` into caller-owned `out` using the current default observation format (`ObsV2`).
#[inline]
pub fn encode_obs_into(
    state: &GameState,
    use_canonical_mask: bool,
    is_afterstate: bool,
    out: &mut ObsV1,
) {
    encode_obs_into_version(state, use_canonical_mask, is_afterstate, OBS_VERSION_V2, out);
}

/// Encodes `state` into caller-owned `out` using legacy `ObsV1` (`0..40` hex, `0..16` card).
#[inline]
pub fn encode_obs_v1_into(
    state: &GameState,
    use_canonical_mask: bool,
    is_afterstate: bool,
    out: &mut ObsV1,
) {
    encode_obs_into_version(state, use_canonical_mask, is_afterstate, OBS_VERSION_V1, out);
}

/// Convenience wrapper returning an owned `ObsV1` encoded with the default observation format (`ObsV2`).
pub fn encode_obs(state: &GameState, use_canonical_mask: bool, is_afterstate: bool) -> ObsV1 {
    let mut out = ObsV1::zeroed();
    encode_obs_into(state, use_canonical_mask, is_afterstate, &mut out);
    out
}

/// Convenience wrapper returning an owned `ObsV1` encoded with legacy `ObsV1`.
pub fn encode_obs_v1(state: &GameState, use_canonical_mask: bool, is_afterstate: bool) -> ObsV1 {
    let mut out = ObsV1::zeroed();
    encode_obs_v1_into(state, use_canonical_mask, is_afterstate, &mut out);
    out
}
