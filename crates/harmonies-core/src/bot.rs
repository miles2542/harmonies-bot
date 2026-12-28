use crate::action::{Action, NUM_ACTIONS};
use crate::board::{
    Board, StackState, FIRST_SANCTUARY_CARD_ID, FIRST_SANCTUARY_DONE_STATE, NO_COLOR,
    NUM_BASE_STACK_STATES, NUM_COLORS, TOP_COLOR,
};
use crate::cards::{card_placements_for_hex, get_card, ActiveCard};
use crate::geometry::{BoardSide, NEIGHBOR_MASK, SIDE_D_NON_ARID_MASK};
use crate::nn::{HarmoniesNet, NnOutput, NnScratch};
use crate::obs::{encode_obs_into_version, ObsV1};
use crate::scoring::score_player;
use crate::state::{GameState, Phase, Rng};

pub trait Bot {
    fn select_action(&mut self, state: &GameState, rng: &mut Rng) -> u16;
}

/// Uniform random bot over canonical legal actions.
#[derive(Copy, Clone, Debug, Default)]
pub struct RandomBot;

impl Bot for RandomBot {
    fn select_action(&mut self, state: &GameState, rng: &mut Rng) -> u16 {
        let mask = state.canonical_actions();
        let cnt = mask.count();
        debug_assert!(cnt > 0, "no legal actions in RandomBot");
        let pick = rng.gen_range(cnt as usize) as u32;
        mask.nth_set(pick).unwrap()
    }
}

/// Fast zero-NN heuristic anchor bot (`< 1 ms/turn`).
#[derive(Copy, Clone, Debug, Default)]
pub struct GreedyTurnBot;

#[inline]
fn best_card_progress(board: &Board, side: BoardSide, card_id: u8) -> f32 {
    if card_id == 0 {
        return 0.0;
    }
    let card = get_card(card_id);
    if card.is_sanctuary {
        let s_idx = (card_id - FIRST_SANCTUARY_CARD_ID) as usize;
        let done_st = FIRST_SANCTUARY_DONE_STATE + s_idx as u8;
        let hex_count = side.hex_count();
        let mut best = 0.0f32;
        for h in 0..hex_count {
            let st = board.state_raw(h as u8);
            if st == done_st {
                return 1.0;
            }
            if st >= 15 && st < FIRST_SANCTUARY_DONE_STATE {
                let steps = crate::board::SANCTUARY_STEPS[s_idx];
                if st == steps[0].2 {
                    best = best.max(0.5);
                } else if st == steps[1].2 {
                    best = best.max(0.75);
                }
            }
        }
        return best;
    }
    if card.pattern_len == 0 || board.occupied_mask() == 0 {
        return 0.0;
    }
    let hex_count = side.hex_count();
    let inv_len = 1.0f32 / (card.pattern_len as f32);
    let blocking = if card.is_whisper {
        board.whisper_cube_mask()
    } else {
        board.animal_cube_mask()
    } | board.sanctuary_done_mask();
    let cube_mask = card.cube_state_mask;
    let other_masks = card.other_state_masks;
    let other_len = card.other_len as usize;

    let mut best = 0.0f32;
    for h in 0..hex_count {
        if (blocking & (1u32 << h)) != 0 {
            continue;
        }
        let h_st = board.state_raw(h as u8);
        let anchor_match =
            u32::from((h_st as usize) < NUM_BASE_STACK_STATES && (cube_mask & (1u16 << h_st)) != 0);
        for p in card_placements_for_hex(side, card_id, h as u8) {
            let mut m = anchor_match;
            let mut k = 0usize;
            while k < other_len {
                let os = board.state_raw(p[k]);
                if (os as usize) < NUM_BASE_STACK_STATES && (other_masks[k] & (1u16 << os)) != 0 {
                    m += 1;
                }
                k += 1;
            }
            let frac = (m as f32) * inv_len;
            if frac > best {
                best = frac;
                if best >= 0.999 {
                    return 1.0;
                }
            }
        }
    }
    best
}

fn eval_board_heuristic(
    board: &Board,
    side: BoardSide,
    active_cards: &[ActiveCard; 4],
    completed_pts: u16,
    spirit_card: u8,
    spirit_settled: bool,
    is_last_round: bool,
) -> f32 {
    let sb = score_player(
        board,
        side,
        active_cards,
        completed_pts,
        spirit_card,
        spirit_settled,
    );
    let mut score = sb.total as f32;

    // Active card pattern progress bonus (convex toward immediate completion)
    let mut card_prog = 0.0f32;
    for ac in active_cards {
        if ac.card_id != 0 {
            let card = get_card(ac.card_id);
            let prog = best_card_progress(board, side, ac.card_id);
            if card.is_sanctuary {
                if !is_last_round {
                    card_prog += 3.5 * prog;
                }
            } else if card.is_whisper {
                if prog >= 0.999 {
                    card_prog += 4.0;
                } else if !is_last_round {
                    card_prog += 2.0 * prog;
                }
            } else if card.is_spirit {
                if prog >= 0.999 {
                    card_prog += 6.0;
                } else if !is_last_round {
                    card_prog += 3.0 * prog;
                }
            } else {
                let next_gain = if card.point_len > 0 && ac.remaining_cubes > 0 {
                    let placed = (card.point_len - ac.remaining_cubes) as usize;
                    let cur = if placed == 0 {
                        0
                    } else {
                        card.point_locations[placed - 1]
                    };
                    (card.point_locations[placed] - cur) as f32
                } else {
                    4.0
                };
                if prog >= 0.999 {
                    card_prog += next_gain * 0.95 + 2.0;
                } else if !is_last_round {
                    card_prog += (1.5 + 0.65 * next_gain * prog) * prog;
                }
            }
        }
    }
    score += card_prog;
    if is_last_round {
        return score;
    }
    // Slight preference for conserving empty hexes (stacking = higher points per hex)
    score += 0.45 * (board.empty_count() as f32);

    let side_idx = side as usize;
    let hex_count = side.hex_count();
    let occ = board.occupied_mask();
    let mut irrigated_mask = SIDE_D_NON_ARID_MASK;
    if side == BoardSide::SideD {
        let mut w = occ;
        while w != 0 {
            let hx = w.trailing_zeros() as usize;
            w &= w - 1;
            if board.state_raw(hx as u8) == StackState::Water as u8 {
                irrigated_mask |= NEIGHBOR_MASK[side_idx][hx];
            }
        }
    }

    let mut bldg_adj_bonus = 0.0f32;
    let mut setup_bonus = 0.0f32;
    let mut sanc_prefix_bonus = 0.0f32;
    let mut mtn_mask = 0u32;
    let mut field_mask = 0u32;
    for h in 0..hex_count {
        let st = board.state_raw(h as u8);
        if matches!(st, 2..=4) {
            mtn_mask |= 1u32 << h;
        } else if st == StackState::Field as u8 {
            field_mask |= 1u32 << h;
        }
    }

    let mut it = occ;
    while it != 0 {
        let h = it.trailing_zeros() as usize;
        it &= it - 1;
        let st = board.state_raw(h as u8);
        let nb_mask = NEIGHBOR_MASK[side_idx][h];

        // Building adjacent distinct color potential
        if st == StackState::Red1 as u8 || (st >= 12 && st <= 14) {
            let mut nbs = nb_mask & occ;
            let mut col_bits = 0u8;
            while nbs != 0 {
                let nb = nbs.trailing_zeros() as usize;
                nbs &= nbs - 1;
                let tc = TOP_COLOR[board.state_raw(nb as u8) as usize];
                if tc != NO_COLOR {
                    col_bits |= 1u8 << tc;
                }
            }
            let distinct = col_bits.count_ones() as f32;
            let cap = if side == BoardSide::SideC { 4.0 } else { 3.0 };
            if st == StackState::Red1 as u8 {
                bldg_adj_bonus += 0.6 * distinct.min(cap);
            } else if distinct < cap {
                bldg_adj_bonus += 1.2 * distinct;
            }
        }

        // Tree/mountain/field setup & Side D irrigation bonus
        if st == StackState::Trunk1 as u8 {
            let irrig = if side == BoardSide::SideD && (irrigated_mask & (1u32 << h)) != 0 {
                2.2
            } else {
                1.8
            };
            setup_bonus += irrig;
        } else if st == StackState::Trunk2 as u8 {
            let irrig = if side == BoardSide::SideD && (irrigated_mask & (1u32 << h)) != 0 {
                4.2
            } else {
                3.6
            };
            setup_bonus += irrig;
        } else if matches!(st, 7..=9) && side == BoardSide::SideD {
            if (irrigated_mask & (1u32 << h)) != 0 {
                setup_bonus += 0.8;
            }
        } else if st == StackState::Mountain1 as u8 {
            setup_bonus += if (nb_mask & mtn_mask) != 0 { 1.4 } else { 0.8 };
        } else if st == StackState::Mountain2 as u8 {
            setup_bonus += if (nb_mask & mtn_mask) != 0 { 1.6 } else { 1.0 };
        } else if st == StackState::Field as u8 {
            let adj_fields = (nb_mask & field_mask).count_ones();
            if adj_fields == 0 {
                setup_bonus += 1.4;
            } else if adj_fields >= 2 {
                // Avoid wasting a 3rd field in an already-scoring 2-field group
                setup_bonus -= 1.2;
            }
        } else if st >= 15 && st < FIRST_SANCTUARY_DONE_STATE {
            sanc_prefix_bonus += 0.5 * (crate::board::STACK_HEIGHT[st as usize] as f32);
        }
    }

    score + bldg_adj_bonus + setup_bonus + sanc_prefix_bonus
}

fn score_river_card(state: &GameState, p_idx: usize, card_id: u8) -> f32 {
    if card_id == 0 {
        return -1e9;
    }
    let card = get_card(card_id);
    let p = &state.players[p_idx];
    let prog = best_card_progress(&p.board, state.config.side, card_id);

    if card.is_sanctuary {
        let base = 5.5 + 3.5 * prog;
        return base;
    }
    if card.is_whisper {
        return 4.5 + 4.0 * prog;
    }
    let cubes = card.point_len.max(1) as f32;
    let max_pts = if card.point_len > 0 {
        card.point_locations[(card.point_len - 1) as usize] as f32
    } else {
        0.0
    };
    let efficiency = max_pts / cubes;
    efficiency + 4.0 * prog
}

fn finish_hand_greedy(mut sim: GameState) -> f32 {
    let p_idx = sim.active_player as usize;
    while sim.hand_remaining() > 0 {
        let mask = sim.canonical_actions();
        let mut best_a = None;
        let mut best_val = f32::NEG_INFINITY;
        for a in mask.iter() {
            match Action::decode(a) {
                Some(Action::PlaceToken { color, hex }) => {
                    let p = &sim.players[p_idx];
                    let held_sanc = p.held_sanctuary_mask();
                    let mut nb = p.board;
                    let completed = nb.place_token_with_sanctuaries(hex, color, held_sanc);
                    if completed.is_none() {
                        continue;
                    }
                    let val = eval_board_heuristic(
                        &nb,
                        sim.config.side,
                        &p.active_cards,
                        p.completed_animal_points,
                        p.spirit_card,
                        p.spirit_settled,
                        sim.last_round_triggered,
                    ) + if completed.unwrap().is_some() { 6.0 } else { 0.0 };
                    if val > best_val {
                        best_val = val;
                        best_a = Some(a);
                    }
                }
                Some(Action::SettleCube { slot, hex }) => {
                    let p = &sim.players[p_idx];
                    let ac = p.active_cards[slot as usize];
                    let card = get_card(ac.card_id);
                    if ac.remaining_cubes == 1
                        || card.has_transient_state
                        || card.is_spirit
                        || (card.is_whisper && p.board.has_animal_cube(hex))
                    {
                        let mut next_st = sim;
                        next_st.apply_action(a);
                        let np = &next_st.players[p_idx];
                        let val = eval_board_heuristic(
                            &np.board,
                            next_st.config.side,
                            &np.active_cards,
                            np.completed_animal_points,
                            np.spirit_card,
                            np.spirit_settled,
                            next_st.last_round_triggered,
                        ) + 3.0;
                        if val > best_val {
                            best_val = val;
                            best_a = Some(a);
                        }
                    }
                }
                _ => {}
            }
        }
        if let Some(a) = best_a {
            sim.apply_action(a);
        } else {
            break;
        }
    }

    for _ in 0..4 {
        let mask = sim.canonical_actions();
        let mut settled = false;
        for a in mask.iter() {
            if matches!(
                Action::decode(a),
                Some(Action::SettleCube { .. } | Action::StoreSanctuaryCube { .. })
            ) {
                sim.apply_action(a);
                settled = true;
                break;
            }
        }
        if !settled {
            break;
        }
    }

    let p = &sim.players[p_idx];
    let mut bonus = 0.0f32;
    if !sim.drafted_this_turn && p.unfinished_cards() < 4 {
        for r in 0..sim.config.num_river() {
            let cid = sim.river[r];
            if cid != 0 && best_card_progress(&p.board, sim.config.side, cid) >= 0.999 {
                let card = get_card(cid);
                let first_pts = if card.point_len > 0 {
                    card.point_locations[0] as f32
                } else {
                    2.0
                };
                if first_pts > bonus {
                    bonus = first_pts;
                }
            }
        }
    }
    eval_board_heuristic(
        &p.board,
        sim.config.side,
        &p.active_cards,
        p.completed_animal_points,
        p.spirit_card,
        p.spirit_settled,
        sim.last_round_triggered,
    ) + bonus
}

fn greedy_simulate_pick_group(state: &GameState, g: u8) -> f32 {
    let mut sim = *state;
    sim.apply_action(Action::PickGroup(g).encode());
    finish_hand_greedy(sim)
}

impl Bot for GreedyTurnBot {
    fn select_action(&mut self, state: &GameState, rng: &mut Rng) -> u16 {
        let mask = state.canonical_actions();
        let cnt = mask.count();
        debug_assert!(cnt > 0, "no legal actions in GreedyTurnBot");
        if cnt == 1 {
            return mask.nth_set(0).unwrap();
        }

        let p_idx = state.active_player as usize;
        let p = &state.players[p_idx];

        if state.phase == Phase::ChooseSpirit {
            let mut color_counts = [0.0f32; NUM_COLORS];
            for h in 0..state.config.num_holes() {
                for s in 0..3 {
                    let c = state.central_holes[h][s];
                    if c != NO_COLOR {
                        color_counts[c as usize] += 1.0;
                    }
                }
            }
            for r in 0..state.config.num_river() {
                let cid = state.river[r];
                if cid != 0 {
                    let cm = get_card(cid).colors_mask;
                    for c in 0..NUM_COLORS {
                        if (cm & (1u8 << c)) != 0 {
                            color_counts[c] += 0.5;
                        }
                    }
                }
            }
            let mut best_opt = 0u8;
            let mut best_score = f32::NEG_INFINITY;
            for opt in 0..2u8 {
                let sid = p.spirit_options[opt as usize];
                let card = get_card(sid);
                let mut sc = if card.spirit_is_group { 1.0 } else { 0.5 };
                for c in 0..NUM_COLORS {
                    if (card.colors_mask & (1u8 << c)) != 0 {
                        sc += color_counts[c];
                    }
                }
                if sc > best_score {
                    best_score = sc;
                    best_opt = opt;
                }
            }
            return Action::ChooseSpirit(best_opt).encode();
        }

        let base_h = eval_board_heuristic(
            &p.board,
            state.config.side,
            &p.active_cards,
            p.completed_animal_points,
            p.spirit_card,
            p.spirit_settled,
            state.last_round_triggered,
        );

        // 1. Check StoreSanctuaryCube / SettleCube first
        let mut best_settle: Option<(u16, f32)> = None;
        for a in mask.iter() {
            match Action::decode(a) {
                Some(Action::StoreSanctuaryCube { slot }) => {
                    let ac = p.active_cards[slot as usize];
                    let card = get_card(ac.card_id);
                    let pts = if card.point_len > 0 {
                        card.point_locations[(card.point_len - 1) as usize] as f32
                    } else {
                        5.0
                    };
                    let val = 20.0 + pts;
                    if best_settle.map_or(true, |(_, bv)| val > bv) {
                        best_settle = Some((a, val));
                    }
                }
                Some(Action::SettleCube { slot, hex }) => {
                    let ac = p.active_cards[slot as usize];
                    let card = get_card(ac.card_id);
                    let mut sim = *state;
                    sim.apply_action(a);
                    let sp = &sim.players[p_idx];
                    let delta = eval_board_heuristic(
                        &sp.board,
                        sim.config.side,
                        &sp.active_cards,
                        sp.completed_animal_points,
                        sp.spirit_card,
                        sp.spirit_settled,
                        sim.last_round_triggered,
                    ) - base_h;
                    let mut bonus = 0.0f32;
                    if ac.remaining_cubes == 1 {
                        bonus += 8.0;
                    }
                    if card.has_transient_state {
                        bonus += 6.0;
                    }
                    if card.is_spirit {
                        bonus += 5.0;
                    }
                    if card.is_whisper && p.board.has_animal_cube(hex) {
                        bonus += 5.0;
                    }
                    let val = delta + bonus;
                    if val > 0.0 && best_settle.map_or(true, |(_, bv)| val > bv) {
                        best_settle = Some((a, val));
                    }
                }
                _ => {}
            }
        }
        if let Some((a, _)) = best_settle {
            return a;
        }

        // 2. If we have not picked a group yet, evaluate each central hole via 3-token greedy lookahead
        if !state.picked_group {
            // If we have 0 active cards and river cards are available, draft a strong card first so
            // token placement builds toward it.
            if p.unfinished_cards() == 0 && !state.drafted_this_turn {
                let mut best_draft: Option<(u16, f32)> = None;
                for a in mask.iter() {
                    if let Some(Action::DraftRiver(r)) = Action::decode(a) {
                        let sc = score_river_card(state, p_idx, state.river[r as usize]);
                        if best_draft.map_or(true, |(_, bv)| sc > bv) {
                            best_draft = Some((a, sc));
                        }
                    }
                }
                if let Some((a, sc)) = best_draft {
                    if sc >= 4.0 {
                        return a;
                    }
                }
            }

            let mut best_pick: Option<(u16, f32)> = None;
            for a in mask.iter() {
                if let Some(Action::PickGroup(g)) = Action::decode(a) {
                    let val = greedy_simulate_pick_group(state, g);
                    if best_pick.map_or(true, |(_, bv)| val > bv) {
                        best_pick = Some((a, val));
                    }
                }
            }
            if let Some((a, _)) = best_pick {
                return a;
            }
        }

        // 3. Place tokens from hand (with fast top-4 beam lookahead for multi-token combos)
        if state.hand_remaining() > 0 {
            let held_sanc = p.held_sanctuary_mask();
            let mut cands: Vec<(u16, f32)> = Vec::with_capacity(26);
            for a in mask.iter() {
                if let Some(Action::PlaceToken { color, hex }) = Action::decode(a) {
                    let mut nb = p.board;
                    let completed = nb.place_token_with_sanctuaries(hex, color, held_sanc);
                    if completed.is_none() {
                        continue;
                    }
                    let val = eval_board_heuristic(
                        &nb,
                        state.config.side,
                        &p.active_cards,
                        p.completed_animal_points,
                        p.spirit_card,
                        p.spirit_settled,
                        state.last_round_triggered,
                    ) - base_h
                        + if completed.unwrap().is_some() { 6.0 } else { 0.0 };
                    cands.push((a, val));
                }
            }
            if !cands.is_empty() {
                if state.hand_remaining() == 1 || cands.len() == 1 {
                    cands.sort_by(|a, b| b.1.total_cmp(&a.1));
                    return cands[0].0;
                }
                cands.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut best_a = cands[0].0;
                let mut best_val = f32::NEG_INFINITY;
                for &(a, _) in cands.iter().take(6) {
                    let mut sim = *state;
                    sim.apply_action(a);
                    let val = finish_hand_greedy(sim);
                    if val > best_val {
                        best_val = val;
                        best_a = a;
                    }
                }
                return best_a;
            }
        }

        // 4. Draft from river / sanctuary river (avoid dead high-cost cards in final 2 rounds)
        let late_game = p.board.empty_count() <= 5 || state.bag_remaining() <= 12;
        let unfinished = p.unfinished_cards();
        let mut best_draft: Option<(u16, f32)> = None;
        for a in mask.iter() {
            match Action::decode(a) {
                Some(Action::DraftRiver(r)) => {
                    let cid = state.river[r as usize];
                    let card = get_card(cid);
                    let prog = best_card_progress(&p.board, state.config.side, cid);
                    if prog >= 0.999 {
                        let sc = score_river_card(state, p_idx, cid) + 12.0;
                        if best_draft.map_or(true, |(_, bv)| sc > bv) {
                            best_draft = Some((a, sc));
                        }
                        continue;
                    }
                    if late_game && prog < 0.75 && card.point_len >= 3 {
                        continue;
                    }
                    let sc = score_river_card(state, p_idx, cid);
                    let threshold = if late_game {
                        7.5
                    } else if unfinished <= 1 {
                        2.5
                    } else if unfinished == 2 {
                        4.0
                    } else {
                        5.5
                    };
                    if sc >= threshold && best_draft.map_or(true, |(_, bv)| sc > bv) {
                        best_draft = Some((a, sc));
                    }
                }
                Some(Action::DraftSanctuary(s)) => {
                    if late_game {
                        continue;
                    }
                    let cid = state.sanctuary_river[s as usize];
                    let sc = score_river_card(state, p_idx, cid);
                    let threshold = if unfinished <= 2 { 5.0 } else { 6.5 };
                    if sc >= threshold && best_draft.map_or(true, |(_, bv)| sc > bv) {
                        best_draft = Some((a, sc));
                    }
                }
                _ => {}
            }
        }
        if let Some((a, _)) = best_draft {
            return a;
        }

        // 5. Solo discard river (discard lowest-synergy card) or EndTurn
        if state.is_solo() && !state.drafted_this_turn {
            let mut worst_discard: Option<(u16, f32)> = None;
            for a in mask.iter() {
                if let Some(Action::SoloDiscardRiver(r)) = Action::decode(a) {
                    let sc = score_river_card(state, p_idx, state.river[r as usize]);
                    if worst_discard.map_or(true, |(_, wv)| sc < wv) {
                        worst_discard = Some((a, sc));
                    }
                }
            }
            if let Some((a, _)) = worst_discard {
                return a;
            }
        }

        if mask.contains(Action::EndTurn.encode()) {
            return Action::EndTurn.encode();
        }

        // Fallback
        mask.nth_set(rng.gen_range(cnt as usize) as u32).unwrap()
    }
}

/// Direct neural-network policy bot (no tree search), using reusable scratch buffers.
pub struct NnPolicyBot<'a> {
    net: &'a HarmoniesNet,
    scratch: NnScratch,
    obs: ObsV1,
    out: NnOutput,
    temperature: f32,
    use_canonical_mask: bool,
}

impl<'a> NnPolicyBot<'a> {
    pub fn new(net: &'a HarmoniesNet, temperature: f32) -> Self {
        Self {
            scratch: net.make_scratch(),
            obs: ObsV1::zeroed(),
            out: NnOutput::zeroed(),
            net,
            temperature,
            use_canonical_mask: true,
        }
    }

    pub fn with_canonical_mask(mut self, use_canonical_mask: bool) -> Self {
        self.use_canonical_mask = use_canonical_mask;
        self
    }
}

impl<'a> Bot for NnPolicyBot<'a> {
    fn select_action(&mut self, state: &GameState, rng: &mut Rng) -> u16 {
        let mask = if self.use_canonical_mask {
            state.canonical_actions()
        } else {
            state.legal_actions()
        };
        let cnt = mask.count();
        debug_assert!(cnt > 0, "no legal actions in NnPolicyBot");
        if cnt == 1 {
            return mask.nth_set(0).unwrap();
        }

        encode_obs_into_version(
            state,
            self.use_canonical_mask,
            false,
            self.net.obs_version(),
            &mut self.obs,
        );
        self.net
            .forward_into(&self.obs, true, &mut self.scratch, &mut self.out);

        if self.temperature <= 0.0 {
            let mut best_a = mask.nth_set(0).unwrap();
            let mut best_l = f32::NEG_INFINITY;
            for a in mask.iter() {
                let l = self.out.policy_logits[a as usize];
                if l > best_l {
                    best_l = l;
                    best_a = a;
                }
            }
            return best_a;
        }

        let inv_t = 1.0f32 / self.temperature;
        let mut max_l = f32::NEG_INFINITY;
        for a in mask.iter() {
            let l = self.out.policy_logits[a as usize] * inv_t;
            if l > max_l {
                max_l = l;
            }
        }
        let mut probs = [0.0f32; NUM_ACTIONS];
        let mut sum = 0.0f32;
        for a in mask.iter() {
            let p = (self.out.policy_logits[a as usize] * inv_t - max_l).exp();
            probs[a as usize] = p;
            sum += p;
        }
        if !sum.is_finite() || sum <= 0.0 {
            return mask.nth_set(rng.gen_range(cnt as usize) as u32).unwrap();
        }
        let u = ((rng.next_u64() >> 40) as f32) * (1.0 / ((1u32 << 24) as f32)) * sum;
        let mut acc = 0.0f32;
        let mut last = mask.nth_set(0).unwrap();
        for a in mask.iter() {
            last = a;
            acc += probs[a as usize];
            if u <= acc {
                return a;
            }
        }
        last
    }
}
