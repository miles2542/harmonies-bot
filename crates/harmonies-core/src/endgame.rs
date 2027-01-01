use crate::action::{
    DRAFT_RIVER_BASE, END_TURN_ACTION, PICK_GROUP_BASE, PLACE_TOKEN_BASE, SETTLE_CUBE_BASE,
    STORE_SANCTUARY_CUBE_BASE,
};
use crate::cards::legal_cube_hexes_mask;
use crate::macro_search::{MacroSeq, MAX_MACRO_SEQ};
use crate::state::{GameState, Phase, MAX_RIVER};

/// Number of other players who still take a turn in the current round after `active_player`.
#[inline]
pub fn turns_after_hero(state: &GameState) -> usize {
    let np = state.config.num_players as usize;
    if np <= 1 {
        return 0;
    }
    let start = state.starting_player as usize;
    let hero = state.active_player as usize;
    let hero_pos = (hero + np - start) % np;
    np.saturating_sub(1 + hero_pos)
}

/// True when the active player is guaranteed to have no further turns after this one.
#[inline]
pub fn is_final_hero_turn(state: &GameState) -> bool {
    state.phase == Phase::TurnPlay && state.last_round_triggered
}

/// True when the active player is last in round order and can end the game immediately on this turn.
#[inline]
pub fn can_close_immediately_as_last_seat(state: &GameState) -> bool {
    if state.phase != Phase::TurnPlay || state.last_round_triggered || turns_after_hero(state) != 0 {
        return false;
    }
    let empty = state.players[state.active_player as usize].board.empty_count();
    empty <= 5 || state.bag_remaining() <= 3
}

#[derive(Copy, Clone)]
pub struct EndgameTurn {
    pub seq: MacroSeq,
    pub end_state: GameState,
    pub hash: (u64, u64),
    pub total: u16,
    pub cubes: u8,
    pub first_hole: u8,
}

#[inline]
fn score_key(state: &GameState, hero: usize) -> (u16, u8) {
    let sb = state.score_player(hero);
    (sb.total, sb.cubes_placed)
}

/// Bounded exact DFS resolving post-placement cubes, sanctuary storage, and immediate-cube river drafts.
fn resolve_post_place_dfs(
    st: GameState,
    seq: MacroSeq,
    hero: usize,
    nodes_left: &mut u32,
    best_key: &mut (u16, u8),
    best_out: &mut Option<(GameState, MacroSeq)>,
) {
    if *nodes_left == 0 || (seq.len as usize) >= MAX_MACRO_SEQ - 1 {
        return;
    }
    *nodes_left -= 1;

    let mask = st.canonical_actions();
    let mut branched = false;

    // 1. Try canonical SettleCube actions (already ordered ascending by `last_cube_key`).
    for a in (SETTLE_CUBE_BASE as u16)..(STORE_SANCTUARY_CUBE_BASE as u16) {
        if !mask.contains(a) {
            continue;
        }
        branched = true;
        let mut ns = st;
        ns.apply_action(a);
        let mut nseq = seq;
        nseq.push(a);
        resolve_post_place_dfs(ns, nseq, hero, nodes_left, best_key, best_out);
        if *nodes_left == 0 {
            break;
        }
    }

    // 2. Try StoreSanctuaryCube actions (always strictly improving on last cube).
    for a in (STORE_SANCTUARY_CUBE_BASE as u16)..(END_TURN_ACTION as u16) {
        if !mask.contains(a) || *nodes_left == 0 {
            continue;
        }
        branched = true;
        let mut ns = st;
        ns.apply_action(a);
        let mut nseq = seq;
        nseq.push(a);
        resolve_post_place_dfs(ns, nseq, hero, nodes_left, best_key, best_out);
    }

    // 3. If a river draft is legal (slot free, either initially or after completing a card),
    //    try ONLY river cards that immediately have >= 1 legal cube placement on the current board.
    if !st.drafted_this_turn && *nodes_left > 0 {
        let board = &st.players[hero].board;
        let side = st.config.side;
        for r in 0..MAX_RIVER {
            let a = (DRAFT_RIVER_BASE + r) as u16;
            if !mask.contains(a) {
                continue;
            }
            let cid = st.river[r];
            if cid == 0 || legal_cube_hexes_mask(board, side, cid) == 0 {
                continue;
            }
            branched = true;
            let mut ns = st;
            ns.apply_action(a);
            let mut nseq = seq;
            nseq.push(a);
            resolve_post_place_dfs(ns, nseq, hero, nodes_left, best_key, best_out);
            if *nodes_left == 0 {
                break;
            }
        }
    }

    // Evaluate EndTurn whenever no further improving cube/draft was available (or always at leaves).
    if (!branched || *nodes_left == 0) && mask.contains(END_TURN_ACTION as u16) {
        let mut ns = st;
        ns.apply_action(END_TURN_ACTION as u16);
        let mut nseq = seq;
        nseq.push(END_TURN_ACTION as u16);
        let k = score_key(&ns, hero);
        if best_out.is_none() || k > *best_key {
            *best_key = k;
            *best_out = Some((ns, nseq));
        }
    }
}

/// Fast zero-NN-eval exact cube-burst completion for any post-placement state (`hand_remaining == 0`).
/// Returns `Some((end_state, full_seq))` if at least one cube/store/immediate-draft action is available.
pub fn best_cube_burst_completion(
    state: &GameState,
    prefix_seq: MacroSeq,
    max_nodes: u32,
) -> Option<(GameState, MacroSeq)> {
    if state.phase != Phase::TurnPlay || !state.picked_group || state.hand_remaining() != 0 {
        return None;
    }
    let hero = state.active_player as usize;
    let mask = state.canonical_actions();
    let has_cube_or_store = ((SETTLE_CUBE_BASE as u16)..(END_TURN_ACTION as u16))
        .any(|a| mask.contains(a));
    let mut has_imm_draft = false;
    if !has_cube_or_store && !state.drafted_this_turn {
        let board = &state.players[hero].board;
        let side = state.config.side;
        for r in 0..MAX_RIVER {
            let a = (DRAFT_RIVER_BASE + r) as u16;
            if mask.contains(a) {
                let cid = state.river[r];
                if cid != 0 && legal_cube_hexes_mask(board, side, cid) != 0 {
                    has_imm_draft = true;
                    break;
                }
            }
        }
    }
    if !has_cube_or_store && !has_imm_draft {
        return None;
    }

    let mut nodes_left = max_nodes.max(8);
    let mut best_key = (0u16, 0u8);
    let mut best_out = None;
    resolve_post_place_dfs(*state, prefix_seq, hero, &mut nodes_left, &mut best_key, &mut best_out);
    best_out
}

fn push_candidate(out: &mut Vec<EndgameTurn>, cand: EndgameTurn, cap: usize) {
    for existing in out.iter_mut() {
        if existing.hash == cand.hash {
            if (cand.total, cand.cubes) > (existing.total, existing.cubes) {
                *existing = cand;
            }
            return;
        }
    }
    out.push(cand);
    if out.len() > cap.saturating_mul(3).max(24) {
        out.sort_unstable_by(|a, b| (b.total, b.cubes).cmp(&(a.total, a.cubes)));
        out.truncate(cap.saturating_mul(2).max(16));
    }
}

/// Exact deterministic combinatorial solver for a player's final turn (or immediate game-closing turns).
/// Enumerates all legal holes and canonical 3-token placements (bounded by `max_nodes`), resolving
/// exact post-placement cube bursts, sanctuary storage, and immediate-cube river drafts.
pub fn solve_final_turn(
    state: &GameState,
    max_top_k: usize,
    max_nodes: u32,
    require_immediate_close: bool,
) -> Vec<EndgameTurn> {
    if state.phase != Phase::TurnPlay || max_top_k == 0 {
        return Vec::new();
    }
    let hero = state.active_player as usize;
    let empty_now = state.players[hero].board.empty_count();
    let per_step_branch_cap: usize = if empty_now <= 6 {
        26
    } else if empty_now <= 9 {
        10
    } else {
        6
    };

    let mut results: Vec<EndgameTurn> = Vec::with_capacity(max_top_k * 2 + 8);
    let mut place_nodes_left = max_nodes.max(64);
    let mut scored_places: Vec<(u16, i32)> = Vec::with_capacity(64);

    #[allow(clippy::too_many_arguments)]
    fn dfs_place(
        st: GameState,
        seq: MacroSeq,
        hero: usize,
        first_hole: u8,
        branch_cap: usize,
        require_close: bool,
        place_nodes_left: &mut u32,
        scored_places: &mut Vec<(u16, i32)>,
        results: &mut Vec<EndgameTurn>,
        max_top_k: usize,
    ) {
        if *place_nodes_left == 0 || (seq.len as usize) >= MAX_MACRO_SEQ - 1 {
            return;
        }
        let rem = st.hand_remaining();
        if rem == 0 {
            if require_close
                && st.players[hero].board.empty_count() > 2
                && st.bag_remaining() > 3
            {
                return;
            }
            let mut cube_nodes = 48u32;
            let mut best_key = (0u16, 0u8);
            let mut best_out: Option<(GameState, MacroSeq)> = None;
            resolve_post_place_dfs(st, seq, hero, &mut cube_nodes, &mut best_key, &mut best_out);
            if let Some((end_st, end_seq)) = best_out {
                let hash = end_st.obs_hash_128();
                push_candidate(
                    results,
                    EndgameTurn {
                        seq: end_seq,
                        end_state: end_st,
                        hash,
                        total: best_key.0,
                        cubes: best_key.1,
                        first_hole,
                    },
                    max_top_k,
                );
            }
            return;
        }

        // If require_close, prune branches that cannot reach empty <= 2 with remaining tokens.
        if require_close && st.bag_remaining() > 3 {
            let empty_cur = st.players[hero].board.empty_count();
            if empty_cur > 2 + rem {
                return;
            }
        }

        let mask = st.canonical_actions();
        let mut actions: [u16; 32] = [0; 32];
        let mut n_act = 0usize;

        if branch_cap >= 26 {
            for a in (PLACE_TOKEN_BASE as u16)..(SETTLE_CUBE_BASE as u16) {
                if mask.contains(a) && n_act < actions.len() {
                    actions[n_act] = a;
                    n_act += 1;
                }
            }
        } else {
            scored_places.clear();
            let base_sc = st.score_player(hero).total as i32;
            for a in (PLACE_TOKEN_BASE as u16)..(SETTLE_CUBE_BASE as u16) {
                if !mask.contains(a) {
                    continue;
                }
                let mut tmp = st;
                tmp.apply_action(a);
                let delta = tmp.score_player(hero).total as i32 - base_sc;
                // Small bonus for unlocking legal cubes on active cards.
                let mut cube_bonus = 0i32;
                let b = &tmp.players[hero].board;
                let side = tmp.config.side;
                for slot in 0..4 {
                    let ac = tmp.players[hero].active_cards[slot];
                    if ac.card_id != 0 && ac.remaining_cubes > 0 {
                        cube_bonus += legal_cube_hexes_mask(b, side, ac.card_id).count_ones() as i32;
                    }
                }
                scored_places.push((a, delta * 4 + cube_bonus * 3));
            }
            scored_places.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for &(a, _) in scored_places.iter().take(branch_cap) {
                if n_act < actions.len() {
                    actions[n_act] = a;
                    n_act += 1;
                }
            }
        }

        for &a in &actions[..n_act] {
            if *place_nodes_left == 0 {
                break;
            }
            *place_nodes_left -= 1;
            let mut ns = st;
            ns.apply_action(a);
            let mut nseq = seq;
            nseq.push(a);
            dfs_place(
                ns,
                nseq,
                hero,
                first_hole,
                branch_cap,
                require_close,
                place_nodes_left,
                scored_places,
                results,
                max_top_k,
            );
        }
    }

    if !state.picked_group {
        let mask = state.canonical_actions();
        let mut holes: [u16; 5] = [0; 5];
        let mut n_holes = 0usize;
        for g in 0..5usize {
            let a = (PICK_GROUP_BASE + g) as u16;
            if mask.contains(a) {
                holes[n_holes] = a;
                n_holes += 1;
            }
        }
        let budget_per_hole = (place_nodes_left / (n_holes.max(1) as u32)).max(32);
        for &a in &holes[..n_holes] {
            let mut ns = *state;
            ns.apply_action(a);
            let mut seq = MacroSeq::new();
            seq.push(a);
            let mut hole_budget = budget_per_hole;
            dfs_place(
                ns,
                seq,
                hero,
                (a as usize - PICK_GROUP_BASE) as u8,
                per_step_branch_cap,
                require_immediate_close,
                &mut hole_budget,
                &mut scored_places,
                &mut results,
                max_top_k,
            );
        }
    } else {
        dfs_place(
            *state,
            MacroSeq::new(),
            hero,
            255,
            per_step_branch_cap,
            require_immediate_close,
            &mut place_nodes_left,
            &mut scored_places,
            &mut results,
            max_top_k,
        );
    }

    results.sort_unstable_by(|a, b| (b.total, b.cubes).cmp(&(a.total, a.cubes)));

    if max_top_k > 1 && results.len() > max_top_k {
        // Ensure top candidate from each distinct hole survives for opponent-denial search.
        let mut kept: Vec<EndgameTurn> = Vec::with_capacity(max_top_k);
        let mut seen_hole = [false; 5];
        for &r in &results {
            let h = r.first_hole as usize;
            if h < 5 && !seen_hole[h] && kept.len() < max_top_k {
                seen_hole[h] = true;
                kept.push(r);
            }
        }
        for &r in &results {
            if kept.len() >= max_top_k {
                break;
            }
            if !kept.iter().any(|k| k.hash == r.hash) {
                kept.push(r);
            }
        }
        kept.sort_unstable_by(|a, b| (b.total, b.cubes).cmp(&(a.total, a.cubes)));
        return kept;
    }

    if results.len() > max_top_k {
        results.truncate(max_top_k);
    }
    results
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::Color;
    use crate::cards::ActiveCard;
    use crate::geometry::BoardSide;
    use crate::state::{GameConfig, Rng};

    #[test]
    fn endgame_solver_finds_complete_draft_cube_chain() {
        let mut rng = Rng::new(42);
        let mut st = GameState::new_game(
            GameConfig::with_expansions(2, BoardSide::SideB, false, true, false, false),
            &mut rng,
        );
        // Set up near-end final turn on Side B with 4 cards and 1 cube away from completing card #5 (G + Bl*).
        st.last_round_triggered = true;
        st.active_player = 1;
        st.starting_player = 0;
        let b = &mut st.players[1].board;
        // Fill 20 hexes with Blue/Green/Yellow so empty = 5.
        for h in 0..20u8 {
            let col = match h % 3 {
                0 => Color::Blue,
                1 => Color::Green,
                _ => Color::Yellow,
            };
            let _ = b.place_token(h, col);
        }
        st.players[1].active_cards = [
            ActiveCard { card_id: 5, remaining_cubes: 1 },
            ActiveCard { card_id: 31, remaining_cubes: 2 },
            ActiveCard { card_id: 21, remaining_cubes: 3 },
            ActiveCard { card_id: 26, remaining_cubes: 3 },
        ];
        // Put card #5's cousin (#31: G + Y*) in river slot 0 so completing #5 frees a slot to draft & cube!
        st.river[0] = 31;

        let turns = solve_final_turn(&st, 8, 1024, false);
        assert!(!turns.is_empty(), "endgame solver returned no turns");
        // Verify best turn is 100% legal and increases score significantly.
        let base_sc = st.score_player(1).total;
        let best = turns[0];
        let mut replay = st;
        for &a in best.seq.as_slice() {
            assert!(replay.legal_actions().contains(a), "illegal endgame action {a}");
            replay.apply_action(a);
        }
        assert_eq!(replay.phase, Phase::AwaitingRefill);
        assert!(best.total > base_sc, "best={} <= base={}", best.total, base_sc);
        assert_eq!(replay.score_player(1).total, best.total);
    }

    #[test]
    fn settle_cube_canonicalization_is_lossless() {
        let mut rng = Rng::new(7);
        let mut st = GameState::new_game(
            GameConfig::with_expansions(2, BoardSide::SideB, false, true, false, false),
            &mut rng,
        );
        // Build a board with multiple legal cubes on 2 cards.
        let b = &mut st.players[0].board;
        let _ = b.place_token(0, Color::Green);
        let _ = b.place_token(1, Color::Blue);
        let _ = b.place_token(4, Color::Blue);
        let _ = b.place_token(5, Color::Yellow);
        let _ = b.place_token(8, Color::Yellow);
        st.players[0].active_cards[0] = ActiveCard { card_id: 5, remaining_cubes: 3 };
        st.players[0].active_cards[1] = ActiveCard { card_id: 31, remaining_cubes: 3 };
        st.picked_group = true;
        st.hand_tokens = [0; 6];
        st.drafted_this_turn = true;

        // Collect all terminal cube subsets via legal_actions vs canonical_actions.
        fn collect(st: GameState, canon: bool, out: &mut Vec<(u64, u64)>) {
            let mask = if canon { st.canonical_actions() } else { st.legal_actions() };
            for a in (SETTLE_CUBE_BASE as u16)..(STORE_SANCTUARY_CUBE_BASE as u16) {
                if mask.contains(a) {
                    let mut ns = st;
                    ns.apply_action(a);
                    collect(ns, canon, out);
                }
            }
            let h = st.obs_hash_128();
            if !out.contains(&h) {
                out.push(h);
            }
        }
        let mut all_leg = Vec::new();
        let mut all_can = Vec::new();
        collect(st, false, &mut all_leg);
        collect(st, true, &mut all_can);
        all_leg.sort_unstable();
        all_can.sort_unstable();
        assert_eq!(all_leg, all_can, "SettleCube canonicalization lost reachable states!");
    }
}
