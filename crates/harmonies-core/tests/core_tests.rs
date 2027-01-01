use std::collections::HashSet;
use std::mem::size_of;

use harmonies_core::{
    coord_to_idx, get_card, get_card_placement, legal_cube_hexes_mask, next_stack_state,
    score_player, solo_suns, Action, ActiveCard, Board, BoardSide, Color, GameConfig, GameState,
    Phase, Rng, StackState, BUILDING_STATE_MASK, END_TURN_ACTION, ILLEGAL, NEIGHBORS, NO_HEX,
    NUM_ANIMAL_CARDS, NUM_CARDS, NUM_COLORS, PLACE_TRANSITION, SANCTUARY_STEPS,
    SIDE_D_NON_ARID_MASK, TOTAL_TOKENS,
};

#[test]
fn compact_struct_sizes() {
    assert!(
        size_of::<Board>() <= 44,
        "Board too large: {} bytes",
        size_of::<Board>()
    );
    assert!(
        size_of::<GameState>() <= 512,
        "GameState unexpectedly large: {} bytes",
        size_of::<GameState>()
    );
}

#[test]
fn geometry_symmetry_and_counts() {
    for side in [
        BoardSide::SideA,
        BoardSide::SideB,
        BoardSide::SideC,
        BoardSide::SideD,
    ] {
        let count = side.hex_count();
        assert_eq!(side.active_mask().count_ones() as usize, count);
        for i in 0..count {
            let (c, r) = side.coords()[i];
            assert_eq!(coord_to_idx(side, c, r), Some(i as u8));
            for d in 0..6 {
                let nb = side.neighbors()[i][d];
                if nb != NO_HEX {
                    assert!((nb as usize) < count);
                    let opp = (d + 3) % 6;
                    assert_eq!(
                        side.neighbors()[nb as usize][opp], i as u8,
                        "neighbor asymmetry on {side:?} hex {i} dir {d}"
                    );
                }
            }
        }
    }
    assert_eq!(BoardSide::SideA.hex_count(), 23);
    assert_eq!(BoardSide::SideB.hex_count(), 25);
    assert_eq!(BoardSide::SideC.hex_count(), 26);
    assert_eq!(BoardSide::SideD.hex_count(), 25);
    assert_eq!(coord_to_idx(BoardSide::SideA, 1, 4), None);
    assert_eq!(coord_to_idx(BoardSide::SideA, 3, 4), None);
    assert_eq!(coord_to_idx(BoardSide::SideB, 6, 3), Some(24));
    assert_eq!(coord_to_idx(BoardSide::SideB, 5, 3), None);
    assert_eq!(coord_to_idx(BoardSide::SideC, 3, 2), None); // central crater
    assert_eq!(SIDE_D_NON_ARID_MASK.count_ones(), 7);
    assert_eq!(NUM_CARDS, 72);
}

#[test]
fn stacking_transition_table_exact_and_no_height3_red() {
    let legal: &[(StackState, Color, StackState)] = &[
        (StackState::Empty, Color::Blue, StackState::Water),
        (StackState::Empty, Color::Grey, StackState::Mountain1),
        (StackState::Empty, Color::Brown, StackState::Trunk1),
        (StackState::Empty, Color::Green, StackState::Tree1),
        (StackState::Empty, Color::Yellow, StackState::Field),
        (StackState::Empty, Color::Red, StackState::Red1),
        (StackState::Mountain1, Color::Grey, StackState::Mountain2),
        (StackState::Mountain1, Color::Red, StackState::BuildingGrey),
        (StackState::Mountain2, Color::Grey, StackState::Mountain3),
        (StackState::Trunk1, Color::Brown, StackState::Trunk2),
        (StackState::Trunk1, Color::Green, StackState::Tree2),
        (StackState::Trunk1, Color::Red, StackState::BuildingBrown),
        (StackState::Trunk2, Color::Green, StackState::Tree3),
        (StackState::Red1, Color::Red, StackState::BuildingRed),
    ];

    for st in 0..15u8 {
        for c in 0..NUM_COLORS {
            let expected = legal
                .iter()
                .find(|(s, col, _)| *s as u8 == st && *col as usize == c)
                .map(|(_, _, next)| *next as u8)
                .unwrap_or(ILLEGAL);
            assert_eq!(
                PLACE_TRANSITION[st as usize][c], expected,
                "mismatch at state={st}, color={c}"
            );
        }
    }

    // Explicitly reject height-3 buildings.
    assert_eq!(
        PLACE_TRANSITION[StackState::Mountain2 as usize][Color::Red as usize],
        ILLEGAL
    );
    assert_eq!(
        PLACE_TRANSITION[StackState::Trunk2 as usize][Color::Red as usize],
        ILLEGAL
    );
    assert_eq!(
        PLACE_TRANSITION[StackState::BuildingGrey as usize][Color::Red as usize],
        ILLEGAL
    );
    assert_eq!(
        PLACE_TRANSITION[StackState::BuildingBrown as usize][Color::Red as usize],
        ILLEGAL
    );
    assert_eq!(
        PLACE_TRANSITION[StackState::BuildingRed as usize][Color::Red as usize],
        ILLEGAL
    );
}

#[test]
fn building_pattern_rejects_bare_red1() {
    assert_eq!(BUILDING_STATE_MASK & (1u16 << StackState::Red1 as u8), 0);
    assert_ne!(
        BUILDING_STATE_MASK & (1u16 << StackState::BuildingGrey as u8),
        0
    );
    assert_ne!(
        BUILDING_STATE_MASK & (1u16 << StackState::BuildingBrown as u8),
        0
    );
    assert_ne!(
        BUILDING_STATE_MASK & (1u16 << StackState::BuildingRed as u8),
        0
    );

    // Card 6: Bldg (0) -> Water* (3).
    let side = BoardSide::SideA;
    let h0 = coord_to_idx(side, 2, 2).unwrap();
    let h1 = NEIGHBORS[side.index()][h0 as usize][3];

    let mut b = Board::new(side);
    b.set_cell(side, h0, StackState::Red1, false);
    b.set_cell(side, h1, StackState::Water, false);
    assert_eq!(legal_cube_hexes_mask(&b, side, 6), 0);

    for bldg in [
        StackState::BuildingGrey,
        StackState::BuildingBrown,
        StackState::BuildingRed,
    ] {
        b.set_cell(side, h0, bldg, false);
        assert_eq!(legal_cube_hexes_mask(&b, side, 6), 1u32 << h1);
    }
}

#[test]
fn precomputed_placements_match_neighbor_walk() {
    for side in [
        BoardSide::SideA,
        BoardSide::SideB,
        BoardSide::SideC,
        BoardSide::SideD,
    ] {
        let count = side.hex_count();
        let nb = side.neighbors();
        for cid in 1..=62u8 {
            let card = get_card(cid);
            // Independent brute-force reference for legal_cube_hexes_mask on random boards.
            let mut rng = Rng::new(0x1234_5678 + cid as u64 + side.index() as u64 * 100);
            for _ in 0..8 {
                let mut b = Board::new(side);
                for h in 0..count as u8 {
                    let st = StackState::from_u8((rng.gen_range(15)) as u8).unwrap();
                    let has_cube = st != StackState::Empty && rng.gen_range(10) == 0;
                    b.set_cell(side, h, st, has_cube);
                }

                let fast = legal_cube_hexes_mask(&b, side, cid);
                let mut brute = 0u32;
                for start in 0..count as u8 {
                    for mirror in [false, true] {
                        for rot in 0..6 {
                            let mut ok = true;
                            let mut cur = start;
                            let mut used = 0u32;
                            let mut cube_h = NO_HEX;
                            for si in 0..card.pattern_len as usize {
                                let step = card.pattern[si];
                                if si > 0 {
                                    let pos = step.position as usize % 6;
                                    let d = if mirror { (6 - pos + rot) % 6 } else { (pos + rot) % 6 };
                                    cur = nb[cur as usize][d];
                                    if cur == NO_HEX {
                                        ok = false;
                                        break;
                                    }
                                }
                                let bit = 1u32 << cur;
                                if (used & bit) != 0 {
                                    ok = false;
                                    break;
                                }
                                used |= bit;
                                if (step.state_mask & (1u16 << b.state_raw(cur))) == 0 {
                                    ok = false;
                                    break;
                                }
                                if step.allow_cube {
                                    let blocked = if card.is_whisper {
                                        b.has_whisper_cube(cur)
                                    } else {
                                        b.has_animal_cube(cur)
                                    };
                                    if blocked {
                                        ok = false;
                                        break;
                                    }
                                    cube_h = cur;
                                }
                            }
                            if ok && cube_h != NO_HEX {
                                brute |= 1u32 << cube_h;
                            }
                        }
                    }
                }
                assert_eq!(
                    fast, brute,
                    "placement mismatch side={side:?} card={cid}"
                );
            }
        }
    }

    // Smoke-check PatternPlacement helper shape.
    let h = coord_to_idx(BoardSide::SideA, 2, 2).unwrap();
    let p = get_card_placement(BoardSide::SideA, 1, h, 0);
    assert_eq!(p.cube_hex, h);
    assert_eq!(p.len, 3);
    assert_eq!(p.reqs[0].0, h);
}

#[test]
fn side_a_cyclic_river_diameter() {
    let side = BoardSide::SideA;
    let mut b = Board::new(side);
    // Ring of 6 blue hexes around (2, 2): diameter in edges = 3 -> length = 4 hexes -> 8 pts.
    let center = coord_to_idx(side, 2, 2).unwrap();
    for d in 0..6 {
        let h = NEIGHBORS[side.index()][center as usize][d];
        assert_ne!(h, NO_HEX);
        b.set_cell(side, h, StackState::Water, false);
    }
    let no_cards = [ActiveCard::default(); 4];
    let sb = score_player(&b, side, &no_cards, 0, 0, false);
    assert_eq!(sb.water, 8);
    assert_eq!(sb.total, 8);
}

#[test]
fn side_b_islands_scoring() {
    let side = BoardSide::SideB;
    let mut b = Board::new(side);
    let no_cards = [ActiveCard::default(); 4];
    // Empty board = 1 island = 5 pts.
    assert_eq!(score_player(&b, side, &no_cards, 0, 0, false).water, 5);
    // Cut off col 0 using col 1 completely filled with water -> 2 islands = 10 pts.
    for r in 0..3 {
        b.set_cell(
            side,
            coord_to_idx(side, 1, r).unwrap(),
            StackState::Water,
            false,
        );
    }
    assert_eq!(score_player(&b, side, &no_cards, 0, 0, false).water, 10);
}

#[test]
fn all_ten_spirit_cards_score_correctly() {
    let side = BoardSide::SideA;
    let no_cards = [ActiveCard::default(); 4];
    let mut b = Board::new(side);

    // 3 fields in a group (col 0: 0,1,2), 1 isolated field (col 4: 0).
    for r in 0..3 {
        b.set_cell(side, coord_to_idx(side, 0, r).unwrap(), StackState::Field, false);
    }
    b.set_cell(side, coord_to_idx(side, 4, 0).unwrap(), StackState::Field, false);

    // Trees: 1x Tree1, 1x Tree2, 1x Tree3.
    b.set_cell(side, coord_to_idx(side, 2, 0).unwrap(), StackState::Tree1, false);
    b.set_cell(side, coord_to_idx(side, 2, 1).unwrap(), StackState::Tree2, false);
    b.set_cell(side, coord_to_idx(side, 2, 2).unwrap(), StackState::Tree3, false);

    // Buildings: 2 adjacent (col 4: 2,3) + 1 isolated (col 2: 4) + 1 bare Red1 (ignored).
    b.set_cell(side, coord_to_idx(side, 4, 2).unwrap(), StackState::BuildingGrey, false);
    b.set_cell(side, coord_to_idx(side, 4, 3).unwrap(), StackState::BuildingBrown, false);
    b.set_cell(side, coord_to_idx(side, 2, 4).unwrap(), StackState::BuildingRed, false);
    b.set_cell(side, coord_to_idx(side, 4, 4).unwrap(), StackState::Red1, false);

    // Mountains: 1x M1 (isolated), 1x M2 (isolated), 1x M3 (isolated).
    b.set_cell(side, coord_to_idx(side, 0, 4).unwrap(), StackState::Mountain1, false);
    b.set_cell(side, coord_to_idx(side, 1, 3).unwrap(), StackState::Mountain2, false);
    b.set_cell(side, coord_to_idx(side, 3, 0).unwrap(), StackState::Mountain3, false);

    // Water: group of 2 (col 1: 0,1) + 1 isolated (col 3: 3).
    b.set_cell(side, coord_to_idx(side, 1, 0).unwrap(), StackState::Water, false);
    b.set_cell(side, coord_to_idx(side, 1, 1).unwrap(), StackState::Water, false);
    b.set_cell(side, coord_to_idx(side, 3, 3).unwrap(), StackState::Water, false);

    let expected: &[(u8, u16)] = &[
        (33, 12), // 10 (group of 3) + 2 (group of 1)
        (34, 10), // 2 groups * 5
        (35, 8),  // 4 * (1 tree2 + 1 tree3)
        (36, 7),  // 3 * (1 tree1 + 1 tree2) + 1 tree3
        (37, 8),  // 2 building groups * 4 (Red1 ignored)
        (38, 6),  // 1 building group >=2 * 6
        (39, 8),  // 4 * (1 M2 + 1 M3)
        (40, 7),  // 3 * (1 M1 + 1 M2) + 1 M3
        (41, 7),  // 1 water group >=2 * 7
        (42, 6),  // 3 water tokens * 2
    ];

    for &(id, exp) in expected {
        assert_eq!(
            score_player(&b, side, &no_cards, 0, id, false).spirit,
            0,
            "unsettled spirit {id} should score 0"
        );
        assert_eq!(
            score_player(&b, side, &no_cards, 0, id, true).spirit,
            exp,
            "spirit {id} mismatch"
        );
    }
}

#[test]
fn cube_interleave_before_stacking_and_completing_4th_card_unlocks_draft() {
    let cfg = GameConfig::new(2, BoardSide::SideA, false);
    let mut st = GameState::new_empty(cfg);
    st.phase = Phase::TurnPlay;
    st.picked_group = true;
    st.hand_tokens[Color::Grey as usize] = 1;
    st.river[0] = 5;

    // Card 26: Field(0) -> Mountain1*(3).
    let h_field = coord_to_idx(BoardSide::SideA, 2, 2).unwrap();
    let h_m1 = NEIGHBORS[BoardSide::SideA.index()][h_field as usize][3];
    st.players[0].board.set_cell(BoardSide::SideA, h_field, StackState::Field, false);
    st.players[0].board.set_cell(BoardSide::SideA, h_m1, StackState::Mountain1, false);

    // Fill all 4 slots; slot 0 has remaining_cubes = 1 so settling unlocks DraftRiver(0).
    st.players[0].active_cards = [
        ActiveCard { card_id: 26, remaining_cubes: 1 },
        ActiveCard { card_id: 1, remaining_cubes: 3 },
        ActiveCard { card_id: 2, remaining_cubes: 3 },
        ActiveCard { card_id: 3, remaining_cubes: 4 },
    ];

    let legal = st.legal_actions();
    assert!(!legal.contains(Action::DraftRiver(0).encode()));
    let settle = Action::SettleCube { slot: 0, hex: h_m1 }.encode();
    assert!(legal.contains(settle));
    assert!(st.has_cube_interleave_risk());

    // Settle BEFORE placing Grey on h_m1.
    st.apply_action(settle);
    assert_eq!(st.players[0].completed_animal_count, 1);
    assert_eq!(st.players[0].animal_cubes_placed, 1);
    assert_eq!(st.players[0].unfinished_cards(), 3);

    // Now drafting is unlocked mid-turn!
    let legal2 = st.legal_actions();
    assert!(legal2.contains(Action::DraftRiver(0).encode()));
    // And h_m1 is now locked by the cube so Grey cannot be stacked there.
    assert!(!legal2.contains(Action::PlaceToken { color: Color::Grey, hex: h_m1 }.encode()));
}

#[test]
fn canonical_actions_preserve_all_reachable_turn_end_states() {
    let enumerate_turn_ends = |start: &GameState, use_canonical: bool| -> HashSet<u64> {
        let mut out = HashSet::new();
        let mut visited = HashSet::new();
        let mut stack = vec![*start];
        while let Some(st) = stack.pop() {
            if st.phase == Phase::AwaitingRefill {
                out.insert(st.zobrist_hash());
                continue;
            }
            let key = st.zobrist_hash();
            if !visited.insert(key) {
                continue;
            }
            let mask = if use_canonical {
                st.canonical_actions()
            } else {
                st.legal_actions()
            };
            for a in mask.iter() {
                let mut next = st;
                next.apply_action(a);
                stack.push(next);
            }
        }
        out
    };

    // Case 1: 3 identical Blue tokens on a tiny synthetic board (6x reduction!).
    let cfg = GameConfig::new(2, BoardSide::SideA, false);
    let mut st = GameState::new_empty(cfg);
    st.phase = Phase::TurnPlay;
    st.picked_group = true;
    st.hand_tokens[Color::Blue as usize] = 3;
    // Occupy all but 4 hexes so enumeration is instant.
    for h in 0..19u8 {
        st.players[0].board.set_cell(BoardSide::SideA, h, StackState::Field, false);
    }
    let full = enumerate_turn_ends(&st, false);
    let canon = enumerate_turn_ends(&st, true);
    assert_eq!(full, canon);
    assert_eq!(full.len(), 4); // C(4,3) = 4

    // Case 2: Mixed colors with stacking possibility (Brown, Green, Blue) and NO transient mountain card.
    let mut st2 = GameState::new_empty(cfg);
    st2.phase = Phase::TurnPlay;
    st2.picked_group = true;
    st2.hand_tokens[Color::Brown as usize] = 1;
    st2.hand_tokens[Color::Green as usize] = 1;
    st2.hand_tokens[Color::Blue as usize] = 1;
    for h in 0..20u8 {
        st2.players[0].board.set_cell(BoardSide::SideA, h, StackState::Water, false);
    }
    st2.players[0].active_cards[0] = ActiveCard { card_id: 5, remaining_cubes: 2 }; // Tree1-Water*
    let full2 = enumerate_turn_ends(&st2, false);
    let canon2 = enumerate_turn_ends(&st2, true);
    assert_eq!(full2, canon2);

    // Case 3: Transient Mountain1 cube interleave (Grey, Red) with card 26 (Field - Mountain1*).
    let mut st3 = GameState::new_empty(cfg);
    st3.phase = Phase::TurnPlay;
    st3.picked_group = true;
    st3.hand_tokens[Color::Grey as usize] = 1;
    st3.hand_tokens[Color::Red as usize] = 1;
    for h in 0..21u8 {
        st3.players[0].board.set_cell(BoardSide::SideA, h, StackState::Water, false);
    }
    let h_f = coord_to_idx(BoardSide::SideA, 4, 3).unwrap();
    let h_m = coord_to_idx(BoardSide::SideA, 4, 4).unwrap();
    st3.players[0].board.set_cell(BoardSide::SideA, h_f, StackState::Field, false);
    st3.players[0].board.set_cell(BoardSide::SideA, h_m, StackState::Empty, false);
    st3.players[0].active_cards[0] = ActiveCard { card_id: 26, remaining_cubes: 2 };
    let full3 = enumerate_turn_ends(&st3, false);
    let canon3 = enumerate_turn_ends(&st3, true);
    assert_eq!(full3, canon3);
}

#[test]
fn solo_mode_and_suns_and_tiebreaker() {
    assert_eq!(solo_suns(165, BoardSide::SideA, None), 11); // 8 + 1 + 2
    assert_eq!(solo_suns(110, BoardSide::SideA, Some(33)), 6); // 4 + 1 + 1 (group)
    assert_eq!(solo_suns(89, BoardSide::SideB, Some(35)), 2); // 2 + 0 + 0 (individual)

    // Tiebreaker (score_aux): board-placed Animal + Spirit + Whisper cubes count;
    // Sanctuary-stored cubes are excluded.
    let cfg = GameConfig::crescendo(2, BoardSide::SideA, true);
    let mut st = GameState::new_empty(cfg);
    st.players[0].completed_animal_points = 20;
    for h in 0..4u8 {
        st.players[0].board.set_cell(BoardSide::SideA, h, StackState::Field, true);
    }
    st.players[0].sanctuary_cubes_stored = 0;
    st.players[1].completed_animal_points = 20;
    for h in 0..3u8 {
        st.players[1].board.set_cell(BoardSide::SideA, h, StackState::Field, true);
    }
    st.players[1].sanctuary_cubes_stored = 2;
    assert_eq!(st.winners_mask(), 0b01);
    assert_eq!(st.score_player(0).cubes_placed, 4);
    assert_eq!(st.score_player(1).cubes_placed, 3);

    // Solo discard river action legality.
    let mut rng = Rng::new(77);
    let mut solo = GameState::new_game(GameConfig::new(1, BoardSide::SideA, false), &mut rng);
    assert_eq!(solo.bag_remaining(), 111);
    assert_eq!(solo.total_tokens_in_system(), TOTAL_TOKENS as u16);
    solo.apply_action(Action::PickGroup(0).encode());
    while solo.hand_remaining() > 0 {
        let mask = solo.legal_actions();
        let a = mask
            .iter()
            .find(|&id| matches!(Action::decode(id), Some(Action::PlaceToken { .. })))
            .unwrap();
        solo.apply_action(a);
    }
    let m = solo.legal_actions();
    assert!(m.contains(END_TURN_ACTION as u16));
    assert!(m.contains(Action::SoloDiscardRiver(0).encode()));
    solo.apply_action(Action::SoloDiscardRiver(0).encode());
    assert_eq!(solo.phase, Phase::AwaitingRefill);
    solo.apply_refill(&mut rng);
    assert_eq!(solo.total_tokens_in_system(), TOTAL_TOKENS as u16);
    assert_eq!(solo.discarded_tokens.iter().sum::<u8>(), 6);
}

#[test]
fn explicit_refill_replay_hook() {
    let mut rng = Rng::new(999);
    let mut st = GameState::new_game(GameConfig::new(2, BoardSide::SideA, false), &mut rng);
    st.apply_action(Action::PickGroup(0).encode());
    st.apply_action(Action::DraftRiver(0).encode());
    while st.hand_remaining() > 0 {
        let a = st
            .legal_actions()
            .iter()
            .find(|&id| matches!(Action::decode(id), Some(Action::PlaceToken { .. })))
            .unwrap();
        st.apply_action(a);
    }
    st.apply_action(END_TURN_ACTION as u16);
    assert_eq!(st.phase, Phase::AwaitingRefill);

    let refill_tokens = [Color::Blue, Color::Grey, Color::Brown];
    // Find one card still in deck_mask.
    let next_card = (1..=NUM_ANIMAL_CARDS as u8)
        .find(|&id| (st.deck_mask & (1u64 << (id - 1))) != 0)
        .unwrap();
    st.apply_explicit_refill(&refill_tokens, Some(next_card), None);
    assert_eq!(st.phase, Phase::TurnPlay);
    assert_eq!(st.active_player, 1);
    assert_eq!(st.central_holes[0], [0, 1, 2]);
    assert_eq!(st.river[0], next_card);
}

#[test]
fn fuzz_2000_complete_games_all_modes() {
    let mut rng = Rng::new(0xDEAD_BEEF_CAFE_BABEu64);
    let mut games_played = 0usize;

    for num_players in 1..=4u8 {
        for side in [BoardSide::SideA, BoardSide::SideB] {
            for nature_spirit in [false, true] {
                let cfg = GameConfig::new(num_players, side, nature_spirit);
                // 16 configs * 130 games = 2,080 complete games.
                for _ in 0..130 {
                    let mut st = GameState::new_game(cfg, &mut rng);
                    assert_eq!(st.total_tokens_in_system(), TOTAL_TOKENS as u16);
                    let mut steps = 0usize;
                    while st.phase != Phase::GameOver {
                        steps += 1;
                        assert!(steps < 2000, "game did not terminate: {cfg:?}");
                        if st.phase == Phase::AwaitingRefill {
                            st.apply_refill(&mut rng);
                            assert_eq!(st.total_tokens_in_system(), TOTAL_TOKENS as u16);
                            continue;
                        }
                        let use_canon = (games_played & 1) == 0;
                        let mask = if use_canon {
                            st.canonical_actions()
                        } else {
                            st.legal_actions()
                        };
                        let cnt = mask.count();
                        assert!(cnt > 0, "no legal actions in phase {:?}", st.phase);
                        let p = &st.players[st.active_player as usize];
                        if st.picked_group {
                            assert!(
                                p.board.empty_count() >= st.hand_remaining(),
                                "empty_hexes < remaining_hand_tokens"
                            );
                        }
                        let pick = rng.gen_range(cnt as usize) as u32;
                        let action = mask.nth_set(pick).unwrap();
                        st.apply_action(action);
                        assert_eq!(st.total_tokens_in_system(), TOTAL_TOKENS as u16);
                    }
                    assert_eq!(st.phase, Phase::GameOver);
                    assert_ne!(st.winners_mask(), 0);
                    games_played += 1;
                }
            }
        }
    }
    assert!(games_played >= 2000);
}

#[test]
fn side_c_and_side_d_scoring_rules() {
    let no_cards = [ActiveCard::default(); 4];

    // Side C: Buildings require >= 4 distinct adjacent colors and score 8 pts each.
    let side_c = BoardSide::SideC;
    let mut bc = Board::new(side_c);
    let center = coord_to_idx(side_c, 2, 2).unwrap();
    bc.set_cell(side_c, center, StackState::BuildingGrey, false);
    let valid_nbs: Vec<u8> = side_c.neighbors()[center as usize]
        .iter()
        .copied()
        .filter(|&h| h != NO_HEX)
        .collect();
    bc.set_cell(side_c, valid_nbs[0], StackState::Water, false); // Blue
    bc.set_cell(side_c, valid_nbs[1], StackState::Tree1, false); // Green
    bc.set_cell(side_c, valid_nbs[2], StackState::Field, false); // Yellow
    // Only 3 distinct adjacent colors -> 0 pts on Side C.
    assert_eq!(score_player(&bc, side_c, &no_cards, 0, 0, false).buildings, 0);
    // Add 4th distinct color (Grey) -> 8 pts on Side C.
    bc.set_cell(side_c, valid_nbs[3], StackState::Mountain1, false);
    assert_eq!(score_player(&bc, side_c, &no_cards, 0, 0, false).buildings, 8);

    // Side D: Arid vs non-arid irrigation for Trees (2/4/9) and Fields (6 if >=1 hex irrigated).
    let side_d = BoardSide::SideD;
    let mut bd = Board::new(side_d);
    let non_arid_0 = coord_to_idx(side_d, 0, 1).unwrap();
    let non_arid_1 = coord_to_idx(side_d, 0, 2).unwrap();
    let non_arid_2 = coord_to_idx(side_d, 1, 0).unwrap();
    let arid_a = coord_to_idx(side_d, 3, 2).unwrap();
    let arid_b = coord_to_idx(side_d, 3, 3).unwrap();
    assert_ne!(SIDE_D_NON_ARID_MASK & (1u32 << non_arid_0), 0);
    assert_eq!(SIDE_D_NON_ARID_MASK & (1u32 << arid_a), 0);
    assert_eq!(SIDE_D_NON_ARID_MASK & (1u32 << arid_b), 0);

    // Irrigated trees on non-arid hexes: 2 + 4 + 9 = 15.
    bd.set_cell(side_d, non_arid_0, StackState::Tree1, false);
    bd.set_cell(side_d, non_arid_1, StackState::Tree2, false);
    bd.set_cell(side_d, non_arid_2, StackState::Tree3, false);
    // Unirrigated arid tree: 0 pts.
    bd.set_cell(side_d, arid_a, StackState::Tree3, false);
    assert_eq!(score_player(&bd, side_d, &no_cards, 0, 0, false).trees, 15);

    // Place Water adjacent to arid_a -> now arid_a is irrigated (+9 pts -> 24 total).
    bd.set_cell(side_d, arid_b, StackState::Water, false);
    assert_eq!(score_player(&bd, side_d, &no_cards, 0, 0, false).trees, 24);

    // Fields on Side D: component of 2 arid hexes scores 0; component touching non-arid scores 6.
    let mut bd_f = Board::new(side_d);
    let f_arid1 = coord_to_idx(side_d, 4, 2).unwrap();
    let f_arid2 = coord_to_idx(side_d, 4, 3).unwrap();
    bd_f.set_cell(side_d, f_arid1, StackState::Field, false);
    bd_f.set_cell(side_d, f_arid2, StackState::Field, false);
    assert_eq!(score_player(&bd_f, side_d, &no_cards, 0, 0, false).fields, 0);

    // Field component with 1 non-arid hex (1,2) and 1 arid hex (2,2) -> 6 pts.
    let f_non_arid = coord_to_idx(side_d, 1, 2).unwrap();
    let f_adj_arid = coord_to_idx(side_d, 2, 2).unwrap();
    assert_ne!(SIDE_D_NON_ARID_MASK & (1u32 << f_non_arid), 0);
    assert_eq!(SIDE_D_NON_ARID_MASK & (1u32 << f_adj_arid), 0);
    bd_f.set_cell(side_d, f_non_arid, StackState::Field, false);
    bd_f.set_cell(side_d, f_adj_arid, StackState::Field, false);
    assert_eq!(score_player(&bd_f, side_d, &no_cards, 0, 0, false).fields, 6);
}

#[test]
fn whispers_cooccupancy_blocking_and_scoring() {
    let side = BoardSide::SideA;
    let h0 = coord_to_idx(side, 2, 2).unwrap();
    let h1 = side.neighbors()[h0 as usize][0];
    let no_cards = [ActiveCard::default(); 4];

    // Whisper card 53: Field* adjacent to bare Red1.
    let mut b53 = Board::new(side);
    b53.set_cell(side, h0, StackState::Field, false);
    b53.set_cell(side, h1, StackState::Red1, false);
    assert_ne!(
        legal_cube_hexes_mask(&b53, side, 53) & (1u32 << h0),
        0,
        "Whisper 53 should match Field* adjacent to bare Red1"
    );

    // Whisper card 55: Mountain1* adjacent to Water.
    let mut b = Board::new(side);
    b.set_cell(side, h0, StackState::Mountain1, false);
    b.set_cell(side, h1, StackState::Water, false);
    let m_w = legal_cube_hexes_mask(&b, side, 55);
    assert_ne!(m_w & (1u32 << h0), 0, "Whisper 55 should match Mountain1*");

    // Place Whisper cube on h0: solo Whisper scores 2, blocks 2nd Whisper, blocks token stacking,
    // but still allows an Animal cube to co-occupy h0.
    b.place_whisper_cube(h0);
    assert!(b.has_whisper_cube(h0));
    assert!(!b.has_animal_cube(h0));
    assert_eq!(legal_cube_hexes_mask(&b, side, 55) & (1u32 << h0), 0);
    assert_eq!(
        b.legal_placement_mask(side, Color::Grey) & (1u32 << h0),
        0,
        "Whisper cube must block token stacking"
    );
    assert_eq!(score_player(&b, side, &no_cards, 0, 0, false).whispers, 2);

    // Co-occupy h0 with an Animal cube -> Whisper score jumps from 2 to 5.
    b.place_cube(h0);
    assert!(b.has_animal_cube(h0) && b.has_whisper_cube(h0));
    assert_eq!(score_player(&b, side, &no_cards, 0, 0, false).whispers, 5);
}

#[test]
fn sanctuary_prefix_completion_unfinished_and_cube_storage() {
    let side = BoardSide::SideA;
    let no_cards = [ActiveCard::default(); 4];

    // Sanctuary 63 (index 0): check SANCTUARY_STEPS[0] transitions.
    let s63_steps = SANCTUARY_STEPS[0];
    let held_63 = 1u16 << 0;
    // Without holding S63, non-base transitions must be illegal.
    // Test building Sanctuary 63 from Empty through all 4 tokens.
    let mut b = Board::new(side);
    let h_sanc = coord_to_idx(side, 2, 2).unwrap();
    let mut cur = StackState::Empty as u8;
    for &(from_st, col_u8, to_st) in &s63_steps {
        if cur == StackState::Empty as u8 && from_st != StackState::Empty as u8 {
            // Reach from_st via base placement (height 1) first.
            let c0 = (0..6u8)
                .find(|&c| PLACE_TRANSITION[0][c as usize] == from_st)
                .unwrap();
            let res0 = b.place_token_with_sanctuaries(h_sanc, Color::from_index(c0).unwrap(), held_63);
            assert!(res0.is_some());
            assert_eq!(b.state_raw(h_sanc), from_st);
            cur = from_st;
        }
        assert_eq!(cur, from_st);
        let col = Color::from_index(col_u8).unwrap();
        let next = next_stack_state(cur, col, held_63);
        assert_eq!(next, to_st);
        let applied = b.place_token_with_sanctuaries(h_sanc, col, held_63);
        assert!(applied.is_some());
        assert_eq!(b.state_raw(h_sanc), to_st);
        cur = to_st;
    }
    assert_ne!(b.sanctuary_done_mask() & (1u32 << h_sanc), 0);
    // Completed Sanctuary is locked from further tokens.
    for c in 0..6u8 {
        assert_eq!(
            b.legal_placement_mask_with_sanctuaries(side, Color::from_index(c).unwrap(), 0x3FF)
                & (1u32 << h_sanc),
            0
        );
    }

    // Completed Sanctuary scores 3 per adjacent hex matching its colors_mask.
    let sanc_def = get_card(63);
    let match_color = (0..6u8)
        .find(|&c| (sanc_def.colors_mask & (1u8 << c)) != 0)
        .unwrap();
    let match_state = StackState::from_u8(PLACE_TRANSITION[0][match_color as usize]).unwrap();
    let nb0 = side.neighbors()[h_sanc as usize][0];
    let nb1 = side.neighbors()[h_sanc as usize][1];
    b.set_cell(side, nb0, match_state, false);
    b.set_cell(side, nb1, match_state, false);
    let sb = score_player(&b, side, &no_cards, 0, 0, false);
    assert_eq!(sb.sanctuaries, 6);

    // Unfinished Sanctuary stack [Green, Green] (S72 prefix) scores as height-2 Tree (+3 on Side A).
    let mut b_unf = Board::new(side);
    let h_u = coord_to_idx(side, 0, 0).unwrap();
    let held_72 = 1u16 << (72 - 63);
    assert!(b_unf.place_token_with_sanctuaries(h_u, Color::Green, held_72).is_some());
    let res_gg = b_unf.place_token_with_sanctuaries(h_u, Color::Green, held_72);
    assert_eq!(res_gg, Some(None));
    assert_eq!(b_unf.sanctuary_done_mask() & (1u32 << h_u), 0);
    assert_ne!(b_unf.state_raw(h_u), StackState::Tree2 as u8);
    assert_eq!(score_player(&b_unf, side, &no_cards, 0, 0, false).trees, 3);

    // Unfinished Sanctuary stacks with height > 1 topped by Yellow (e.g. [Y, Y] / [G, G, Y])
    // or Blue (e.g. [Bl, Bl] / [Y, Bl]) do NOT count as height-1 Fields or Water.
    let mut b_side_c = Board::new(BoardSide::SideC);
    let h_f1 = coord_to_idx(BoardSide::SideC, 3, 3).unwrap();
    let h_yy = coord_to_idx(BoardSide::SideC, 4, 3).unwrap();
    let h_f2 = coord_to_idx(BoardSide::SideC, 6, 3).unwrap();
    let h_f3 = coord_to_idx(BoardSide::SideC, 6, 4).unwrap();
    b_side_c.set_cell(BoardSide::SideC, h_f1, StackState::Field, false);
    b_side_c.set_cell(BoardSide::SideC, h_yy, StackState::Prefix55, false);
    b_side_c.set_cell(BoardSide::SideC, h_f2, StackState::Field, false);
    b_side_c.set_cell(BoardSide::SideC, h_f3, StackState::Field, false);
    assert_eq!(score_player(&b_side_c, BoardSide::SideC, &no_cards, 0, 0, false).fields, 5);

    let mut b_w = Board::new(BoardSide::SideC);
    let h_w1 = coord_to_idx(BoardSide::SideC, 1, 1).unwrap();
    let h_bb = coord_to_idx(BoardSide::SideC, 2, 1).unwrap();
    b_w.set_cell(BoardSide::SideC, h_w1, StackState::Water, false);
    b_w.set_cell(BoardSide::SideC, h_bb, StackState::Prefix11, false);
    assert_eq!(score_player(&b_w, BoardSide::SideC, &no_cards, 0, 0, false).water, 0);

    // Single-start Sanctuary binding: once S64 [5, 1, 1, 1] is started on one hex ([5, 1]),
    // another Field ([5]) hex cannot start a second S64 stack while the first is in progress.
    let mut b_bind = Board::new(side);
    let h_a = coord_to_idx(side, 0, 0).unwrap();
    let h_b = coord_to_idx(side, 0, 1).unwrap();
    let held_64 = 1u16 << (64 - 63);
    b_bind.set_cell(side, h_a, StackState::Field, false);
    b_bind.set_cell(side, h_b, StackState::Field, false);
    // Before starting S64, both Field hexes accept Blue.
    let m_before = b_bind.legal_placement_mask_with_sanctuaries(side, Color::Blue, held_64);
    assert_ne!(m_before & (1u32 << h_a), 0);
    assert_ne!(m_before & (1u32 << h_b), 0);
    // Start S64 on h_a ([5, 1]): now h_a still accepts Blue ([5, 1, 1]), but h_b does NOT.
    assert_eq!(
        b_bind.place_token_with_sanctuaries(h_a, Color::Blue, held_64),
        Some(None)
    );
    let m_after = b_bind.legal_placement_mask_with_sanctuaries(side, Color::Blue, held_64);
    assert_ne!(m_after & (1u32 << h_a), 0);
    assert_eq!(m_after & (1u32 << h_b), 0);
    assert_eq!(b_bind.place_token_with_sanctuaries(h_b, Color::Blue, held_64), None);

    // Unsettled Spirit card lives in active_cards and counts exactly once toward the 4-card cap.
    let cfg_sp = GameConfig::new(2, side, true);
    let mut st_sp = GameState::new_empty(cfg_sp);
    st_sp.players[0].spirit_options = [33, 34];
    st_sp.river = [1, 2, 3, 5, 6];
    st_sp.apply_action(Action::ChooseSpirit(0).encode());
    assert_eq!(st_sp.players[0].spirit_card, 33);
    assert_eq!(st_sp.players[0].unfinished_cards(), 1);
    st_sp.players[0].active_cards[1] = ActiveCard { card_id: 1, remaining_cubes: 2 };
    st_sp.players[0].active_cards[2] = ActiveCard { card_id: 2, remaining_cubes: 2 };
    assert_eq!(st_sp.players[0].unfinished_cards(), 3);
    assert!(st_sp.legal_actions().contains(Action::DraftRiver(3).encode()));
    st_sp.players[0].active_cards[3] = ActiveCard { card_id: 3, remaining_cubes: 2 };
    assert_eq!(st_sp.players[0].unfinished_cards(), 4);
    assert!(!st_sp.legal_actions().contains(Action::DraftRiver(3).encode()));
    // Settling the Spirit clears its active_cards slot and unlocks drafting again.
    let h_tr = coord_to_idx(side, 2, 2).unwrap();
    let h_f1 = side.neighbors()[h_tr as usize][0];
    let h_f2 = side.neighbors()[h_f1 as usize][0];
    st_sp.players[0].board.set_cell(side, h_tr, StackState::Tree2, false);
    st_sp.players[0].board.set_cell(side, h_f1, StackState::Field, false);
    st_sp.players[0].board.set_cell(side, h_f2, StackState::Field, false);
    st_sp.apply_action(Action::SettleCube { slot: 0, hex: h_f1 }.encode());
    assert!(st_sp.players[0].spirit_settled);
    assert_eq!(st_sp.players[0].unfinished_cards(), 3);
    assert!(st_sp.legal_actions().contains(Action::DraftRiver(3).encode()));

    // Tight-board feasibility with a started Sanctuary must stay consistent with single-start binding
    // (can_place_with_sanctuaries must agree with place_token_with_sanctuaries and never panic).
    let cfg_tight = GameConfig::crescendo(2, side, false);
    let mut st_tight = GameState::new_empty(cfg_tight);
    st_tight.phase = Phase::TurnPlay;
    st_tight.picked_group = true;
    st_tight.hand_tokens[Color::Blue as usize] = 2;
    st_tight.players[0].active_cards[0] = ActiveCard { card_id: 64, remaining_cubes: 0 };
    for h in 0..20u8 {
        st_tight.players[0].board.set_cell(side, h, StackState::Water, false);
    }
    st_tight.players[0].board.set_cell(side, 20, StackState::Prefix51, false);
    st_tight.players[0].board.set_cell(side, 21, StackState::Field, false);
    // Hex 22 remains Empty (empty_count == 1 < hand_remaining == 2).
    assert_eq!(st_tight.players[0].board.empty_count(), 1);
    assert!(!st_tight.players[0].board.can_place_with_sanctuaries(21, Color::Blue, held_64));
    assert!(st_tight.players[0].board.can_place_with_sanctuaries(20, Color::Blue, held_64));
    let tight_legal = st_tight.legal_actions();
    assert!(!tight_legal.contains(Action::PlaceToken { color: Color::Blue, hex: 21 }.encode()));
    assert!(tight_legal.contains(Action::PlaceToken { color: Color::Blue, hex: 20 }.encode()));
    assert!(tight_legal.contains(Action::PlaceToken { color: Color::Blue, hex: 22 }.encode()));

    // StoreSanctuaryCube removes a cube from an active Animal card without incrementing score_aux.
    let cfg = GameConfig::crescendo(2, side, false);
    let mut st = GameState::new_empty(cfg);
    st.phase = Phase::TurnPlay;
    st.picked_group = true;
    st.players[0].completed_sanctuary_colors_mask = 1u8 << (Color::Blue as u8);
    let c1 = get_card(1);
    let card_for_blue = (1..=32u8)
        .find(|&id| (get_card(id).colors_mask & (1u8 << (Color::Blue as u8))) != 0)
        .unwrap_or(c1.type_arg);
    st.players[0].active_cards[0] = ActiveCard {
        card_id: card_for_blue,
        remaining_cubes: 1,
    };
    let store_act = Action::StoreSanctuaryCube { slot: 0 }.encode();
    assert!(st.legal_actions().contains(store_act));
    st.apply_action(store_act);
    assert_eq!(st.players[0].sanctuary_cubes_stored, 1);
    assert_eq!(st.players[0].animal_cubes_placed, 0);
    assert_eq!(st.players[0].completed_animal_count, 1);
    assert_eq!(st.score_player(0).cubes_placed, 0);
}

#[test]
fn fuzz_expansions_side_c_side_d_and_crescendo() {
    let mut rng = Rng::new(0xC0DE_5AFE_1234_9876u64);
    let configs = [
        GameConfig::crescendo(2, BoardSide::SideA, true),
        GameConfig::crescendo(2, BoardSide::SideB, true),
        GameConfig::crescendo(2, BoardSide::SideC, true),
        GameConfig::crescendo(2, BoardSide::SideD, true),
        GameConfig::crescendo(3, BoardSide::SideC, false),
        GameConfig::crescendo(4, BoardSide::SideD, true),
        GameConfig::crescendo(1, BoardSide::SideC, false),
        GameConfig::with_expansions(2, BoardSide::SideD, false, true, false, false),
        GameConfig::with_expansions(2, BoardSide::SideC, false, false, true, false),
        GameConfig::with_expansions(2, BoardSide::SideB, false, false, false, true),
    ];

    for &cfg in &configs {
        for g in 0..40 {
            let mut st = GameState::new_game(cfg, &mut rng);
            assert_eq!(st.total_tokens_in_system(), TOTAL_TOKENS as u16);
            let mut steps = 0usize;
            while st.phase != Phase::GameOver {
                steps += 1;
                assert!(steps < 2500, "expansion game did not terminate: {cfg:?}");
                if st.phase == Phase::AwaitingRefill {
                    st.apply_refill(&mut rng);
                    assert_eq!(st.total_tokens_in_system(), TOTAL_TOKENS as u16);
                    continue;
                }
                let mask = if (g & 1) == 0 {
                    st.canonical_actions()
                } else {
                    st.legal_actions()
                };
                let cnt = mask.count();
                assert!(cnt > 0, "no legal actions in phase {:?} for {cfg:?}", st.phase);
                let pick = rng.gen_range(cnt as usize) as u32;
                let action = mask.nth_set(pick).unwrap();
                st.apply_action(action);
                assert_eq!(st.total_tokens_in_system(), TOTAL_TOKENS as u16);
            }
            assert_eq!(st.phase, Phase::GameOver);
            assert_ne!(st.winners_mask(), 0);
        }
    }
}

#[test]
fn obs_v1_static_card_props_and_channel_invariants() {
    use harmonies_core::obs::{
        encode_obs_v1_into, static_card_props_v1, ObsV1, CARD_BEST_PROGRESS, CARD_IS_PRESENT,
        CARD_IS_SANCTUARY_STARTED, GLOB_IS_AFTERSTATE, GLOB_IS_CHOOSE_SPIRIT, GLOB_SIDE_BASE,
        HEX_IS_ACTIVE, HEX_IS_FIXED_NON_ARID, HEX_IS_IRRIGATED, HEX_PATTERN_PROGRESS_BASE,
        OBS_CARD_VOCAB, OBS_GLOBAL_DIM, OBS_HEX_COUNT, OBS_HEX_DIM,
    };

    let props = static_card_props_v1();
    assert_eq!(props.len(), OBS_CARD_VOCAB);
    assert!(props[0].iter().all(|&v| v == 0.0));
    for cid in 1..=72usize {
        let kind_sum: f32 = props[cid][0..5].iter().sum();
        assert!((kind_sum - 1.0).abs() < 1e-6, "card {cid} kind one-hot");
        for &v in &props[cid] {
            assert!(v.is_finite(), "non-finite prop on card {cid}");
        }
    }

    // Side D irrigation + inactive hex zeroing + Sanctuary single-start binding in ObsV1.
    let cfg = GameConfig::crescendo(3, BoardSide::SideD, true);
    let mut rng = Rng::new(42);
    let mut st = GameState::new_game(cfg, &mut rng);
    let mut obs = ObsV1::zeroed();
    encode_obs_v1_into(&st, true, false, &mut obs);
    assert_eq!(obs.side_idx, 3);
    assert_eq!(obs.active_seats, 3);
    assert_eq!(obs.global_feats[GLOB_SIDE_BASE + 3], 1.0);
    assert_eq!(obs.global_feats[GLOB_IS_CHOOSE_SPIRIT], 1.0);
    assert_eq!(obs.global_feats[GLOB_IS_AFTERSTATE], 0.0);
    // Inactive hex 25 on Side D (25 active hexes) must be completely zeroed.
    assert!(obs.hero_hex[25].iter().all(|&v| v == 0.0));
    for h in 0..25 {
        assert_eq!(obs.hero_hex[h][HEX_IS_ACTIVE], 1.0);
        let expected_fixed = if (SIDE_D_NON_ARID_MASK & (1u32 << h)) != 0 {
            1.0
        } else {
            0.0
        };
        assert_eq!(obs.hero_hex[h][HEX_IS_FIXED_NON_ARID], expected_fixed);
        assert_eq!(obs.hero_hex[h][HEX_IS_IRRIGATED], expected_fixed);
    }
    // Spirit options present during ChooseSpirit.
    assert_ne!(obs.card_ids[12], 0);
    assert_ne!(obs.card_ids[13], 0);
    assert_eq!(obs.card_feats[12][CARD_IS_PRESENT], 1.0);

    // Choose spirit -> TurnPlay: spirit options cleared, opponent relative seats populated.
    st.apply_action(Action::ChooseSpirit(0).encode());
    let h_a = coord_to_idx(BoardSide::SideD, 0, 1).unwrap();
    let h_b = coord_to_idx(BoardSide::SideD, 0, 2).unwrap();
    st.players[0].active_cards[1] = ActiveCard {
        card_id: 64,
        remaining_cubes: 0,
    };
    st.players[0]
        .board
        .set_cell(BoardSide::SideD, h_a, StackState::Prefix51, false);
    st.players[0]
        .board
        .set_cell(BoardSide::SideD, h_b, StackState::Field, false);
    encode_obs_v1_into(&st, true, false, &mut obs);
    assert_eq!(obs.card_ids[12], 0);
    assert_eq!(obs.card_ids[13], 0);
    assert_eq!(obs.card_feats[1][CARD_IS_SANCTUARY_STARTED], 1.0);
    assert!((obs.card_feats[1][CARD_BEST_PROGRESS] - 0.5).abs() < 1e-6);
    assert!((obs.hero_hex[h_a as usize][HEX_PATTERN_PROGRESS_BASE + 1] - 0.5).abs() < 1e-6);
    // Single-start binding: h_b cannot start a second S64 once started on h_a.
    assert_eq!(obs.hero_hex[h_b as usize][HEX_PATTERN_PROGRESS_BASE + 1], 0.0);
    // 3P -> opp 0 and opp 1 present, opp 2 zeroed.
    assert_eq!(obs.opp_feats[0][0], 1.0);
    assert_eq!(obs.opp_feats[1][0], 1.0);
    assert!(obs.opp_feats[2].iter().all(|&v| v == 0.0));

    // Fuzz ObsV1 across all 4 board sides, player counts, and afterstates: no NaN/Inf, exact mask match.
    for side in [
        BoardSide::SideA,
        BoardSide::SideB,
        BoardSide::SideC,
        BoardSide::SideD,
    ] {
        let cfg_s = GameConfig::crescendo(2, side, true);
        let mut g = GameState::new_game(cfg_s, &mut rng);
        for _ in 0..80 {
            if g.phase == Phase::GameOver {
                break;
            }
            if g.phase == Phase::AwaitingRefill {
                encode_obs_v1_into(&g, true, true, &mut obs);
                assert_eq!(obs.global_feats[GLOB_IS_AFTERSTATE], 1.0);
                assert!(obs.action_mask.iter().all(|&m| m == 0));
                g.apply_refill(&mut rng);
                continue;
            }
            encode_obs_v1_into(&g, true, false, &mut obs);
            assert_eq!(obs.side_idx as usize, side.index());
            for h in side.hex_count()..OBS_HEX_COUNT {
                assert!(obs.hero_hex[h].iter().all(|&v| v == 0.0));
            }
            for h in 0..OBS_HEX_COUNT {
                for c in 0..OBS_HEX_DIM {
                    assert!(obs.hero_hex[h][c].is_finite());
                }
            }
            for i in 0..OBS_GLOBAL_DIM {
                assert!(obs.global_feats[i].is_finite());
            }
            let mask = g.canonical_actions();
            let mut ones = 0u32;
            for (idx, &m) in obs.action_mask.iter().enumerate() {
                assert_eq!(m != 0, mask.contains(idx as u16));
                ones += m as u32;
            }
            assert_eq!(ones, mask.count());
            let pick = rng.gen_range(ones as usize) as u32;
            g.apply_action(mask.nth_set(pick).unwrap());
        }
    }
}

#[test]
fn hrm1_codec_crc32_and_forward_all_presets() {
    use harmonies_core::{
        crc32_ieee, encode_obs_v1, f16_bits_to_f32, f32_to_f16_bits, HarmoniesNet, Hrm1Config,
        HRM1_HEADER_BYTES, NUM_ACTIONS,
    };

    // Standard CRC-32 check vector ("123456789" -> 0xCBF43926).
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);

    // f16 roundtrip on key values including subnormals and negatives.
    for &v in &[0.0f32, -0.0, 1.0, -1.0, 0.5, 1.5, 65504.0, -0.000061035156] {
        let rt = f16_bits_to_f32(f32_to_f16_bits(v));
        assert!((rt - v).abs() <= 1e-3, "f16 roundtrip failed for {v}: got {rt}");
    }

    let mut rng = Rng::new(0xABCD_EF01);
    let st = GameState::new_game(GameConfig::crescendo(3, BoardSide::SideD, true), &mut rng);
    let obs = encode_obs_v1(&st, true, false);

    for cfg in [
        Hrm1Config::base(),
        Hrm1Config::medium(),
        Hrm1Config::large(),
        Hrm1Config::xlarge(),
    ] {
        let expected_params = cfg.expected_param_count().unwrap();
        let net = HarmoniesNet::init_random(cfg, 12345);
        let blob = net.to_hrm1_bytes();
        assert_eq!(blob.len(), HRM1_HEADER_BYTES + expected_params * 2);

        // Corrupt 1 payload byte -> CRC-32 must reject.
        let mut bad = blob.clone();
        bad[HRM1_HEADER_BYTES + 7] ^= 0x01;
        assert!(HarmoniesNet::from_hrm1_bytes(&bad).is_err());

        // Reload and verify deterministic finite outputs & legal-masking.
        let loaded = HarmoniesNet::from_hrm1_bytes(&blob).unwrap();
        let mut scratch = loaded.make_scratch();
        let out_masked = loaded.forward(&obs, true, &mut scratch);
        let out_unmasked = loaded.forward(&obs, false, &mut scratch);

        for a in 0..NUM_ACTIONS {
            assert!(out_unmasked.policy_logits[a].is_finite());
            if obs.action_mask[a] == 0 {
                assert_eq!(out_masked.policy_logits[a], -1.0e9);
            } else {
                assert_eq!(out_masked.policy_logits[a], out_unmasked.policy_logits[a]);
            }
        }
        for p in 0..4 {
            assert!(out_masked.v_dec_win[p].is_finite());
            assert!(out_masked.v_after_win[p].is_finite());
            for b in 0..40 {
                assert!(out_masked.pmf_dec[p][b].is_finite());
                assert!(out_masked.pmf_after[p][b].is_finite());
            }
        }
    }
}

#[test]
fn greedy_turn_bot_beats_random_in_crn_arena() {
    use harmonies_core::{run_crn_arena, ArenaConfig, GreedyTurnBot, RandomBot};

    let cfg = ArenaConfig {
        game_config: GameConfig::new(2, BoardSide::SideA, true),
        num_seeds: 20,
        base_seed: 2026,
    };
    let mut hero = GreedyTurnBot;
    let mut opp = RandomBot;
    let res = run_crn_arena(cfg, &mut hero, &mut opp);

    assert_eq!(res.games_played, 40);
    assert!(
        res.hero_win_rate > 0.95,
        "GreedyTurnBot win rate vs RandomBot too low: {:.3} (hero={:.1}, opp={:.1})",
        res.hero_win_rate,
        res.hero_mean_score,
        res.opp_mean_score
    );
    assert!(
        res.hero_mean_score > 70.0,
        "GreedyTurnBot avg score on 2P Side A Spirit too low: {:.1}",
        res.hero_mean_score
    );
    assert!(res.elo_delta > 300.0);
    assert!(res.elo_ci95_low < res.elo_delta && res.elo_delta <= res.elo_ci95_high);
}

#[test]
fn crn_arena_determinism_and_solo_support() {
    use harmonies_core::{run_crn_arena, ArenaConfig, GreedyTurnBot, RandomBot};

    let cfg_2p = ArenaConfig {
        game_config: GameConfig::crescendo(2, BoardSide::SideC, true),
        num_seeds: 4,
        base_seed: 777,
    };
    let r1 = run_crn_arena(cfg_2p, &mut GreedyTurnBot, &mut RandomBot);
    let r2 = run_crn_arena(cfg_2p, &mut GreedyTurnBot, &mut RandomBot);
    assert_eq!(r1.games_played, 8);
    assert_eq!(r1.hero_wins, r2.hero_wins);
    assert_eq!(r1.hero_mean_score, r2.hero_mean_score);

    let cfg_1p = ArenaConfig {
        game_config: GameConfig::new(1, BoardSide::SideA, false),
        num_seeds: 6,
        base_seed: 888,
    };
    let r_solo = run_crn_arena(cfg_1p, &mut GreedyTurnBot, &mut RandomBot);
    assert_eq!(r_solo.games_played, 6);
    assert!(
        r_solo.hero_mean_score > r_solo.opp_mean_score + 15.0,
        "GreedyTurnBot should beat RandomBot in Solo: hero={:.1} opp={:.1}",
        r_solo.hero_mean_score,
        r_solo.opp_mean_score
    );
}

#[test]
fn search_session_chunked_determinism_and_completed_q_policy() {
    use harmonies_core::{
        Bot, HarmoniesNet, Hrm1Config, NnPolicyBot, SearchConfig, SearchSession, NUM_ACTIONS,
    };

    let tiny_cfg = Hrm1Config {
        d_hex: 16,
        hex_blocks: 1,
        d_card: 16,
        attn_layers: 1,
        attn_heads: 2,
        d_trunk: 32,
        d_v: 16,
    };
    let net = HarmoniesNet::init_random(tiny_cfg, 0x1234_5678);

    // Advance a 2P Crescendo game to a mid-turn decision state.
    let mut rng = Rng::new(42);
    let mut st = GameState::new_game(GameConfig::crescendo(2, BoardSide::SideB, true), &mut rng);
    let mut pol_bot = NnPolicyBot::new(&net, 0.0);
    for _ in 0..8 {
        if st.phase == Phase::AwaitingRefill {
            st.apply_refill(&mut rng);
        } else {
            let a = pol_bot.select_action(&st, &mut rng);
            assert!(st.canonical_actions().contains(a));
            st.apply_action(a);
        }
    }
    if st.phase == Phase::AwaitingRefill {
        st.apply_refill(&mut rng);
    }

    let scfg = SearchConfig {
        sims: 16,
        num_worlds: 2,
        c_puct: 1.5,
        c_scale: 50.0,
        max_root_children: 16,
        max_internal_children: 8,
        cross_turn_lookahead: true,
        max_refill_children: 2,
        add_gumbel_noise: false,
        use_canonical_mask: true,
        ..SearchConfig::default()
    };

    // Run chunked in steps of 5 sims vs one-shot finish and assert identical results.
    let mut s1 = SearchSession::new(st, &net, scfg, 999);
    while !s1.step_sims(&net, 5) {}
    let adv1 = s1.snapshot();

    let mut s2 = SearchSession::new(st, &net, scfg, 999);
    let adv2 = s2.finish(&net);

    assert_eq!(adv1.best_action, adv2.best_action);
    assert_eq!(adv1.sims_done, 32);
    assert_eq!(adv1.nn_evals, adv2.nn_evals);

    let legal = st.canonical_actions();
    assert!(legal.contains(adv1.best_action));
    let mut prob_sum = 0.0f32;
    for a in 0..NUM_ACTIONS {
        let p = adv1.completed_q_policy[a];
        assert!(p.is_finite() && p >= 0.0);
        if !legal.contains(a as u16) {
            assert_eq!(p, 0.0, "illegal action {a} had nonzero completed_q_policy");
        }
        prob_sum += p;
    }
    assert!(
        (prob_sum - 1.0).abs() < 1e-4,
        "completed_q_policy sum != 1.0: {prob_sum}"
    );
}

#[test]
fn reachability_lut_exactness_and_step_reach() {
    use harmonies_core::{
        step_reach, Color, StackState, BASE_NEXT_COLOR_MASK, BASE_REACH_DIST,
        BASE_REQ_COLORS_PACKED, BUILDING_STATE_MASK, NUM_BASE_STACK_STATES, PLACE_TRANSITION,
        REACH_UNREACHABLE,
    };

    // Verify self-distance = 0 and triangle inequality / exact BFS against PLACE_TRANSITION.
    for from in 0..NUM_BASE_STACK_STATES {
        assert_eq!(BASE_REACH_DIST[from][from], 0);
        assert_eq!(BASE_NEXT_COLOR_MASK[from][from], 0);
        assert_eq!(BASE_REQ_COLORS_PACKED[from][from], 0);
    }

    // Empty -> Tree3 (Br -> Br -> G): dist 3, next = Brown, req = 2*Brown + 1*Green.
    let e = StackState::Empty as usize;
    let t3 = StackState::Tree3 as usize;
    assert_eq!(BASE_REACH_DIST[e][t3], 3);
    assert_eq!(BASE_NEXT_COLOR_MASK[e][t3], 1u8 << Color::Brown as u8);
    let req_t3 = BASE_REQ_COLORS_PACKED[e][t3];
    assert_eq!((req_t3 >> (Color::Brown as usize * 4)) & 0xF, 2);
    assert_eq!((req_t3 >> (Color::Green as usize * 4)) & 0xF, 1);

    // Trunk2 -> Tree3: dist 1, next = Green.
    let tr2 = StackState::Trunk2 as usize;
    assert_eq!(BASE_REACH_DIST[tr2][t3], 1);
    assert_eq!(BASE_NEXT_COLOR_MASK[tr2][t3], 1u8 << Color::Green as u8);

    // Water -> Tree3: unreachable.
    assert_eq!(BASE_REACH_DIST[StackState::Water as usize][t3], REACH_UNREACHABLE);

    // step_reach on already-matched state with cube still returns (0, 0).
    assert_eq!(
        step_reach(StackState::Water as u8, true, 1u16 << StackState::Water as u8),
        (0, 0)
    );
    // step_reach on unmatched state with cube returns UNREACHABLE.
    assert_eq!(
        step_reach(StackState::Trunk2 as u8, true, 1u16 << StackState::Tree3 as u8),
        (REACH_UNREACHABLE, 0)
    );
    // step_reach on Empty -> BUILDING_STATE_MASK returns dist 2, next = Grey | Brown | Red.
    let expected_bld_mask =
        (1u8 << Color::Grey as u8) | (1u8 << Color::Brown as u8) | (1u8 << Color::Red as u8);
    assert_eq!(
        step_reach(StackState::Empty as u8, false, BUILDING_STATE_MASK),
        (2, expected_bld_mask)
    );
    // Every next color in BASE_NEXT_COLOR_MASK strictly decreases distance by 1.
    for from in 0..NUM_BASE_STACK_STATES {
        for to in 0..NUM_BASE_STACK_STATES {
            let d = BASE_REACH_DIST[from][to];
            let m = BASE_NEXT_COLOR_MASK[from][to];
            if d == 0 || d == REACH_UNREACHABLE {
                assert_eq!(m, 0);
            } else {
                assert_ne!(m, 0);
                for c in 0..6usize {
                    let nxt = PLACE_TRANSITION[from][c];
                    let valid_step = (nxt as usize) < NUM_BASE_STACK_STATES
                        && BASE_REACH_DIST[nxt as usize][to] != REACH_UNREACHABLE
                        && BASE_REACH_DIST[nxt as usize][to] + 1 == d;
                    assert_eq!((m & (1u8 << c)) != 0, valid_step);
                }
            }
        }
    }
}

#[test]
fn obsv2_feasible_progress_one_away_gain_and_hole_synergy() {
    use harmonies_core::obs::{
        encode_obs_into, encode_obs_v1_into, ObsV1, CARD_ACTIVE_TERRAIN_OVERLAP,
        CARD_BEST_PROGRESS, CARD_COMPLETABLE_FROM_HOLES, CARD_FEASIBLE_PLACEMENTS_NORM,
        CARD_MAX_STACK_HEIGHT_NORM, CARD_MIN_TOKENS_TO_CUBE_NORM, CARD_OPP_CONTEST_SYNERGY,
        HEX_ACTIVE_CARD_URGENCY_BASE, HEX_PATTERN_PROGRESS_BASE,
        HEX_TOKEN_ADVANCES_ACTIVE_VAL_BASE, HEX_TOKEN_COMPLETES_ACTIVE_GAIN_BASE,
        OBS_CARD_DIM, OBS_CARD_DIM_V1, OBS_HEX_DIM, OBS_HEX_DIM_V1,
    };
    use harmonies_core::{card_placements_for_hex, get_card, ActiveCard, Color};

    let mut rng = Rng::new(77);
    let mut st = GameState::new_game(GameConfig::new(2, BoardSide::SideA, false), &mut rng);
    st.phase = Phase::TurnPlay;
    st.active_player = 0;
    st.picked_group = true;
    st.hand_tokens = [0; 6];
    st.hand_tokens[Color::Green as usize] = 1; // 1 Green in hand

    // Pick card 1 (Tree3 + Water + ...), inspect its first placement at an interior hex.
    let cid = 1u8;
    let card = get_card(cid);
    let anchor = 11u8;
    let placements = card_placements_for_hex(BoardSide::SideA, cid, anchor);
    assert!(!placements.is_empty());
    let p = placements[0];

    // Put card 1 in hero slot 0 (3 cubes remaining -> next gain = 4 pts = 0.4) and in opponent slot 0.
    st.players[0].active_cards = [ActiveCard::default(); 4];
    st.players[0].active_cards[0] = ActiveCard {
        card_id: cid,
        remaining_cubes: card.point_len,
    };
    st.players[1].active_cards = [ActiveCard::default(); 4];
    st.players[1].active_cards[0] = ActiveCard {
        card_id: cid,
        remaining_cubes: card.point_len,
    };

    // Place exact required states on anchor and all other steps EXCEPT the Tree3 step,
    // which we put at Trunk2 (1 Green away from Tree3).
    let anchor_state = StackState::from_u8(card.cube_state_mask.trailing_zeros() as u8).unwrap();
    let mut tree3_hex = None;
    st.players[0]
        .board
        .set_cell(BoardSide::SideA, anchor, anchor_state, false);
    for k in 0..card.other_len as usize {
        let req_st = card.other_state_masks[k].trailing_zeros() as u8;
        if req_st == StackState::Tree3 as u8 && tree3_hex.is_none() {
            tree3_hex = Some(p[k]);
            st.players[0]
                .board
                .set_cell(BoardSide::SideA, p[k], StackState::Trunk2, false);
        } else {
            let st_enum = StackState::from_u8(req_st).unwrap();
            st.players[0]
                .board
                .set_cell(BoardSide::SideA, p[k], st_enum, false);
        }
    }
    let build_hex = tree3_hex.expect("card 1 has a Tree3 step") as usize;

    let mut obs_v2 = ObsV1::zeroed();
    encode_obs_into(&st, true, false, &mut obs_v2);

    // 1-away Green completion gain on build_hex must be > 0 (0.4 for card 1 first cube).
    let g_idx = HEX_TOKEN_COMPLETES_ACTIVE_GAIN_BASE + Color::Green as usize;
    assert!(
        (obs_v2.hero_hex[build_hex][g_idx] - 0.4).abs() < 1e-5,
        "expected 0.4 completion gain on build_hex, got {}",
        obs_v2.hero_hex[build_hex][g_idx]
    );
    // Active card urgency on build_hex must be 1 / (1 + 1) = 0.5.
    assert!(
        (obs_v2.hero_hex[build_hex][HEX_ACTIVE_CARD_URGENCY_BASE] - 0.5).abs() < 1e-5,
        "expected 0.5 urgency on build_hex, got {}",
        obs_v2.hero_hex[build_hex][HEX_ACTIVE_CARD_URGENCY_BASE]
    );
    // Card slot 0 should be completable from hand (1 Green in hand), min_tokens = 1 -> 0.5,
    // opp contest synergy = 1.0 (opponent holds same card), max height = 3/4 = 0.75.
    assert_eq!(obs_v2.card_feats[0][CARD_COMPLETABLE_FROM_HOLES], 1.0);
    assert!((obs_v2.card_feats[0][CARD_MIN_TOKENS_TO_CUBE_NORM] - 0.5).abs() < 1e-5);
    assert!((obs_v2.card_feats[0][CARD_OPP_CONTEST_SYNERGY] - 1.0).abs() < 1e-5);
    assert!((obs_v2.card_feats[0][CARD_MAX_STACK_HEIGHT_NORM] - 0.75).abs() < 1e-5);
    assert!(obs_v2.card_feats[0][CARD_FEASIBLE_PLACEMENTS_NORM] > 0.0);
    assert_eq!(obs_v2.card_feats[0][CARD_ACTIVE_TERRAIN_OVERLAP], 0.0); // no other active card

    // Now test dead-blocked vs feasible progress:
    // Fill every active hex on the board with Field (irreversible) except anchor (matched) and
    // build_hex (Water, which cannot become Tree3).
    for h in 0..BoardSide::SideA.hex_count() as u8 {
        if h != anchor && !p[..card.other_len as usize].contains(&h) {
            st.players[0]
                .board
                .set_cell(BoardSide::SideA, h, StackState::Field, false);
        }
    }
    st.players[0]
        .board
        .set_cell(BoardSide::SideA, build_hex as u8, StackState::Water, false);

    let mut obs_v1_dead = ObsV1::zeroed();
    let mut obs_v2_dead = ObsV1::zeroed();
    encode_obs_v1_into(&st, true, false, &mut obs_v1_dead);
    encode_obs_into(&st, true, false, &mut obs_v2_dead);

    // ObsV1 leaves extended channels strictly zeroed.
    for h in 0..BoardSide::SideA.hex_count() {
        for c in OBS_HEX_DIM_V1..OBS_HEX_DIM {
            assert_eq!(obs_v1_dead.hero_hex[h][c], 0.0);
        }
    }
    for s in 0..14 {
        for c in OBS_CARD_DIM_V1..OBS_CARD_DIM {
            assert_eq!(obs_v1_dead.card_feats[s][c], 0.0);
        }
    }
    // ObsV1 falsely reports 2/3 progress on the dead placement at anchor; ObsV2 reports 0.0!
    assert!(
        obs_v1_dead.hero_hex[anchor as usize][HEX_PATTERN_PROGRESS_BASE] > 0.5,
        "ObsV1 should report raw non-feasible progress"
    );
    assert_eq!(
        obs_v2_dead.hero_hex[anchor as usize][HEX_PATTERN_PROGRESS_BASE], 0.0,
        "ObsV2 must report 0.0 feasible progress on dead-blocked placement"
    );
    assert_eq!(obs_v2_dead.card_feats[0][CARD_BEST_PROGRESS], 0.0);
    assert_eq!(obs_v2_dead.card_feats[0][CARD_FEASIBLE_PLACEMENTS_NORM], 0.0);
    assert_eq!(obs_v2_dead.card_feats[0][CARD_MIN_TOKENS_TO_CUBE_NORM], 0.0);
    assert_eq!(obs_v2_dead.hero_hex[build_hex][HEX_TOKEN_ADVANCES_ACTIVE_VAL_BASE], 0.0);
}
