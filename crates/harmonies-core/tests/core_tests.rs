use std::collections::HashSet;
use std::mem::size_of;

use harmonies_core::{
    coord_to_idx, get_card, get_card_placement, legal_cube_hexes_mask, score_player, solo_suns,
    Action, ActiveCard, Board, BoardSide, Color, GameConfig, GameState, Phase, Rng, StackState,
    BUILDING_STATE_MASK, END_TURN_ACTION, ILLEGAL, NEIGHBORS, NO_HEX, NUM_ANIMAL_CARDS,
    NUM_CARDS, NUM_COLORS, PLACE_TRANSITION, TOTAL_TOKENS,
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
    for side in [BoardSide::SideA, BoardSide::SideB] {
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
    assert_eq!(coord_to_idx(BoardSide::SideA, 1, 4), None);
    assert_eq!(coord_to_idx(BoardSide::SideA, 3, 4), None);
    assert_eq!(coord_to_idx(BoardSide::SideB, 6, 3), Some(24));
    assert_eq!(coord_to_idx(BoardSide::SideB, 5, 3), None);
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
    for side in [BoardSide::SideA, BoardSide::SideB] {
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

    // Tiebreaker: same score, more animal cubes wins (spirit cube excluded).
    let cfg = GameConfig::new(2, BoardSide::SideA, true);
    let mut st = GameState::new_empty(cfg);
    st.players[0].completed_animal_points = 20;
    st.players[0].animal_cubes_placed = 3;
    st.players[1].completed_animal_points = 20;
    st.players[1].animal_cubes_placed = 4;
    st.players[0].spirit_card = 33;
    st.players[0].spirit_settled = true;
    assert_eq!(st.winners_mask(), 0b10);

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
        .find(|&id| (st.deck_mask & (1u32 << (id - 1))) != 0)
        .unwrap();
    st.apply_explicit_refill(&refill_tokens, Some(next_card));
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
