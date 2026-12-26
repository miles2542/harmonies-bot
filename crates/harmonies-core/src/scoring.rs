use crate::board::{Board, StackState, TOP_COLOR};
use crate::cards::{get_card, ActiveCard};
use crate::geometry::{BoardSide, NEIGHBOR_MASK};

#[derive(Copy, Clone, Debug, Default, Eq, PartialEq)]
pub struct ScoreBreakdown {
    pub trees: u16,
    pub mountains: u16,
    pub fields: u16,
    pub buildings: u16,
    pub water: u16,
    pub animals: u16,
    pub spirit: u16,
    pub total: u16,
    pub cubes_placed: u8,
}

#[inline]
fn count_components(mask: u32, side_idx: usize) -> u16 {
    let mut remaining = mask;
    let mut count = 0u16;
    while remaining != 0 {
        let seed = remaining.trailing_zeros() as usize;
        let mut frontier = 1u32 << seed;
        remaining ^= frontier;
        while frontier != 0 {
            let u = frontier.trailing_zeros() as usize;
            frontier &= frontier - 1;
            let next = NEIGHBOR_MASK[side_idx][u] & remaining;
            remaining ^= next;
            frontier |= next;
        }
        count += 1;
    }
    count
}

#[inline]
fn count_components_ge2(mask: u32, side_idx: usize) -> u16 {
    let mut remaining = mask;
    let mut count = 0u16;
    while remaining != 0 {
        let seed = remaining.trailing_zeros() as usize;
        let mut comp = 1u32 << seed;
        let mut frontier = comp;
        remaining ^= comp;
        while frontier != 0 {
            let u = frontier.trailing_zeros() as usize;
            frontier &= frontier - 1;
            let next = NEIGHBOR_MASK[side_idx][u] & remaining;
            remaining ^= next;
            comp |= next;
            frontier |= next;
        }
        if comp.count_ones() >= 2 {
            count += 1;
        }
    }
    count
}

#[inline]
fn river_length_points(len: u32) -> u16 {
    match len {
        0 | 1 => 0,
        2 => 2,
        3 => 5,
        4 => 8,
        5 => 11,
        6 => 15,
        l => 15 + 4 * (l - 6) as u16,
    }
}

/// Exact all-pairs shortest-path diameter (endpoints included) across connected blue components.
fn score_side_a_river(water_mask: u32) -> u16 {
    let mut remaining = water_mask;
    let mut best_len = 0u32;
    let side_idx = BoardSide::SideA.index();

    while remaining != 0 {
        let seed = remaining.trailing_zeros() as usize;
        let mut comp = 1u32 << seed;
        let mut frontier = comp;
        remaining ^= comp;
        while frontier != 0 {
            let u = frontier.trailing_zeros() as usize;
            frontier &= frontier - 1;
            let next = NEIGHBOR_MASK[side_idx][u] & remaining;
            remaining ^= next;
            comp |= next;
            frontier |= next;
        }

        let comp_size = comp.count_ones();
        if comp_size <= 1 || comp_size <= best_len {
            continue;
        }

        let mut sources = comp;
        while sources != 0 {
            let s = sources.trailing_zeros() as usize;
            sources &= sources - 1;

            let mut visited = 1u32 << s;
            let mut f = visited;
            let mut dist = 1u32;
            loop {
                let mut next = 0u32;
                let mut cur = f;
                while cur != 0 {
                    let u = cur.trailing_zeros() as usize;
                    cur &= cur - 1;
                    next |= NEIGHBOR_MASK[side_idx][u];
                }
                next &= comp & !visited;
                if next == 0 {
                    break;
                }
                visited |= next;
                f = next;
                dist += 1;
            }
            if dist > best_len {
                best_len = dist;
            }
        }
    }

    river_length_points(best_len)
}

#[inline]
pub fn score_animal_card(card_id: u8, remaining_cubes: u8) -> u16 {
    let card = get_card(card_id);
    if card.is_spirit {
        return 0;
    }
    let placed = card.point_len.saturating_sub(remaining_cubes);
    if placed == 0 {
        0
    } else {
        card.point_locations[(placed - 1) as usize] as u16
    }
}

/// Scores a settled Nature's Spirit card (`33..=42`).
/// Note: Spirits #37/#38 count height-2 Buildings only (single Red1 excluded) and
/// Spirits #39/#40 count all matching-height Mountains including isolated ones.
fn score_spirit(
    spirit_id: u8,
    side_idx: usize,
    water_mask: u32,
    field_mask: u32,
    building_mask: u32,
    tree_counts: [u16; 3],
    mountain_counts: [u16; 3],
) -> u16 {
    match spirit_id {
        33 => {
            let mut remaining = field_mask;
            let mut pts = 0u16;
            while remaining != 0 {
                let seed = remaining.trailing_zeros() as usize;
                let mut comp = 1u32 << seed;
                let mut frontier = comp;
                remaining ^= comp;
                while frontier != 0 {
                    let u = frontier.trailing_zeros() as usize;
                    frontier &= frontier - 1;
                    let next = NEIGHBOR_MASK[side_idx][u] & remaining;
                    remaining ^= next;
                    comp |= next;
                    frontier |= next;
                }
                pts += if comp.count_ones() >= 3 { 10 } else { 2 };
            }
            pts
        }
        34 => 5 * count_components(field_mask, side_idx),
        35 => 4 * (tree_counts[1] + tree_counts[2]),
        36 => 3 * (tree_counts[0] + tree_counts[1]) + tree_counts[2],
        37 => 4 * count_components(building_mask, side_idx),
        38 => 6 * count_components_ge2(building_mask, side_idx),
        39 => 4 * (mountain_counts[1] + mountain_counts[2]),
        40 => 3 * (mountain_counts[0] + mountain_counts[1]) + mountain_counts[2],
        41 => 7 * count_components_ge2(water_mask, side_idx),
        42 => 2 * water_mask.count_ones() as u16,
        _ => 0,
    }
}

/// Zero-allocation full score evaluation for a player board and card state.
/// `completed_animal_points` is the sum of points from completed animal cards (not spirits),
/// and `animal_cubes_placed` counts placed cubes (callers can pass the exact board/card cube total).
pub fn score_player(
    board: &Board,
    side: BoardSide,
    active_cards: &[ActiveCard; 4],
    completed_animal_points: u16,
    spirit_card: u8,
    spirit_settled: bool,
) -> ScoreBreakdown {
    let side_idx = side.index();
    let active = side.active_mask();

    let mut water_mask = 0u32;
    let mut mountain_mask = 0u32;
    let mut field_mask = 0u32;
    let mut building_mask = 0u32;
    let mut tree_counts = [0u16; 3];
    let mut mountain_counts = [0u16; 3];
    let mut trees = 0u16;

    let mut occ = board.occupied_mask() & active;
    while occ != 0 {
        let idx = occ.trailing_zeros() as usize;
        occ &= occ - 1;
        let bit = 1u32 << idx;
        match board.state_raw(idx as u8) {
            s if s == StackState::Water as u8 => water_mask |= bit,
            s if s == StackState::Mountain1 as u8 => {
                mountain_mask |= bit;
                mountain_counts[0] += 1;
            }
            s if s == StackState::Mountain2 as u8 => {
                mountain_mask |= bit;
                mountain_counts[1] += 1;
            }
            s if s == StackState::Mountain3 as u8 => {
                mountain_mask |= bit;
                mountain_counts[2] += 1;
            }
            s if s == StackState::Tree1 as u8 => {
                tree_counts[0] += 1;
                trees += 1;
            }
            s if s == StackState::Tree2 as u8 => {
                tree_counts[1] += 1;
                trees += 3;
            }
            s if s == StackState::Tree3 as u8 => {
                tree_counts[2] += 1;
                trees += 7;
            }
            s if s == StackState::Field as u8 => field_mask |= bit,
            s if s == StackState::BuildingGrey as u8
                || s == StackState::BuildingBrown as u8
                || s == StackState::BuildingRed as u8 =>
            {
                building_mask |= bit;
            }
            _ => {}
        }
    }

    // Mountains: 1/3/7 only if adjacent to >= 1 other mountain.
    let mut mountains = 0u16;
    let mut m_iter = mountain_mask;
    while m_iter != 0 {
        let idx = m_iter.trailing_zeros() as usize;
        m_iter &= m_iter - 1;
        if (NEIGHBOR_MASK[side_idx][idx] & mountain_mask) != 0 {
            let st = board.state_raw(idx as u8);
            mountains += if st == StackState::Mountain1 as u8 {
                1
            } else if st == StackState::Mountain2 as u8 {
                3
            } else {
                7
            };
        }
    }

    // Fields: 5 per connected component of size >= 2.
    let fields = 5 * count_components_ge2(field_mask, side_idx);

    // Buildings: 5 per height-2 building adjacent to >= 3 distinct top-token colors.
    let mut buildings = 0u16;
    let mut b_iter = building_mask;
    while b_iter != 0 {
        let idx = b_iter.trailing_zeros() as usize;
        b_iter &= b_iter - 1;
        let mut color_mask = 0u8;
        let mut nb = NEIGHBOR_MASK[side_idx][idx] & board.occupied_mask();
        while nb != 0 {
            let n_idx = nb.trailing_zeros() as usize;
            nb &= nb - 1;
            let tc = TOP_COLOR[board.state_raw(n_idx as u8) as usize];
            if tc < 6 {
                color_mask |= 1u8 << tc;
            }
        }
        if color_mask.count_ones() >= 3 {
            buildings += 5;
        }
    }

    // Water: Side A longest river shortest-path diameter; Side B islands (min 1).
    let water = match side {
        BoardSide::SideA | BoardSide::SideC | BoardSide::SideD => score_side_a_river(water_mask),
        BoardSide::SideB => {
            let non_water = active & !water_mask;
            let islands = count_components(non_water, side_idx).max(1);
            5 * islands
        }
    };

    // Animal cards.
    let mut animals = completed_animal_points;
    let mut i = 0;
    while i < 4 {
        let ac = active_cards[i];
        if ac.card_id != 0 {
            animals += score_animal_card(ac.card_id, ac.remaining_cubes);
        }
        i += 1;
    }

    // Nature's Spirit card bonus.
    let spirit = if spirit_settled && spirit_card >= 33 && spirit_card <= 42 {
        score_spirit(
            spirit_card,
            side_idx,
            water_mask,
            field_mask,
            building_mask,
            tree_counts,
            mountain_counts,
        )
    } else {
        0
    };

    let cubes_placed = (board.cube_mask() & active).count_ones() as u8;
    let total = trees + mountains + fields + buildings + water + animals + spirit;

    ScoreBreakdown {
        trees,
        mountains,
        fields,
        buildings,
        water,
        animals,
        spirit,
        total,
        cubes_placed,
    }
}

/// Solo mode Sun rating calculator (`score_suns + side_bonus + spirit_bonus`).
pub fn solo_suns(total_score: u16, side: BoardSide, spirit_card: Option<u8>) -> u8 {
    let score_suns = match total_score {
        160.. => 8,
        150..=159 => 7,
        140..=149 => 6,
        130..=139 => 5,
        110..=129 => 4,
        90..=109 => 3,
        70..=89 => 2,
        40..=69 => 1,
        _ => 0,
    };
    let side_bonus = match side {
        BoardSide::SideA => 1,
        BoardSide::SideB | BoardSide::SideC | BoardSide::SideD => 0,
    };
    let spirit_bonus = match spirit_card {
        None => 2,
        Some(id) if (33..=42).contains(&id) => {
            if get_card(id).spirit_is_group {
                1
            } else {
                0
            }
        }
        Some(_) => 0,
    };
    score_suns + side_bonus + spirit_bonus
}
