use crate::action::{
    Action, ActionMask, CHOOSE_SPIRIT_BASE, DRAFT_RIVER_BASE, DRAFT_SANCTUARY_BASE,
    END_TURN_ACTION, PICK_GROUP_BASE, PLACE_TOKEN_BASE, SETTLE_CUBE_BASE, SOLO_DISCARD_RIVER_BASE,
    STORE_SANCTUARY_CUBE_BASE,
};
use crate::board::{
    Board, Color, StackState, FIRST_SANCTUARY_CARD_ID, INITIAL_BAG_COUNTS, NO_COLOR, NUM_COLORS,
    NUM_SANCTUARY_CARDS,
};
use crate::cards::{
    get_card, legal_cube_hexes_mask, ActiveCard, CardKind, NUM_ANIMAL_CARDS, NUM_PULSE_CARDS,
    NUM_SPIRIT_CARDS, NUM_WHISPER_CARDS,
};
use crate::geometry::{BoardSide, MAX_HEXES};
use crate::scoring::{score_player, ScoreBreakdown};

pub const MAX_PLAYERS: usize = 4;
pub const MAX_HOLES: usize = 5;
pub const MAX_RIVER: usize = 5;
pub const MAX_SANCTUARY_RIVER: usize = 3;
pub const SOLO_HOLES: usize = 3;
pub const SOLO_RIVER: usize = 3;
pub const NO_HOLE: u8 = 255;
pub const NO_PLACED_KEY: u8 = 255;
pub const NO_CUBE_KEY: u16 = u16::MAX;

/// Deterministic zero-dependency SplitMix64 PRNG.
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct Rng {
    state: u64,
}

impl Rng {
    #[inline]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    pub fn gen_range(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        ((self.next_u64() as u128 * upper as u128) >> 64) as usize
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct GameConfig {
    pub num_players: u8,
    pub side: BoardSide,
    pub nature_spirit: bool,
    pub pulse: bool,
    pub whispers: bool,
    pub sanctuaries: bool,
}

impl GameConfig {
    #[inline]
    pub const fn new(num_players: u8, side: BoardSide, nature_spirit: bool) -> Self {
        Self {
            num_players,
            side,
            nature_spirit,
            pulse: false,
            whispers: false,
            sanctuaries: false,
        }
    }

    #[inline]
    pub const fn with_expansions(
        num_players: u8,
        side: BoardSide,
        nature_spirit: bool,
        pulse: bool,
        whispers: bool,
        sanctuaries: bool,
    ) -> Self {
        Self {
            num_players,
            side,
            nature_spirit,
            pulse,
            whispers,
            sanctuaries,
        }
    }

    #[inline]
    pub const fn crescendo(num_players: u8, side: BoardSide, nature_spirit: bool) -> Self {
        Self::with_expansions(num_players, side, nature_spirit, true, true, true)
    }

    #[inline]
    pub const fn is_solo(self) -> bool {
        self.num_players == 1
    }

    #[inline]
    pub const fn num_holes(self) -> usize {
        if self.is_solo() {
            SOLO_HOLES
        } else {
            MAX_HOLES
        }
    }

    #[inline]
    pub const fn num_river(self) -> usize {
        if self.is_solo() {
            SOLO_RIVER
        } else {
            MAX_RIVER
        }
    }
}

#[repr(u8)]
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub enum Phase {
    ChooseSpirit = 0,
    TurnPlay = 1,
    AwaitingRefill = 2,
    GameOver = 3,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct PlayerState {
    pub board: Board,
    pub active_cards: [ActiveCard; 4],
    pub completed_animal_points: u16,
    pub completed_animal_count: u8,
    /// Board-placed Animal + Pulse + Spirit + Whisper cubes (matches `score_aux`).
    pub animal_cubes_placed: u8,
    pub sanctuary_cubes_stored: u8,
    pub completed_sanctuary_colors_mask: u8,
    pub spirit_options: [u8; 2],
    pub spirit_card: u8,
    pub spirit_settled: bool,
}

impl PlayerState {
    #[inline]
    pub const fn new(side: BoardSide) -> Self {
        Self {
            board: Board::new(side),
            active_cards: [ActiveCard {
                card_id: 0,
                remaining_cubes: 0,
            }; 4],
            completed_animal_points: 0,
            completed_animal_count: 0,
            animal_cubes_placed: 0,
            sanctuary_cubes_stored: 0,
            completed_sanctuary_colors_mask: 0,
            spirit_options: [0, 0],
            spirit_card: 0,
            spirit_settled: false,
        }
    }

    /// Counts all unfinished active cards in `active_cards` (Animal, Pulse, Whisper,
    /// unsettled Spirit, and unbuilt Sanctuary cards all occupy a slot here until completed).
    #[inline]
    pub fn unfinished_cards(&self) -> u8 {
        let mut n = 0u8;
        let mut i = 0;
        while i < 4 {
            if self.active_cards[i].card_id != 0 {
                n += 1;
            }
            i += 1;
        }
        n
    }

    #[inline]
    pub fn has_one_cube_active_card(&self) -> bool {
        let mut i = 0;
        while i < 4 {
            let ac = self.active_cards[i];
            if ac.card_id != 0 && ac.remaining_cubes == 1 {
                return true;
            }
            i += 1;
        }
        false
    }

    /// 10-bit mask where bit `s` is set iff unbuilt Sanctuary card `63 + s` is in hand.
    #[inline]
    pub fn held_sanctuary_mask(&self) -> u16 {
        let mut mask = 0u16;
        let mut i = 0;
        while i < 4 {
            let cid = self.active_cards[i].card_id;
            if cid >= FIRST_SANCTUARY_CARD_ID {
                mask |= 1u16 << (cid - FIRST_SANCTUARY_CARD_ID);
            }
            i += 1;
        }
        mask
    }

    #[inline]
    pub fn has_unbuilt_sanctuary(&self) -> bool {
        self.held_sanctuary_mask() != 0
    }

    #[inline]
    pub fn first_empty_slot(&self) -> Option<usize> {
        let mut i = 0;
        while i < 4 {
            if self.active_cards[i].card_id == 0 {
                return Some(i);
            }
            i += 1;
        }
        None
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
pub struct GameState {
    pub players: [PlayerState; MAX_PLAYERS],
    /// Bit `card_id - 1` set for cards remaining in the Animal/Pulse/Whisper draw deck.
    pub deck_mask: u64,
    /// Bit `card_id - 63` set for cards remaining in the Sanctuary draw deck.
    pub sanctuary_deck_mask: u16,
    pub central_holes: [[u8; 3]; MAX_HOLES],
    pub bag: [u8; NUM_COLORS],
    pub hand_tokens: [u8; NUM_COLORS],
    pub discarded_tokens: [u8; NUM_COLORS],
    pub river: [u8; MAX_RIVER],
    pub sanctuary_river: [u8; MAX_SANCTUARY_RIVER],
    pub config: GameConfig,
    pub phase: Phase,
    pub active_player: u8,
    pub starting_player: u8,
    pub round: u8,
    pub emptied_hole: u8,
    pub picked_group: bool,
    pub drafted_this_turn: bool,
    pub drafted_sanctuary_this_turn: bool,
    pub last_round_triggered: bool,
    pub last_placed_key: u8,
    pub last_cube_key: u16,
}

#[inline]
fn draw_token_from_bag(bag: &mut [u8; NUM_COLORS], rng: &mut Rng) -> Option<Color> {
    let total = bag[0] as usize
        + bag[1] as usize
        + bag[2] as usize
        + bag[3] as usize
        + bag[4] as usize
        + bag[5] as usize;
    if total == 0 {
        return None;
    }
    let mut pick = rng.gen_range(total);
    let mut c = 0usize;
    while c < NUM_COLORS {
        let cnt = bag[c] as usize;
        if pick < cnt {
            bag[c] -= 1;
            return Color::from_index(c as u8);
        }
        pick -= cnt;
        c += 1;
    }
    unreachable!()
}

#[inline]
fn draw_card_from_deck(deck_mask: &mut u64, rng: &mut Rng) -> Option<u8> {
    let count = deck_mask.count_ones() as usize;
    if count == 0 {
        return None;
    }
    let mut pick = rng.gen_range(count);
    let mut m = *deck_mask;
    while pick > 0 {
        m &= m - 1;
        pick -= 1;
    }
    let bit = m.trailing_zeros();
    *deck_mask &= !(1u64 << bit);
    Some(bit as u8 + 1)
}

#[inline]
fn draw_sanctuary_from_deck(sanc_mask: &mut u16, rng: &mut Rng) -> Option<u8> {
    let count = sanc_mask.count_ones() as usize;
    if count == 0 {
        return None;
    }
    let mut pick = rng.gen_range(count);
    let mut m = *sanc_mask;
    while pick > 0 {
        m &= m - 1;
        pick -= 1;
    }
    let bit = m.trailing_zeros();
    *sanc_mask &= !(1u16 << bit);
    Some(FIRST_SANCTUARY_CARD_ID + bit as u8)
}

#[inline]
fn can_place_remaining_nonempty(
    board: &Board,
    hand: &[u8; NUM_COLORS],
    rem: u8,
    held_sanctuary_mask: u16,
) -> bool {
    if board.empty_count() >= rem {
        return true;
    }
    let mut c = 0usize;
    while c < NUM_COLORS {
        if hand[c] > 0 {
            let color = match Color::from_index(c as u8) {
                Some(col) => col,
                None => unreachable!(),
            };
            let mut next_hand = *hand;
            next_hand[c] -= 1;
            let mut occ =
                board.occupied_mask() & !board.any_cube_mask() & !board.sanctuary_done_mask();
            while occ != 0 {
                let h = occ.trailing_zeros() as u8;
                occ &= occ - 1;
                if board.can_place_with_sanctuaries(h, color, held_sanctuary_mask) {
                    let mut nb = *board;
                    let completed = nb
                        .place_token_with_sanctuaries(h, color, held_sanctuary_mask)
                        .unwrap();
                    let next_sanc = match completed {
                        Some(cid) => held_sanctuary_mask & !(1u16 << (cid - FIRST_SANCTUARY_CARD_ID)),
                        None => held_sanctuary_mask,
                    };
                    if rem == 1
                        || can_place_remaining_nonempty(&nb, &next_hand, rem - 1, next_sanc)
                    {
                        return true;
                    }
                }
            }
            if board.empty_count() > 0 {
                let mut nb = *board;
                let empty_hex = (!nb.occupied_mask()).trailing_zeros() as u8;
                let _ = nb.place_token_with_sanctuaries(empty_hex, color, held_sanctuary_mask);
                if rem == 1
                    || can_place_remaining_nonempty(&nb, &next_hand, rem - 1, held_sanctuary_mask)
                {
                    return true;
                }
            }
            return false;
        }
        c += 1;
    }
    true
}

#[inline]
fn initial_deck_mask(config: GameConfig) -> u64 {
    let mut mask: u64 = (1u64 << NUM_ANIMAL_CARDS) - 1; // 1..=32
    if config.pulse {
        mask |= ((1u64 << NUM_PULSE_CARDS) - 1) << 42; // 43..=52
    }
    if config.whispers {
        mask |= ((1u64 << NUM_WHISPER_CARDS) - 1) << 52; // 53..=62
    }
    mask
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

impl GameState {
    pub fn new_empty(config: GameConfig) -> Self {
        debug_assert!((1..=4).contains(&config.num_players));
        let empty_player = PlayerState::new(config.side);
        Self {
            players: [empty_player; MAX_PLAYERS],
            deck_mask: initial_deck_mask(config),
            sanctuary_deck_mask: if config.sanctuaries {
                (1u16 << NUM_SANCTUARY_CARDS) - 1
            } else {
                0
            },
            central_holes: [[NO_COLOR; 3]; MAX_HOLES],
            bag: INITIAL_BAG_COUNTS,
            hand_tokens: [0u8; NUM_COLORS],
            discarded_tokens: [0u8; NUM_COLORS],
            river: [0u8; MAX_RIVER],
            sanctuary_river: [0u8; MAX_SANCTUARY_RIVER],
            config,
            phase: if config.nature_spirit {
                Phase::ChooseSpirit
            } else {
                Phase::TurnPlay
            },
            active_player: 0,
            starting_player: 0,
            round: 1,
            emptied_hole: NO_HOLE,
            picked_group: false,
            drafted_this_turn: false,
            drafted_sanctuary_this_turn: false,
            last_round_triggered: false,
            last_placed_key: NO_PLACED_KEY,
            last_cube_key: NO_CUBE_KEY,
        }
    }

    pub fn new_game(config: GameConfig, rng: &mut Rng) -> Self {
        let mut st = Self::new_empty(config);
        let num_holes = config.num_holes();
        for h in 0..num_holes {
            for slot in 0..3 {
                if let Some(c) = draw_token_from_bag(&mut st.bag, rng) {
                    st.central_holes[h][slot] = c as u8;
                }
            }
        }
        let num_river = config.num_river();
        for r in 0..num_river {
            if let Some(cid) = draw_card_from_deck(&mut st.deck_mask, rng) {
                st.river[r] = cid;
            }
        }
        if config.sanctuaries {
            for s in 0..MAX_SANCTUARY_RIVER {
                if let Some(cid) = draw_sanctuary_from_deck(&mut st.sanctuary_deck_mask, rng) {
                    st.sanctuary_river[s] = cid;
                }
            }
        }
        if config.nature_spirit {
            let mut spirit_pool = [33u8, 34, 35, 36, 37, 38, 39, 40, 41, 42];
            let mut pool_len = NUM_SPIRIT_CARDS;
            for p in 0..config.num_players as usize {
                for opt in 0..2 {
                    let pick = rng.gen_range(pool_len);
                    st.players[p].spirit_options[opt] = spirit_pool[pick];
                    pool_len -= 1;
                    spirit_pool[pick] = spirit_pool[pool_len];
                }
            }
        }
        st
    }

    #[inline]
    pub const fn is_solo(&self) -> bool {
        self.config.is_solo()
    }

    #[inline]
    pub fn bag_remaining(&self) -> u8 {
        self.bag[0] + self.bag[1] + self.bag[2] + self.bag[3] + self.bag[4] + self.bag[5]
    }

    #[inline]
    pub fn hand_remaining(&self) -> u8 {
        self.hand_tokens[0]
            + self.hand_tokens[1]
            + self.hand_tokens[2]
            + self.hand_tokens[3]
            + self.hand_tokens[4]
            + self.hand_tokens[5]
    }

    #[inline]
    pub fn total_tokens_in_system(&self) -> u16 {
        let mut total = self.bag_remaining() as u16
            + self.hand_remaining() as u16
            + (self.discarded_tokens[0]
                + self.discarded_tokens[1]
                + self.discarded_tokens[2]
                + self.discarded_tokens[3]
                + self.discarded_tokens[4]
                + self.discarded_tokens[5]) as u16;
        for h in 0..self.config.num_holes() {
            for s in 0..3 {
                if self.central_holes[h][s] != NO_COLOR {
                    total += 1;
                }
            }
        }
        for p in 0..self.config.num_players as usize {
            total += self.players[p].board.total_tokens(self.config.side) as u16;
        }
        total
    }

    /// True when placing a token from hand could cover a transient stack state
    /// (`Mountain1`, `Mountain2`, `Trunk1`, `Trunk2`, or `Red1`) required by an active or
    /// potentially draftable pattern card.
    ///
    /// Checked per transient state against the actual covering colors in `hand_tokens` and
    /// unlocked stacks on the active player's board, so non-conflicting colors keep full
    /// canonical token-ordering reduction without blocking any legal move sequence.
    #[inline]
    pub fn has_cube_interleave_risk(&self) -> bool {
        let g = self.hand_tokens[Color::Grey as usize];
        let br = self.hand_tokens[Color::Brown as usize];
        let gr = self.hand_tokens[Color::Green as usize];
        let r = self.hand_tokens[Color::Red as usize];
        if g == 0 && br == 0 && gr == 0 && r == 0 {
            return false;
        }
        let p = &self.players[self.active_player as usize];
        let mut req_transient = 0u8;
        let mut i = 0;
        while i < 4 {
            let ac = p.active_cards[i];
            if ac.card_id != 0 && ac.card_id <= 62 && ac.remaining_cubes > 0 {
                req_transient |= get_card(ac.card_id).transient_states_mask;
            }
            i += 1;
        }
        let can_draft_later = !self.drafted_this_turn
            && (p.unfinished_cards() < 4 || p.has_one_cube_active_card() || p.has_unbuilt_sanctuary());
        if can_draft_later {
            let nr = self.config.num_river();
            let mut rv = 0;
            while rv < nr {
                let cid = self.river[rv];
                if cid != 0 && cid <= 62 {
                    req_transient |= get_card(cid).transient_states_mask;
                }
                rv += 1;
            }
        }
        if req_transient == 0 {
            return false;
        }

        // Scan unlocked occupied hexes on the active player's board for existing transient states.
        let mut board_t = 0u8;
        let mut occ = p.board.occupied_mask() & !p.board.any_cube_mask();
        while occ != 0 {
            let hx = occ.trailing_zeros() as u8;
            occ &= occ - 1;
            match p.board.state_raw(hx) {
                x if x == StackState::Mountain1 as u8 => board_t |= 1u8 << 0,
                x if x == StackState::Mountain2 as u8 => board_t |= 1u8 << 1,
                x if x == StackState::Trunk1 as u8 => board_t |= 1u8 << 2,
                x if x == StackState::Trunk2 as u8 => board_t |= 1u8 << 3,
                x if x == StackState::Red1 as u8 => board_t |= 1u8 << 4,
                _ => {}
            }
        }

        // Bit 0: Mountain1 (covered by Grey or Red; created by Grey)
        if (req_transient & (1u8 << 0)) != 0
            && (g > 0 || r > 0)
            && ((board_t & (1u8 << 0)) != 0 || g >= 2 || (g >= 1 && r >= 1))
        {
            return true;
        }
        // Bit 1: Mountain2 (covered by Grey; created by Grey on Mountain1 or 2x Grey)
        if (req_transient & (1u8 << 1)) != 0
            && g > 0
            && ((board_t & (1u8 << 1)) != 0 || ((board_t & (1u8 << 0)) != 0 && g >= 2) || g >= 3)
        {
            return true;
        }
        // Bit 2: Trunk1 (covered by Brown, Green, or Red; created by Brown)
        if (req_transient & (1u8 << 2)) != 0
            && (br > 0 || gr > 0 || r > 0)
            && ((board_t & (1u8 << 2)) != 0 || br >= 2 || (br >= 1 && (gr >= 1 || r >= 1)))
        {
            return true;
        }
        // Bit 3: Trunk2 (covered by Green; created by Brown on Trunk1 or 2x Brown)
        if (req_transient & (1u8 << 3)) != 0
            && gr > 0
            && ((board_t & (1u8 << 3)) != 0 || ((board_t & (1u8 << 2)) != 0 && br >= 1) || br >= 2)
        {
            return true;
        }
        // Bit 4: Red1 (covered by Red; created by Red)
        if (req_transient & (1u8 << 4)) != 0
            && r > 0
            && ((board_t & (1u8 << 4)) != 0 || r >= 2)
        {
            return true;
        }
        false
    }

    /// Full exact legal action mask matching BGA micro-steps.
    pub fn legal_actions(&self) -> ActionMask {
        let mut mask = ActionMask::empty();
        match self.phase {
            Phase::ChooseSpirit => {
                mask.set(CHOOSE_SPIRIT_BASE as u16);
                mask.set((CHOOSE_SPIRIT_BASE + 1) as u16);
            }
            Phase::AwaitingRefill | Phase::GameOver => {}
            Phase::TurnPlay => {
                let p = &self.players[self.active_player as usize];
                let side = self.config.side;
                let held_sanc = p.held_sanctuary_mask();

                if !self.picked_group {
                    let nh = self.config.num_holes();
                    for g in 0..nh {
                        if self.central_holes[g][0] != NO_COLOR
                            || self.central_holes[g][1] != NO_COLOR
                            || self.central_holes[g][2] != NO_COLOR
                        {
                            let mut hand = [0u8; NUM_COLORS];
                            let mut cnt = 0u8;
                            for s in 0..3 {
                                let c = self.central_holes[g][s];
                                if c != NO_COLOR {
                                    hand[c as usize] += 1;
                                    cnt += 1;
                                }
                            }
                            if p.board.empty_count() >= cnt
                                || can_place_remaining_nonempty(&p.board, &hand, cnt, held_sanc)
                            {
                                mask.set((PICK_GROUP_BASE + g) as u16);
                            }
                        }
                    }
                }

                let unfinished = p.unfinished_cards();
                if !self.drafted_this_turn && unfinished < 4 {
                    let nr = self.config.num_river();
                    for r in 0..nr {
                        if self.river[r] != 0 {
                            mask.set((DRAFT_RIVER_BASE + r) as u16);
                        }
                    }
                }

                if self.config.sanctuaries && !self.drafted_sanctuary_this_turn && unfinished < 4 {
                    for s in 0..MAX_SANCTUARY_RIVER {
                        if self.sanctuary_river[s] != 0 {
                            mask.set((DRAFT_SANCTUARY_BASE + s) as u16);
                        }
                    }
                }

                let rem = self.hand_remaining();
                if rem > 0 {
                    let need_feasibility = p.board.empty_count() < rem;
                    for c_idx in 0..NUM_COLORS {
                        if self.hand_tokens[c_idx] == 0 {
                            continue;
                        }
                        let color = Color::from_index(c_idx as u8).unwrap();
                        let mut hex_mask =
                            p.board.legal_placement_mask_with_sanctuaries(side, color, held_sanc);
                        while hex_mask != 0 {
                            let h = hex_mask.trailing_zeros() as u8;
                            hex_mask &= hex_mask - 1;
                            let ok = if !need_feasibility {
                                true
                            } else {
                                let mut nb = p.board;
                                let completed = nb
                                    .place_token_with_sanctuaries(h, color, held_sanc)
                                    .unwrap();
                                let next_sanc = match completed {
                                    Some(cid) => {
                                        held_sanc & !(1u16 << (cid - FIRST_SANCTUARY_CARD_ID))
                                    }
                                    None => held_sanc,
                                };
                                let mut nhand = self.hand_tokens;
                                nhand[c_idx] -= 1;
                                can_place_remaining_nonempty(&nb, &nhand, rem - 1, next_sanc)
                            };
                            if ok {
                                mask.set(
                                    (PLACE_TOKEN_BASE + c_idx * MAX_HEXES + h as usize) as u16,
                                );
                            }
                        }
                    }
                }

                let need_cube_feasibility = rem > 0 && p.board.empty_count() < rem;
                for slot in 0..4usize {
                    let ac = p.active_cards[slot];
                    if ac.card_id == 0 {
                        continue;
                    }
                    let card = get_card(ac.card_id);
                    if card.is_sanctuary {
                        continue;
                    }
                    if ac.remaining_cubes > 0 {
                        let mut cube_mask = legal_cube_hexes_mask(&p.board, side, ac.card_id);
                        while cube_mask != 0 {
                            let h = cube_mask.trailing_zeros() as u8;
                            cube_mask &= cube_mask - 1;
                            let ok = if !need_cube_feasibility {
                                true
                            } else {
                                let mut nb = p.board;
                                if card.is_whisper {
                                    nb.place_whisper_cube(h);
                                } else {
                                    nb.place_cube(h);
                                }
                                can_place_remaining_nonempty(
                                    &nb,
                                    &self.hand_tokens,
                                    rem,
                                    held_sanc,
                                )
                            };
                            if ok {
                                mask.set(
                                    (SETTLE_CUBE_BASE + slot * MAX_HEXES + h as usize) as u16,
                                );
                            }
                        }

                        // Last cube of an Animal/Pulse card can be stored on a color-matching
                        // completed Sanctuary.
                        if ac.remaining_cubes == 1
                            && matches!(card.kind, CardKind::Animal | CardKind::Pulse)
                            && (card.colors_mask & p.completed_sanctuary_colors_mask) != 0
                        {
                            mask.set((STORE_SANCTUARY_CUBE_BASE + slot) as u16);
                        }
                    }
                }

                if self.picked_group && rem == 0 {
                    mask.set(END_TURN_ACTION as u16);
                    if self.is_solo() && !self.drafted_this_turn {
                        for r in 0..SOLO_RIVER {
                            if self.river[r] != 0 {
                                mask.set((SOLO_DISCARD_RIVER_BASE + r) as u16);
                            }
                        }
                    }
                }
            }
        }
        mask
    }

    /// Lossless search canonicalization: collapses pure token-placement permutation duplicates
    /// (up to 6x) whenever no transient cube-interleave risk or unbuilt Sanctuary is present,
    /// and collapses post-placement consecutive cube-settlement permutations (up to k!).
    pub fn canonical_actions(&self) -> ActionMask {
        let mut mask = self.legal_actions();
        let p = &self.players[self.active_player as usize];
        if self.phase != Phase::TurnPlay {
            return mask;
        }
        if self.picked_group && self.hand_remaining() == 0 {
            if self.last_cube_key != NO_CUBE_KEY {
                let hi = (self.last_cube_key as usize).min(STORE_SANCTUARY_CUBE_BASE - 1);
                for a in SETTLE_CUBE_BASE..=hi {
                    mask.clear(a as u16);
                }
            }
            return mask;
        }
        if !self.picked_group
            || self.hand_remaining() == 0
            || self.has_cube_interleave_risk()
            || p.has_unbuilt_sanctuary()
        {
            return mask;
        }

        let mut min_color = 0usize;
        while min_color < NUM_COLORS && self.hand_tokens[min_color] == 0 {
            min_color += 1;
        }
        if min_color >= NUM_COLORS {
            return mask;
        }

        for c in (min_color + 1)..NUM_COLORS {
            if self.hand_tokens[c] > 0 {
                let base = PLACE_TOKEN_BASE + c * MAX_HEXES;
                for h in 0..MAX_HEXES {
                    mask.clear((base + h) as u16);
                }
            }
        }

        let base = PLACE_TOKEN_BASE + min_color * MAX_HEXES;
        let same_color_count = self.hand_tokens[min_color];
        let min_hex = if self.last_placed_key != NO_PLACED_KEY
            && (self.last_placed_key as usize) / MAX_HEXES == min_color
        {
            (self.last_placed_key as usize) % MAX_HEXES
        } else {
            0
        };
        for h in 0..min_hex {
            mask.clear((base + h) as u16);
        }

        if same_color_count > 1 {
            let color = Color::from_index(min_color as u8).unwrap();
            let legal_hexes = p.board.legal_placement_mask(self.config.side, color);
            let need_after = (same_color_count - 1) as u32;
            let non_stackable = matches!(color, Color::Blue | Color::Green | Color::Yellow);
            for h in min_hex..MAX_HEXES {
                let a = (base + h) as u16;
                if !mask.contains(a) {
                    continue;
                }
                let ok = if non_stackable {
                    let after_mask = if h + 1 < 32 {
                        legal_hexes >> (h + 1)
                    } else {
                        0
                    };
                    after_mask.count_ones() >= need_after
                } else {
                    let mut nb = p.board;
                    nb.place_token(h as u8, color);
                    let mut rem_mask = nb.legal_placement_mask(self.config.side, color);
                    rem_mask &= !((1u32 << h) - 1);
                    if need_after == 1 {
                        rem_mask != 0
                    } else {
                        let mut found = false;
                        let mut it = rem_mask;
                        while it != 0 {
                            let h2 = it.trailing_zeros() as usize;
                            it &= it - 1;
                            let mut nb2 = nb;
                            nb2.place_token(h2 as u8, color);
                            let rem2 = nb2.legal_placement_mask(self.config.side, color)
                                & !((1u32 << h2) - 1);
                            if rem2 != 0 {
                                found = true;
                                break;
                            }
                        }
                        found
                    }
                };
                if !ok {
                    mask.clear(a);
                }
            }
        }

        mask
    }

    /// Deterministic state transition for a single micro-step action.
    /// On `EndTurn` / `SoloDiscardRiver`, transitions to `Phase::AwaitingRefill`.
    pub fn apply_action(&mut self, action: u16) {
        let decoded = Action::decode(action).expect("invalid action id");
        match decoded {
            Action::ChooseSpirit(opt) => {
                debug_assert_eq!(self.phase, Phase::ChooseSpirit);
                let p = &mut self.players[self.active_player as usize];
                let spirit_id = p.spirit_options[opt as usize];
                debug_assert!((33..=42).contains(&spirit_id));
                p.spirit_card = spirit_id;
                p.spirit_settled = false;
                let slot = p.first_empty_slot().expect("empty slot for spirit");
                p.active_cards[slot] = ActiveCard {
                    card_id: spirit_id,
                    remaining_cubes: 1,
                };
                self.phase = Phase::TurnPlay;
            }
            Action::PickGroup(g) => {
                debug_assert_eq!(self.phase, Phase::TurnPlay);
                debug_assert!(!self.picked_group);
                let hole = g as usize;
                for s in 0..3 {
                    let c = self.central_holes[hole][s];
                    if c != NO_COLOR {
                        self.hand_tokens[c as usize] += 1;
                        self.central_holes[hole][s] = NO_COLOR;
                    }
                }
                self.picked_group = true;
                self.emptied_hole = g;
                self.last_placed_key = NO_PLACED_KEY;
                self.last_cube_key = NO_CUBE_KEY;
            }
            Action::DraftRiver(r) => {
                debug_assert_eq!(self.phase, Phase::TurnPlay);
                debug_assert!(!self.drafted_this_turn);
                let risk_before = self.has_cube_interleave_risk();
                let cid = self.river[r as usize];
                debug_assert!(cid != 0);
                self.river[r as usize] = 0;
                let p = &mut self.players[self.active_player as usize];
                let slot = p.first_empty_slot().expect("free card slot");
                let card = get_card(cid);
                p.active_cards[slot] = ActiveCard {
                    card_id: cid,
                    remaining_cubes: card.point_len,
                };
                self.drafted_this_turn = true;
                self.last_cube_key = NO_CUBE_KEY;
                if risk_before {
                    self.last_placed_key = NO_PLACED_KEY;
                }
            }
            Action::DraftSanctuary(s) => {
                debug_assert_eq!(self.phase, Phase::TurnPlay);
                debug_assert!(self.config.sanctuaries && !self.drafted_sanctuary_this_turn);
                let cid = self.sanctuary_river[s as usize];
                debug_assert!(cid >= FIRST_SANCTUARY_CARD_ID);
                self.sanctuary_river[s as usize] = 0;
                let p = &mut self.players[self.active_player as usize];
                let slot = p.first_empty_slot().expect("free card slot for sanctuary");
                p.active_cards[slot] = ActiveCard {
                    card_id: cid,
                    remaining_cubes: 0,
                };
                self.drafted_sanctuary_this_turn = true;
                self.last_placed_key = NO_PLACED_KEY;
                self.last_cube_key = NO_CUBE_KEY;
            }
            Action::PlaceToken { color, hex } => {
                debug_assert_eq!(self.phase, Phase::TurnPlay);
                debug_assert!(self.hand_tokens[color as usize] > 0);
                let risk_before = self.has_cube_interleave_risk();
                let p = &mut self.players[self.active_player as usize];
                let held_sanc = p.held_sanctuary_mask();
                let completed = p
                    .board
                    .place_token_with_sanctuaries(hex, color, held_sanc)
                    .expect("illegal PlaceToken");
                if let Some(sanc_id) = completed {
                    p.completed_sanctuary_colors_mask |= get_card(sanc_id).colors_mask;
                    for slot in 0..4 {
                        if p.active_cards[slot].card_id == sanc_id {
                            p.active_cards[slot] = ActiveCard::default();
                            break;
                        }
                    }
                }
                self.hand_tokens[color as usize] -= 1;
                self.last_cube_key = NO_CUBE_KEY;
                self.last_placed_key = if risk_before || held_sanc != 0 {
                    NO_PLACED_KEY
                } else {
                    (color as u8) * (MAX_HEXES as u8) + hex
                };
            }
            Action::SettleCube { slot, hex } => {
                debug_assert_eq!(self.phase, Phase::TurnPlay);
                let risk_before = self.has_cube_interleave_risk();
                let p = &mut self.players[self.active_player as usize];
                let s = slot as usize;
                let ac = p.active_cards[s];
                debug_assert!(ac.card_id != 0 && ac.remaining_cubes > 0);
                let card = get_card(ac.card_id);
                let ok = if card.is_whisper {
                    p.board.place_whisper_cube(hex)
                } else {
                    p.board.place_cube(hex)
                };
                debug_assert!(ok, "illegal SettleCube({slot}, {hex})");
                p.animal_cubes_placed += 1;
                let new_rem = ac.remaining_cubes - 1;
                match card.kind {
                    CardKind::Spirit => {
                        debug_assert_eq!(new_rem, 0);
                        p.spirit_settled = true;
                        p.active_cards[s] = ActiveCard::default();
                    }
                    CardKind::Whisper => {
                        if new_rem == 0 {
                            p.active_cards[s] = ActiveCard::default();
                        } else {
                            p.active_cards[s].remaining_cubes = new_rem;
                        }
                    }
                    CardKind::Animal | CardKind::Pulse => {
                        if new_rem == 0 {
                            p.completed_animal_points +=
                                card.point_locations[(card.point_len - 1) as usize] as u16;
                            p.completed_animal_count += 1;
                            p.active_cards[s] = ActiveCard::default();
                        } else {
                            p.active_cards[s].remaining_cubes = new_rem;
                        }
                    }
                    CardKind::Sanctuary => unreachable!("sanctuary cannot settle cube"),
                }
                if self.picked_group && self.hand_remaining() == 0 {
                    self.last_cube_key = action;
                } else {
                    self.last_cube_key = NO_CUBE_KEY;
                }
                if risk_before {
                    self.last_placed_key = NO_PLACED_KEY;
                }
            }
            Action::StoreSanctuaryCube { slot } => {
                debug_assert_eq!(self.phase, Phase::TurnPlay);
                let p = &mut self.players[self.active_player as usize];
                let s = slot as usize;
                let ac = p.active_cards[s];
                debug_assert!(ac.card_id != 0 && ac.remaining_cubes == 1);
                let card = get_card(ac.card_id);
                debug_assert!(matches!(card.kind, CardKind::Animal | CardKind::Pulse));
                debug_assert!((card.colors_mask & p.completed_sanctuary_colors_mask) != 0);
                p.completed_animal_points +=
                    card.point_locations[(card.point_len - 1) as usize] as u16;
                p.completed_animal_count += 1;
                p.sanctuary_cubes_stored += 1;
                p.active_cards[s] = ActiveCard::default();
                self.last_placed_key = NO_PLACED_KEY;
                self.last_cube_key = NO_CUBE_KEY;
            }
            Action::EndTurn => {
                debug_assert_eq!(self.phase, Phase::TurnPlay);
                debug_assert!(self.picked_group && self.hand_remaining() == 0);
                self.last_placed_key = NO_PLACED_KEY;
                self.last_cube_key = NO_CUBE_KEY;
                self.phase = Phase::AwaitingRefill;
            }
            Action::SoloDiscardRiver(r) => {
                debug_assert_eq!(self.phase, Phase::TurnPlay);
                debug_assert!(self.is_solo() && self.picked_group && self.hand_remaining() == 0);
                debug_assert!(!self.drafted_this_turn);
                debug_assert!(self.river[r as usize] != 0);
                self.river[r as usize] = 0;
                self.last_placed_key = NO_PLACED_KEY;
                self.last_cube_key = NO_CUBE_KEY;
                self.phase = Phase::AwaitingRefill;
            }
        }
    }

    fn finish_refill_and_advance(&mut self) {
        if self.bag_remaining() == 0
            || self.players[self.active_player as usize].board.empty_count() <= 2
        {
            self.last_round_triggered = true;
        }

        self.picked_group = false;
        self.emptied_hole = NO_HOLE;
        self.drafted_this_turn = false;
        self.drafted_sanctuary_this_turn = false;
        self.last_placed_key = NO_PLACED_KEY;
        self.last_cube_key = NO_CUBE_KEY;

        let next = (self.active_player + 1) % self.config.num_players;
        self.active_player = next;
        if next == self.starting_player {
            self.round = self.round.saturating_add(1);
            if self.last_round_triggered {
                self.phase = Phase::GameOver;
                return;
            }
        }

        if self.config.nature_spirit && self.players[next as usize].spirit_card == 0 {
            self.phase = Phase::ChooseSpirit;
        } else {
            self.phase = Phase::TurnPlay;
        }
    }

    /// Stochastic end-of-turn refill using the provided deterministic PRNG.
    pub fn apply_refill(&mut self, rng: &mut Rng) {
        debug_assert_eq!(self.phase, Phase::AwaitingRefill);
        if self.is_solo() {
            for h in 0..SOLO_HOLES {
                for s in 0..3 {
                    let c = self.central_holes[h][s];
                    if c != NO_COLOR {
                        self.discarded_tokens[c as usize] += 1;
                        self.central_holes[h][s] = NO_COLOR;
                    }
                }
            }
            for h in 0..SOLO_HOLES {
                for s in 0..3 {
                    if let Some(c) = draw_token_from_bag(&mut self.bag, rng) {
                        self.central_holes[h][s] = c as u8;
                    }
                }
            }
        } else if self.emptied_hole != NO_HOLE {
            let h = self.emptied_hole as usize;
            for s in 0..3 {
                if let Some(c) = draw_token_from_bag(&mut self.bag, rng) {
                    self.central_holes[h][s] = c as u8;
                }
            }
        }

        let nr = self.config.num_river();
        for r in 0..nr {
            if self.river[r] == 0 {
                if let Some(cid) = draw_card_from_deck(&mut self.deck_mask, rng) {
                    self.river[r] = cid;
                }
            }
        }

        if self.config.sanctuaries {
            for s in 0..MAX_SANCTUARY_RIVER {
                if self.sanctuary_river[s] == 0 {
                    if let Some(cid) = draw_sanctuary_from_deck(&mut self.sanctuary_deck_mask, rng)
                    {
                        self.sanctuary_river[s] = cid;
                    }
                }
            }
        }

        self.finish_refill_and_advance();
    }

    /// Coupled Common-Random-Numbers refill: pulls available tokens/cards in pre-sampled order
    /// so sibling search branches face comparable refill worlds, falling back to `fallback_rng`.
    pub fn apply_crn_refill(
        &mut self,
        token_order: &[u8],
        card_order: &[u8],
        sanc_order: &[u8],
        fallback_rng: &mut Rng,
    ) {
        debug_assert_eq!(self.phase, Phase::AwaitingRefill);
        let mut ti = 0usize;
        let mut draw_tok = |bag: &mut [u8; NUM_COLORS], rng: &mut Rng| -> Option<Color> {
            while ti < token_order.len() {
                let c = token_order[ti] as usize;
                ti += 1;
                if c < NUM_COLORS && bag[c] > 0 {
                    bag[c] -= 1;
                    return Color::from_index(c as u8);
                }
            }
            draw_token_from_bag(bag, rng)
        };

        if self.is_solo() {
            for h in 0..SOLO_HOLES {
                for s in 0..3 {
                    let c = self.central_holes[h][s];
                    if c != NO_COLOR {
                        self.discarded_tokens[c as usize] += 1;
                        self.central_holes[h][s] = NO_COLOR;
                    }
                }
            }
            for h in 0..SOLO_HOLES {
                for s in 0..3 {
                    if let Some(c) = draw_tok(&mut self.bag, fallback_rng) {
                        self.central_holes[h][s] = c as u8;
                    }
                }
            }
        } else if self.emptied_hole != NO_HOLE {
            let h = self.emptied_hole as usize;
            for s in 0..3 {
                if let Some(c) = draw_tok(&mut self.bag, fallback_rng) {
                    self.central_holes[h][s] = c as u8;
                }
            }
        }

        let mut ci = 0usize;
        let nr = self.config.num_river();
        for r in 0..nr {
            if self.river[r] == 0 {
                let mut picked = None;
                while ci < card_order.len() {
                    let cid = card_order[ci];
                    ci += 1;
                    if cid >= 1 && cid <= 62 && (self.deck_mask & (1u64 << (cid - 1))) != 0 {
                        self.deck_mask &= !(1u64 << (cid - 1));
                        picked = Some(cid);
                        break;
                    }
                }
                if picked.is_none() {
                    picked = draw_card_from_deck(&mut self.deck_mask, fallback_rng);
                }
                if let Some(cid) = picked {
                    self.river[r] = cid;
                }
            }
        }

        if self.config.sanctuaries {
            let mut si = 0usize;
            for s in 0..MAX_SANCTUARY_RIVER {
                if self.sanctuary_river[s] == 0 {
                    let mut picked = None;
                    while si < sanc_order.len() {
                        let cid = sanc_order[si];
                        si += 1;
                        if cid >= FIRST_SANCTUARY_CARD_ID {
                            let bit = 1u16 << (cid - FIRST_SANCTUARY_CARD_ID);
                            if (self.sanctuary_deck_mask & bit) != 0 {
                                self.sanctuary_deck_mask &= !bit;
                                picked = Some(cid);
                                break;
                            }
                        }
                    }
                    if picked.is_none() {
                        picked = draw_sanctuary_from_deck(&mut self.sanctuary_deck_mask, fallback_rng);
                    }
                    if let Some(cid) = picked {
                        self.sanctuary_river[s] = cid;
                    }
                }
            }
        }

        self.finish_refill_and_advance();
    }

    /// Deterministic replay hook for BGA parity: applies known refilled tokens, optional river
    /// card, and optional sanctuary river card.
    pub fn apply_explicit_refill(
        &mut self,
        new_tokens: &[Color],
        new_river_card: Option<u8>,
        new_sanctuary_card: Option<u8>,
    ) {
        debug_assert_eq!(self.phase, Phase::AwaitingRefill);
        let mut ti = 0usize;
        if self.is_solo() {
            for h in 0..SOLO_HOLES {
                for s in 0..3 {
                    let c = self.central_holes[h][s];
                    if c != NO_COLOR {
                        self.discarded_tokens[c as usize] += 1;
                        self.central_holes[h][s] = NO_COLOR;
                    }
                }
            }
            for h in 0..SOLO_HOLES {
                for s in 0..3 {
                    if ti < new_tokens.len() {
                        let c = new_tokens[ti];
                        ti += 1;
                        self.bag[c as usize] = self.bag[c as usize].saturating_sub(1);
                        self.central_holes[h][s] = c as u8;
                    }
                }
            }
        } else if self.emptied_hole != NO_HOLE {
            let h = self.emptied_hole as usize;
            for s in 0..3 {
                if ti < new_tokens.len() {
                    let c = new_tokens[ti];
                    ti += 1;
                    self.bag[c as usize] = self.bag[c as usize].saturating_sub(1);
                    self.central_holes[h][s] = c as u8;
                }
            }
        }

        if let Some(cid) = new_river_card {
            debug_assert!(cid >= 1 && cid <= 62);
            self.deck_mask &= !(1u64 << (cid - 1));
            let nr = self.config.num_river();
            for r in 0..nr {
                if self.river[r] == 0 {
                    self.river[r] = cid;
                    break;
                }
            }
        }

        if let Some(cid) = new_sanctuary_card {
            debug_assert!(cid >= FIRST_SANCTUARY_CARD_ID);
            self.sanctuary_deck_mask &= !(1u16 << (cid - FIRST_SANCTUARY_CARD_ID));
            for s in 0..MAX_SANCTUARY_RIVER {
                if self.sanctuary_river[s] == 0 {
                    self.sanctuary_river[s] = cid;
                    break;
                }
            }
        }

        self.finish_refill_and_advance();
    }

    #[inline]
    pub fn score_player(&self, player_idx: usize) -> ScoreBreakdown {
        let p = &self.players[player_idx];
        score_player(
            &p.board,
            self.config.side,
            &p.active_cards,
            p.completed_animal_points,
            p.spirit_card,
            p.spirit_settled,
        )
    }

    /// Returns a bitmask of winning player indices (`bit p` set).
    /// Tiebreaker: highest total score, then most board-placed cubes (`score_aux`,
    /// which includes Animal + Pulse + Spirit + Whisper cubes and excludes Sanctuary-stored cubes).
    pub fn winners_mask(&self) -> u8 {
        let mut best_score = 0u16;
        let mut best_cubes = 0u8;
        let mut mask = 0u8;
        for p_idx in 0..self.config.num_players as usize {
            let sb = self.score_player(p_idx);
            let sc = sb.total;
            let cubes = sb.cubes_placed;
            if p_idx == 0 || sc > best_score || (sc == best_score && cubes > best_cubes) {
                best_score = sc;
                best_cubes = cubes;
                mask = 1u8 << p_idx;
            } else if sc == best_score && cubes == best_cubes {
                mask |= 1u8 << p_idx;
            }
        }
        mask
    }

    /// Fast deterministic 64-bit state hash (no allocations, identical on native & wasm32).
    pub fn zobrist_hash(&self) -> u64 {
        let mut h = mix64(
            (self.config.num_players as u64)
                | ((self.config.side as u64) << 4)
                | ((self.config.nature_spirit as u64) << 8)
                | ((self.config.pulse as u64) << 9)
                | ((self.config.whispers as u64) << 10)
                | ((self.config.sanctuaries as u64) << 11)
                | ((self.phase as u64) << 12)
                | ((self.active_player as u64) << 16)
                | ((self.starting_player as u64) << 20)
                | ((self.round as u64) << 24)
                | ((self.emptied_hole as u64) << 32)
                | ((self.picked_group as u64) << 40)
                | ((self.drafted_this_turn as u64) << 41)
                | ((self.drafted_sanctuary_this_turn as u64) << 42)
                | ((self.last_round_triggered as u64) << 43)
                | ((self.last_placed_key as u64) << 48),
        );
        h ^= mix64(self.deck_mask.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        h ^= mix64((self.last_cube_key as u64) ^ 0x7a1b_2c3d_4e5f_6071);
        h ^= mix64((self.sanctuary_deck_mask as u64) ^ 0x4242_1337_cafe_f00d);

        let mut bag_word = 0u64;
        let mut hand_word = 0u64;
        for c in 0..NUM_COLORS {
            bag_word |= (self.bag[c] as u64) << (c * 8);
            hand_word |= (self.hand_tokens[c] as u64) << (c * 8);
        }
        h ^= mix64(bag_word ^ 0x1111_2222_3333_4444);
        h ^= mix64(hand_word ^ 0x5555_6666_7777_8888);

        let mut river_word = 0u64;
        for r in 0..MAX_RIVER {
            river_word |= (self.river[r] as u64) << (r * 8);
        }
        for s in 0..MAX_SANCTUARY_RIVER {
            river_word |= (self.sanctuary_river[s] as u64) << ((MAX_RIVER + s) * 8);
        }
        h ^= mix64(river_word ^ 0x9999_aaaa_bbbb_cccc);

        for hole in 0..MAX_HOLES {
            let hw = (self.central_holes[hole][0] as u64)
                | ((self.central_holes[hole][1] as u64) << 8)
                | ((self.central_holes[hole][2] as u64) << 16);
            h ^= mix64(hw ^ ((hole as u64 + 1).wrapping_mul(0xd1b5_4a32_d192_ed03)));
        }

        let hex_count = self.config.side.hex_count();
        for p_idx in 0..self.config.num_players as usize {
            let p = &self.players[p_idx];
            let psalt = (p_idx as u64 + 1).wrapping_mul(0x94d0_49bb_1331_11eb);
            let mut meta = (p.completed_animal_points as u64)
                | ((p.completed_animal_count as u64) << 16)
                | ((p.animal_cubes_placed as u64) << 24)
                | ((p.sanctuary_cubes_stored as u64) << 32)
                | ((p.completed_sanctuary_colors_mask as u64) << 40)
                | ((p.spirit_card as u64) << 48)
                | ((p.spirit_settled as u64) << 56);
            h ^= mix64(meta ^ psalt);
            let opt_meta = (p.spirit_options[0] as u64) | ((p.spirit_options[1] as u64) << 8);
            h ^= mix64(opt_meta ^ psalt.rotate_left(7));
            meta = 0;
            for s in 0..4 {
                meta |= (p.active_cards[s].card_id as u64) << (s * 16);
                meta |= (p.active_cards[s].remaining_cubes as u64) << (s * 16 + 8);
            }
            h ^= mix64(meta ^ psalt.rotate_left(17));
            let mut occ = p.board.occupied_mask();
            while occ != 0 {
                let hx = occ.trailing_zeros() as usize;
                occ &= occ - 1;
                if hx < hex_count {
                    let v = (p.board.state_raw(hx as u8) as u64)
                        | ((p.board.has_animal_cube(hx as u8) as u64) << 6)
                        | ((p.board.has_whisper_cube(hx as u8) as u64) << 7);
                    h ^= mix64((v | ((hx as u64) << 8)) ^ psalt.rotate_left((hx as u32) & 31));
                }
            }
        }
        h
    }

    /// 128-bit deterministic observation-equivalence hash for NN evaluation caching.
    ///
    /// Includes all fields that affect `ObsV1` tensors (including `discarded_tokens`) and
    /// excludes canonicalization-only fields (`last_placed_key`, `emptied_hole`) that do
    /// not affect unmasked network outputs.
    pub fn obs_hash_128(&self) -> (u64, u64) {
        let header = (self.config.num_players as u64)
            | ((self.config.side as u64) << 4)
            | ((self.config.nature_spirit as u64) << 8)
            | ((self.config.pulse as u64) << 9)
            | ((self.config.whispers as u64) << 10)
            | ((self.config.sanctuaries as u64) << 11)
            | ((self.phase as u64) << 12)
            | ((self.active_player as u64) << 16)
            | ((self.starting_player as u64) << 20)
            | ((self.round as u64) << 24)
            | ((self.picked_group as u64) << 40)
            | ((self.drafted_this_turn as u64) << 41)
            | ((self.drafted_sanctuary_this_turn as u64) << 42)
            | ((self.last_round_triggered as u64) << 43);
        let mut h1 = mix64(header);
        let mut h2 = mix64(header ^ 0xa076_1d64_78bd_642f);

        let d1 = self.deck_mask.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h1 ^= mix64(d1);
        h2 ^= mix64(self.deck_mask.rotate_left(19) ^ 0xe703_7ed1_a0b4_28db);
        let sd = self.sanctuary_deck_mask as u64;
        h1 ^= mix64(sd ^ 0x4242_1337_cafe_f00d);
        h2 ^= mix64(sd.wrapping_mul(0x8ebc_6af0_9c88_c6e3));

        let mut bag_word = 0u64;
        let mut hand_word = 0u64;
        let mut disc_word = 0u64;
        for c in 0..NUM_COLORS {
            bag_word |= (self.bag[c] as u64) << (c * 8);
            hand_word |= (self.hand_tokens[c] as u64) << (c * 8);
            disc_word |= (self.discarded_tokens[c] as u64) << (c * 8);
        }
        h1 ^= mix64(bag_word ^ 0x1111_2222_3333_4444);
        h2 ^= mix64(bag_word.rotate_left(13) ^ 0x5899_65cc_7537_4cc3);
        h1 ^= mix64(hand_word ^ 0x5555_6666_7777_8888);
        h2 ^= mix64(hand_word.rotate_left(29) ^ 0x1d8e_4e27_c47d_124f);
        h1 ^= mix64(disc_word ^ 0x3c6e_f372_fe94_f82b);
        h2 ^= mix64(disc_word.rotate_left(7) ^ 0xbb67_ae85_84ca_a73b);

        let mut river_word = 0u64;
        for r in 0..MAX_RIVER {
            river_word |= (self.river[r] as u64) << (r * 8);
        }
        for s in 0..MAX_SANCTUARY_RIVER {
            river_word |= (self.sanctuary_river[s] as u64) << ((MAX_RIVER + s) * 8);
        }
        h1 ^= mix64(river_word ^ 0x9999_aaaa_bbbb_cccc);
        h2 ^= mix64(river_word.rotate_left(23) ^ 0xa54f_f53a_5f1d_36f1);

        for hole in 0..MAX_HOLES {
            let hw = (self.central_holes[hole][0] as u64)
                | ((self.central_holes[hole][1] as u64) << 8)
                | ((self.central_holes[hole][2] as u64) << 16);
            let salt = (hole as u64 + 1).wrapping_mul(0xd1b5_4a32_d192_ed03);
            h1 ^= mix64(hw ^ salt);
            h2 ^= mix64(hw.rotate_left(11) ^ salt.rotate_left(31));
        }

        let hex_count = self.config.side.hex_count();
        for p_idx in 0..self.config.num_players as usize {
            let p = &self.players[p_idx];
            let psalt = (p_idx as u64 + 1).wrapping_mul(0x94d0_49bb_1331_11eb);
            let mut meta = (p.completed_animal_points as u64)
                | ((p.completed_animal_count as u64) << 16)
                | ((p.animal_cubes_placed as u64) << 24)
                | ((p.sanctuary_cubes_stored as u64) << 32)
                | ((p.completed_sanctuary_colors_mask as u64) << 40)
                | ((p.spirit_card as u64) << 48)
                | ((p.spirit_settled as u64) << 56);
            h1 ^= mix64(meta ^ psalt);
            h2 ^= mix64(meta.rotate_left(17) ^ psalt.rotate_left(37));
            let opt_meta = (p.spirit_options[0] as u64) | ((p.spirit_options[1] as u64) << 8);
            h1 ^= mix64(opt_meta ^ psalt.rotate_left(7));
            h2 ^= mix64(opt_meta.wrapping_mul(0x2545_f491_4f6c_dd1d) ^ psalt);
            meta = 0;
            for s in 0..4 {
                meta |= (p.active_cards[s].card_id as u64) << (s * 16);
                meta |= (p.active_cards[s].remaining_cubes as u64) << (s * 16 + 8);
            }
            h1 ^= mix64(meta ^ psalt.rotate_left(17));
            h2 ^= mix64(meta.rotate_left(25) ^ psalt.rotate_left(43));
            let mut occ = p.board.occupied_mask();
            while occ != 0 {
                let hx = occ.trailing_zeros() as usize;
                occ &= occ - 1;
                if hx < hex_count {
                    let v = (p.board.state_raw(hx as u8) as u64)
                        | ((p.board.has_animal_cube(hx as u8) as u64) << 6)
                        | ((p.board.has_whisper_cube(hx as u8) as u64) << 7);
                    let w = v | ((hx as u64) << 8);
                    h1 ^= mix64(w ^ psalt.rotate_left((hx as u32) & 31));
                    h2 ^= mix64(w.wrapping_mul(0xbf58_476d_1ce4_e5b9) ^ psalt.rotate_left(((hx as u32) + 13) & 31));
                }
            }
        }
        (h1, h2)
    }
}

/// Helper used by tests and diagnostics to convert a `StackState` safely.
#[inline]
pub const fn is_valid_state_byte(v: u8) -> bool {
    StackState::from_u8(v).is_some()
}
