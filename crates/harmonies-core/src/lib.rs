#![forbid(unused_must_use)]

pub mod action;
pub mod board;
pub mod bot;
mod card_tables;
pub mod cards;
pub mod eval;
pub mod endgame;
pub mod geometry;
pub mod macro_search;
pub mod nn;
#[cfg(target_arch = "x86_64")]
mod nn_simd;
pub mod obs;
pub mod scoring;
pub mod search;
pub mod state;

pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

pub use action::{
    Action, ActionMask, CHOOSE_SPIRIT_BASE, DRAFT_RIVER_BASE, DRAFT_SANCTUARY_BASE,
    END_TURN_ACTION, NUM_ACTIONS, PICK_GROUP_BASE, PLACE_TOKEN_BASE, SETTLE_CUBE_BASE,
    SOLO_DISCARD_RIVER_BASE, STORE_SANCTUARY_CUBE_BASE,
};
pub use board::{
    next_stack_state, step_reach, step_reach_with_req, Board, Color, StackState, ALL_COLORS,
    ANIMAL_CUBE_BIT, ANY_CUBE_BITS, BASE_NEXT_COLOR_MASK, BASE_REACH_DIST, BASE_REQ_COLORS_PACKED,
    BUILDING_STATE_MASK, FIRST_SANCTUARY_CARD_ID, FIRST_SANCTUARY_DONE_STATE, ILLEGAL,
    INITIAL_BAG_COUNTS, NO_COLOR, NUM_BASE_STACK_STATES, NUM_COLORS, NUM_SANCTUARY_CARDS,
    NUM_STACK_STATES, PLACE_TRANSITION, REACH_UNREACHABLE, SANCTUARY_STEPS, STACK_HEIGHT,
    STATE_MASK_BITS, TOP_COLOR, TOTAL_TOKENS, WHISPER_CUBE_BIT,
};
pub use cards::{
    card_placements_for_hex, get_card, get_card_placement, legal_cube_hexes_mask, ActiveCard,
    CardDef, CardKind, PatternPlacement, PatternStep, CARDS, MAX_PATTERN_LEN, MAX_POINTS_LEN,
    NUM_ANIMAL_CARDS, NUM_CARDS, NUM_PULSE_CARDS, NUM_SPIRIT_CARDS, NUM_WHISPER_CARDS,
    TRANSIENT_MOUNTAIN_CARDS_MASK, TRANSIENT_STATE_CARDS_MASK,
};
pub use geometry::{
    coord_to_idx, BoardSide, ACTIVE_MASK, COORDS, HEX_COUNT, MAX_HEXES, NEIGHBORS, NEIGHBOR_MASK,
    NO_HEX, NUM_SIDES, SIDE_A_ACTIVE_MASK, SIDE_A_HEX_COUNT, SIDE_B_ACTIVE_MASK, SIDE_B_HEX_COUNT,
    SIDE_C_ACTIVE_MASK, SIDE_C_HEX_COUNT, SIDE_D_ACTIVE_MASK, SIDE_D_HEX_COUNT,
    SIDE_D_NON_ARID_MASK,
};
pub use macro_search::{
    MacroSearchAdvice, MacroSearchBot, MacroSearchConfig, MacroSearchSession, MacroSeq,
    MacroTurnCandidate, MAX_MACRO_SEQ, MAX_REFILL_CHILDREN,
};
pub use nn::{
    crc32_ieee, f16_bits_to_f32, f32_to_f16_bits, EvalMode, HarmoniesNet, Hrm1Config, NnOutput,
    NnScratch, HRM1_HEADER_BYTES, HRM1_MAGIC, HRM1_QUANT_F16, HRM1_VERSION, HRM1_VERSION_V1,
    HRM1_VERSION_V2, SCORE_PMF_BINS, SCORE_PMF_MIN, SCORE_PMF_STEP,
};
pub use obs::{
    encode_obs, encode_obs_into, encode_obs_into_version, encode_obs_v1, encode_obs_v1_into,
    static_card_props_v1, ObsV1, OBS_CARD_DIM, OBS_CARD_DIM_V1, OBS_CARD_SLOTS, OBS_CARD_VOCAB,
    OBS_GLOBAL_DIM, OBS_HEX_COUNT, OBS_HEX_DIM, OBS_HEX_DIM_V1, OBS_HOLE_COUNT, OBS_HOLE_DIM,
    OBS_MODE_DIM, OBS_OPP_ACTIVE_CARDS, OBS_OPP_COUNT, OBS_OPP_DIM, OBS_STATIC_CARD_PROP_DIM,
    OBS_VERSION_V1, OBS_VERSION_V2, STATIC_CARD_PROPS_V1,
};
pub use bot::{Bot, GreedyTurnBot, NnPolicyBot, RandomBot};
pub use endgame::{
    best_cube_burst_completion, can_close_immediately_as_last_seat, is_final_hero_turn,
    solve_final_turn, turns_after_hero, EndgameTurn,
};
pub use eval::{
    compute_elo_with_ci, finalize_arena_result, play_crn_game, run_crn_arena, run_crn_seed,
    ArenaConfig, ArenaResult,
};
pub use scoring::{score_animal_card, score_player, solo_suns, ScoreBreakdown};
pub use search::{
    compute_margin_vec, eval_expected_scores, eval_value_vec, pmf_expected_score,
    score_lead_utility, terminal_scores, terminal_value_vec, SearchAdvice, SearchBot,
    SearchCandidate, SearchConfig, SearchSession,
};
pub use state::{
    GameConfig, GameState, Phase, PlayerState, Rng, MAX_HOLES, MAX_PLAYERS, MAX_RIVER,
    MAX_SANCTUARY_RIVER, NO_CUBE_KEY, NO_HOLE, NO_PLACED_KEY, SOLO_HOLES, SOLO_RIVER,
};
