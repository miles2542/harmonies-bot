use crate::bot::Bot;
use crate::state::{GameConfig, GameState, Phase, Rng};

#[derive(Copy, Clone, Debug)]
pub struct ArenaConfig {
    pub game_config: GameConfig,
    pub num_seeds: u32,
    pub base_seed: u64,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct ArenaResult {
    pub games_played: u32,
    pub hero_wins: f64,
    pub hero_win_rate: f64,
    pub elo_delta: f64,
    pub elo_ci95_low: f64,
    pub elo_ci95_high: f64,
    pub hero_mean_score: f64,
    pub opp_mean_score: f64,
    pub mean_score_margin: f64,
    pub mean_turns: f64,
}

#[inline]
fn winrate_to_elo(w: f64, baseline: f64) -> f64 {
    let wc = w.clamp(1e-6, 1.0 - 1e-6);
    let bc = baseline.clamp(1e-6, 1.0 - 1e-6);
    400.0 * ((wc / (1.0 - wc)) / (bc / (1.0 - bc))).log10()
}

/// Multiplayer-adjusted log-odds Elo delta with Wilson 95% confidence interval.
pub fn compute_elo_with_ci(wins: f64, games: u32, num_players: u8) -> (f64, f64, f64) {
    if games == 0 {
        return (0.0, 0.0, 0.0);
    }
    let n = games as f64;
    let p = (wins / n).clamp(0.0, 1.0);
    let baseline = if num_players <= 1 {
        0.5
    } else {
        1.0 / (num_players as f64)
    };
    let z = 1.959_963_984_540_054_f64;
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let half = (z * ((p * (1.0 - p) + z2 / (4.0 * n)) / n).sqrt()) / denom;
    let lo = (center - half).clamp(1e-6, 1.0 - 1e-6);
    let hi = (center + half).clamp(1e-6, 1.0 - 1e-6);
    (
        winrate_to_elo(p, baseline),
        winrate_to_elo(lo, baseline),
        winrate_to_elo(hi, baseline),
    )
}

#[inline]
fn seed_for_index(base_seed: u64, idx: u32) -> u64 {
    base_seed.wrapping_add((idx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
}

#[inline]
fn refill_rng_for_turn(game_seed: u64, turn_idx: u32) -> Rng {
    Rng::new(game_seed ^ ((turn_idx as u64 + 1).wrapping_mul(0xbf58_476d_1ce4_e5b9)))
}

/// Plays a single CRN game from `initial_state` with deterministic per-turn refill streams.
/// Returns `(final_state, turns_played)`.
pub fn play_crn_game(
    initial_state: &GameState,
    game_seed: u64,
    hero_seat: usize,
    hero_bot: &mut dyn Bot,
    opp_bot: &mut dyn Bot,
) -> (GameState, u32) {
    let mut st = *initial_state;
    let mut bot_rng = Rng::new(game_seed ^ ((hero_seat as u64 + 1).wrapping_mul(0x94d0_49bb_1331_11eb)));
    let mut turns = 0u32;

    while st.phase != Phase::GameOver {
        if st.phase == Phase::AwaitingRefill {
            let mut r_rng = refill_rng_for_turn(game_seed, turns);
            st.apply_refill(&mut r_rng);
            turns += 1;
            continue;
        }
        let ap = st.active_player as usize;
        let act = if ap == hero_seat {
            hero_bot.select_action(&st, &mut bot_rng)
        } else {
            opp_bot.select_action(&st, &mut bot_rng)
        };
        st.apply_action(act);
    }
    (st, turns)
}

/// Evaluates a single CRN seed (all seat permutations for 2P-4P, or paired 1P Solo games).
pub fn run_crn_seed(
    game_config: GameConfig,
    seed_idx: u32,
    base_seed: u64,
    hero_bot: &mut dyn Bot,
    opp_bot: &mut dyn Bot,
) -> (u32, f64, f64, f64, u64) {
    let game_seed = seed_for_index(base_seed, seed_idx);
    let mut init_rng = Rng::new(game_seed);
    let base_state = GameState::new_game(game_config, &mut init_rng);
    let np = game_config.num_players as usize;

    if np == 1 {
        let (st_h, t_h) = play_crn_game(&base_state, game_seed, 0, hero_bot, opp_bot);
        let (st_o, t_o) = play_crn_game(&base_state, game_seed, 1, hero_bot, opp_bot);
        let sb_h = st_h.score_player(0);
        let sb_o = st_o.score_player(0);
        let win = if sb_h.total > sb_o.total
            || (sb_h.total == sb_o.total && sb_h.cubes_placed > sb_o.cubes_placed)
        {
            1.0
        } else if sb_h.total == sb_o.total && sb_h.cubes_placed == sb_o.cubes_placed {
            0.5
        } else {
            0.0
        };
        return (
            1,
            win,
            sb_h.total as f64,
            sb_o.total as f64,
            ((t_h + t_o) / 2) as u64,
        );
    }

    let mut games = 0u32;
    let mut hero_wins = 0.0f64;
    let mut hero_score_sum = 0.0f64;
    let mut opp_score_sum = 0.0f64;
    let mut turns_sum = 0u64;

    for hero_seat in 0..np {
        let (st, turns) = play_crn_game(&base_state, game_seed, hero_seat, hero_bot, opp_bot);
        let wmask = st.winners_mask();
        let share = 1.0f64 / (wmask.count_ones().max(1) as f64);
        if (wmask & (1u8 << hero_seat)) != 0 {
            hero_wins += share;
        }
        let h_score = st.score_player(hero_seat).total as f64;
        let mut o_sum = 0.0f64;
        for p in 0..np {
            if p != hero_seat {
                o_sum += st.score_player(p).total as f64;
            }
        }
        hero_score_sum += h_score;
        opp_score_sum += o_sum / ((np - 1) as f64);
        turns_sum += turns as u64;
        games += 1;
    }

    (games, hero_wins, hero_score_sum, opp_score_sum, turns_sum)
}

/// Deterministic Common-Random-Numbers (CRN) seat-permuted Arena evaluator.
pub fn run_crn_arena(
    cfg: ArenaConfig,
    hero_bot: &mut dyn Bot,
    opp_bot: &mut dyn Bot,
) -> ArenaResult {
    let mut games_played = 0u32;
    let mut hero_wins = 0.0f64;
    let mut hero_score_sum = 0.0f64;
    let mut opp_score_sum = 0.0f64;
    let mut turns_sum = 0u64;

    for s in 0..cfg.num_seeds {
        let (g, w, hs, os, t) =
            run_crn_seed(cfg.game_config, s, cfg.base_seed, hero_bot, opp_bot);
        games_played += g;
        hero_wins += w;
        hero_score_sum += hs;
        opp_score_sum += os;
        turns_sum += t;
    }

    finalize_arena_result(
        cfg.game_config.num_players,
        games_played,
        hero_wins,
        hero_score_sum,
        opp_score_sum,
        turns_sum,
    )
}

/// Aggregates partial CRN seed sums (useful for parallel Rayon runners in `harmonies-py`).
pub fn finalize_arena_result(
    num_players: u8,
    games_played: u32,
    hero_wins: f64,
    hero_score_sum: f64,
    opp_score_sum: f64,
    turns_sum: u64,
) -> ArenaResult {
    if games_played == 0 {
        return ArenaResult::default();
    }
    let g = games_played as f64;
    let hero_win_rate = hero_wins / g;
    let (elo_delta, elo_ci95_low, elo_ci95_high) =
        compute_elo_with_ci(hero_wins, games_played, num_players);
    let hero_mean_score = hero_score_sum / g;
    let opp_mean_score = opp_score_sum / g;
    ArenaResult {
        games_played,
        hero_wins,
        hero_win_rate,
        elo_delta,
        elo_ci95_low,
        elo_ci95_high,
        hero_mean_score,
        opp_mean_score,
        mean_score_margin: hero_mean_score - opp_mean_score,
        mean_turns: (turns_sum as f64) / g,
    }
}
