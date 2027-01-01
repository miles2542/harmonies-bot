use std::collections::HashMap;
use std::fs;
use std::future::{poll_fn, Future};
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};
use harmonies_core::macro_search::MacroEvaluator;
use harmonies_core::nn::{f32_to_f16_bits, EvalMode, NnScratch};
use numpy::{PyReadonlyArray2, PyReadwriteArray2};
use std::path::Path;

use crate::vec_env::{write_cat_row, ModeMix};
use harmonies_core::{
    coord_to_idx, encode_obs_into, encode_obs_into_version, finalize_arena_result, get_card,
    run_crn_seed, Action, ActiveCard, BoardSide, Bot, Color, GameConfig, GameState, GreedyTurnBot,
    HarmoniesNet, Hrm1Config, MacroSearchBot, MacroSearchConfig, MacroSearchSession, NnOutput,
    NnPolicyBot, ObsV1, Phase, RandomBot, Rng, SearchBot,
    SearchConfig, SearchSession, DRAFT_RIVER_BASE, DRAFT_SANCTUARY_BASE, END_TURN_ACTION, NO_COLOR,
    NUM_ACTIONS, OBS_CARD_DIM, OBS_CARD_SLOTS, OBS_GLOBAL_DIM, OBS_HEX_COUNT, OBS_HEX_DIM,
    OBS_HOLE_COUNT, OBS_HOLE_DIM, OBS_OPP_ACTIVE_CARDS, OBS_OPP_COUNT, OBS_OPP_DIM, OBS_VERSION_V2,
    PICK_GROUP_BASE, PLACE_TOKEN_BASE, SCORE_PMF_BINS, SCORE_PMF_MIN, SCORE_PMF_STEP,
    SETTLE_CUBE_BASE, STORE_SANCTUARY_CUBE_BASE,
};
use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use serde_json::Value;

fn parse_config_preset(name: &str) -> PyResult<GameConfig> {
    match name {
        "2p-arena" => Ok(GameConfig::with_expansions(2, BoardSide::SideB, false, true, false, false)),
        "2p-base-a" => Ok(GameConfig::with_expansions(2, BoardSide::SideA, false, false, false, false)),
        "2p-spirit-a" => Ok(GameConfig::with_expansions(2, BoardSide::SideA, true, false, false, false)),
        "2p-crescendo-c" => Ok(GameConfig::with_expansions(2, BoardSide::SideC, false, true, true, true)),
        "2p-crescendo-d" => Ok(GameConfig::with_expansions(2, BoardSide::SideD, false, true, true, true)),
        "3p-crescendo" => Ok(GameConfig::with_expansions(3, BoardSide::SideC, false, true, true, true)),
        "4p-crescendo" => Ok(GameConfig::with_expansions(4, BoardSide::SideC, false, true, true, true)),
        "4p-base-a" => Ok(GameConfig::with_expansions(4, BoardSide::SideA, false, false, false, false)),
        "1p-solo" => Ok(GameConfig::with_expansions(1, BoardSide::SideA, false, false, false, false)),
        other => Err(PyValueError::new_err(format!("unknown config preset '{other}'"))),
    }
}

fn load_net_from_spec(spec: &str, inline_bytes: Option<&[u8]>) -> PyResult<HarmoniesNet> {
    match spec {
        "bytes" => {
            let b = inline_bytes
                .ok_or_else(|| PyValueError::new_err("spec 'bytes' requires weights bytes argument"))?;
            HarmoniesNet::from_hrm1_bytes(b)
                .map_err(|e| PyValueError::new_err(format!("invalid HRM1 weights bytes: {e:?}")))
        }
        "random-base" => Ok(HarmoniesNet::init_random(Hrm1Config::base(), 0xCAFE_BABE)),
        "random-medium" => Ok(HarmoniesNet::init_random(Hrm1Config::medium(), 0xCAFE_BABE)),
        "random-large" => Ok(HarmoniesNet::init_random(Hrm1Config::large(), 0xCAFE_BABE)),
        "random-xlarge" => Ok(HarmoniesNet::init_random(Hrm1Config::xlarge(), 0xCAFE_BABE)),
        path => {
            let bytes = fs::read(path)
                .map_err(|e| PyValueError::new_err(format!("failed to read '{path}': {e}")))?;
            HarmoniesNet::from_hrm1_bytes(&bytes)
                .map_err(|e| PyValueError::new_err(format!("invalid HRM1 weights '{path}': {e:?}")))
        }
    }
}

enum ArenaBotKind {
    Random,
    Greedy,
    Nn(HarmoniesNet),
    Search(HarmoniesNet, SearchConfig),
    Macro(HarmoniesNet, MacroSearchConfig),
}

fn parse_bot_spec(spec: &str, inline_bytes: Option<&[u8]>) -> PyResult<ArenaBotKind> {
    if spec == "random" {
        return Ok(ArenaBotKind::Random);
    }
    if spec == "greedy" {
        return Ok(ArenaBotKind::Greedy);
    }
    if let Some(rest) = spec.strip_prefix("nn:") {
        let mut use_int8 = false;
        let mut path_parts: Vec<&str> = Vec::new();
        for part in rest.split(':') {
            if let Some(v) = part.strip_prefix("int8=") {
                use_int8 = match v {
                    "1" | "true" => true,
                    "0" | "false" => false,
                    _ => return Err(PyValueError::new_err(format!("invalid int8='{v}'"))),
                };
            } else {
                path_parts.push(part);
            }
        }
        let model_spec = path_parts.join(":");
        return Ok(ArenaBotKind::Nn(
            load_net_from_spec(&model_spec, inline_bytes)?.with_int8(use_int8),
        ));
    }
    if let Some(rest) = spec.strip_prefix("search:") {
        let mut cfg = SearchConfig::default();
        let mut use_int8 = false;
        let mut path_parts: Vec<&str> = Vec::new();
        for part in rest.split(':') {
            if let Some(v) = part.strip_prefix("sims=") {
                cfg.sims = v
                    .parse::<u32>()
                    .map_err(|_| PyValueError::new_err(format!("invalid sims='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("worlds=") {
                cfg.num_worlds = v
                    .parse::<u32>()
                    .map_err(|_| PyValueError::new_err(format!("invalid worlds='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("c_puct=") {
                cfg.c_puct = v
                    .parse::<f32>()
                    .map_err(|_| PyValueError::new_err(format!("invalid c_puct='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("reuse=") {
                cfg.reuse_subtree = match v {
                    "1" | "true" => true,
                    "0" | "false" => false,
                    _ => return Err(PyValueError::new_err(format!("invalid reuse='{v}'"))),
                };
            } else if let Some(v) = part.strip_prefix("min_new_sims=") {
                cfg.min_new_sims = v
                    .parse::<u32>()
                    .map_err(|_| PyValueError::new_err(format!("invalid min_new_sims='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("int8=") {
                use_int8 = match v {
                    "1" | "true" => true,
                    "0" | "false" => false,
                    _ => return Err(PyValueError::new_err(format!("invalid int8='{v}'"))),
                };
            } else {
                path_parts.push(part);
            }
        }
        let model_spec = path_parts.join(":");
        return Ok(ArenaBotKind::Search(
            load_net_from_spec(&model_spec, inline_bytes)?.with_int8(use_int8),
            cfg,
        ));
    }
    if let Some(rest) = spec.strip_prefix("macro:") {
        let mut cfg = MacroSearchConfig::reanalyze_std();
        let mut use_int8 = false;
        let mut path_parts: Vec<&str> = Vec::new();
        for part in rest.split(':') {
            if let Some(v) = part.strip_prefix("preset=") {
                cfg = match v {
                    "reanalyze_fast" => MacroSearchConfig::reanalyze_fast(),
                    "reanalyze_std" => MacroSearchConfig::reanalyze_std(),
                    "live_2s" | "live_fast_2s" => MacroSearchConfig::live_fast_2s(),
                    "live_5s" | "live_fast_5s" => MacroSearchConfig::live_fast_5s(),
                    "live_15s" | "live_deep_15s" => MacroSearchConfig::live_deep_15s(),
                    "live_45s" | "live_deep_45s" => MacroSearchConfig::live_deep_45s(),
                    "strong_1050" => MacroSearchConfig::strong_1050(),
                    "strong_2s" => MacroSearchConfig::strong_2s(),
                    "strong_deep" => MacroSearchConfig::strong_deep(),
                    _ => return Err(PyValueError::new_err(format!("invalid preset='{v}'"))),
                };
            } else if let Some(v) = part.strip_prefix("evals=") {
                let evals = v
                    .parse::<u32>()
                    .map_err(|_| PyValueError::new_err(format!("invalid evals='{v}'")))?;
                cfg.eval_budget = evals;
                cfg.max_sims = evals.saturating_mul(2);
            } else if let Some(v) = part.strip_prefix("w_root=") {
                cfg.w_root = v
                    .parse::<u8>()
                    .map_err(|_| PyValueError::new_err(format!("invalid w_root='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("k_root=") {
                cfg.k_root = v
                    .parse::<u8>()
                    .map_err(|_| PyValueError::new_err(format!("invalid k_root='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("w_d1=") {
                cfg.w_int_d1 = v
                    .parse::<u8>()
                    .map_err(|_| PyValueError::new_err(format!("invalid w_d1='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("k_d1=") {
                cfg.k_int_d1 = v
                    .parse::<u8>()
                    .map_err(|_| PyValueError::new_err(format!("invalid k_d1='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("w_deep=") {
                cfg.w_int_deep = v
                    .parse::<u8>()
                    .map_err(|_| PyValueError::new_err(format!("invalid w_deep='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("k_deep=") {
                cfg.k_int_deep = v
                    .parse::<u8>()
                    .map_err(|_| PyValueError::new_err(format!("invalid k_deep='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("tau=") {
                cfg.tau_macro = v
                    .parse::<f32>()
                    .map_err(|_| PyValueError::new_err(format!("invalid tau='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("r_max=") {
                cfg.max_refill_children = v
                    .parse::<u8>()
                    .map_err(|_| PyValueError::new_err(format!("invalid r_max='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("strat=") {
                cfg.stratify_holes_ply1 = v
                    .parse::<u8>()
                    .map_err(|_| PyValueError::new_err(format!("invalid strat='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("win_w=") {
                cfg.win_weight = v
                    .parse::<f32>()
                    .map_err(|_| PyValueError::new_err(format!("invalid win_w='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("c_stat=") {
                cfg.score_static_weight = v
                    .parse::<f32>()
                    .map_err(|_| PyValueError::new_err(format!("invalid c_stat='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("s_stat=") {
                cfg.score_static_scale = v
                    .parse::<f32>()
                    .map_err(|_| PyValueError::new_err(format!("invalid s_stat='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("c_dyn=") {
                cfg.score_dyn_weight = v
                    .parse::<f32>()
                    .map_err(|_| PyValueError::new_err(format!("invalid c_dyn='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("s_dyn=") {
                cfg.score_dyn_scale = v
                    .parse::<f32>()
                    .map_err(|_| PyValueError::new_err(format!("invalid s_dyn='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("c_abs=") {
                cfg.score_abs_weight = v
                    .parse::<f32>()
                    .map_err(|_| PyValueError::new_err(format!("invalid c_abs='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("fpu_r=") {
                cfg.fpu_reduction_root = v
                    .parse::<f32>()
                    .map_err(|_| PyValueError::new_err(format!("invalid fpu_r='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("fpu_i=") {
                cfg.fpu_reduction_int = v
                    .parse::<f32>()
                    .map_err(|_| PyValueError::new_err(format!("invalid fpu_i='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("len_a=") {
                cfg.beam_len_alpha = v
                    .parse::<f32>()
                    .map_err(|_| PyValueError::new_err(format!("invalid len_a='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("rerank=") {
                cfg.root_v_rerank_beta = v
                    .parse::<f32>()
                    .map_err(|_| PyValueError::new_err(format!("invalid rerank='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("c_scale=") {
                cfg.c_scale = v
                    .parse::<f32>()
                    .map_err(|_| PyValueError::new_err(format!("invalid c_scale='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("c_damp=") {
                cfg.c_scale_visit_damp = v
                    .parse::<f32>()
                    .map_err(|_| PyValueError::new_err(format!("invalid c_damp='{v}'")))?;
            } else if let Some(v) = part.strip_prefix("crn=") {
                cfg.use_crn_refills = matches!(v, "1" | "true");
            } else if let Some(v) = part.strip_prefix("endgame=") {
                cfg.use_endgame_solver = matches!(v, "1" | "true");
            } else if let Some(v) = part.strip_prefix("burst=") {
                cfg.inject_cube_burst = matches!(v, "1" | "true");
            } else if let Some(v) = part.strip_prefix("dirichlet=") {
                cfg.use_dirichlet_noise = matches!(v, "1" | "true");
            } else if let Some(v) = part.strip_prefix("tt=") {
                cfg.use_transpositions = matches!(v, "1" | "true");
            } else if let Some(v) = part.strip_prefix("int8=") {
                use_int8 = match v {
                    "1" | "true" => true,
                    "0" | "false" => false,
                    _ => return Err(PyValueError::new_err(format!("invalid int8='{v}'"))),
                };
            } else {
                path_parts.push(part);
            }
        }
        let model_spec = path_parts.join(":");
        return Ok(ArenaBotKind::Macro(
            load_net_from_spec(&model_spec, inline_bytes)?.with_int8(use_int8),
            cfg,
        ));
    }
    Err(PyValueError::new_err(format!(
        "unknown bot spec '{spec}' (expected random | greedy | nn:<path|bytes> | search:<path|bytes> | macro:<path|bytes>)"
    )))
}

struct DynBot<'a> {
    inner: Box<dyn Bot + 'a>,
}

impl<'a> Bot for DynBot<'a> {
    fn select_action(&mut self, state: &GameState, rng: &mut Rng) -> u16 {
        self.inner.select_action(state, rng)
    }
}

fn make_bot<'a>(kind: &'a ArenaBotKind) -> DynBot<'a> {
    match kind {
        ArenaBotKind::Random => DynBot {
            inner: Box::new(RandomBot),
        },
        ArenaBotKind::Greedy => DynBot {
            inner: Box::new(GreedyTurnBot),
        },
        ArenaBotKind::Nn(net) => DynBot {
            inner: Box::new(NnPolicyBot::new(net, 0.0)),
        },
        ArenaBotKind::Search(net, cfg) => DynBot {
            inner: Box::new(SearchBot::new(net, *cfg)),
        },
        ArenaBotKind::Macro(net, cfg) => DynBot {
            inner: Box::new(MacroSearchBot::new(net, *cfg)),
        },
    }
}

/// Runs `num_seeds` CRN seat-rotated games in parallel across Rayon threads (releasing the GIL).
#[pyfunction]
#[pyo3(signature = (
    hero_spec,
    opp_spec,
    config_name = "2p-arena",
    num_seeds = 20,
    base_seed = 42,
    hero_weights_bytes = None,
    opp_weights_bytes = None
))]
pub fn rust_arena_eval<'py>(
    py: Python<'py>,
    hero_spec: &str,
    opp_spec: &str,
    config_name: &str,
    num_seeds: u32,
    base_seed: u64,
    hero_weights_bytes: Option<&[u8]>,
    opp_weights_bytes: Option<&[u8]>,
) -> PyResult<Py<PyDict>> {
    let game_config = parse_config_preset(config_name)?;
    let hero_kind = parse_bot_spec(hero_spec, hero_weights_bytes)?;
    let opp_kind = parse_bot_spec(opp_spec, opp_weights_bytes)?;

    let res = py.allow_threads(move || {
        let partials: Vec<(u32, f64, f64, f64, u64)> = (0..num_seeds)
            .into_par_iter()
            .map(|s| {
                let mut hb = make_bot(&hero_kind);
                let mut ob = make_bot(&opp_kind);
                run_crn_seed(game_config, s, base_seed, &mut hb, &mut ob)
            })
            .collect();
        let mut games = 0u32;
        let mut wins = 0.0f64;
        let mut h_sum = 0.0f64;
        let mut o_sum = 0.0f64;
        let mut t_sum = 0u64;
        for (g, w, hs, os, ts) in partials {
            games += g;
            wins += w;
            h_sum += hs;
            o_sum += os;
            t_sum += ts;
        }
        finalize_arena_result(game_config.num_players, games, wins, h_sum, o_sum, t_sum)
    });

    let d = PyDict::new(py);
    d.set_item("games_played", res.games_played)?;
    d.set_item("hero_wins", res.hero_wins)?;
    d.set_item("hero_win_rate", res.hero_win_rate)?;
    d.set_item("elo_delta", res.elo_delta)?;
    d.set_item("elo_ci95_low", res.elo_ci95_low)?;
    d.set_item("elo_ci95_high", res.elo_ci95_high)?;
    d.set_item("hero_mean_score", res.hero_mean_score)?;
    d.set_item("opp_mean_score", res.opp_mean_score)?;
    d.set_item("mean_score_margin", res.mean_score_margin)?;
    d.set_item("mean_turns", res.mean_turns)?;
    Ok(d.unbind())
}

/// Runs `SearchSession` on a deterministic mid-game position seeded from `seed` and `rollout_steps`.
#[pyfunction]
#[pyo3(signature = (
    weights_bytes,
    config_name = "2p-arena",
    seed = 42,
    rollout_steps = 16,
    sims = 64,
    num_worlds = 1,
    c_puct = 1.5,
    c_scale = 50.0,
    add_gumbel_noise = false
))]
#[allow(clippy::too_many_arguments)]
pub fn rust_search_advise_from_seed<'py>(
    py: Python<'py>,
    weights_bytes: &[u8],
    config_name: &str,
    seed: u64,
    rollout_steps: u32,
    sims: u32,
    num_worlds: u32,
    c_puct: f32,
    c_scale: f32,
    add_gumbel_noise: bool,
) -> PyResult<Py<PyDict>> {
    let game_config = parse_config_preset(config_name)?;
    let net = HarmoniesNet::from_hrm1_bytes(weights_bytes)
        .map_err(|e| PyValueError::new_err(format!("invalid HRM1 weights: {e:?}")))?;

    let scfg = SearchConfig {
        sims,
        num_worlds,
        c_puct,
        c_scale,
        add_gumbel_noise,
        ..SearchConfig::default()
    };

    let (advice, mask_vec) = py.allow_threads(move || {
        let mut rng = Rng::new(seed);
        let mut st = GameState::new_game(game_config, &mut rng);
        let mut greedy = GreedyTurnBot;
        for _ in 0..rollout_steps {
            if st.phase == Phase::GameOver {
                break;
            }
            if st.phase == Phase::AwaitingRefill {
                st.apply_refill(&mut rng);
                continue;
            }
            let a = greedy.select_action(&st, &mut rng);
            st.apply_action(a);
        }
        while st.phase == Phase::AwaitingRefill {
            st.apply_refill(&mut rng);
        }
        let legal = if scfg.use_canonical_mask {
            st.canonical_actions()
        } else {
            st.legal_actions()
        };
        let mut mask = vec![0u8; NUM_ACTIONS];
        for a in 0..NUM_ACTIONS {
            if legal.contains(a as u16) {
                mask[a] = 1;
            }
        }
        let mut sess = SearchSession::new(st, &net, scfg, seed ^ 0xA5A5_5A5A);
        let adv = sess.finish(&net);
        (adv, mask)
    });

    let d = PyDict::new(py);
    d.set_item("best_action", advice.best_action)?;
    d.set_item("root_v", advice.root_v.to_vec())?;
    d.set_item(
        "completed_q_policy",
        PyArray1::from_vec(py, advice.completed_q_policy.to_vec()),
    )?;
    d.set_item("action_mask", PyArray1::from_vec(py, mask_vec))?;
    d.set_item("sims_done", advice.sims_done)?;
    d.set_item("nn_evals", advice.nn_evals)?;
    Ok(d.unbind())
}

// ============================================================================
// BGA Replay Parser & Evaluator (shared logic matching harmonies-cli)
// ============================================================================

#[derive(Clone)]
struct CardInst {
    type_arg: u8,
    is_spirit: bool,
    is_sanctuary: bool,
}

struct ParsedReplay {
    num_players: usize,
    decisions: Vec<(GameState, u16, u32)>,
    afterstates: Vec<GameState>,
    total_turns: u32,
    final_scores: [f32; 4],
    final_win_targets: [f32; 4],
    final_cat_scores: [[f32; 9]; 4],
    final_cubes: [f32; 4],
    unmapped: usize,
}

fn val_to_u64(v: &Value) -> Option<u64> {
    if let Some(n) = v.as_u64() {
        Some(n)
    } else if let Some(s) = v.as_str() {
        s.parse::<u64>().ok()
    } else {
        None
    }
}

fn val_to_bool(v: &Value) -> bool {
    match v {
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_i64().unwrap_or(0) != 0,
        Value::String(s) => s == "1" || s.eq_ignore_ascii_case("true"),
        _ => false,
    }
}

fn val_to_string(v: &Value) -> Option<String> {
    if let Some(s) = v.as_str() {
        Some(s.to_string())
    } else if let Some(n) = v.as_u64() {
        Some(n.to_string())
    } else {
        v.as_i64().map(|n| n.to_string())
    }
}

fn parse_cell_id(s: &str) -> Option<(String, u8, u8)> {
    let rest = s.strip_prefix("cell_")?;
    let mut parts = rest.split('_');
    let pid = parts.next()?.to_string();
    let col: u8 = parts.next()?.parse().ok()?;
    let row: u8 = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((pid, col, row))
}

fn register_card_inst(c: &Value, map: &mut HashMap<u64, CardInst>) {
    let Some(obj) = c.as_object() else { return };
    let Some(id) = obj.get("id").and_then(val_to_u64) else {
        return;
    };
    let Some(ta) = obj.get("type_arg").and_then(val_to_u64) else {
        return;
    };
    if ta == 0 || ta > 72 {
        return;
    }
    let ta_u8 = ta as u8;
    let def = get_card(ta_u8);
    map.insert(
        id,
        CardInst {
            type_arg: ta_u8,
            is_spirit: obj.get("isSpirit").map(val_to_bool).unwrap_or(def.is_spirit),
            is_sanctuary: obj
                .get("isSanctuary")
                .map(val_to_bool)
                .unwrap_or(def.is_sanctuary),
        },
    );
}

fn populate_holes(v: &Value, st: &mut GameState, dec_bag: bool) {
    let Some(map) = v.as_object() else { return };
    for (k, arr_val) in map {
        let Ok(hole_1) = k.parse::<usize>() else {
            continue;
        };
        if hole_1 == 0 || hole_1 > 5 {
            continue;
        }
        let Some(arr) = arr_val.as_array() else {
            continue;
        };
        let mut slot_cols = [NO_COLOR; 3];
        for (i, tok) in arr.iter().take(3).enumerate() {
            if let Some(ta) = tok.get("type_arg").and_then(val_to_u64) {
                if let Some(c) = Color::from_bga_type_arg(ta as u8) {
                    slot_cols[i] = c as u8;
                    if dec_bag {
                        st.bag[c as usize] = st.bag[c as usize].saturating_sub(1);
                    }
                }
            }
        }
        st.central_holes[hole_1 - 1] = slot_cols;
    }
}

fn parse_replay_file(path: &Path) -> Result<ParsedReplay, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let root: Value =
        serde_json::from_str(&raw).map_err(|e| format!("json {}: {e}", path.display()))?;
    let meta = root.get("meta").unwrap_or(&Value::Null);
    let gd = root.get("gamedatas").unwrap_or(&Value::Null);
    let logs = root
        .get("g_gamelogs")
        .and_then(|v| v.as_array())
        .ok_or_else(|| format!("missing g_gamelogs in {}", path.display()))?;

    let side_raw = meta
        .get("boardSide")
        .and_then(|v| v.as_str())
        .or_else(|| {
            gd.get("tableOptionsData")
                .and_then(|o| o.get("boardSide"))
                .and_then(|v| v.as_str())
        })
        .unwrap_or("A");
    let side = match side_raw.chars().last().unwrap_or('A').to_ascii_uppercase() {
        'A' => BoardSide::SideA,
        'B' => BoardSide::SideB,
        'C' => BoardSide::SideC,
        'D' => BoardSide::SideD,
        _ => return Err(format!("unknown boardSide '{side_raw}'")),
    };

    let players_obj = gd
        .get("players")
        .and_then(|v| v.as_object())
        .ok_or_else(|| "missing gamedatas.players".to_string())?;
    let mut player_ids: Vec<String> = players_obj.keys().cloned().collect();
    player_ids.sort();
    let mut pid_to_idx: HashMap<String, usize> = HashMap::new();
    for (i, pid) in player_ids.iter().enumerate() {
        pid_to_idx.insert(pid.clone(), i);
    }
    let pc = player_ids.len() as u8;
    if pc == 0 || pc > 4 {
        return Err(format!("invalid player count {pc}"));
    }

    let opts = gd.get("tableOptionsData").unwrap_or(&Value::Null);
    let sp = meta.get("spirit").map(val_to_bool).unwrap_or(false)
        || opts.get("isSpiritCardsOn").map(val_to_bool).unwrap_or(false);
    let pu = meta.get("pulse").map(val_to_bool).unwrap_or(false)
        || opts
            .get("expansion")
            .and_then(val_to_u64)
            .map(|e| e == 1)
            .unwrap_or(false);
    let wh = meta.get("whispers").map(val_to_bool).unwrap_or(false)
        || opts.get("isWhispersOn").map(val_to_bool).unwrap_or(false);
    let sa = meta.get("sanctuaries").map(val_to_bool).unwrap_or(false)
        || opts
            .get("isSanctuariesOn")
            .map(val_to_bool)
            .unwrap_or(false);

    let cfg = GameConfig::with_expansions(pc, side, sp, pu, wh, sa);
    let mut st = GameState::new_empty(cfg);
    st.phase = Phase::TurnPlay;
    st.round = 1;

    let mut has_setup_holes = false;
    let mut has_setup_river = false;
    let mut has_setup_sriver = false;
    let mut has_setup_spirits = false;
    if let Some(first_data) = logs.first().and_then(|e| e.get("data")).and_then(|v| v.as_array()) {
        for item in first_data {
            if item.get("type").and_then(|v| v.as_str()) == Some("materialMove") {
                let a = item.get("args").unwrap_or(&Value::Null);
                let mt = a.get("type").and_then(|v| v.as_str()).unwrap_or("");
                let mf = a.get("from").and_then(|v| v.as_str()).unwrap_or("");
                let mto = a.get("to").and_then(|v| v.as_str()).unwrap_or("");
                if mt == "TOKEN" && mf == "DECK" && mto == "HOLE" {
                    has_setup_holes = true;
                } else if mt == "CARD" && mf == "DECK" && mto == "RIVER" {
                    has_setup_river = true;
                } else if mt == "CARD" && mf == "DECK" && mto == "SANCTUARY_RIVER" {
                    has_setup_sriver = true;
                } else if mt == "CARD" && mf == "DECK" && mto == "SPIRITS" {
                    has_setup_spirits = true;
                }
            }
        }
    }

    if !has_setup_holes {
        if let Some(tocb) = gd.get("tokensOnCentralBoard") {
            populate_holes(tocb, &mut st, true);
        }
    }
    let mut card_instances: HashMap<u64, CardInst> = HashMap::new();
    if let Some(river) = gd.get("river").and_then(|v| v.as_array()) {
        for (i, c) in river.iter().enumerate() {
            register_card_inst(c, &mut card_instances);
            if !has_setup_river && i < 5 {
                if let Some(ta) = c.get("type_arg").and_then(val_to_u64) {
                    st.river[i] = ta as u8;
                }
            }
        }
    }
    if let Some(sriver) = gd.get("sanctuaryRiver").and_then(|v| v.as_array()) {
        for (i, c) in sriver.iter().enumerate() {
            register_card_inst(c, &mut card_instances);
            if !has_setup_sriver && i < 3 {
                if let Some(ta) = c.get("type_arg").and_then(val_to_u64) {
                    st.sanctuary_river[i] = ta as u8;
                }
            }
        }
    }
    if let Some(spirits) = gd.get("spiritsCards").and_then(|v| v.as_array()) {
        let mut spirit_opts: [Vec<u8>; 4] = Default::default();
        for c in spirits {
            register_card_inst(c, &mut card_instances);
            if !has_setup_spirits {
                if let (Some(ta), Some(loc_arg)) = (
                    c.get("type_arg").and_then(val_to_u64),
                    c.get("location_arg").and_then(val_to_string),
                ) {
                    if let Some(&p_idx) = pid_to_idx.get(&loc_arg) {
                        if spirit_opts[p_idx].len() < 2 {
                            spirit_opts[p_idx].push(ta as u8);
                        }
                    }
                }
            }
        }
        if !has_setup_spirits {
            for p_idx in 0..(pc as usize) {
                if spirit_opts[p_idx].len() == 2 {
                    st.players[p_idx].spirit_options = [spirit_opts[p_idx][0], spirit_opts[p_idx][1]];
                }
            }
        }
    }

    let mut slot_inst_ids = [[0u64; 4]; 4];
    let mut cur_turn_pid: Option<String> = None;
    let mut turns_completed = 0u32;
    let mut decisions = Vec::new();
    let mut afterstates = Vec::new();
    let mut unmapped = 0usize;

    fn push_dec(
        decisions: &mut Vec<(GameState, u16, u32)>,
        unmapped: &mut usize,
        s: &GameState,
        a: Action,
        turn_idx: u32,
    ) {
        let code = a.encode();
        if s.legal_actions().contains(code) {
            decisions.push((*s, code, turn_idx));
        } else {
            *unmapped += 1;
        }
    }

    for entry in logs {
        let Some(data_list) = entry.get("data").and_then(|v| v.as_array()) else {
            continue;
        };
        for item in data_list {
            let Some(obj) = item.as_object() else { continue };
            let ntype = obj.get("type").and_then(|v| v.as_str()).unwrap_or("");
            let args = obj.get("args").unwrap_or(&Value::Null);
            match ntype {
                "holeEmptied" => {
                    if let Some(arr) = args.get("tokens").and_then(|v| v.as_array()) {
                        if let Some(hole_1) = args.get("hole").and_then(val_to_u64) {
                            if (1..=5).contains(&hole_1) {
                                let h_idx = (hole_1 - 1) as usize;
                                if st.central_holes[h_idx][0] == NO_COLOR {
                                    let mut cols = [NO_COLOR; 3];
                                    for (i, t) in arr.iter().take(3).enumerate() {
                                        if let Some(ta) = t.get("type_arg").and_then(val_to_u64) {
                                            if let Some(c) = Color::from_bga_type_arg(ta as u8) {
                                                cols[i] = c as u8;
                                            }
                                        }
                                    }
                                    st.central_holes[h_idx] = cols;
                                }
                                st.phase = Phase::TurnPlay;
                                push_dec(&mut decisions, &mut unmapped, &st, Action::PickGroup(h_idx as u8), turns_completed);
                                st.central_holes[h_idx] = [NO_COLOR; 3];
                                st.emptied_hole = h_idx as u8;
                            } else {
                                unmapped += 1;
                            }
                        }
                        st.picked_group = true;
                        st.hand_tokens = [0; 6];
                        for t in arr {
                            if let Some(ta) = t.get("type_arg").and_then(val_to_u64) {
                                if let Some(c) = Color::from_bga_type_arg(ta as u8) {
                                    st.hand_tokens[c as usize] += 1;
                                }
                            }
                        }
                    }
                }
                "sanctuaryColors" => {
                    if let Some(pid) = args.get("playerId").and_then(val_to_string) {
                        if let Some(&p_idx) = pid_to_idx.get(&pid) {
                            if let Some(cols) = args.get("colors").and_then(|v| v.as_array()) {
                                for c in cols {
                                    if let Some(ta) = val_to_u64(c) {
                                        if let Some(col) = Color::from_bga_type_arg(ta as u8) {
                                            st.players[p_idx].completed_sanctuary_colors_mask |=
                                                1u8 << (col as u8);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                "sanctuaryCubeMove" => {
                    let pid = args.get("player_id").and_then(val_to_string).unwrap_or_default();
                    let from_inst = args.get("fromArg").and_then(val_to_u64).unwrap_or(0);
                    if let Some(&p_idx) = pid_to_idx.get(&pid) {
                        if let Some(slot) = slot_inst_ids[p_idx].iter().position(|&id| id == from_inst)
                        {
                            st.active_player = p_idx as u8;
                            st.phase = Phase::TurnPlay;
                            push_dec(&mut decisions, &mut unmapped, &st, Action::StoreSanctuaryCube { slot: slot as u8 }, turns_completed);
                            let ac = &mut st.players[p_idx].active_cards[slot];
                            if ac.remaining_cubes > 0 {
                                ac.remaining_cubes -= 1;
                            }
                            st.players[p_idx].sanctuary_cubes_stored += 1;
                            if ac.remaining_cubes == 0 {
                                let def = get_card(ac.card_id);
                                if !def.is_whisper && !def.is_sanctuary && def.point_len > 0 {
                                    st.players[p_idx].completed_animal_points +=
                                        def.point_locations[(def.point_len - 1) as usize] as u16;
                                    st.players[p_idx].completed_animal_count += 1;
                                }
                                *ac = ActiveCard::default();
                                slot_inst_ids[p_idx][slot] = 0;
                            }
                        } else {
                            unmapped += 1;
                        }
                    }
                }
                "materialMove" => {
                    let mtype = args.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    let mfrom = args.get("from").and_then(|v| v.as_str()).unwrap_or("");
                    let mto = args.get("to").and_then(|v| v.as_str()).unwrap_or("");
                    let mats = args
                        .get("material")
                        .and_then(|v| v.as_array())
                        .map(|a| a.as_slice())
                        .unwrap_or(&[]);

                    if mtype == "TOKEN" && mfrom == "DECK" && mto == "HOLE" {
                        if let Some(hole_1) = args.get("toArg").and_then(val_to_u64) {
                            if (1..=5).contains(&hole_1) {
                                let mut cols = [NO_COLOR; 3];
                                for (i, tok) in mats.iter().take(3).enumerate() {
                                    if let Some(ta) = tok.get("type_arg").and_then(val_to_u64) {
                                        if let Some(c) = Color::from_bga_type_arg(ta as u8) {
                                            cols[i] = c as u8;
                                            st.bag[c as usize] =
                                                st.bag[c as usize].saturating_sub(1);
                                        }
                                    }
                                }
                                st.central_holes[(hole_1 - 1) as usize] = cols;
                            }
                        }
                    } else if mtype == "CARD" && mfrom == "DECK" && mto == "RIVER" {
                        for c in mats {
                            register_card_inst(c, &mut card_instances);
                            if let Some(ta) = c.get("type_arg").and_then(val_to_u64) {
                                let is_sanc = c.get("isSanctuary").map(val_to_bool).unwrap_or(false)
                                    || ta >= 63;
                                if is_sanc {
                                    if let Some(slot) =
                                        st.sanctuary_river.iter().position(|&x| x == 0)
                                    {
                                        st.sanctuary_river[slot] = ta as u8;
                                    }
                                } else if let Some(slot) = st.river.iter().position(|&x| x == 0) {
                                    st.river[slot] = ta as u8;
                                }
                            }
                        }
                    } else if mtype == "CARD" && mfrom == "DECK" && mto == "SANCTUARY_RIVER" {
                        for c in mats {
                            register_card_inst(c, &mut card_instances);
                            if let Some(ta) = c.get("type_arg").and_then(val_to_u64) {
                                if let Some(slot) = st.sanctuary_river.iter().position(|&x| x == 0) {
                                    st.sanctuary_river[slot] = ta as u8;
                                }
                            }
                        }
                    } else if mtype == "CARD" && mfrom == "DECK" && mto == "SPIRITS" {
                        for c in mats {
                            register_card_inst(c, &mut card_instances);
                            if let (Some(ta), Some(pid)) = (
                                c.get("type_arg").and_then(val_to_u64),
                                args.get("toArg")
                                    .and_then(val_to_string)
                                    .or_else(|| c.get("location_arg").and_then(val_to_string)),
                            ) {
                                if let Some(&p_idx) = pid_to_idx.get(&pid) {
                                    let opts_p = &mut st.players[p_idx].spirit_options;
                                    if opts_p[0] == 0 {
                                        opts_p[0] = ta as u8;
                                    } else if opts_p[1] == 0 && opts_p[0] != ta as u8 {
                                        opts_p[1] = ta as u8;
                                    }
                                }
                            }
                        }
                    } else if mtype == "CARD" && mto == "HAND" {
                        let pid = args
                            .get("toArg")
                            .and_then(val_to_string)
                            .or_else(|| args.get("playerId").and_then(val_to_string))
                            .unwrap_or_default();
                        if let Some(&p_idx) = pid_to_idx.get(&pid) {
                            for c in mats {
                                register_card_inst(c, &mut card_instances);
                                let Some(cid_inst) = c.get("id").and_then(val_to_u64) else {
                                    continue;
                                };
                                let Some(inst) = card_instances.get(&cid_inst).cloned() else {
                                    continue;
                                };
                                let def = get_card(inst.type_arg);
                                if inst.is_spirit {
                                    let opts_p = st.players[p_idx].spirit_options;
                                    if let Some(opt_idx) =
                                        opts_p.iter().position(|&x| x == inst.type_arg)
                                    {
                                        let mut sp_st = st;
                                        sp_st.active_player = p_idx as u8;
                                        sp_st.phase = Phase::ChooseSpirit;
                                        push_dec(&mut decisions, &mut unmapped, &sp_st, Action::ChooseSpirit(opt_idx as u8), turns_completed);
                                    } else if opts_p != [0, 0] {
                                        unmapped += 1;
                                    }
                                    st.players[p_idx].spirit_card = inst.type_arg;
                                    st.players[p_idx].spirit_settled = false;
                                } else if inst.is_sanctuary {
                                    if let Some(sslot) = st
                                        .sanctuary_river
                                        .iter()
                                        .position(|&x| x == inst.type_arg)
                                    {
                                        st.active_player = p_idx as u8;
                                        st.phase = Phase::TurnPlay;
                                        push_dec(&mut decisions, &mut unmapped, &st, Action::DraftSanctuary(sslot as u8), turns_completed);
                                        st.sanctuary_river[sslot] = 0;
                                    } else {
                                        unmapped += 1;
                                    }
                                    st.drafted_sanctuary_this_turn = true;
                                } else {
                                    if let Some(rslot) =
                                        st.river.iter().position(|&x| x == inst.type_arg)
                                    {
                                        st.active_player = p_idx as u8;
                                        st.phase = Phase::TurnPlay;
                                        push_dec(&mut decisions, &mut unmapped, &st, Action::DraftRiver(rslot as u8), turns_completed);
                                        st.river[rslot] = 0;
                                    } else {
                                        unmapped += 1;
                                    }
                                    st.drafted_this_turn = true;
                                }
                                let rem = if inst.is_sanctuary {
                                    0
                                } else if inst.is_spirit {
                                    1
                                } else {
                                    def.point_len
                                };
                                if let Some(slot) = st.players[p_idx]
                                    .active_cards
                                    .iter()
                                    .position(|ac| ac.card_id == 0)
                                {
                                    st.players[p_idx].active_cards[slot] = ActiveCard {
                                        card_id: inst.type_arg,
                                        remaining_cubes: rem,
                                    };
                                    slot_inst_ids[p_idx][slot] = cid_inst;
                                }
                            }
                        }
                    } else if mtype == "CARD" && mfrom == "HAND" && mto == "DONE" {
                        let pid = args
                            .get("toArg")
                            .and_then(val_to_string)
                            .or_else(|| args.get("playerId").and_then(val_to_string))
                            .unwrap_or_default();
                        if let Some(&p_idx) = pid_to_idx.get(&pid) {
                            for c in mats {
                                register_card_inst(c, &mut card_instances);
                                let Some(cid_inst) = c.get("id").and_then(val_to_u64) else {
                                    continue;
                                };
                                let Some(inst) = card_instances.get(&cid_inst).cloned() else {
                                    continue;
                                };
                                if let Some(slot) =
                                    slot_inst_ids[p_idx].iter().position(|&id| id == cid_inst)
                                {
                                    let ac = st.players[p_idx].active_cards[slot];
                                    let def = get_card(ac.card_id);
                                    if inst.is_spirit {
                                        st.players[p_idx].spirit_settled = true;
                                    } else if inst.is_sanctuary {
                                        st.players[p_idx].completed_sanctuary_colors_mask |=
                                            def.colors_mask;
                                    } else if !def.is_whisper && def.point_len > 0 {
                                        st.players[p_idx].completed_animal_points +=
                                            def.point_locations[(def.point_len - 1) as usize] as u16;
                                        st.players[p_idx].completed_animal_count += 1;
                                    }
                                    st.players[p_idx].active_cards[slot] = ActiveCard::default();
                                    slot_inst_ids[p_idx][slot] = 0;
                                } else if inst.is_spirit {
                                    st.players[p_idx].spirit_settled = true;
                                }
                            }
                        }
                    } else if mtype == "TOKEN" && mto == "HEX" {
                        let pid = args
                            .get("toArg")
                            .and_then(val_to_string)
                            .or_else(|| args.get("player_id").and_then(val_to_string))
                            .unwrap_or_default();
                        if let Some(&p_idx) = pid_to_idx.get(&pid) {
                            for tok in mats {
                                let loc = tok.get("location").and_then(|v| v.as_str()).unwrap_or("");
                                let Some((_, col, row)) = parse_cell_id(loc) else {
                                    continue;
                                };
                                let Some(hex) = coord_to_idx(side, col, row) else {
                                    continue;
                                };
                                let Some(ta) = tok.get("type_arg").and_then(val_to_u64) else {
                                    continue;
                                };
                                let Some(color) = Color::from_bga_type_arg(ta as u8) else {
                                    continue;
                                };
                                st.active_player = p_idx as u8;
                                st.phase = Phase::TurnPlay;
                                push_dec(&mut decisions, &mut unmapped, &st, Action::PlaceToken { color, hex }, turns_completed);
                                let held_sanc = st.players[p_idx].held_sanctuary_mask();
                                let _ = st.players[p_idx]
                                    .board
                                    .place_token_with_sanctuaries(hex, color, held_sanc);
                                st.hand_tokens[color as usize] =
                                    st.hand_tokens[color as usize].saturating_sub(1);
                            }
                        }
                    } else if mtype == "CUBE" && mfrom == "CARD" && mto == "HEX" {
                        let pid = args
                            .get("toArg")
                            .and_then(val_to_string)
                            .or_else(|| args.get("player_id").and_then(val_to_string))
                            .unwrap_or_default();
                        let from_inst = args.get("fromArg").and_then(val_to_u64).unwrap_or(0);
                        if let Some(&p_idx) = pid_to_idx.get(&pid) {
                            for cb in mats {
                                let loc = cb.get("location").and_then(|v| v.as_str()).unwrap_or("");
                                let ctype = cb.get("type_arg").and_then(val_to_u64).unwrap_or(1);
                                let Some((_, col, row)) = parse_cell_id(loc) else {
                                    continue;
                                };
                                let Some(hex) = coord_to_idx(side, col, row) else {
                                    continue;
                                };
                                if let Some(slot) =
                                    slot_inst_ids[p_idx].iter().position(|&id| id == from_inst)
                                {
                                    st.active_player = p_idx as u8;
                                    st.phase = Phase::TurnPlay;
                                    push_dec(
                                        &mut decisions,
                                        &mut unmapped,
                                        &st,
                                        Action::SettleCube {
                                            slot: slot as u8,
                                            hex,
                                        },
                                        turns_completed,
                                    );
                                } else {
                                    unmapped += 1;
                                }
                                if ctype == 3 {
                                    st.players[p_idx].board.place_whisper_cube(hex);
                                } else {
                                    st.players[p_idx].board.place_cube(hex);
                                }
                                st.players[p_idx].animal_cubes_placed += 1;
                                if let Some(slot) =
                                    slot_inst_ids[p_idx].iter().position(|&id| id == from_inst)
                                {
                                    let ac = &mut st.players[p_idx].active_cards[slot];
                                    let def = get_card(ac.card_id);
                                    if ac.remaining_cubes > 0 {
                                        ac.remaining_cubes -= 1;
                                    }
                                    if ac.remaining_cubes == 0 {
                                        if def.is_spirit {
                                            st.players[p_idx].spirit_settled = true;
                                        } else if !def.is_whisper
                                            && !def.is_sanctuary
                                            && def.point_len > 0
                                        {
                                            st.players[p_idx].completed_animal_points +=
                                                def.point_locations[(def.point_len - 1) as usize]
                                                    as u16;
                                            st.players[p_idx].completed_animal_count += 1;
                                        }
                                        *ac = ActiveCard::default();
                                        slot_inst_ids[p_idx][slot] = 0;
                                    }
                                }
                            }
                        }
                    }
                }
                "gameStateChange" => {
                    let gs_id = args.get("id").and_then(val_to_u64).unwrap_or(0);
                    if gs_id == 80 {
                        if st.picked_group && st.hand_remaining() == 0 {
                            st.phase = Phase::TurnPlay;
                            push_dec(&mut decisions, &mut unmapped, &st, Action::EndTurn, turns_completed);
                            let mut after_st = st;
                            after_st.phase = Phase::AwaitingRefill;
                            afterstates.push(after_st);
                        }
                        if st.picked_group {
                            turns_completed += 1;
                            st.round = (turns_completed / (pc as u32) + 1).min(255) as u8;
                            let ap = st.active_player as usize;
                            if st.players[ap].board.empty_count() <= 2
                                || st.bag.iter().map(|&x| x as u16).sum::<u16>() < 3
                            {
                                st.last_round_triggered = true;
                            }
                        }
                        st.picked_group = false;
                        st.hand_tokens = [0; 6];
                        st.drafted_this_turn = false;
                        st.drafted_sanctuary_this_turn = false;
                        cur_turn_pid = None;
                        continue;
                    }
                    if gs_id != 30 {
                        continue;
                    }
                    let Some(active_pid) = args.get("active_player").and_then(val_to_string) else {
                        continue;
                    };
                    if cur_turn_pid.as_deref() != Some(active_pid.as_str()) {
                        st.picked_group = false;
                        st.hand_tokens = [0; 6];
                        st.drafted_this_turn = false;
                        st.drafted_sanctuary_this_turn = false;
                        cur_turn_pid = Some(active_pid.clone());
                    }
                    if let Some(&p_idx) = pid_to_idx.get(&active_pid) {
                        st.active_player = p_idx as u8;
                        st.phase = Phase::TurnPlay;
                        if let Some(gargs) = args.get("args").and_then(|v| v.as_object()) {
                            if let Some(tocb) = gargs.get("tokensOnCentralBoard") {
                                if !st.picked_group {
                                    populate_holes(tocb, &mut st, false);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let mut totals = [0u16; 4];
    let mut cubes = [0u16; 4];
    let mut final_scores = [0.0f32; 4];
    let mut final_cat_scores = [[0.0f32; 9]; 4];
    let mut final_cubes = [0.0f32; 4];
    for p_idx in 0..(pc as usize) {
        let sb = st.score_player(p_idx);
        totals[p_idx] = sb.total;
        cubes[p_idx] = sb.cubes_placed as u16;
        final_scores[p_idx] = sb.total as f32;
        final_cubes[p_idx] = sb.cubes_placed as f32;
        final_cat_scores[p_idx] = [
            sb.trees as f32,
            sb.mountains as f32,
            sb.fields as f32,
            sb.buildings as f32,
            sb.water as f32,
            sb.animals as f32,
            sb.spirit as f32,
            sb.whispers as f32,
            sb.sanctuaries as f32,
        ];
    }
    let mut final_win_targets = [0.0f32; 4];
    if pc == 1 {
        final_win_targets[0] = final_scores[0] / 150.0;
    } else {
        let mut best_key = (0u16, 0u16);
        for p_idx in 0..(pc as usize) {
            let k = (totals[p_idx], cubes[p_idx]);
            if k > best_key {
                best_key = k;
            }
        }
        let n_winners = (0..(pc as usize))
            .filter(|&p| (totals[p], cubes[p]) == best_key)
            .count();
        let share = if n_winners > 0 {
            1.0 / (n_winners as f32)
        } else {
            0.0
        };
        for p_idx in 0..(pc as usize) {
            if (totals[p_idx], cubes[p_idx]) == best_key {
                final_win_targets[p_idx] = share;
            }
        }
    }

    Ok(ParsedReplay {
        num_players: pc as usize,
        decisions,
        afterstates,
        total_turns: turns_completed,
        final_scores,
        final_win_targets,
        final_cat_scores,
        final_cubes,
        unmapped,
    })
}

const FAMILY_NAMES: [&str; 8] = [
    "ChooseSpirit",
    "PickGroup",
    "DraftRiver",
    "DraftSanctuary",
    "PlaceToken",
    "SettleCube",
    "StoreSanctuaryCube",
    "EndTurn",
];

#[inline]
fn action_family_idx(a: u16) -> usize {
    let idx = a as usize;
    if idx < PICK_GROUP_BASE {
        0
    } else if idx < DRAFT_RIVER_BASE {
        1
    } else if idx < DRAFT_SANCTUARY_BASE {
        2
    } else if idx < PLACE_TOKEN_BASE {
        3
    } else if idx < SETTLE_CUBE_BASE {
        4
    } else if idx < STORE_SANCTUARY_CUBE_BASE {
        5
    } else if idx < END_TURN_ACTION {
        6
    } else {
        7
    }
}

/// Evaluates `HRM1` weights against human BGA replays in parallel across Rayon threads.
#[pyfunction]
pub fn rust_eval_human_replays<'py>(
    py: Python<'py>,
    replay_paths: Vec<String>,
    weights_bytes: &[u8],
) -> PyResult<Py<PyDict>> {
    let net = HarmoniesNet::from_hrm1_bytes(weights_bytes)
        .map_err(|e| PyValueError::new_err(format!("invalid HRM1 weights: {e:?}")))?;

    let parsed: Result<Vec<ParsedReplay>, String> = py.allow_threads(|| {
        replay_paths
            .par_iter()
            .map(|p| parse_replay_file(Path::new(p)))
            .collect()
    });
    let replays = parsed.map_err(PyValueError::new_err)?;

    let (
        n_dec,
        n_aft,
        n_unmapped,
        top1,
        top3,
        nll_sum,
        fam_cnt,
        fam_top1,
        fam_nll,
        vd_brier,
        vd_ll,
        vd_cnt,
        vd_mae,
        vd_pmf_cnt,
        va_brier,
        va_ll,
        va_cnt,
        va_mae,
        va_pmf_cnt,
    ) = py.allow_threads(|| {
        let mut scratch = net.make_scratch();
        let mut obs = ObsV1::zeroed();
        let mut out = NnOutput::zeroed();

        let mut n_dec = 0usize;
        let mut n_aft = 0usize;
        let mut n_unmapped = 0usize;
        let mut top1 = 0usize;
        let mut top3 = 0usize;
        let mut nll_sum = 0.0f64;
        let mut fam_cnt = [0usize; 8];
        let mut fam_top1 = [0usize; 8];
        let mut fam_nll = [0.0f64; 8];

        let mut vd_brier = 0.0f64;
        let mut vd_ll = 0.0f64;
        let mut vd_cnt = 0usize;
        let mut vd_mae = 0.0f64;
        let mut vd_pmf_cnt = 0usize;

        let mut va_brier = 0.0f64;
        let mut va_ll = 0.0f64;
        let mut va_cnt = 0usize;
        let mut va_mae = 0.0f64;
        let mut va_pmf_cnt = 0usize;

        let obs_ver = net.obs_version();
        for rep in &replays {
            n_unmapped += rep.unmapped;
            let np = rep.num_players;
            for &(st, act, _turn_idx) in &rep.decisions {
                encode_obs_into_version(&st, false, false, obs_ver, &mut obs);
                net.forward_into(&obs, false, &mut scratch, &mut out);
                let a_idx = act as usize;
                let mut max_l = f32::NEG_INFINITY;
                for a in 0..NUM_ACTIONS {
                    if obs.action_mask[a] != 0 && out.policy_logits[a] > max_l {
                        max_l = out.policy_logits[a];
                    }
                }
                let mut sum_e = 0.0f64;
                for a in 0..NUM_ACTIONS {
                    if obs.action_mask[a] != 0 {
                        sum_e += ((out.policy_logits[a] - max_l) as f64).exp();
                    }
                }
                let t_l = out.policy_logits[a_idx];
                let nll = -(((t_l - max_l) as f64) - sum_e.max(1e-12).ln());
                let mut better = 0usize;
                for a in 0..NUM_ACTIONS {
                    if a != a_idx && obs.action_mask[a] != 0 && out.policy_logits[a] > t_l {
                        better += 1;
                    }
                }
                n_dec += 1;
                nll_sum += nll;
                if better == 0 {
                    top1 += 1;
                }
                if better < 3 {
                    top3 += 1;
                }
                let fi = action_family_idx(act);
                fam_cnt[fi] += 1;
                fam_nll[fi] += nll;
                if better == 0 {
                    fam_top1[fi] += 1;
                }

                let ap = st.active_player as usize;
                if np >= 2 {
                    let mut ml = f32::NEG_INFINITY;
                    for r in 0..np {
                        ml = ml.max(out.v_dec_win[r]);
                    }
                    let mut se = 0.0f64;
                    let mut pr = [0.0f64; 4];
                    for r in 0..np {
                        pr[r] = ((out.v_dec_win[r] - ml) as f64).exp();
                        se += pr[r];
                    }
                    let mut b = 0.0f64;
                    let mut ll = 0.0f64;
                    for r in 0..np {
                        let p = (pr[r] / se.max(1e-12)).clamp(1e-7, 1.0 - 1e-7);
                        let y = rep.final_win_targets[(ap + r) % np] as f64;
                        b += (p - y) * (p - y);
                        ll -= y * p.ln();
                    }
                    vd_brier += b / (np as f64);
                    vd_ll += ll;
                    vd_cnt += 1;
                }
                for r in 0..np {
                    let lg = &out.pmf_dec[r];
                    let mut ml = f32::NEG_INFINITY;
                    for &l in lg {
                        ml = ml.max(l);
                    }
                    let mut se = 0.0f64;
                    let mut es = 0.0f64;
                    for b in 0..SCORE_PMF_BINS {
                        let e = ((lg[b] - ml) as f64).exp();
                        se += e;
                        es += e * ((SCORE_PMF_MIN + SCORE_PMF_STEP * b as f32) as f64);
                    }
                    vd_mae += (es / se.max(1e-12) - rep.final_scores[(ap + r) % np] as f64).abs();
                    vd_pmf_cnt += 1;
                }
            }

            for &st in &rep.afterstates {
                encode_obs_into_version(&st, false, true, obs_ver, &mut obs);
                net.forward_into(&obs, true, &mut scratch, &mut out);
                n_aft += 1;
                let ap = st.active_player as usize;
                if np >= 2 {
                    let mut ml = f32::NEG_INFINITY;
                    for r in 0..np {
                        ml = ml.max(out.v_after_win[r]);
                    }
                    let mut se = 0.0f64;
                    let mut pr = [0.0f64; 4];
                    for r in 0..np {
                        pr[r] = ((out.v_after_win[r] - ml) as f64).exp();
                        se += pr[r];
                    }
                    let mut b = 0.0f64;
                    let mut ll = 0.0f64;
                    for r in 0..np {
                        let p = (pr[r] / se.max(1e-12)).clamp(1e-7, 1.0 - 1e-7);
                        let y = rep.final_win_targets[(ap + r) % np] as f64;
                        b += (p - y) * (p - y);
                        ll -= y * p.ln();
                    }
                    va_brier += b / (np as f64);
                    va_ll += ll;
                    va_cnt += 1;
                }
                for r in 0..np {
                    let lg = &out.pmf_after[r];
                    let mut ml = f32::NEG_INFINITY;
                    for &l in lg {
                        ml = ml.max(l);
                    }
                    let mut se = 0.0f64;
                    let mut es = 0.0f64;
                    for b in 0..SCORE_PMF_BINS {
                        let e = ((lg[b] - ml) as f64).exp();
                        se += e;
                        es += e * ((SCORE_PMF_MIN + SCORE_PMF_STEP * b as f32) as f64);
                    }
                    va_mae += (es / se.max(1e-12) - rep.final_scores[(ap + r) % np] as f64).abs();
                    va_pmf_cnt += 1;
                }
            }
        }
        (
            n_dec, n_aft, n_unmapped, top1, top3, nll_sum, fam_cnt, fam_top1, fam_nll, vd_brier,
            vd_ll, vd_cnt, vd_mae, vd_pmf_cnt, va_brier, va_ll, va_cnt, va_mae, va_pmf_cnt,
        )
    });

    let d = PyDict::new(py);
    let denom = n_dec.max(1) as f64;
    d.set_item("replays", replays.len())?;
    d.set_item("decisions", n_dec)?;
    d.set_item("afterstates", n_aft)?;
    d.set_item("unmapped_actions", n_unmapped)?;
    d.set_item("top1", top1 as f64 / denom)?;
    d.set_item("top3", top3 as f64 / denom)?;
    d.set_item("mean_nll", nll_sum / denom)?;
    d.set_item("v_dec_brier", vd_brier / vd_cnt.max(1) as f64)?;
    d.set_item("v_dec_logloss", vd_ll / vd_cnt.max(1) as f64)?;
    d.set_item("v_dec_pmf_mae", vd_mae / vd_pmf_cnt.max(1) as f64)?;
    d.set_item("v_after_brier", va_brier / va_cnt.max(1) as f64)?;
    d.set_item("v_after_logloss", va_ll / va_cnt.max(1) as f64)?;
    d.set_item("v_after_pmf_mae", va_mae / va_pmf_cnt.max(1) as f64)?;

    let fam_dict = PyDict::new(py);
    for (i, name) in FAMILY_NAMES.iter().enumerate() {
        if fam_cnt[i] > 0 {
            let fd = PyDict::new(py);
            fd.set_item("count", fam_cnt[i])?;
            fd.set_item("top1", fam_top1[i] as f64 / fam_cnt[i] as f64)?;
            fd.set_item("nll", fam_nll[i] / fam_cnt[i] as f64)?;
            fam_dict.set_item(*name, fd)?;
        }
    }
    d.set_item("per_family", fam_dict)?;
    Ok(d.unbind())
}

/// Extracts supervised training tensors (`ObsV1` with `use_canonical_mask = false`) from BGA replays.
#[pyfunction]
pub fn extract_replay_dataset<'py>(
    py: Python<'py>,
    replay_paths: Vec<String>,
) -> PyResult<Py<PyDict>> {
    let parsed: Result<Vec<ParsedReplay>, String> = py.allow_threads(|| {
        replay_paths
            .par_iter()
            .map(|p| parse_replay_file(Path::new(p)))
            .collect()
    });
    let replays = parsed.map_err(PyValueError::new_err)?;

    let n_dec: usize = replays.iter().map(|r| r.decisions.len()).sum();
    let n_aft: usize = replays.iter().map(|r| r.afterstates.len()).sum();
    let n_unmapped: usize = replays.iter().map(|r| r.unmapped).sum();

    struct SlExtracted {
        hero_hex: Vec<f32>,
        card_ids: Vec<u8>,
        card_feats: Vec<f32>,
        opp_card_ids: Vec<u8>,
        opp_feats: Vec<f32>,
        holes: Vec<f32>,
        global_feats: Vec<f32>,
        side_idx: Vec<u8>,
        active_seats: Vec<u8>,
        action_mask: Vec<u8>,
        actions: Vec<u16>,
        win_targets: Vec<f32>,
        final_scores: Vec<f32>,
        final_cat_scores: Vec<f32>,
        final_cubes: Vec<f32>,
        turns_left: Vec<f32>,
        after_hero_hex: Vec<f32>,
        after_card_ids: Vec<u8>,
        after_card_feats: Vec<f32>,
        after_opp_card_ids: Vec<u8>,
        after_opp_feats: Vec<f32>,
        after_holes: Vec<f32>,
        after_global_feats: Vec<f32>,
        after_side_idx: Vec<u8>,
        after_active_seats: Vec<u8>,
        after_win_targets: Vec<f32>,
        after_final_scores: Vec<f32>,
    }

    let ext = py.allow_threads(|| {
        let mut hero_hex = Vec::with_capacity(n_dec * OBS_HEX_COUNT * OBS_HEX_DIM);
        let mut card_ids = Vec::with_capacity(n_dec * OBS_CARD_SLOTS);
        let mut card_feats = Vec::with_capacity(n_dec * OBS_CARD_SLOTS * OBS_CARD_DIM);
        let mut opp_card_ids = Vec::with_capacity(n_dec * OBS_OPP_COUNT * OBS_OPP_ACTIVE_CARDS);
        let mut opp_feats = Vec::with_capacity(n_dec * OBS_OPP_COUNT * OBS_OPP_DIM);
        let mut holes = Vec::with_capacity(n_dec * OBS_HOLE_COUNT * OBS_HOLE_DIM);
        let mut global_feats = Vec::with_capacity(n_dec * OBS_GLOBAL_DIM);
        let mut side_idx = Vec::with_capacity(n_dec);
        let mut active_seats = Vec::with_capacity(n_dec);
        let mut action_mask = Vec::with_capacity(n_dec * NUM_ACTIONS);
        let mut actions = Vec::with_capacity(n_dec);
        let mut win_targets = Vec::with_capacity(n_dec * 4);
        let mut final_scores = Vec::with_capacity(n_dec * 4);
        let mut final_cat_scores = Vec::with_capacity(n_dec * 4 * 9);
        let mut final_cubes = Vec::with_capacity(n_dec * 4);
        let mut turns_left = Vec::with_capacity(n_dec);

        let mut after_hero_hex = Vec::with_capacity(n_aft * OBS_HEX_COUNT * OBS_HEX_DIM);
        let mut after_card_ids = Vec::with_capacity(n_aft * OBS_CARD_SLOTS);
        let mut after_card_feats = Vec::with_capacity(n_aft * OBS_CARD_SLOTS * OBS_CARD_DIM);
        let mut after_opp_card_ids =
            Vec::with_capacity(n_aft * OBS_OPP_COUNT * OBS_OPP_ACTIVE_CARDS);
        let mut after_opp_feats = Vec::with_capacity(n_aft * OBS_OPP_COUNT * OBS_OPP_DIM);
        let mut after_holes = Vec::with_capacity(n_aft * OBS_HOLE_COUNT * OBS_HOLE_DIM);
        let mut after_global_feats = Vec::with_capacity(n_aft * OBS_GLOBAL_DIM);
        let mut after_side_idx = Vec::with_capacity(n_aft);
        let mut after_active_seats = Vec::with_capacity(n_aft);
        let mut after_win_targets = Vec::with_capacity(n_aft * 4);
        let mut after_final_scores = Vec::with_capacity(n_aft * 4);

        let mut obs = ObsV1::zeroed();
        for rep in &replays {
            let np = rep.num_players;
            for &(st, act, turn_idx) in &rep.decisions {
                encode_obs_into(&st, false, false, &mut obs);
                for h in 0..OBS_HEX_COUNT {
                    hero_hex.extend_from_slice(&obs.hero_hex[h]);
                }
                card_ids.extend_from_slice(&obs.card_ids);
                for c in 0..OBS_CARD_SLOTS {
                    card_feats.extend_from_slice(&obs.card_feats[c]);
                }
                for o in 0..OBS_OPP_COUNT {
                    opp_card_ids.extend_from_slice(&obs.opp_card_ids[o]);
                    opp_feats.extend_from_slice(&obs.opp_feats[o]);
                }
                for h in 0..OBS_HOLE_COUNT {
                    holes.extend_from_slice(&obs.holes[h]);
                }
                global_feats.extend_from_slice(&obs.global_feats);
                side_idx.push(obs.side_idx);
                active_seats.push(obs.active_seats);
                action_mask.extend_from_slice(&obs.action_mask);
                actions.push(act);

                let ap = st.active_player as usize;
                let mut rel_w = [0.0f32; 4];
                let mut rel_s = [0.0f32; 4];
                let mut rel_c = [0.0f32; 4 * 9];
                let mut rel_cb = [0.0f32; 4];
                for r in 0..np {
                    let abs_p = (ap + r) % np;
                    rel_w[r] = rep.final_win_targets[abs_p];
                    rel_s[r] = rep.final_scores[abs_p];
                    rel_c[r * 9..(r + 1) * 9].copy_from_slice(&rep.final_cat_scores[abs_p]);
                    rel_cb[r] = rep.final_cubes[abs_p];
                }
                win_targets.extend_from_slice(&rel_w);
                final_scores.extend_from_slice(&rel_s);
                final_cat_scores.extend_from_slice(&rel_c);
                final_cubes.extend_from_slice(&rel_cb);
                turns_left.push(rep.total_turns.saturating_sub(turn_idx) as f32);
            }

            for &st in &rep.afterstates {
                encode_obs_into(&st, false, true, &mut obs);
                for h in 0..OBS_HEX_COUNT {
                    after_hero_hex.extend_from_slice(&obs.hero_hex[h]);
                }
                after_card_ids.extend_from_slice(&obs.card_ids);
                for c in 0..OBS_CARD_SLOTS {
                    after_card_feats.extend_from_slice(&obs.card_feats[c]);
                }
                for o in 0..OBS_OPP_COUNT {
                    after_opp_card_ids.extend_from_slice(&obs.opp_card_ids[o]);
                    after_opp_feats.extend_from_slice(&obs.opp_feats[o]);
                }
                for h in 0..OBS_HOLE_COUNT {
                    after_holes.extend_from_slice(&obs.holes[h]);
                }
                after_global_feats.extend_from_slice(&obs.global_feats);
                after_side_idx.push(obs.side_idx);
                after_active_seats.push(obs.active_seats);

                let ap = st.active_player as usize;
                let mut rel_w = [0.0f32; 4];
                let mut rel_s = [0.0f32; 4];
                for r in 0..np {
                    let abs_p = (ap + r) % np;
                    rel_w[r] = rep.final_win_targets[abs_p];
                    rel_s[r] = rep.final_scores[abs_p];
                }
                after_win_targets.extend_from_slice(&rel_w);
                after_final_scores.extend_from_slice(&rel_s);
            }
        }
        SlExtracted {
            hero_hex,
            card_ids,
            card_feats,
            opp_card_ids,
            opp_feats,
            holes,
            global_feats,
            side_idx,
            active_seats,
            action_mask,
            actions,
            win_targets,
            final_scores,
            final_cat_scores,
            final_cubes,
            turns_left,
            after_hero_hex,
            after_card_ids,
            after_card_feats,
            after_opp_card_ids,
            after_opp_feats,
            after_holes,
            after_global_feats,
            after_side_idx,
            after_active_seats,
            after_win_targets,
            after_final_scores,
        }
    });

    let d = PyDict::new(py);
    d.set_item("num_decisions", n_dec)?;
    d.set_item("num_afterstates", n_aft)?;
    d.set_item("unmapped_actions", n_unmapped)?;
    d.set_item(
        "hero_hex",
        PyArray1::from_vec(py, ext.hero_hex).reshape([n_dec, OBS_HEX_COUNT, OBS_HEX_DIM])?,
    )?;
    d.set_item(
        "card_ids",
        PyArray1::from_vec(py, ext.card_ids).reshape([n_dec, OBS_CARD_SLOTS])?,
    )?;
    d.set_item(
        "card_feats",
        PyArray1::from_vec(py, ext.card_feats).reshape([n_dec, OBS_CARD_SLOTS, OBS_CARD_DIM])?,
    )?;
    d.set_item(
        "opp_card_ids",
        PyArray1::from_vec(py, ext.opp_card_ids)
            .reshape([n_dec, OBS_OPP_COUNT, OBS_OPP_ACTIVE_CARDS])?,
    )?;
    d.set_item(
        "opp_feats",
        PyArray1::from_vec(py, ext.opp_feats).reshape([n_dec, OBS_OPP_COUNT, OBS_OPP_DIM])?,
    )?;
    d.set_item(
        "holes",
        PyArray1::from_vec(py, ext.holes).reshape([n_dec, OBS_HOLE_COUNT, OBS_HOLE_DIM])?,
    )?;
    d.set_item(
        "global_feats",
        PyArray1::from_vec(py, ext.global_feats).reshape([n_dec, OBS_GLOBAL_DIM])?,
    )?;
    d.set_item("side_idx", PyArray1::from_vec(py, ext.side_idx))?;
    d.set_item("active_seats", PyArray1::from_vec(py, ext.active_seats))?;
    d.set_item(
        "action_mask",
        PyArray1::from_vec(py, ext.action_mask).reshape([n_dec, NUM_ACTIONS])?,
    )?;
    d.set_item("actions", PyArray1::from_vec(py, ext.actions))?;
    d.set_item(
        "win_targets",
        PyArray1::from_vec(py, ext.win_targets).reshape([n_dec, 4])?,
    )?;
    d.set_item(
        "final_scores",
        PyArray1::from_vec(py, ext.final_scores).reshape([n_dec, 4])?,
    )?;
    d.set_item(
        "final_cat_scores",
        PyArray1::from_vec(py, ext.final_cat_scores).reshape([n_dec, 4, 9])?,
    )?;
    d.set_item(
        "final_cubes",
        PyArray1::from_vec(py, ext.final_cubes).reshape([n_dec, 4])?,
    )?;
    d.set_item("turns_left", PyArray1::from_vec(py, ext.turns_left))?;

    d.set_item(
        "after_hero_hex",
        PyArray1::from_vec(py, ext.after_hero_hex).reshape([n_aft, OBS_HEX_COUNT, OBS_HEX_DIM])?,
    )?;
    d.set_item(
        "after_card_ids",
        PyArray1::from_vec(py, ext.after_card_ids).reshape([n_aft, OBS_CARD_SLOTS])?,
    )?;
    d.set_item(
        "after_card_feats",
        PyArray1::from_vec(py, ext.after_card_feats)
            .reshape([n_aft, OBS_CARD_SLOTS, OBS_CARD_DIM])?,
    )?;
    d.set_item(
        "after_opp_card_ids",
        PyArray1::from_vec(py, ext.after_opp_card_ids)
            .reshape([n_aft, OBS_OPP_COUNT, OBS_OPP_ACTIVE_CARDS])?,
    )?;
    d.set_item(
        "after_opp_feats",
        PyArray1::from_vec(py, ext.after_opp_feats)
            .reshape([n_aft, OBS_OPP_COUNT, OBS_OPP_DIM])?,
    )?;
    d.set_item(
        "after_holes",
        PyArray1::from_vec(py, ext.after_holes).reshape([n_aft, OBS_HOLE_COUNT, OBS_HOLE_DIM])?,
    )?;
    d.set_item(
        "after_global_feats",
        PyArray1::from_vec(py, ext.after_global_feats).reshape([n_aft, OBS_GLOBAL_DIM])?,
    )?;
    d.set_item("after_side_idx", PyArray1::from_vec(py, ext.after_side_idx))?;
    d.set_item(
        "after_active_seats",
        PyArray1::from_vec(py, ext.after_active_seats),
    )?;
    d.set_item(
        "after_win_targets",
        PyArray1::from_vec(py, ext.after_win_targets).reshape([n_aft, 4])?,
    )?;
    d.set_item(
        "after_final_scores",
        PyArray1::from_vec(py, ext.after_final_scores).reshape([n_aft, 4])?,
    )?;
    Ok(d.unbind())
}

// ============================================================================
// Parallel Completed-Q Reanalyze Shard Generator
// ============================================================================

struct ReanalyzeDecRec {
    obs: ObsV1,
    pi_search: [f32; NUM_ACTIONS],
    v_search_rel: [f32; 4],
    active_player: u8,
    turn_idx: u32,
}

struct ReanalyzeAftRec {
    obs: ObsV1,
    afterstate_seat: u8,
    v_search_rel: Option<[f32; 4]>,
}

struct ReanalyzeGameOut {
    game_id: i32,
    num_players: usize,
    total_turns: u32,
    decisions: Vec<ReanalyzeDecRec>,
    afterstates: Vec<ReanalyzeAftRec>,
    win_targets_abs: [f32; 4],
    final_scores_abs: [f32; 4],
    final_cat_scores_abs: [[f32; 9]; 4],
    final_cubes_abs: [f32; 4],
    pi_entropy_sum: f64,
    mean_player_score: f64,
}

fn sample_action_from_pi(
    pi: &[f32; NUM_ACTIONS],
    legal_mask: &[u8; NUM_ACTIONS],
    fallback: u16,
    temperature: f32,
    turn_idx: u32,
    temp_drop_turn: u32,
    rng: &mut Rng,
) -> u16 {
    if turn_idx >= temp_drop_turn || temperature <= 1e-4 {
        let mut best_a = fallback;
        let mut best_p = -1.0f32;
        for a in 0..NUM_ACTIONS {
            if legal_mask[a] != 0 && pi[a] > best_p {
                best_p = pi[a];
                best_a = a as u16;
            }
        }
        return best_a;
    }

    let inv_t = 1.0f64 / (temperature as f64);
    let mut max_lp = f64::NEG_INFINITY;
    for a in 0..NUM_ACTIONS {
        if legal_mask[a] != 0 && pi[a] > 0.0 {
            let lp = (pi[a] as f64).ln() * inv_t;
            if lp > max_lp {
                max_lp = lp;
            }
        }
    }
    if !max_lp.is_finite() {
        return fallback;
    }
    let mut weights = [0.0f64; NUM_ACTIONS];
    let mut sum = 0.0f64;
    for a in 0..NUM_ACTIONS {
        if legal_mask[a] != 0 && pi[a] > 0.0 {
            let w = ((pi[a] as f64).ln() * inv_t - max_lp).exp();
            weights[a] = w;
            sum += w;
        }
    }
    if sum <= 0.0 || !sum.is_finite() {
        return fallback;
    }
    let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * sum;
    let mut acc = 0.0f64;
    let mut last_legal = fallback;
    for a in 0..NUM_ACTIONS {
        if weights[a] > 0.0 {
            last_legal = a as u16;
            acc += weights[a];
            if u <= acc {
                return a as u16;
            }
        }
    }
    last_legal
}

fn run_single_reanalyze_game(
    game_idx: usize,
    base_seed: u64,
    net: &HarmoniesNet,
    mix: &ModeMix,
    scfg: SearchConfig,
    temperature: f32,
    temp_drop_turn: u32,
) -> ReanalyzeGameOut {
    let game_seed = base_seed
        .wrapping_add((game_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ 0x517C_C1B7_2722_0A95;
    let mut rng = Rng::new(game_seed);
    let gcfg = mix.sample(&mut rng);
    let np = gcfg.num_players as usize;
    let mut st = GameState::new_game(gcfg, &mut rng);

    let mut turn_idx: u32 = 0;
    let mut step_counter: u64 = 0;
    let mut decisions: Vec<ReanalyzeDecRec> = Vec::with_capacity(96);
    let mut afterstates: Vec<ReanalyzeAftRec> = Vec::with_capacity(32);
    let mut pi_entropy_sum = 0.0f64;
    let mut session: Option<SearchSession> = None;
    let mut last_action: Option<u16> = None;

    while st.phase != Phase::GameOver {
        if st.phase == Phase::AwaitingRefill {
            let mut a_obs = ObsV1::zeroed();
            encode_obs_into(&st, true, true, &mut a_obs);
            afterstates.push(ReanalyzeAftRec {
                obs: a_obs,
                afterstate_seat: st.active_player,
                v_search_rel: None,
            });
            turn_idx += 1;
            st.apply_refill(&mut rng);
            last_action = None;
            continue;
        }

        let legal = st.canonical_actions();
        let legal_cnt = legal.count();
        if legal_cnt == 0 {
            break;
        }
        if legal_cnt == 1 {
            if let Some(sole) = legal.iter().next() {
                st.apply_action(sole);
                last_action = None;
                continue;
            }
            break;
        }

        let step_seed = game_seed ^ step_counter.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        step_counter += 1;
        let mut d_obs = ObsV1::zeroed();
        encode_obs_into(&st, true, false, &mut d_obs);
        let pre_obs = if net.obs_version() == OBS_VERSION_V2 {
            Some(&d_obs)
        } else {
            None
        };

        let adv = if let Some(ref mut sess) = session {
            if let Some(prev_act) = last_action {
                sess.advance(prev_act, st, pre_obs, net, step_seed);
            } else {
                sess.reset_to(st, pre_obs, net, step_seed);
            }
            sess.finish(net)
        } else {
            let mut sess = SearchSession::new_with_scratch_and_obs(
                st,
                pre_obs,
                net,
                scfg,
                step_seed,
                net.make_scratch(),
            );
            let adv = sess.finish(net);
            session = Some(sess);
            adv
        };

        let ap = st.active_player as usize;
        let mut v_rel = [0.0f32; 4];
        for r in 0..np {
            v_rel[r] = adv.root_v[(ap + r) % np];
        }

        let mut ent = 0.0f64;
        for a in 0..NUM_ACTIONS {
            let p = adv.completed_q_policy[a] as f64;
            if p > 1e-12 {
                ent -= p * p.ln();
            }
        }
        pi_entropy_sum += ent;

        let chosen = sample_action_from_pi(
            &adv.completed_q_policy,
            &d_obs.action_mask,
            adv.best_action,
            temperature,
            turn_idx,
            temp_drop_turn,
            &mut rng,
        );

        decisions.push(ReanalyzeDecRec {
            obs: d_obs,
            pi_search: adv.completed_q_policy,
            v_search_rel: v_rel,
            active_player: st.active_player,
            turn_idx,
        });

        st.apply_action(chosen);
        last_action = Some(chosen);
    }

    let mut win_targets_abs = [0.0f32; 4];
    let mut final_scores_abs = [0.0f32; 4];
    let mut final_cat_scores_abs = [[0.0f32; 9]; 4];
    let mut final_cubes_abs = [0.0f32; 4];

    if np == 1 {
        let sb = st.score_player(0);
        win_targets_abs[0] = sb.total as f32 / 150.0;
        final_scores_abs[0] = sb.total as f32;
        final_cubes_abs[0] = sb.cubes_placed as f32;
        write_cat_row(&mut final_cat_scores_abs[0], &sb);
    } else {
        let wmask = st.winners_mask();
        let wcnt = wmask.count_ones().max(1) as f32;
        let share = 1.0f32 / wcnt;
        for p in 0..np {
            let sb = st.score_player(p);
            if (wmask & (1u8 << p)) != 0 {
                win_targets_abs[p] = share;
            }
            final_scores_abs[p] = sb.total as f32;
            final_cubes_abs[p] = sb.cubes_placed as f32;
            write_cat_row(&mut final_cat_scores_abs[p], &sb);
        }
    }

    let mut score_sum = 0.0f64;
    for p in 0..np {
        score_sum += final_scores_abs[p] as f64;
    }

    ReanalyzeGameOut {
        game_id: game_idx as i32,
        num_players: np,
        total_turns: turn_idx,
        decisions,
        afterstates,
        win_targets_abs,
        final_scores_abs,
        final_cat_scores_abs,
        final_cubes_abs,
        pi_entropy_sum,
        mean_player_score: score_sum / (np.max(1) as f64),
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_single_macro_reanalyze_game(
    game_idx: usize,
    base_seed: u64,
    net: &impl MacroEvaluator,
    mix: &ModeMix,
    mcfg: MacroSearchConfig,
    temperature: f32,
    temp_drop_turn: u32,
    pcr_full_prob: f32,
    pcr_fast_budget: u32,
) -> ReanalyzeGameOut {
    let game_seed = base_seed
        .wrapping_add((game_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ 0x517C_C1B7_2722_0A95;
    let mut rng = Rng::new(game_seed);
    let gcfg = mix.sample(&mut rng);
    let np = gcfg.num_players as usize;
    let mut st = GameState::new_game(gcfg, &mut rng);

    let mut turn_idx: u32 = 0;
    let mut step_counter: u64 = 0;
    let mut decisions: Vec<ReanalyzeDecRec> = Vec::with_capacity(96);
    let mut afterstates: Vec<ReanalyzeAftRec> = Vec::with_capacity(32);
    let mut pi_entropy_sum = 0.0f64;
    let mut session: Option<MacroSearchSession> = None;
    let mut pending_aft_v: Option<[f32; 4]> = None;

    let fast_cfg = MacroSearchConfig {
        eval_budget: pcr_fast_budget.max(60),
        max_sims: pcr_fast_budget.max(60).saturating_mul(2),
        w_root: mcfg.w_root.min(6),
        k_root: mcfg.k_root.min(14),
        w_int_d1: mcfg.w_int_d1.min(2),
        k_int_d1: mcfg.k_int_d1.min(4),
        w_int_deep: 1,
        k_int_deep: 1,
        max_refill_children: 2,
        add_gumbel_noise: false,
        root_v_rerank_beta: 0.0,
        ..mcfg
    };

    while st.phase != Phase::GameOver {
        if st.phase == Phase::AwaitingRefill {
            let mut a_obs = ObsV1::zeroed();
            encode_obs_into(&st, true, true, &mut a_obs);
            afterstates.push(ReanalyzeAftRec {
                obs: a_obs,
                afterstate_seat: st.active_player,
                v_search_rel: pending_aft_v.take(),
            });
            turn_idx += 1;
            st.apply_refill(&mut rng);
            continue;
        }

        let legal = st.canonical_actions();
        let legal_cnt = legal.count();
        if legal_cnt == 0 {
            break;
        }
        if legal_cnt == 1 {
            if let Some(sole) = legal.iter().next() {
                st.apply_action(sole);
                continue;
            }
            break;
        }

        let turn_seed = game_seed ^ step_counter.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        step_counter += 1;

        let is_full_turn = if pcr_full_prob >= 0.999 {
            true
        } else {
            let u = ((rng.next_u64() >> 40) as f32 + 0.5) * (1.0 / ((1u32 << 24) as f32));
            u < pcr_full_prob
        };
        let turn_cfg = if is_full_turn { mcfg } else { fast_cfg };

        let sess = if let Some(ref mut s) = session {
            s.reset_to_with_cfg(st, turn_cfg, net.network(), turn_seed);
            s
        } else {
            session = Some(MacroSearchSession::new(st, net.network(), turn_cfg, turn_seed));
            session.as_mut().unwrap()
        };
        sess.step_with(net, turn_cfg.eval_budget).await;

        let greedy = !is_full_turn || turn_idx >= temp_drop_turn || temperature <= 1e-4;
        let chosen_k = sess.sample_root_turn(temperature, greedy, &mut rng);
        let chosen_seq = sess.edge_seq(chosen_k);
        pending_aft_v = sess.edge_afterstate_v_win_rel(chosen_k);
        if chosen_seq.is_empty() {
            let fallback = legal.iter().next().unwrap();
            st.apply_action(fallback);
            continue;
        }

        for &act in chosen_seq.as_slice() {
            if st.phase == Phase::GameOver || st.phase == Phase::AwaitingRefill {
                break;
            }
            let step_legal = st.canonical_actions();
            if step_legal.count() <= 1 || !step_legal.contains(act) {
                if let Some(sole) = step_legal.iter().next() {
                    st.apply_action(if step_legal.contains(act) { act } else { sole });
                }
                continue;
            }

            if is_full_turn {
                let mut d_obs = ObsV1::zeroed();
                encode_obs_into(&st, true, false, &mut d_obs);
                let (pi_dag, v_rel) = sess.marginalize_with(&st, net).await;

                let mut ent = 0.0f64;
                for a in 0..NUM_ACTIONS {
                    let p = pi_dag[a] as f64;
                    if p > 1e-12 {
                        ent -= p * p.ln();
                    }
                }
                pi_entropy_sum += ent;

                decisions.push(ReanalyzeDecRec {
                    obs: d_obs,
                    pi_search: pi_dag,
                    v_search_rel: v_rel,
                    active_player: st.active_player,
                    turn_idx,
                });
            }
            st.apply_action(act);
        }
    }

    let mut win_targets_abs = [0.0f32; 4];
    let mut final_scores_abs = [0.0f32; 4];
    let mut final_cat_scores_abs = [[0.0f32; 9]; 4];
    let mut final_cubes_abs = [0.0f32; 4];

    if np == 1 {
        let sb = st.score_player(0);
        win_targets_abs[0] = sb.total as f32 / 150.0;
        final_scores_abs[0] = sb.total as f32;
        final_cubes_abs[0] = sb.cubes_placed as f32;
        write_cat_row(&mut final_cat_scores_abs[0], &sb);
    } else {
        let wmask = st.winners_mask();
        let wcnt = wmask.count_ones().max(1) as f32;
        let share = 1.0f32 / wcnt;
        for p in 0..np {
            let sb = st.score_player(p);
            if (wmask & (1u8 << p)) != 0 {
                win_targets_abs[p] = share;
            }
            final_scores_abs[p] = sb.total as f32;
            final_cubes_abs[p] = sb.cubes_placed as f32;
            write_cat_row(&mut final_cat_scores_abs[p], &sb);
        }
    }

    let mut score_sum = 0.0f64;
    for p in 0..np {
        score_sum += final_scores_abs[p] as f64;
    }

    ReanalyzeGameOut {
        game_id: game_idx as i32,
        num_players: np,
        total_turns: turn_idx,
        decisions,
        afterstates,
        win_targets_abs,
        final_scores_abs,
        final_cat_scores_abs,
        final_cubes_abs,
        pi_entropy_sum,
        mean_player_score: score_sum / (np.max(1) as f64),
    }
}

const FLOATS: usize = OBS_HEX_COUNT * OBS_HEX_DIM + OBS_CARD_SLOTS * OBS_CARD_DIM
    + OBS_OPP_COUNT * OBS_OPP_DIM + OBS_HOLE_COUNT * OBS_HOLE_DIM + OBS_GLOBAL_DIM;
const BYTES: usize = OBS_CARD_SLOTS + OBS_OPP_COUNT * OBS_OPP_ACTIVE_CARDS + 2;
// GPU computes [4] expected scores for decision and afterstate directly on-device.
const OUTPUTS: usize = NUM_ACTIONS + 16;

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
#[target_feature(enable = "f16c,avx")]
unsafe fn pack_avx(dst: &mut [u16], src: &[f32]) {
    use std::arch::x86_64::*;
    for (output, input) in dst.chunks_exact_mut(8).zip(src.chunks_exact(8)) {
        // Both unaligned accesses span exactly one eight-element chunk.
        unsafe {
            let x = _mm256_loadu_ps(input.as_ptr());
            _mm_storeu_si128(output.as_mut_ptr().cast(), _mm256_cvtps_ph::<0>(x));
        }
    }
}

#[allow(unsafe_code)]
fn pack_half(dst: &mut [u16], src: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if src.len() % 8 == 0 && is_x86_feature_detected!("f16c") && is_x86_feature_detected!("avx") {
        unsafe { pack_avx(dst, src) };
        return;
    }
    for (v, &x) in dst.iter_mut().zip(src) {
        *v = f32_to_f16_bits(x);
    }
}

#[derive(Default)]
struct Exchange {
    obs: ObsV1,
    out: NnOutput,
}

struct Remote<'a> {
    net: &'a HarmoniesNet,
    slot: Arc<Mutex<Exchange>>,
}

impl MacroEvaluator for Remote<'_> {
    fn network(&self) -> &HarmoniesNet { self.net }

    async fn evaluate(&self, obs: &ObsV1, _: EvalMode, _: &mut NnScratch, out: &mut NnOutput) {
        let mut submitted = false;
        poll_fn(|_| {
            let mut slot = self.slot.lock().unwrap();
            if submitted {
                out.clone_from(&slot.out);
                Poll::Ready(())
            } else {
                slot.obs.clone_from(obs);
                submitted = true;
                Poll::Pending
            }
        }).await
    }
}

struct Lane<'a> {
    game: Pin<Box<dyn Future<Output = ReanalyzeGameOut> + Send + 'a>>,
    slot: Arc<Mutex<Exchange>>,
    pending: bool,
    completed: Option<ReanalyzeGameOut>,
}

impl Lane<'_> {
    fn advance(&mut self, floats: &mut [u16], bytes: &mut [u8], result: &[f32]) -> Result<(), String> {
        if self.pending {
            if !result.iter().all(|v| v.is_finite()) {
                return Err("non-finite GPU search evaluation".into());
            }
            let out = &mut self.slot.lock().unwrap().out;
            let mut rest = result;
            for field in [
                out.policy_logits.as_mut_slice(),
                &mut out.v_dec_win,
                &mut out.v_after_win,
                &mut out.exp_dec,
                &mut out.exp_after,
            ] {
                let (src, tail) = rest.split_at(field.len());
                field.copy_from_slice(src);
                rest = tail;
            }
            out.has_exp_scores = true;
        }
        match self.game.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            Poll::Ready(game) => self.completed = Some(game),
            Poll::Pending => {
                self.pending = true;
                let obs = &self.slot.lock().unwrap().obs;
                let mut rest = floats;
                for field in [obs.hero_hex.as_flattened(), obs.card_feats.as_flattened(),
                              obs.opp_feats.as_flattened(), obs.holes.as_flattened(), &obs.global_feats] {
                    let (dst, tail) = rest.split_at_mut(field.len());
                    pack_half(dst, field);
                    rest = tail;
                }
                bytes[..OBS_CARD_SLOTS].copy_from_slice(&obs.card_ids);
                bytes[OBS_CARD_SLOTS..BYTES - 2].copy_from_slice(obs.opp_card_ids.as_flattened());
                bytes[BYTES - 2] = obs.side_idx;
                bytes[BYTES - 1] = obs.active_seats;
            }
        }
        Ok(())
    }
}

struct MacroSearchBatchRunner<'a> {
    net: &'a HarmoniesNet,
    mix: &'a ModeMix,
    mcfg: MacroSearchConfig,
    base_seed: u64,
    temperature: f32,
    temp_drop_turn: u32,
    pcr_full_prob: f32,
    pcr_fast_budget: u32,
}

impl MacroSearchBatchRunner<'_> {
    fn lane(&self, index: usize) -> Lane<'_> {
        let slot = Arc::new(Mutex::new(Exchange::default()));
        let remote = Remote { net: self.net, slot: slot.clone() };
        let game = Box::pin(async move {
            run_single_macro_reanalyze_game(
                index,
                self.base_seed,
                &remote,
                self.mix,
                self.mcfg,
                self.temperature,
                self.temp_drop_turn,
                self.pcr_full_prob,
                self.pcr_fast_budget,
            )
            .await
        });
        Lane { game, slot, pending: false, completed: None }
    }

    fn run(&self, py: Python<'_>, callback: &Bound<'_, PyAny>, count: usize, threads: usize)
        -> PyResult<(Vec<ReanalyzeGameOut>, u64)>
    {
        let capacity: usize = callback.getattr("capacity")?.extract()?;
        if !(1..=512).contains(&capacity) {
            return Err(PyValueError::new_err("invalid GPU batch capacity"));
        }
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        // Schedule longer multi-player games first (LPT) so shorter games backfill
        // completed slots instead of leaving 4P stragglers draining half-empty batches.
        let mut order: Vec<(u8, usize)> = (0..count)
            .map(|i| {
                let seed = self
                    .base_seed
                    .wrapping_add((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    ^ 0x517C_C1B7_2722_0A95;
                let mut rng = Rng::new(seed);
                let np = self.mix.sample(&mut rng).num_players;
                (np, i)
            })
            .collect();
        order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let total_players: usize = order.iter().map(|&(np, _)| np as usize).sum();
        let max_players = order.first().map_or(1, |&(np, _)| (np as usize).max(1));
        let ideal_slot = (total_players / max_players).div_ceil(2);
        let slot_cap = if count >= 128 {
            ideal_slot.div_ceil(64).saturating_mul(64).clamp(64, capacity)
        } else {
            capacity
        };
        let mut indices = order.into_iter().map(|(_, i)| i);
        let mut batches = [Vec::new(), Vec::new()];
        for lanes in &mut batches {
            lanes.extend(indices.by_ref().take(slot_cap).map(|i| self.lane(i)));
        }
        let mut games = Vec::with_capacity(count);
        let mut evals = 0;
        while games.len() < count {
            for (index, lanes) in batches.iter_mut().enumerate() {
                if lanes.is_empty() { continue; }
                {
                    // The event for this buffer has completed. The other buffer can still be in flight.
                    let buffers = callback.call_method1("acquire", (index,))?;
                    let (mut f, mut b, r): (PyReadwriteArray2<u16>, PyReadwriteArray2<u8>,
                                            PyReadonlyArray2<f32>) = buffers.extract()?;
                    let f = f.as_slice_mut()?;
                    let b = b.as_slice_mut()?;
                    let r = r.as_slice()?;
                    if f.len() != capacity * FLOATS || b.len() != capacity * BYTES || r.len() != capacity * OUTPUTS {
                        return Err(PyValueError::new_err("packed search buffer size mismatch"));
                    }
                    py.allow_threads(|| pool.install(|| {
                        lanes.par_iter_mut().zip(f.par_chunks_mut(FLOATS)).zip(b.par_chunks_mut(BYTES))
                            .zip(r.par_chunks(OUTPUTS)).try_for_each(|(((lane, x), y), z)| lane.advance(x, y, z))
                    })).map_err(PyValueError::new_err)?;
                    let mut i = 0;
                    while i < lanes.len() {
                        if let Some(game) = lanes[i].completed.take() {
                            games.push(game);
                            if let Some(next) = indices.next() {
                                lanes[i] = self.lane(next);
                                lanes[i].advance(&mut f[i*FLOATS..(i+1)*FLOATS],
                                    &mut b[i*BYTES..(i+1)*BYTES], &[]).map_err(PyValueError::new_err)?;
                                continue;
                            }
                            lanes.swap_remove(i);
                            let last = lanes.len();
                            f.copy_within(last*FLOATS..(last+1)*FLOATS, i*FLOATS);
                            b.copy_within(last*BYTES..(last+1)*BYTES, i*BYTES);
                        } else {
                            i += 1;
                        }
                    }
                }
                if !lanes.is_empty() {
                    callback.call_method1("submit", (index, lanes.len()))?;
                    evals += lanes.len() as u64;
                }
            }
        }
        games.sort_unstable_by_key(|g| g.game_id);
        Ok((games, evals))
    }
}

/// Runs `num_games` independent Completed-Q Gumbel-PUCT self-play games in parallel across Rayon threads.
#[pyfunction]
#[pyo3(signature = (
    weights_bytes,
    num_games,
    base_seed = 42,
    mode_mix = None,
    sims = 64,
    num_worlds = 1,
    c_puct = 1.5,
    c_scale = 50.0,
    max_root_children = 24,
    max_internal_children = 10,
    cross_turn_lookahead = true,
    add_gumbel_noise = true,
    temperature = 1.0,
    temp_drop_turn = 12,
    num_threads = 0,
    reuse_subtree = true,
    min_new_sims = 0,
    use_int8 = true,
    search_mode = "micro",
    macro_eval_budget = 450,
    macro_w_root = 8,
    macro_k_root = 18,
    macro_w_d1 = 2,
    macro_k_d1 = 5,
    macro_w_deep = 2,
    macro_k_deep = 4,
    macro_r_max = 2,
    gpu_eval = None,
    macro_win_weight = 1.0,
    macro_score_static_w = 0.0,
    macro_score_static_s = 30.0,
    macro_score_dyn_w = 0.0,
    macro_score_dyn_s = 15.0,
    macro_score_abs_w = 0.0,
    macro_fpu_root = 0.0,
    macro_fpu_int = 0.0,
    macro_use_crn = false,
    macro_use_endgame = false,
    macro_beam_len_alpha = 0.0,
    macro_inject_burst = false,
    macro_root_rerank = 0.0,
    macro_use_dirichlet = false,
    macro_c_scale_damp = 0.0,
    macro_use_tt = false,
    macro_strat = 0,
    macro_conf_d1 = 0.90,
    macro_conf_deep = 0.85,
    pcr_full_prob = 1.0,
    pcr_fast_budget = 250,
))]
#[allow(clippy::too_many_arguments)]
pub fn rust_generate_reanalyze_batch<'py>(
    py: Python<'py>,
    weights_bytes: &[u8],
    num_games: usize,
    base_seed: u64,
    mode_mix: Option<&Bound<'_, PyDict>>,
    sims: u32,
    num_worlds: u32,
    c_puct: f32,
    c_scale: f32,
    max_root_children: usize,
    max_internal_children: usize,
    cross_turn_lookahead: bool,
    add_gumbel_noise: bool,
    temperature: f32,
    temp_drop_turn: u32,
    num_threads: usize,
    reuse_subtree: bool,
    min_new_sims: u32,
    use_int8: bool,
    search_mode: &str,
    macro_eval_budget: u32,
    macro_w_root: u8,
    macro_k_root: u8,
    macro_w_d1: u8,
    macro_k_d1: u8,
    macro_w_deep: u8,
    macro_k_deep: u8,
    macro_r_max: u8,
    gpu_eval: Option<&Bound<'py, PyAny>>,
    macro_win_weight: f32,
    macro_score_static_w: f32,
    macro_score_static_s: f32,
    macro_score_dyn_w: f32,
    macro_score_dyn_s: f32,
    macro_score_abs_w: f32,
    macro_fpu_root: f32,
    macro_fpu_int: f32,
    macro_use_crn: bool,
    macro_use_endgame: bool,
    macro_beam_len_alpha: f32,
    macro_inject_burst: bool,
    macro_root_rerank: f32,
    macro_use_dirichlet: bool,
    macro_c_scale_damp: f32,
    macro_use_tt: bool,
    macro_strat: u8,
    macro_conf_d1: f32,
    macro_conf_deep: f32,
    pcr_full_prob: f32,
    pcr_fast_budget: u32,
) -> PyResult<Py<PyDict>> {
    let use_macro = match search_mode {
        "micro" => false,
        "macro" => true,
        other => {
            return Err(PyValueError::new_err(format!(
                "invalid search_mode='{other}' (expected 'micro' | 'macro')"
            )))
        }
    };
    let net = HarmoniesNet::from_hrm1_bytes(weights_bytes)
        .map_err(|e| PyValueError::new_err(format!("invalid HRM1 weights: {e:?}")))?
        .with_int8(use_int8 && gpu_eval.is_none());
    let mix = match mode_mix {
        Some(d) => ModeMix::from_py_dict(d)?,
        None => ModeMix::default(),
    };
    let scfg = SearchConfig {
        sims,
        num_worlds,
        c_puct,
        c_scale,
        max_root_children,
        max_internal_children,
        cross_turn_lookahead,
        add_gumbel_noise,
        use_canonical_mask: true,
        reuse_subtree,
        min_new_sims,
        ..SearchConfig::default()
    };
    let mcfg = MacroSearchConfig {
        eval_budget: macro_eval_budget,
        max_sims: macro_eval_budget.saturating_mul(2),
        num_worlds: num_worlds.max(1),
        w_root: macro_w_root,
        k_root: macro_k_root,
        w_int_d1: macro_w_d1,
        k_int_d1: macro_k_d1,
        w_int_deep: macro_w_deep,
        k_int_deep: macro_k_deep,
        conf_prune_d1: macro_conf_d1,
        conf_prune_deep: macro_conf_deep,
        c_puct,
        c_scale,
        max_refill_children: macro_r_max,
        stratify_holes_ply1: macro_strat,
        add_gumbel_noise,
        win_weight: macro_win_weight,
        score_static_weight: macro_score_static_w,
        score_static_scale: macro_score_static_s,
        score_dyn_weight: macro_score_dyn_w,
        score_dyn_scale: macro_score_dyn_s,
        score_abs_weight: macro_score_abs_w,
        fpu_reduction_root: macro_fpu_root,
        fpu_reduction_int: macro_fpu_int,
        use_crn_refills: macro_use_crn,
        use_endgame_solver: macro_use_endgame,
        beam_len_alpha: macro_beam_len_alpha,
        inject_cube_burst: macro_inject_burst,
        root_v_rerank_beta: macro_root_rerank,
        use_dirichlet_noise: macro_use_dirichlet,
        c_scale_visit_damp: macro_c_scale_damp,
        use_transpositions: macro_use_tt,
        ..MacroSearchConfig::reanalyze_std()
    };

    struct ReanalyzeFlat {
        n_dec: usize,
        n_aft: usize,
        mean_pi_entropy: f64,
        mean_score: f64,
        mean_turns: f64,
        dec_hero_hex: Vec<f32>,
        dec_card_ids: Vec<u8>,
        dec_card_feats: Vec<f32>,
        dec_opp_card_ids: Vec<u8>,
        dec_opp_feats: Vec<f32>,
        dec_holes: Vec<f32>,
        dec_global_feats: Vec<f32>,
        dec_side_idx: Vec<u8>,
        dec_active_seats: Vec<u8>,
        dec_action_mask: Vec<u8>,
        dec_pi_search: Vec<f32>,
        dec_v_search: Vec<f32>,
        dec_win_targets: Vec<f32>,
        dec_final_scores: Vec<f32>,
        dec_final_cat_scores: Vec<f32>,
        dec_final_cubes: Vec<f32>,
        dec_turns_left: Vec<f32>,
        dec_game_id: Vec<i32>,
        aft_hero_hex: Vec<f32>,
        aft_card_ids: Vec<u8>,
        aft_card_feats: Vec<f32>,
        aft_opp_card_ids: Vec<u8>,
        aft_opp_feats: Vec<f32>,
        aft_holes: Vec<f32>,
        aft_global_feats: Vec<f32>,
        aft_side_idx: Vec<u8>,
        aft_active_seats: Vec<u8>,
        aft_v_search: Vec<f32>,
        aft_win_targets: Vec<f32>,
        aft_final_scores: Vec<f32>,
        aft_game_id: Vec<i32>,
    }

    let (gpu_games, gpu_evals) = if let Some(callback) = gpu_eval {
        if !use_macro || net.obs_version() != OBS_VERSION_V2 {
            return Err(PyValueError::new_err("GPU search requires macro mode and HRM1 v2"));
        }
        let runner = MacroSearchBatchRunner {
            net: &net,
            mix: &mix,
            mcfg,
            base_seed,
            temperature,
            temp_drop_turn,
            pcr_full_prob,
            pcr_fast_budget,
        };
        let (games, evals) = runner.run(py, callback, num_games, num_threads)?;
        (Some(games), evals)
    } else {
        (None, 0)
    };
    let flat_res: Result<ReanalyzeFlat, String> = py.allow_threads(|| {
        let run_games = || -> Vec<ReanalyzeGameOut> {
            (0..num_games)
                .into_par_iter()
                .map(|g| {
                    if use_macro {
                        let game = run_single_macro_reanalyze_game(
                            g,
                            base_seed,
                            &net,
                            &mix,
                            mcfg,
                            temperature,
                            temp_drop_turn,
                            pcr_full_prob,
                            pcr_fast_budget,
                        );
                        match std::pin::pin!(game).poll(&mut Context::from_waker(Waker::noop())) {
                            Poll::Ready(output) => output,
                            Poll::Pending => unreachable!("local evaluation is synchronous"),
                        }
                    } else {
                        run_single_reanalyze_game(
                            g,
                            base_seed,
                            &net,
                            &mix,
                            scfg,
                            temperature,
                            temp_drop_turn,
                        )
                    }
                })
                .collect()
        };

        let games: Vec<ReanalyzeGameOut> = if let Some(games) = gpu_games {
            games
        } else if num_threads > 0 {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .build()
                .map_err(|e| format!("failed to build rayon pool: {e}"))?;
            pool.install(run_games)
        } else {
            run_games()
        };

        let n_dec: usize = games.iter().map(|g| g.decisions.len()).sum();
        let n_aft: usize = games.iter().map(|g| g.afterstates.len()).sum();
        let ent_sum: f64 = games.iter().map(|g| g.pi_entropy_sum).sum();
        let score_sum: f64 = games.iter().map(|g| g.mean_player_score).sum();
        let turns_sum: f64 = games.iter().map(|g| g.total_turns as f64).sum();

        let mut dec_hero_hex = Vec::with_capacity(n_dec * OBS_HEX_COUNT * OBS_HEX_DIM);
        let mut dec_card_ids = Vec::with_capacity(n_dec * OBS_CARD_SLOTS);
        let mut dec_card_feats = Vec::with_capacity(n_dec * OBS_CARD_SLOTS * OBS_CARD_DIM);
        let mut dec_opp_card_ids =
            Vec::with_capacity(n_dec * OBS_OPP_COUNT * OBS_OPP_ACTIVE_CARDS);
        let mut dec_opp_feats = Vec::with_capacity(n_dec * OBS_OPP_COUNT * OBS_OPP_DIM);
        let mut dec_holes = Vec::with_capacity(n_dec * OBS_HOLE_COUNT * OBS_HOLE_DIM);
        let mut dec_global_feats = Vec::with_capacity(n_dec * OBS_GLOBAL_DIM);
        let mut dec_side_idx = Vec::with_capacity(n_dec);
        let mut dec_active_seats = Vec::with_capacity(n_dec);
        let mut dec_action_mask = Vec::with_capacity(n_dec * NUM_ACTIONS);
        let mut dec_pi_search = Vec::with_capacity(n_dec * NUM_ACTIONS);
        let mut dec_v_search = Vec::with_capacity(n_dec * 4);
        let mut dec_win_targets = Vec::with_capacity(n_dec * 4);
        let mut dec_final_scores = Vec::with_capacity(n_dec * 4);
        let mut dec_final_cat_scores = Vec::with_capacity(n_dec * 4 * 9);
        let mut dec_final_cubes = Vec::with_capacity(n_dec * 4);
        let mut dec_turns_left = Vec::with_capacity(n_dec);
        let mut dec_game_id = Vec::with_capacity(n_dec);

        let mut aft_hero_hex = Vec::with_capacity(n_aft * OBS_HEX_COUNT * OBS_HEX_DIM);
        let mut aft_card_ids = Vec::with_capacity(n_aft * OBS_CARD_SLOTS);
        let mut aft_card_feats = Vec::with_capacity(n_aft * OBS_CARD_SLOTS * OBS_CARD_DIM);
        let mut aft_opp_card_ids =
            Vec::with_capacity(n_aft * OBS_OPP_COUNT * OBS_OPP_ACTIVE_CARDS);
        let mut aft_opp_feats = Vec::with_capacity(n_aft * OBS_OPP_COUNT * OBS_OPP_DIM);
        let mut aft_holes = Vec::with_capacity(n_aft * OBS_HOLE_COUNT * OBS_HOLE_DIM);
        let mut aft_global_feats = Vec::with_capacity(n_aft * OBS_GLOBAL_DIM);
        let mut aft_side_idx = Vec::with_capacity(n_aft);
        let mut aft_active_seats = Vec::with_capacity(n_aft);
        let mut aft_v_search = Vec::with_capacity(n_aft * 4);
        let mut aft_win_targets = Vec::with_capacity(n_aft * 4);
        let mut aft_final_scores = Vec::with_capacity(n_aft * 4);
        let mut aft_game_id = Vec::with_capacity(n_aft);

        for g in &games {
            let np = g.num_players;
            for rec in &g.decisions {
                let obs = &rec.obs;
                for h in 0..OBS_HEX_COUNT {
                    dec_hero_hex.extend_from_slice(&obs.hero_hex[h]);
                }
                dec_card_ids.extend_from_slice(&obs.card_ids);
                for c in 0..OBS_CARD_SLOTS {
                    dec_card_feats.extend_from_slice(&obs.card_feats[c]);
                }
                for o in 0..OBS_OPP_COUNT {
                    dec_opp_card_ids.extend_from_slice(&obs.opp_card_ids[o]);
                    dec_opp_feats.extend_from_slice(&obs.opp_feats[o]);
                }
                for h in 0..OBS_HOLE_COUNT {
                    dec_holes.extend_from_slice(&obs.holes[h]);
                }
                dec_global_feats.extend_from_slice(&obs.global_feats);
                dec_side_idx.push(obs.side_idx);
                dec_active_seats.push(obs.active_seats);
                dec_action_mask.extend_from_slice(&obs.action_mask);
                dec_pi_search.extend_from_slice(&rec.pi_search);
                dec_v_search.extend_from_slice(&rec.v_search_rel);

                let ap = rec.active_player as usize;
                let mut rel_w = [0.0f32; 4];
                let mut rel_s = [0.0f32; 4];
                let mut rel_c = [0.0f32; 4 * 9];
                let mut rel_cb = [0.0f32; 4];
                for r in 0..np {
                    let abs_p = (ap + r) % np;
                    rel_w[r] = g.win_targets_abs[abs_p];
                    rel_s[r] = g.final_scores_abs[abs_p];
                    rel_c[r * 9..(r + 1) * 9].copy_from_slice(&g.final_cat_scores_abs[abs_p]);
                    rel_cb[r] = g.final_cubes_abs[abs_p];
                }
                dec_win_targets.extend_from_slice(&rel_w);
                dec_final_scores.extend_from_slice(&rel_s);
                dec_final_cat_scores.extend_from_slice(&rel_c);
                dec_final_cubes.extend_from_slice(&rel_cb);
                dec_turns_left.push(g.total_turns.saturating_sub(rec.turn_idx) as f32);
                dec_game_id.push(g.game_id);
            }

            for rec in &g.afterstates {
                let obs = &rec.obs;
                for h in 0..OBS_HEX_COUNT {
                    aft_hero_hex.extend_from_slice(&obs.hero_hex[h]);
                }
                aft_card_ids.extend_from_slice(&obs.card_ids);
                for c in 0..OBS_CARD_SLOTS {
                    aft_card_feats.extend_from_slice(&obs.card_feats[c]);
                }
                for o in 0..OBS_OPP_COUNT {
                    aft_opp_card_ids.extend_from_slice(&obs.opp_card_ids[o]);
                    aft_opp_feats.extend_from_slice(&obs.opp_feats[o]);
                }
                for h in 0..OBS_HOLE_COUNT {
                    aft_holes.extend_from_slice(&obs.holes[h]);
                }
                aft_global_feats.extend_from_slice(&obs.global_feats);
                aft_side_idx.push(obs.side_idx);
                aft_active_seats.push(obs.active_seats);

                let ap = rec.afterstate_seat as usize;
                let mut rel_w = [0.0f32; 4];
                let mut rel_s = [0.0f32; 4];
                for r in 0..np {
                    let abs_p = (ap + r) % np;
                    rel_w[r] = g.win_targets_abs[abs_p];
                    rel_s[r] = g.final_scores_abs[abs_p];
                }
                aft_v_search.extend_from_slice(&rec.v_search_rel.unwrap_or(rel_w));
                aft_win_targets.extend_from_slice(&rel_w);
                aft_final_scores.extend_from_slice(&rel_s);
                aft_game_id.push(g.game_id);
            }
        }

        Ok(ReanalyzeFlat {
            n_dec,
            n_aft,
            mean_pi_entropy: ent_sum / (n_dec.max(1) as f64),
            mean_score: score_sum / (num_games.max(1) as f64),
            mean_turns: turns_sum / (num_games.max(1) as f64),
            dec_hero_hex,
            dec_card_ids,
            dec_card_feats,
            dec_opp_card_ids,
            dec_opp_feats,
            dec_holes,
            dec_global_feats,
            dec_side_idx,
            dec_active_seats,
            dec_action_mask,
            dec_pi_search,
            dec_v_search,
            dec_win_targets,
            dec_final_scores,
            dec_final_cat_scores,
            dec_final_cubes,
            dec_turns_left,
            dec_game_id,
            aft_hero_hex,
            aft_card_ids,
            aft_card_feats,
            aft_opp_card_ids,
            aft_opp_feats,
            aft_holes,
            aft_global_feats,
            aft_side_idx,
            aft_active_seats,
            aft_v_search,
            aft_win_targets,
            aft_final_scores,
            aft_game_id,
        })
    });

    let f = flat_res.map_err(PyValueError::new_err)?;
    let n_dec = f.n_dec;
    let n_aft = f.n_aft;

    let d = PyDict::new(py);
    d.set_item("num_games", num_games)?;
    if gpu_eval.is_some() {
        d.set_item("gpu_evals", gpu_evals)?;
    }
    d.set_item("num_decisions", n_dec)?;
    d.set_item("num_afterstates", n_aft)?;
    d.set_item("mean_pi_entropy", f.mean_pi_entropy)?;
    d.set_item("mean_score", f.mean_score)?;
    d.set_item("mean_turns", f.mean_turns)?;

    d.set_item(
        "dec_hero_hex",
        PyArray1::from_vec(py, f.dec_hero_hex).reshape([n_dec, OBS_HEX_COUNT, OBS_HEX_DIM])?,
    )?;
    d.set_item(
        "dec_card_ids",
        PyArray1::from_vec(py, f.dec_card_ids).reshape([n_dec, OBS_CARD_SLOTS])?,
    )?;
    d.set_item(
        "dec_card_feats",
        PyArray1::from_vec(py, f.dec_card_feats).reshape([n_dec, OBS_CARD_SLOTS, OBS_CARD_DIM])?,
    )?;
    d.set_item(
        "dec_opp_card_ids",
        PyArray1::from_vec(py, f.dec_opp_card_ids)
            .reshape([n_dec, OBS_OPP_COUNT, OBS_OPP_ACTIVE_CARDS])?,
    )?;
    d.set_item(
        "dec_opp_feats",
        PyArray1::from_vec(py, f.dec_opp_feats).reshape([n_dec, OBS_OPP_COUNT, OBS_OPP_DIM])?,
    )?;
    d.set_item(
        "dec_holes",
        PyArray1::from_vec(py, f.dec_holes).reshape([n_dec, OBS_HOLE_COUNT, OBS_HOLE_DIM])?,
    )?;
    d.set_item(
        "dec_global_feats",
        PyArray1::from_vec(py, f.dec_global_feats).reshape([n_dec, OBS_GLOBAL_DIM])?,
    )?;
    d.set_item("dec_side_idx", PyArray1::from_vec(py, f.dec_side_idx))?;
    d.set_item(
        "dec_active_seats",
        PyArray1::from_vec(py, f.dec_active_seats),
    )?;
    d.set_item(
        "dec_action_mask",
        PyArray1::from_vec(py, f.dec_action_mask).reshape([n_dec, NUM_ACTIONS])?,
    )?;
    d.set_item(
        "dec_pi_search",
        PyArray1::from_vec(py, f.dec_pi_search).reshape([n_dec, NUM_ACTIONS])?,
    )?;
    d.set_item(
        "dec_v_search",
        PyArray1::from_vec(py, f.dec_v_search).reshape([n_dec, 4])?,
    )?;
    d.set_item(
        "dec_win_targets",
        PyArray1::from_vec(py, f.dec_win_targets).reshape([n_dec, 4])?,
    )?;
    d.set_item(
        "dec_final_scores",
        PyArray1::from_vec(py, f.dec_final_scores).reshape([n_dec, 4])?,
    )?;
    d.set_item(
        "dec_final_cat_scores",
        PyArray1::from_vec(py, f.dec_final_cat_scores).reshape([n_dec, 4, 9])?,
    )?;
    d.set_item(
        "dec_final_cubes",
        PyArray1::from_vec(py, f.dec_final_cubes).reshape([n_dec, 4])?,
    )?;
    d.set_item("dec_turns_left", PyArray1::from_vec(py, f.dec_turns_left))?;
    d.set_item("dec_game_id", PyArray1::from_vec(py, f.dec_game_id))?;

    d.set_item(
        "aft_hero_hex",
        PyArray1::from_vec(py, f.aft_hero_hex).reshape([n_aft, OBS_HEX_COUNT, OBS_HEX_DIM])?,
    )?;
    d.set_item(
        "aft_card_ids",
        PyArray1::from_vec(py, f.aft_card_ids).reshape([n_aft, OBS_CARD_SLOTS])?,
    )?;
    d.set_item(
        "aft_card_feats",
        PyArray1::from_vec(py, f.aft_card_feats).reshape([n_aft, OBS_CARD_SLOTS, OBS_CARD_DIM])?,
    )?;
    d.set_item(
        "aft_opp_card_ids",
        PyArray1::from_vec(py, f.aft_opp_card_ids)
            .reshape([n_aft, OBS_OPP_COUNT, OBS_OPP_ACTIVE_CARDS])?,
    )?;
    d.set_item(
        "aft_opp_feats",
        PyArray1::from_vec(py, f.aft_opp_feats).reshape([n_aft, OBS_OPP_COUNT, OBS_OPP_DIM])?,
    )?;
    d.set_item(
        "aft_holes",
        PyArray1::from_vec(py, f.aft_holes).reshape([n_aft, OBS_HOLE_COUNT, OBS_HOLE_DIM])?,
    )?;
    d.set_item(
        "aft_global_feats",
        PyArray1::from_vec(py, f.aft_global_feats).reshape([n_aft, OBS_GLOBAL_DIM])?,
    )?;
    d.set_item("aft_side_idx", PyArray1::from_vec(py, f.aft_side_idx))?;
    d.set_item(
        "aft_active_seats",
        PyArray1::from_vec(py, f.aft_active_seats),
    )?;
    d.set_item(
        "aft_v_search",
        PyArray1::from_vec(py, f.aft_v_search).reshape([n_aft, 4])?,
    )?;
    d.set_item(
        "aft_win_targets",
        PyArray1::from_vec(py, f.aft_win_targets).reshape([n_aft, 4])?,
    )?;
    d.set_item(
        "aft_final_scores",
        PyArray1::from_vec(py, f.aft_final_scores).reshape([n_aft, 4])?,
    )?;
    d.set_item("aft_game_id", PyArray1::from_vec(py, f.aft_game_id))?;
    Ok(d.unbind())
}
