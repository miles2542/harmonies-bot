use crate::action::{ActionMask, DRAFT_RIVER_BASE, NUM_ACTIONS, PICK_GROUP_BASE};
use crate::board::NUM_COLORS;
use crate::bot::Bot;
use crate::endgame::{
    best_cube_burst_completion, can_close_immediately_as_last_seat, is_final_hero_turn,
    solve_final_turn, turns_after_hero,
};
use crate::nn::{BeamBatch, EvalMode, HarmoniesNet, NnOutput, NnScratch};
use crate::obs::{encode_obs_into_version, ObsV1};
use crate::search::{
    compute_margin_vec, eval_expected_scores, eval_value_vec, score_lead_utility, terminal_scores,
    terminal_value_vec,
};
use crate::state::{GameState, Phase, Rng, MAX_PLAYERS};

use core::future::Future;
use core::task::{Context, Poll, Waker};

/// An external evaluator can suspend search at each cache miss.
pub trait MacroEvaluator: Sync {
    fn network(&self) -> &HarmoniesNet;
    fn local(&self) -> bool { false }
    fn evaluate(&self, obs: &ObsV1, mode: EvalMode, scratch: &mut NnScratch, out: &mut NnOutput)
        -> impl Future<Output = ()> + Send;
}

impl MacroEvaluator for HarmoniesNet {
    fn network(&self) -> &HarmoniesNet { self }
    fn local(&self) -> bool { true }
    async fn evaluate(&self, obs: &ObsV1, mode: EvalMode, scratch: &mut NnScratch, out: &mut NnOutput) {
        self.forward_into_mode(obs, matches!(mode, EvalMode::Afterstate { .. }), mode, scratch, out);
    }
}

fn run_local<T>(future: impl Future<Output = T>) -> T {
    match core::pin::pin!(future).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(value) => value,
        Poll::Pending => unreachable!("local evaluation is synchronous"),
    }
}

pub const MAX_MACRO_SEQ: usize = 24;
pub const MAX_REFILL_CHILDREN: usize = 6;
const BEAM_DEDUP_CAP: usize = 512;
const COMP_DEDUP_CAP: usize = 256;
const NODE_TT_CAP: usize = 2048;
const ROOT_DAG_CAP: usize = 256;
const CRN_MAX_DEPTH: usize = 12;
const CRN_TOK_LEN: usize = 12;
const CRN_CARD_LEN: usize = 6;
const CRN_SANC_LEN: usize = 4;
const UNMATERIALIZED: u32 = u32::MAX;
const NO_EDGE: u32 = u32::MAX;

#[inline]
fn next_uniform_open(rng: &mut Rng) -> f32 {
    let u = ((rng.next_u64() >> 40) as f32 + 0.5) * (1.0 / ((1u32 << 24) as f32));
    u.clamp(1e-7, 1.0 - 1e-7)
}

#[inline]
fn sample_standard_normal(rng: &mut Rng) -> f32 {
    let u1 = next_uniform_open(rng);
    let u2 = next_uniform_open(rng);
    (-2.0 * u1.ln()).sqrt() * (core::f32::consts::TAU * u2).cos()
}

/// Deterministic zero-dependency Marsaglia-Tsang Gamma(alpha, 1) sampler for Dirichlet noise.
fn sample_gamma_unit(alpha: f32, rng: &mut Rng) -> f32 {
    let a = alpha.max(1e-3);
    if a < 1.0 {
        let u = next_uniform_open(rng);
        return sample_gamma_unit(a + 1.0, rng) * u.powf(1.0 / a);
    }
    let d = a - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    for _ in 0..64 {
        let x = sample_standard_normal(rng);
        let v = 1.0 + c * x;
        if v <= 0.0 {
            continue;
        }
        let v3 = v * v * v;
        let u = next_uniform_open(rng);
        if u < 1.0 - 0.0331 * (x * x) * (x * x) {
            return d * v3;
        }
        if u.ln() < 0.5 * x * x + d * (1.0 - v3 + v3.ln()) {
            return d * v3;
        }
    }
    a
}

#[inline]
fn beam_rank_score(log_p: f32, seq_len: u8, alpha: f32) -> f32 {
    if alpha <= 0.0 {
        log_p
    } else {
        log_p / (seq_len.max(1) as f32).powf(alpha)
    }
}

#[inline]
fn sample_gumbel(rng: &mut Rng) -> f32 {
    let u = next_uniform_open(rng);
    -(-u.ln()).ln()
}

#[inline]
fn logsumexp(a: f32, b: f32) -> f32 {
    let (hi, lo) = if a >= b { (a, b) } else { (b, a) };
    if hi <= -1e29 {
        return lo;
    }
    hi + (lo - hi).exp().ln_1p()
}

#[inline]
fn refill_k_allowed(visits: u32, max_refill: u8, c_pw: f32, alpha_pw: f32) -> usize {
    if max_refill == 0 {
        return 0;
    }
    let v = visits.max(1) as f32;
    let k = 1usize.saturating_add((c_pw * v.powf(alpha_pw)).floor() as usize);
    k.min(max_refill as usize).min(MAX_REFILL_CHILDREN)
}

/// Fixed-size action sequence representing one full player turn (up to `MAX_MACRO_SEQ` micro-steps).
#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub struct MacroSeq {
    pub actions: [u16; MAX_MACRO_SEQ],
    pub len: u8,
}

impl Default for MacroSeq {
    fn default() -> Self {
        Self::new()
    }
}

impl MacroSeq {
    #[inline]
    pub const fn new() -> Self {
        Self {
            actions: [0; MAX_MACRO_SEQ],
            len: 0,
        }
    }

    #[inline]
    pub fn push(&mut self, action: u16) -> bool {
        let idx = self.len as usize;
        if idx >= MAX_MACRO_SEQ {
            return false;
        }
        self.actions[idx] = action;
        self.len += 1;
        true
    }

    #[inline]
    pub fn as_slice(&self) -> &[u16] {
        &self.actions[..self.len as usize]
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[derive(Copy, Clone, Debug)]
pub struct MacroSearchConfig {
    pub eval_budget: u32,
    pub max_sims: u32,
    pub num_worlds: u32,
    pub w_root: u8,
    pub k_root: u8,
    pub w_int_d1: u8,
    pub k_int_d1: u8,
    pub w_int_deep: u8,
    pub k_int_deep: u8,
    pub conf_prune_d1: f32,
    pub conf_prune_deep: f32,
    pub tau_macro: f32,
    pub c_puct: f32,
    pub c_scale: f32,
    pub max_refill_children: u8,
    pub refill_pw_c: f32,
    pub refill_pw_alpha: f32,
    pub stratify_holes_ply1: u8,
    pub add_gumbel_noise: bool,
    pub reuse_turn_plan: bool,
    // Dynamic score-lead utility (0.0 weights preserve legacy pure win-rate search)
    pub win_weight: f32,
    pub score_static_weight: f32,
    pub score_static_scale: f32,
    pub score_dyn_weight: f32,
    pub score_dyn_scale: f32,
    pub score_abs_weight: f32,
    // Search scaling & beam/target hygiene
    pub fpu_reduction_root: f32,
    pub fpu_reduction_int: f32,
    pub use_crn_refills: bool,
    pub use_endgame_solver: bool,
    pub beam_len_alpha: f32,
    pub inject_cube_burst: bool,
    pub root_v_rerank_beta: f32,
    pub use_dirichlet_noise: bool,
    pub c_scale_visit_damp: f32,
    pub use_transpositions: bool,
}

impl Default for MacroSearchConfig {
    fn default() -> Self {
        Self::reanalyze_std()
    }
}

impl MacroSearchConfig {
    #[inline]
    pub const fn uses_score_utility(&self) -> bool {
        self.win_weight != 1.0
            || self.score_static_weight != 0.0
            || self.score_dyn_weight != 0.0
            || self.score_abs_weight != 0.0
    }

    pub const fn reanalyze_fast() -> Self {
        Self {
            eval_budget: 250,
            max_sims: 500,
            num_worlds: 1,
            w_root: 6,
            k_root: 16,
            w_int_d1: 2,
            k_int_d1: 5,
            w_int_deep: 1,
            k_int_deep: 1,
            conf_prune_d1: 0.90,
            conf_prune_deep: 0.85,
            tau_macro: 1.5,
            c_puct: 1.5,
            c_scale: 50.0,
            max_refill_children: 2,
            refill_pw_c: 0.65,
            refill_pw_alpha: 0.45,
            stratify_holes_ply1: 0,
            add_gumbel_noise: false,
            reuse_turn_plan: true,
            win_weight: 1.0,
            score_static_weight: 0.0,
            score_static_scale: 30.0,
            score_dyn_weight: 0.0,
            score_dyn_scale: 15.0,
            score_abs_weight: 0.0,
            fpu_reduction_root: 0.0,
            fpu_reduction_int: 0.0,
            use_crn_refills: false,
            use_endgame_solver: false,
            beam_len_alpha: 0.0,
            inject_cube_burst: false,
            root_v_rerank_beta: 0.0,
            use_dirichlet_noise: false,
            c_scale_visit_damp: 0.0,
            use_transpositions: false,
        }
    }

    pub const fn reanalyze_std() -> Self {
        Self {
            eval_budget: 450,
            max_sims: 900,
            w_root: 8,
            k_root: 18,
            w_int_d1: 2,
            k_int_d1: 5,
            w_int_deep: 2,
            k_int_deep: 4,
            max_refill_children: 2,
            refill_pw_c: 0.50,
            ..Self::reanalyze_fast()
        }
    }

    pub const fn live_fast_2s() -> Self {
        Self {
            eval_budget: 2250,
            max_sims: 4500,
            w_root: 12,
            k_root: 24,
            w_int_d1: 2,
            k_int_d1: 6,
            w_int_deep: 2,
            k_int_deep: 4,
            max_refill_children: 4,
            refill_pw_c: 0.55,
            ..Self::reanalyze_fast()
        }
    }

    pub const fn live_fast_5s() -> Self {
        Self {
            eval_budget: 7000,
            max_sims: 14000,
            w_root: 12,
            k_root: 24,
            w_int_d1: 2,
            k_int_d1: 6,
            w_int_deep: 2,
            k_int_deep: 4,
            max_refill_children: 4,
            refill_pw_c: 0.65,
            stratify_holes_ply1: 2,
            ..Self::reanalyze_fast()
        }
    }

    pub const fn live_deep_15s() -> Self {
        Self {
            eval_budget: 21000,
            max_sims: 42000,
            w_root: 16,
            k_root: 32,
            w_int_d1: 2,
            k_int_d1: 6,
            w_int_deep: 2,
            k_int_deep: 4,
            conf_prune_d1: 0.88,
            conf_prune_deep: 0.82,
            max_refill_children: 5,
            refill_pw_c: 0.65,
            stratify_holes_ply1: 3,
            ..Self::reanalyze_fast()
        }
    }

    pub const fn live_deep_45s() -> Self {
        Self {
            eval_budget: 63000,
            max_sims: 126000,
            max_refill_children: 6,
            ..Self::live_deep_15s()
        }
    }

    /// Score-lead + exact endgame + CRN + FPU + cube-burst search preset (`1050` evals).
    pub const fn strong_1050() -> Self {
        Self {
            eval_budget: 1050,
            max_sims: 2100,
            w_root: 10,
            k_root: 20,
            w_int_d1: 2,
            k_int_d1: 6,
            w_int_deep: 2,
            k_int_deep: 4,
            conf_prune_d1: 0.94,
            conf_prune_deep: 0.88,
            max_refill_children: 3,
            refill_pw_c: 0.55,
            refill_pw_alpha: 0.45,
            stratify_holes_ply1: 3,
            score_static_weight: 0.05,
            score_static_scale: 30.0,
            score_dyn_weight: 0.12,
            score_dyn_scale: 15.0,
            fpu_reduction_root: 0.10,
            fpu_reduction_int: 0.15,
            use_crn_refills: true,
            use_endgame_solver: true,
            beam_len_alpha: 0.55,
            inject_cube_burst: true,
            root_v_rerank_beta: 6.0,
            use_dirichlet_noise: true,
            c_scale: 25.0,
            c_scale_visit_damp: 4.0,
            use_transpositions: true,
            ..Self::reanalyze_fast()
        }
    }

    /// Score-lead + exact endgame + CRN + FPU + cube-burst live 2s preset (`2250` evals).
    pub const fn strong_2s() -> Self {
        Self {
            eval_budget: 2250,
            max_sims: 4500,
            w_root: 12,
            k_root: 24,
            max_refill_children: 4,
            ..Self::strong_1050()
        }
    }

    /// Score-lead + exact endgame + CRN + FPU + cube-burst deep preset (`10000` evals).
    pub const fn strong_deep() -> Self {
        Self {
            eval_budget: 10000,
            max_sims: 20000,
            w_root: 14,
            k_root: 28,
            max_refill_children: 5,
            ..Self::strong_1050()
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct MacroTurnCandidate {
    pub seq: MacroSeq,
    pub visits: u32,
    pub prior: f32,
    pub log_p: f32,
    pub q_hero: f32,
    pub v_after: f32,
    pub improved_prob: f32,
}

#[derive(Clone, Debug)]
pub struct MacroSearchAdvice {
    pub best_seq: MacroSeq,
    pub best_idx: usize,
    pub top_turns: Vec<MacroTurnCandidate>,
    pub root_v: [f32; MAX_PLAYERS],
    pub nn_evals: u32,
    pub sims_done: u32,
    pub mean_sim_turns: f32,
    pub max_turn_depth: u8,
    pub frac_ge_2t: f32,
    pub frac_ge_3t: f32,
    pub frac_ge_4t: f32,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum MacroNodeKind {
    TurnStart,
    ChooseSpirit,
    RefillChance,
    Terminal,
}

#[derive(Copy, Clone)]
struct MacroEdge {
    seq: MacroSeq,
    log_p: f32,
    prior: f32,
    child: u32,
    visits: u32,
    w_vec: [f32; MAX_PLAYERS],
    w_win_vec: [f32; MAX_PLAYERS],
}

#[derive(Copy, Clone)]
struct MacroNode {
    state: GameState,
    v_init: [f32; MAX_PLAYERS],
    v_win_init: [f32; MAX_PLAYERS],
    w_vec: [f32; MAX_PLAYERS],
    w_win_vec: [f32; MAX_PLAYERS],
    visits: u32,
    edge_start: u32,
    refill_children: [u32; MAX_REFILL_CHILDREN],
    edge_len: u16,
    depth_turns: u8,
    refill_len: u8,
    kind: MacroNodeKind,
    evaluated: bool,
    expanded: bool,
}

impl MacroNode {
    #[inline]
    fn new(state: GameState, depth_turns: u8) -> Self {
        let kind = match state.phase {
            Phase::GameOver => MacroNodeKind::Terminal,
            Phase::AwaitingRefill => MacroNodeKind::RefillChance,
            Phase::ChooseSpirit => MacroNodeKind::ChooseSpirit,
            Phase::TurnPlay => MacroNodeKind::TurnStart,
        };
        Self {
            state,
            v_init: [0.0; MAX_PLAYERS],
            v_win_init: [0.0; MAX_PLAYERS],
            w_vec: [0.0; MAX_PLAYERS],
            w_win_vec: [0.0; MAX_PLAYERS],
            visits: 0,
            edge_start: 0,
            refill_children: [UNMATERIALIZED; MAX_REFILL_CHILDREN],
            edge_len: 0,
            depth_turns,
            refill_len: 0,
            kind,
            evaluated: false,
            expanded: false,
        }
    }
}

#[derive(Copy, Clone)]
struct DedupSlot {
    gen: u32,
    h1: u64,
    h2: u64,
    slot_idx: u32,
}

struct BeamDedupTable<const CAP: usize> {
    slots: Box<[DedupSlot; CAP]>,
    gen: u32,
}

impl<const CAP: usize> BeamDedupTable<CAP> {
    fn new() -> Self {
        debug_assert!(CAP.is_power_of_two());
        let empty = DedupSlot {
            gen: 0,
            h1: 0,
            h2: 0,
            slot_idx: 0,
        };
        Self {
            slots: vec![empty; CAP].into_boxed_slice().try_into().ok().unwrap(),
            gen: 1,
        }
    }

    #[inline]
    fn clear(&mut self) {
        if self.gen == u32::MAX {
            for s in self.slots.iter_mut() {
                s.gen = 0;
            }
            self.gen = 1;
        } else {
            self.gen += 1;
        }
    }

    #[inline]
    fn get(&self, h1: u64, h2: u64) -> Option<u32> {
        let mask = CAP - 1;
        let base = (h1 as usize) & mask;
        for step in 0..16 {
            let s = &self.slots[(base + step) & mask];
            if s.gen != self.gen {
                return None;
            }
            if s.h1 == h1 && s.h2 == h2 {
                return Some(s.slot_idx);
            }
        }
        None
    }

    #[inline]
    fn insert(&mut self, h1: u64, h2: u64, slot_idx: u32) -> bool {
        let mask = CAP - 1;
        let base = (h1 as usize) & mask;
        for step in 0..16 {
            let s = &mut self.slots[(base + step) & mask];
            if s.gen != self.gen || (s.h1 == h1 && s.h2 == h2) {
                s.gen = self.gen;
                s.h1 = h1;
                s.h2 = h2;
                s.slot_idx = slot_idx;
                return true;
            }
        }
        false
    }
}

#[derive(Clone)]
struct DecCacheEntry {
    gen: u32,
    h1: u64,
    h2: u64,
    v_win: [f32; MAX_PLAYERS],
    scores: [f32; MAX_PLAYERS],
    logits: [f32; NUM_ACTIONS],
}

impl DecCacheEntry {
    fn empty() -> Self {
        Self {
            gen: 0,
            h1: 0,
            h2: 0,
            v_win: [0.0; MAX_PLAYERS],
            scores: [0.0; MAX_PLAYERS],
            logits: [0.0; NUM_ACTIONS],
        }
    }
}

struct DecCache {
    entries: Vec<DecCacheEntry>,
    mask: usize,
    gen: u32,
}

impl DecCache {
    fn with_cap(cap: usize) -> Self {
        let c = cap.next_power_of_two().max(64);
        Self {
            entries: vec![DecCacheEntry::empty(); c],
            mask: c - 1,
            gen: 1,
        }
    }

    #[inline]
    fn set_mask(&self) -> usize {
        self.mask & !1
    }

    #[inline]
    fn clear(&mut self) {
        if self.gen == u32::MAX {
            for e in &mut self.entries {
                e.gen = 0;
            }
            self.gen = 1;
        } else {
            self.gen += 1;
        }
    }

    #[inline]
    fn get(&self, h1: u64, h2: u64) -> Option<&DecCacheEntry> {
        let base = (h1 as usize) & self.set_mask();
        let e0 = &self.entries[base];
        if e0.gen == self.gen && e0.h1 == h1 && e0.h2 == h2 {
            return Some(e0);
        }
        let e1 = &self.entries[base | 1];
        if e1.gen == self.gen && e1.h1 == h1 && e1.h2 == h2 {
            return Some(e1);
        }
        None
    }

    #[inline]
    fn put(
        &mut self,
        h1: u64,
        h2: u64,
        v_win: [f32; MAX_PLAYERS],
        scores: [f32; MAX_PLAYERS],
        logits: &[f32; NUM_ACTIONS],
    ) {
        let base = (h1 as usize) & self.set_mask();
        let idx = if self.entries[base].gen != self.gen
            || (self.entries[base].h1 == h1 && self.entries[base].h2 == h2)
        {
            base
        } else if self.entries[base | 1].gen != self.gen
            || (self.entries[base | 1].h1 == h1 && self.entries[base | 1].h2 == h2)
        {
            base | 1
        } else {
            base | ((h2 as usize) & 1)
        };
        let e = &mut self.entries[idx];
        e.gen = self.gen;
        e.h1 = h1;
        e.h2 = h2;
        e.v_win = v_win;
        e.scores = scores;
        e.logits = *logits;
    }
}

#[derive(Copy, Clone)]
struct AftCacheEntry {
    gen: u32,
    h1: u64,
    h2: u64,
    v_win: [f32; MAX_PLAYERS],
    scores: [f32; MAX_PLAYERS],
}

struct AftCache {
    entries: Vec<AftCacheEntry>,
    mask: usize,
    gen: u32,
}

impl AftCache {
    fn with_cap(cap: usize) -> Self {
        let c = cap.next_power_of_two().max(64);
        Self {
            entries: vec![
                AftCacheEntry {
                    gen: 0,
                    h1: 0,
                    h2: 0,
                    v_win: [0.0; MAX_PLAYERS],
                    scores: [0.0; MAX_PLAYERS],
                };
                c
            ],
            mask: c - 1,
            gen: 1,
        }
    }

    #[inline]
    fn clear(&mut self) {
        if self.gen == u32::MAX {
            for e in &mut self.entries {
                e.gen = 0;
            }
            self.gen = 1;
        } else {
            self.gen += 1;
        }
    }

    #[inline]
    fn get(&self, h1: u64, h2: u64) -> Option<([f32; MAX_PLAYERS], [f32; MAX_PLAYERS])> {
        let base = (h1 as usize) & (self.mask & !1);
        let e0 = &self.entries[base];
        if e0.gen == self.gen && e0.h1 == h1 && e0.h2 == h2 {
            return Some((e0.v_win, e0.scores));
        }
        let e1 = &self.entries[base | 1];
        if e1.gen == self.gen && e1.h1 == h1 && e1.h2 == h2 {
            return Some((e1.v_win, e1.scores));
        }
        None
    }

    #[inline]
    fn put(
        &mut self,
        h1: u64,
        h2: u64,
        v_win: [f32; MAX_PLAYERS],
        scores: [f32; MAX_PLAYERS],
    ) {
        let base = (h1 as usize) & (self.mask & !1);
        let idx = if self.entries[base].gen != self.gen
            || (self.entries[base].h1 == h1 && self.entries[base].h2 == h2)
        {
            base
        } else if self.entries[base | 1].gen != self.gen
            || (self.entries[base | 1].h1 == h1 && self.entries[base | 1].h2 == h2)
        {
            base | 1
        } else {
            base | ((h2 as usize) & 1)
        };
        let e = &mut self.entries[idx];
        e.gen = self.gen;
        e.h1 = h1;
        e.h2 = h2;
        e.v_win = v_win;
        e.scores = scores;
    }
}

#[derive(Clone)]
struct CrnRefillTable {
    tokens: [[[u8; CRN_TOK_LEN]; MAX_REFILL_CHILDREN]; CRN_MAX_DEPTH],
    cards: [[[u8; CRN_CARD_LEN]; MAX_REFILL_CHILDREN]; CRN_MAX_DEPTH],
    sancs: [[[u8; CRN_SANC_LEN]; MAX_REFILL_CHILDREN]; CRN_MAX_DEPTH],
}

impl CrnRefillTable {
    fn zeroed() -> Self {
        Self {
            tokens: [[[255; CRN_TOK_LEN]; MAX_REFILL_CHILDREN]; CRN_MAX_DEPTH],
            cards: [[[0; CRN_CARD_LEN]; MAX_REFILL_CHILDREN]; CRN_MAX_DEPTH],
            sancs: [[[0; CRN_SANC_LEN]; MAX_REFILL_CHILDREN]; CRN_MAX_DEPTH],
        }
    }

    fn populate(&mut self, root_state: &GameState, rng: &mut Rng) {
        let mut deck_list = [0u8; 64];
        let mut deck_len = 0usize;
        let mut dm = root_state.deck_mask;
        while dm != 0 {
            let bit = dm.trailing_zeros() as u8;
            dm &= dm - 1;
            deck_list[deck_len] = bit + 1;
            deck_len += 1;
        }
        let mut sanc_list = [0u8; 16];
        let mut sanc_len = 0usize;
        let mut sm = root_state.sanctuary_deck_mask;
        while sm != 0 {
            let bit = sm.trailing_zeros() as u8;
            sm &= sm - 1;
            sanc_list[sanc_len] = 63 + bit;
            sanc_len += 1;
        }

        for d in 0..CRN_MAX_DEPTH {
            for r in 0..MAX_REFILL_CHILDREN {
                let mut bag = root_state.bag;
                let mut rem_tot: usize = bag.iter().map(|&x| x as usize).sum();
                for t in 0..CRN_TOK_LEN {
                    if rem_tot == 0 {
                        self.tokens[d][r][t] = 255;
                        continue;
                    }
                    let mut pick = rng.gen_range(rem_tot);
                    let mut chosen = 0u8;
                    for c in 0..NUM_COLORS {
                        let cnt = bag[c] as usize;
                        if pick < cnt {
                            bag[c] -= 1;
                            rem_tot -= 1;
                            chosen = c as u8;
                            break;
                        }
                        pick -= cnt;
                    }
                    self.tokens[d][r][t] = chosen;
                }
                let mut dl = deck_list;
                let mut d_rem = deck_len;
                for ci in 0..CRN_CARD_LEN {
                    if d_rem == 0 {
                        self.cards[d][r][ci] = 0;
                    } else {
                        let k = rng.gen_range(d_rem);
                        self.cards[d][r][ci] = dl[k];
                        d_rem -= 1;
                        dl[k] = dl[d_rem];
                    }
                }
                let mut sl = sanc_list;
                let mut s_rem = sanc_len;
                for si in 0..CRN_SANC_LEN {
                    if s_rem == 0 {
                        self.sancs[d][r][si] = 0;
                    } else {
                        let k = rng.gen_range(s_rem);
                        self.sancs[d][r][si] = sl[k];
                        s_rem -= 1;
                        sl[k] = sl[s_rem];
                    }
                }
            }
        }
    }
}

#[derive(Clone)]
struct RootDagEntry {
    v_dec: [f32; MAX_PLAYERS],
    v_win_dec: [f32; MAX_PLAYERS],
    logits: [f32; NUM_ACTIONS],
}

#[derive(Copy, Clone)]
struct DagEdgeStat {
    action: u16,
    next: u32,
    visits: u32,
    w_vec: [f32; MAX_PLAYERS],
    w_win_vec: [f32; MAX_PLAYERS],
}

#[derive(Copy, Clone)]
struct BeamItem {
    state: GameState,
    seq: MacroSeq,
    log_p: f32,
    best_seq_lp: f32,
    first_hole: u16,
}

#[derive(Copy, Clone)]
struct CompletedItem {
    seq: MacroSeq,
    log_p: f32,
    best_seq_lp: f32,
    rank_score: f32,
}

#[derive(Copy, Clone)]
struct PathEntry {
    node_idx: u32,
    edge_idx: u32,
}

/// Zero-alloc Hybrid Adaptive-Beam Macro-PUCT session with Beam-DAG Completed-Q marginalization.
pub struct MacroSearchSession {
    root_state: GameState,
    cfg: MacroSearchConfig,
    nodes: Vec<MacroNode>,
    edges: Vec<MacroEdge>,
    dec_cache: DecCache,
    aft_cache: AftCache,
    node_tt: BeamDedupTable<NODE_TT_CAP>,
    crn_table: CrnRefillTable,
    scratch: NnScratch,
    beam_batch: Option<BeamBatch>,
    obs: ObsV1,
    out: NnOutput,
    rng: Rng,
    // Reusable beam scratch buffers (zero post-warmup alloc)
    beam_cur: Vec<BeamItem>,
    beam_next: Vec<BeamItem>,
    beam_candidates: Vec<BeamItem>,
    completed: Vec<CompletedItem>,
    beam_dedup: BeamDedupTable<BEAM_DEDUP_CAP>,
    comp_dedup: BeamDedupTable<COMP_DEDUP_CAP>,
    step_items: Vec<(u16, f32)>,
    // Root Beam-DAG for zero-extra-eval Completed-Q micro-step marginalization
    root_dag_entries: Vec<RootDagEntry>,
    root_dag_index: BeamDedupTable<ROOT_DAG_CAP>,
    // Reusable index for marginalization lookups (h1,h2) -> linked list in dag_edge_stats
    dag_state_head: BeamDedupTable<BEAM_DEDUP_CAP>,
    dag_edge_stats: Vec<DagEdgeStat>,
    dag_indexed: bool,
    // Reusable simulation path buffer
    path: Vec<PathEntry>,
    // State & telemetry
    root_v: [f32; MAX_PLAYERS],
    root_v_win: [f32; MAX_PLAYERS],
    root_margins: [f32; MAX_PLAYERS],
    root_margins_set: bool,
    root_expanded: bool,
    root_gumbel_applied: bool,
    nn_evals: u32,
    sims_done: u32,
    sum_sim_turns: u64,
    max_turn_depth: u8,
    cnt_ge_2t: u32,
    cnt_ge_3t: u32,
    cnt_ge_4t: u32,
    single_action_fast: Option<u16>,
}

impl MacroSearchSession {
    pub fn new(state: GameState, net: &HarmoniesNet, cfg: MacroSearchConfig, seed: u64) -> Self {
        Self::new_with_scratch(state, net, cfg, seed, net.make_scratch())
    }

    pub fn new_with_scratch(
        state: GameState,
        net: &HarmoniesNet,
        cfg: MacroSearchConfig,
        seed: u64,
        scratch: NnScratch,
    ) -> Self {
        let est_nodes = ((cfg.eval_budget as usize) / 4).clamp(64, 8192);
        let est_edges = (est_nodes * (cfg.k_int_d1.max(4) as usize)).clamp(128, 32768);
        let max_beam_cap = (cfg.w_root.max(cfg.w_int_d1).max(cfg.w_int_deep) as usize).max(16) + 8;
        let cache_cap = if cfg.eval_budget >= 2000 { 8192 } else { 2048 };
        let mut sess = Self {
            root_state: state,
            cfg,
            nodes: Vec::with_capacity(est_nodes),
            edges: Vec::with_capacity(est_edges),
            dec_cache: DecCache::with_cap(cache_cap),
            aft_cache: AftCache::with_cap(cache_cap),
            node_tt: BeamDedupTable::new(),
            crn_table: CrnRefillTable::zeroed(),
            scratch,
            beam_batch: None,
            obs: ObsV1::zeroed(),
            out: NnOutput::zeroed(),
            rng: Rng::new(seed ^ 0x9E37_79B9_7F4A_7C15),
            beam_cur: Vec::with_capacity(max_beam_cap),
            beam_next: Vec::with_capacity(max_beam_cap),
            beam_candidates: Vec::with_capacity(max_beam_cap * 16),
            completed: Vec::with_capacity((cfg.k_root as usize).max(32) * 3),
            beam_dedup: BeamDedupTable::new(),
            comp_dedup: BeamDedupTable::new(),
            step_items: Vec::with_capacity(NUM_ACTIONS),
            root_dag_entries: Vec::with_capacity(ROOT_DAG_CAP),
            root_dag_index: BeamDedupTable::new(),
            dag_state_head: BeamDedupTable::new(),
            dag_edge_stats: Vec::with_capacity(MAX_MACRO_SEQ * (cfg.k_root as usize).max(32)),
            dag_indexed: false,
            path: Vec::with_capacity(32),
            root_v: [0.0; MAX_PLAYERS],
            root_v_win: [0.0; MAX_PLAYERS],
            root_margins: [0.0; MAX_PLAYERS],
            root_margins_set: false,
            root_expanded: false,
            root_gumbel_applied: false,
            nn_evals: 0,
            sims_done: 0,
            sum_sim_turns: 0,
            max_turn_depth: 0,
            cnt_ge_2t: 0,
            cnt_ge_3t: 0,
            cnt_ge_4t: 0,
            single_action_fast: None,
        };
        sess.init_root(state, None, net, seed);
        sess
    }

    pub fn reset_to(
        &mut self,
        state: GameState,
        root_obs: Option<&ObsV1>,
        net: &HarmoniesNet,
        seed: u64,
    ) {
        self.init_root(state, root_obs, net, seed);
    }

    pub fn reset_to_with_cfg(
        &mut self,
        state: GameState,
        cfg: MacroSearchConfig,
        net: &HarmoniesNet,
        seed: u64,
    ) {
        self.cfg = cfg;
        self.init_root(state, None, net, seed);
    }

    fn init_root(
        &mut self,
        state: GameState,
        root_obs: Option<&ObsV1>,
        _net: &HarmoniesNet,
        seed: u64,
    ) {
        self.root_state = state;
        self.nodes.clear();
        self.edges.clear();
        self.dec_cache.clear();
        self.aft_cache.clear();
        self.node_tt.clear();
        self.root_dag_entries.clear();
        self.root_dag_index.clear();
        self.dag_state_head.clear();
        self.dag_edge_stats.clear();
        self.dag_indexed = false;
        self.path.clear();
        self.rng = Rng::new(seed ^ 0x9E37_79B9_7F4A_7C15);
        self.root_v = [0.0; MAX_PLAYERS];
        self.root_v_win = [0.0; MAX_PLAYERS];
        self.root_margins = [0.0; MAX_PLAYERS];
        self.root_margins_set = false;
        self.root_expanded = false;
        self.root_gumbel_applied = false;
        self.nn_evals = 0;
        self.sims_done = 0;
        self.sum_sim_turns = 0;
        self.max_turn_depth = 0;
        self.cnt_ge_2t = 0;
        self.cnt_ge_3t = 0;
        self.cnt_ge_4t = 0;
        self.single_action_fast = None;

        if self.cfg.use_crn_refills {
            let mut crn_rng = Rng::new(seed ^ 0xD1B5_4A32_D192_ED03);
            self.crn_table.populate(&state, &mut crn_rng);
        }

        if state.phase == Phase::GameOver {
            let v_win = terminal_value_vec(&state);
            let sc = terminal_scores(&state);
            let u = self.utility_from_values(&v_win, &sc, state.config.num_players as usize);
            self.root_v = u;
            self.root_v_win = v_win;
            let mut root = MacroNode::new(state, 0);
            root.v_init = u;
            root.v_win_init = v_win;
            root.w_vec = u;
            root.w_win_vec = v_win;
            root.visits = 1;
            root.evaluated = true;
            root.expanded = true;
            self.nodes.push(root);
            self.root_expanded = true;
            return;
        }

        if state.phase == Phase::TurnPlay || state.phase == Phase::ChooseSpirit {
            let mask = state.canonical_actions();
            if mask.count() == 1 {
                self.single_action_fast = mask.iter().next();
                if let Some(obs) = root_obs {
                    self.obs = obs.clone();
                }
                return;
            }
        }

        let root = MacroNode::new(state, 0);
        self.nodes.push(root);
    }

    #[inline]
    fn utility_from_values(
        &self,
        v_win: &[f32; MAX_PLAYERS],
        scores: &[f32; MAX_PLAYERS],
        np: usize,
    ) -> [f32; MAX_PLAYERS] {
        score_lead_utility(
            v_win,
            scores,
            &self.root_margins,
            np,
            self.cfg.win_weight,
            self.cfg.score_static_weight,
            self.cfg.score_static_scale,
            self.cfg.score_dyn_weight,
            self.cfg.score_dyn_scale,
            self.cfg.score_abs_weight,
        )
    }

    #[inline]
    fn terminal_pair(&self, state: &GameState) -> ([f32; MAX_PLAYERS], [f32; MAX_PLAYERS]) {
        let v_win = terminal_value_vec(state);
        if !self.cfg.uses_score_utility() || state.config.num_players <= 1 {
            return (v_win, v_win);
        }
        let sc = terminal_scores(state);
        let u = self.utility_from_values(&v_win, &sc, state.config.num_players as usize);
        (u, v_win)
    }

    #[inline]
    fn need_pmf_for(&self, state: &GameState) -> bool {
        state.config.num_players == 1 || self.cfg.uses_score_utility()
    }

    #[inline]
    pub fn arena_capacities(&self) -> (usize, usize, usize, usize) {
        (
            self.nodes.capacity(),
            self.edges.capacity(),
            self.beam_candidates.capacity(),
            self.root_dag_entries.capacity(),
        )
    }

    #[inline]
    pub fn nn_evals(&self) -> u32 {
        self.nn_evals
    }

    #[inline]
    pub fn sims_done(&self) -> u32 {
        self.sims_done
    }

    #[inline]
    async fn eval_decision_cached(
        &mut self,
        state: &GameState,
        net: &impl MacroEvaluator,
        record_root_dag: bool,
    ) -> ([f32; MAX_PLAYERS], [f32; MAX_PLAYERS], [f32; NUM_ACTIONS]) {
        let (h1, h2) = state.obs_hash_128();
        let np = state.config.num_players as usize;
        let need_pmf = self.need_pmf_for(state);
        if let Some(e) = self.dec_cache.get(h1, h2) {
            let v_win = e.v_win;
            let sc = e.scores;
            let l = e.logits;
            if record_root_dag && !self.root_margins_set && need_pmf && np >= 2 {
                self.root_margins = compute_margin_vec(&sc, np);
                self.root_margins_set = true;
            }
            let u = self.utility_from_values(&v_win, &sc, np);
            if record_root_dag && self.root_dag_index.get(h1, h2).is_none() {
                if self.root_dag_entries.len() < ROOT_DAG_CAP {
                    let idx = self.root_dag_entries.len() as u32;
                    self.root_dag_entries.push(RootDagEntry {
                        v_dec: u,
                        v_win_dec: v_win,
                        logits: l,
                    });
                    let _ = self.root_dag_index.insert(h1, h2, idx);
                }
            }
            return (u, v_win, l);
        }

        encode_obs_into_version(state, true, false, net.network().obs_version(), &mut self.obs);
        net.evaluate(
            &self.obs,
            EvalMode::Decision { need_pmf },
            &mut self.scratch,
            &mut self.out,
        )
        .await;
        self.nn_evals += 1;
        let v_win = eval_value_vec(state, &self.out, false);
        let sc = if need_pmf && np >= 2 {
            eval_expected_scores(state, &self.out, false)
        } else {
            [0.0; MAX_PLAYERS]
        };
        if record_root_dag && !self.root_margins_set && need_pmf && np >= 2 {
            self.root_margins = compute_margin_vec(&sc, np);
            self.root_margins_set = true;
        }
        let u = self.utility_from_values(&v_win, &sc, np);
        let l = self.out.policy_logits;
        self.dec_cache.put(h1, h2, v_win, sc, &l);

        if record_root_dag && self.root_dag_index.get(h1, h2).is_none() {
            if self.root_dag_entries.len() < ROOT_DAG_CAP {
                let idx = self.root_dag_entries.len() as u32;
                self.root_dag_entries.push(RootDagEntry {
                    v_dec: u,
                    v_win_dec: v_win,
                    logits: l,
                });
                let _ = self.root_dag_index.insert(h1, h2, idx);
            }
        }
        (u, v_win, l)
    }

    #[inline]
    async fn eval_afterstate_cached(
        &mut self,
        state: &GameState,
        net: &impl MacroEvaluator,
    ) -> ([f32; MAX_PLAYERS], [f32; MAX_PLAYERS]) {
        let (h1, h2) = state.obs_hash_128();
        let np = state.config.num_players as usize;
        if let Some((v_win, sc)) = self.aft_cache.get(h1, h2) {
            let u = self.utility_from_values(&v_win, &sc, np);
            return (u, v_win);
        }
        let need_pmf = self.need_pmf_for(state);
        encode_obs_into_version(state, true, true, net.network().obs_version(), &mut self.obs);
        net.evaluate(
            &self.obs,
            EvalMode::Afterstate { need_pmf },
            &mut self.scratch,
            &mut self.out,
        )
        .await;
        self.nn_evals += 1;
        let v_win = eval_value_vec(state, &self.out, true);
        let sc = if need_pmf && np >= 2 {
            eval_expected_scores(state, &self.out, true)
        } else {
            [0.0; MAX_PLAYERS]
        };
        self.aft_cache.put(h1, h2, v_win, sc);
        let u = self.utility_from_values(&v_win, &sc, np);
        (u, v_win)
    }

    #[inline]
    fn softmax_masked(&mut self, mask: &ActionMask, logits: &[f32; NUM_ACTIONS]) -> f32 {
        self.step_items.clear();
        let mut max_l = f32::NEG_INFINITY;
        for a in mask.iter() {
            let l = logits[a as usize];
            if l > max_l {
                max_l = l;
            }
            self.step_items.push((a, l));
        }
        if self.step_items.is_empty() {
            return 0.0;
        }
        let mut sum = 0.0f32;
        for item in &mut self.step_items {
            let p = (item.1 - max_l).exp();
            item.1 = p;
            sum += p;
        }
        let inv = if sum > 0.0 && sum.is_finite() {
            1.0 / sum
        } else {
            1.0 / (self.step_items.len() as f32)
        };
        let mut top_p = 0.0f32;
        for item in &mut self.step_items {
            item.1 *= inv;
            if item.1 > top_p {
                top_p = item.1;
            }
        }
        self.step_items
            .sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        top_p
    }

    fn collapse_forced_steps(mut state: GameState, mut seq: MacroSeq) -> (GameState, MacroSeq) {
        while state.phase == Phase::TurnPlay && (seq.len as usize) < MAX_MACRO_SEQ {
            let mask = state.canonical_actions();
            if mask.count() != 1 {
                break;
            }
            if let Some(sole) = mask.iter().next() {
                state.apply_action(sole);
                seq.push(sole);
            } else {
                break;
            }
        }
        (state, seq)
    }

    async fn expand_choose_spirit(&mut self, node_idx: u32, net: &impl MacroEvaluator, is_root: bool) {
        let state = self.nodes[node_idx as usize].state;
        let mask = state.canonical_actions();
        let (v, v_win, logits) = self.eval_decision_cached(&state, net, is_root).await;
        let _ = self.softmax_masked(&mask, &logits);

        let edge_start = self.edges.len() as u32;
        let mut edge_len = 0u16;
        for &(a, p) in &self.step_items {
            let mut seq = MacroSeq::new();
            seq.push(a);
            self.edges.push(MacroEdge {
                seq,
                log_p: p.max(1e-12).ln(),
                prior: p,
                child: UNMATERIALIZED,
                visits: 0,
                w_vec: [0.0; MAX_PLAYERS],
                w_win_vec: [0.0; MAX_PLAYERS],
            });
            edge_len += 1;
        }
        let node = &mut self.nodes[node_idx as usize];
        node.edge_start = edge_start;
        node.edge_len = edge_len;
        node.v_init = v;
        node.v_win_init = v_win;
        if node.visits == 0 {
            node.visits = 1;
            node.w_vec = v;
            node.w_win_vec = v_win;
        }
        node.evaluated = true;
        node.expanded = true;
        if is_root {
            self.root_v = v;
            self.root_v_win = v_win;
            self.root_expanded = true;
        }
    }

    // Stop at a cache-set collision so insertion order and budget stay deterministic.
    fn prefetch_ply(&mut self, start: usize, net: &HarmoniesNet) -> usize {
        let set_mask = self.dec_cache.set_mask();
        let mut keys = [(0u64, 0u64); 4];
        let mut n = 0;
        for item in self.beam_cur.iter().skip(start).take(4) {
            let key = item.state.obs_hash_128();
            if item.seq.len as usize >= MAX_MACRO_SEQ
                || self.dec_cache.get(key.0, key.1).is_some()
                || keys[..n].iter().any(|k| ((k.0 ^ key.0) as usize & set_mask) == 0)
                || item.state.canonical_actions().count() == 0
            {
                break;
            }
            keys[n] = key;
            n += 1;
        }
        if n < 2 {
            return start + 1;
        }
        let need_pmf = self.need_pmf_for(&self.beam_cur[start].state);
        let batch = self.beam_batch.get_or_insert_with(|| BeamBatch::new(net.config()));
        let items = &self.beam_cur[start..start + n];
        for (item, obs) in items.iter().zip(&mut batch.obs) {
            encode_obs_into_version(&item.state, true, false, net.obs_version(), obs);
        }
        net.beam_decisions(batch, n, need_pmf);
        let np = items[0].state.config.num_players as usize;
        for (i, item) in items.iter().enumerate() {
            let (h1, h2) = keys[i];
            let v_win = eval_value_vec(&item.state, &batch.out[i], false);
            let sc = if need_pmf && np >= 2 {
                eval_expected_scores(&item.state, &batch.out[i], false)
            } else {
                [0.0; MAX_PLAYERS]
            };
            self.dec_cache.put(h1, h2, v_win, sc, &batch.out[i].policy_logits);
        }
        self.nn_evals += n as u32;
        start + n
    }

    #[inline]
    fn record_completed_turn(&mut self, end_state: &GameState, seq: MacroSeq, lp: f32) {
        let (h1, h2) = end_state.obs_hash_128();
        let alpha = self.cfg.beam_len_alpha;
        if let Some(slot) = self.comp_dedup.get(h1, h2) {
            let existing = &mut self.completed[slot as usize];
            existing.log_p = logsumexp(existing.log_p, lp);
            if lp > existing.best_seq_lp {
                existing.best_seq_lp = lp;
                existing.seq = seq;
            }
            existing.rank_score = beam_rank_score(existing.log_p, existing.seq.len, alpha);
        } else {
            let idx = self.completed.len() as u32;
            self.completed.push(CompletedItem {
                seq,
                log_p: lp,
                best_seq_lp: lp,
                rank_score: beam_rank_score(lp, seq.len, alpha),
            });
            let _ = self.comp_dedup.insert(h1, h2, idx);
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_turn_beam(
        &mut self,
        start_state: GameState,
        width: usize,
        max_k: usize,
        conf_prune: f32,
        stratify_holes_ply1: u8,
        is_root: bool,
        net: &impl MacroEvaluator,
    ) -> ([f32; MAX_PLAYERS], [f32; MAX_PLAYERS]) {
        self.beam_cur.clear();
        self.beam_next.clear();
        self.beam_candidates.clear();
        self.completed.clear();
        self.comp_dedup.clear();

        let (start_st, start_seq) = Self::collapse_forced_steps(start_state, MacroSeq::new());
        if start_st.phase != Phase::TurnPlay {
            let pair = if start_st.phase == Phase::GameOver {
                self.terminal_pair(&start_st)
            } else {
                self.eval_afterstate_cached(&start_st, net).await
            };
            self.completed.push(CompletedItem {
                seq: start_seq,
                log_p: 0.0,
                best_seq_lp: 0.0,
                rank_score: 0.0,
            });
            return pair;
        }

        let (root_v, root_v_win, _) = self.eval_decision_cached(&start_st, net, is_root).await;

        // Exact deterministic endgame solver on guaranteed final turns.
        if self.cfg.use_endgame_solver && is_final_hero_turn(&start_st) {
            let after_turns = turns_after_hero(&start_st);
            let want_k = if after_turns == 0 && !self.cfg.add_gumbel_noise {
                1usize
            } else if after_turns == 0 {
                max_k.min(8)
            } else {
                max_k
            };
            let max_nodes = if is_root { 1536 } else { 384 };
            let exact = solve_final_turn(&start_st, want_k, max_nodes, false);
            if !exact.is_empty() {
                let best_tot = exact[0].total as f32;
                for et in &exact {
                    let mut full_seq = start_seq;
                    let mut ok = true;
                    for &a in et.seq.as_slice() {
                        if !full_seq.push(a) {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        continue;
                    }
                    let diff = (et.total as f32 - best_tot) + 0.05 * (et.cubes as f32);
                    let lp = (diff * 0.4).min(0.0);
                    self.record_completed_turn(&et.end_state, full_seq, lp);
                }
                if !self.completed.is_empty() {
                    self.completed
                        .sort_unstable_by(|a, b| b.rank_score.total_cmp(&a.rank_score));
                    if self.completed.len() > max_k {
                        self.completed.truncate(max_k);
                    }
                    return (root_v, root_v_win);
                }
            }
        }

        self.beam_cur.push(BeamItem {
            state: start_st,
            seq: start_seq,
            log_p: 0.0,
            best_seq_lp: 0.0,
            first_hole: u16::MAX,
        });

        let mut ply = 0usize;
        while !self.beam_cur.is_empty() && ply < MAX_MACRO_SEQ {
            self.beam_candidates.clear();
            self.beam_dedup.clear();

            let mut prefetched = 0;
            for bi in 0..self.beam_cur.len() {
                if net.local() && bi == prefetched && self.beam_cur.len() - bi >= 2 {
                    prefetched = self.prefetch_ply(bi, net.network());
                }
                let item = self.beam_cur[bi];
                if (item.seq.len as usize) >= MAX_MACRO_SEQ {
                    continue;
                }
                let mask = item.state.canonical_actions();
                if mask.count() == 0 {
                    continue;
                }
                let (_, _, logits) = self.eval_decision_cached(&item.state, net, is_root).await;
                let top_p = self.softmax_masked(&mask, &logits);

                let branch_limit = if !is_root && top_p >= conf_prune {
                    1usize
                } else {
                    width.min(self.step_items.len())
                };

                for ci in 0..branch_limit {
                    let (a, p) = self.step_items[ci];
                    let step_lp = p.max(1e-12).ln();
                    let next_lp = item.log_p + step_lp;
                    let mut next_st = item.state;
                    next_st.apply_action(a);
                    let mut next_seq = item.seq;
                    next_seq.push(a);
                    let (next_st, next_seq) = Self::collapse_forced_steps(next_st, next_seq);

                    let first_hole = if item.first_hole != u16::MAX {
                        item.first_hole
                    } else if (a as usize) >= PICK_GROUP_BASE && (a as usize) < DRAFT_RIVER_BASE {
                        a
                    } else {
                        u16::MAX
                    };

                    if next_st.phase == Phase::AwaitingRefill || next_st.phase == Phase::GameOver {
                        self.record_completed_turn(&next_st, next_seq, next_lp);
                        continue;
                    }

                    // Inject exact 0-NN-eval post-placement cube burst (+ immediate-cube draft chain)
                    // so multi-cube turns are never dropped by beam truncation or length tax.
                    if self.cfg.inject_cube_burst
                        && next_st.picked_group
                        && next_st.hand_remaining() == 0
                        && item.state.hand_remaining() > 0
                    {
                        if let Some((burst_st, burst_seq)) =
                            best_cube_burst_completion(&next_st, next_seq, if is_root { 64 } else { 32 })
                        {
                            self.record_completed_turn(&burst_st, burst_seq, next_lp - 0.15);
                        }
                    }

                    if (next_seq.len as usize) >= MAX_MACRO_SEQ {
                        continue;
                    }

                    let (h1, h2) = next_st.obs_hash_128();
                    if let Some(slot) = self.beam_dedup.get(h1, h2) {
                        let existing = &mut self.beam_candidates[slot as usize];
                        existing.log_p = logsumexp(existing.log_p, next_lp);
                        if next_lp > existing.best_seq_lp {
                            existing.best_seq_lp = next_lp;
                            existing.seq = next_seq;
                            existing.first_hole = first_hole;
                        }
                    } else {
                        let idx = self.beam_candidates.len() as u32;
                        self.beam_candidates.push(BeamItem {
                            state: next_st,
                            seq: next_seq,
                            log_p: next_lp,
                            best_seq_lp: next_lp,
                            first_hole,
                        });
                        let _ = self.beam_dedup.insert(h1, h2, idx);
                    }
                }
            }

            if self.beam_candidates.is_empty() {
                break;
            }
            self.beam_candidates
                .sort_unstable_by(|a, b| b.log_p.total_cmp(&a.log_p));

            self.beam_next.clear();
            if is_root && ply == 0 && stratify_holes_ply1 > 0 && width >= 6 {
                let target_holes = stratify_holes_ply1 as usize;
                let mut seen_holes = [u16::MAX; 8];
                let mut seen_cnt = 0usize;
                for &cand in &self.beam_candidates {
                    if self.beam_next.len() >= width || seen_cnt >= target_holes {
                        break;
                    }
                    if cand.first_hole == u16::MAX {
                        continue;
                    }
                    let mut already = false;
                    for &sh in &seen_holes[..seen_cnt] {
                        if sh == cand.first_hole {
                            already = true;
                            break;
                        }
                    }
                    if !already {
                        seen_holes[seen_cnt] = cand.first_hole;
                        seen_cnt += 1;
                        self.beam_next.push(cand);
                    }
                }
                for &cand in &self.beam_candidates {
                    if self.beam_next.len() >= width {
                        break;
                    }
                    let dup = self
                        .beam_next
                        .iter()
                        .any(|x| x.seq == cand.seq);
                    if !dup {
                        self.beam_next.push(cand);
                    }
                }
                self.beam_next
                    .sort_unstable_by(|a, b| b.log_p.total_cmp(&a.log_p));
            } else {
                let keep = width.min(self.beam_candidates.len());
                self.beam_next.extend_from_slice(&self.beam_candidates[..keep]);
            }

            core::mem::swap(&mut self.beam_cur, &mut self.beam_next);
            ply += 1;
        }

        // At root, if hero is last in round order and can close immediately, also inject top exact
        // closing turns so PUCT can compare exact immediate-close vs extending the game.
        if is_root && self.cfg.use_endgame_solver && can_close_immediately_as_last_seat(&start_st) {
            let closers = solve_final_turn(&start_st, 4, 768, true);
            let best_lp = self
                .completed
                .iter()
                .map(|c| c.log_p)
                .fold(f32::NEG_INFINITY, f32::max)
                .max(-3.0);
            for (rank, et) in closers.iter().enumerate() {
                let mut full_seq = start_seq;
                let mut ok = true;
                for &a in et.seq.as_slice() {
                    if !full_seq.push(a) {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    self.record_completed_turn(&et.end_state, full_seq, best_lp - 0.5 - 0.25 * (rank as f32));
                }
            }
        }

        // Fallback if beam hit MAX_MACRO_SEQ without completing any turn
        if self.completed.is_empty() && !self.beam_cur.is_empty() {
            let item = self.beam_cur[0];
            self.completed.push(CompletedItem {
                seq: item.seq,
                log_p: item.log_p,
                best_seq_lp: item.best_seq_lp,
                rank_score: beam_rank_score(item.log_p, item.seq.len, self.cfg.beam_len_alpha),
            });
        }

        self.completed
            .sort_unstable_by(|a, b| b.rank_score.total_cmp(&a.rank_score));

        // Optional V_after reranking at root: evaluate top 2*max_k (cached in AftCache -> 0 waste!)
        // and keep the best max_k by blended policy + afterstate utility.
        if is_root
            && self.cfg.root_v_rerank_beta > 0.0
            && self.completed.len() > max_k
            && self.nn_evals + (max_k as u32 * 2) < self.cfg.eval_budget
        {
            let pool_len = self.completed.len().min(max_k * 2);
            self.completed.truncate(pool_len);
            let ap = start_state.active_player as usize;
            let tau = self.cfg.tau_macro.max(1e-3);
            let beta = self.cfg.root_v_rerank_beta;
            for i in 0..pool_len {
                let seq = self.completed[i].seq;
                let mut end_st = start_state;
                for &a in seq.as_slice() {
                    end_st.apply_action(a);
                }
                let (u, _) = if end_st.phase == Phase::GameOver {
                    self.terminal_pair(&end_st)
                } else if end_st.phase == Phase::AwaitingRefill {
                    self.eval_afterstate_cached(&end_st, net).await
                } else {
                    (root_v, root_v_win)
                };
                self.completed[i].rank_score = self.completed[i].rank_score / tau + beta * u[ap];
            }
            self.completed
                .sort_unstable_by(|a, b| b.rank_score.total_cmp(&a.rank_score));
        }

        if self.completed.len() > max_k {
            self.completed.truncate(max_k);
        }
        (root_v, root_v_win)
    }

    fn commit_edges_to_node(
        &mut self,
        node_idx: u32,
        v_init: [f32; MAX_PLAYERS],
        v_win_init: [f32; MAX_PLAYERS],
        is_root: bool,
    ) {
        let tau = self.cfg.tau_macro.max(1e-3);
        let alpha = self.cfg.beam_len_alpha;
        let mut max_lp = f32::NEG_INFINITY;
        for c in &self.completed {
            let s = beam_rank_score(c.log_p, c.seq.len, alpha) / tau;
            if s > max_lp {
                max_lp = s;
            }
        }
        let mut sum = 0.0f32;
        for c in &self.completed {
            let s = beam_rank_score(c.log_p, c.seq.len, alpha) / tau;
            sum += (s - max_lp).exp();
        }
        let inv = if sum > 0.0 && sum.is_finite() {
            1.0 / sum
        } else {
            1.0 / (self.completed.len().max(1) as f32)
        };

        let edge_start = self.edges.len() as u32;
        let edge_len = self.completed.len() as u16;
        for c in &self.completed {
            let s = beam_rank_score(c.log_p, c.seq.len, alpha) / tau;
            let prior = (s - max_lp).exp() * inv;
            self.edges.push(MacroEdge {
                seq: c.seq,
                log_p: beam_rank_score(c.log_p, c.seq.len, alpha),
                prior,
                child: UNMATERIALIZED,
                visits: 0,
                w_vec: [0.0; MAX_PLAYERS],
                w_win_vec: [0.0; MAX_PLAYERS],
            });
        }

        if is_root && self.cfg.add_gumbel_noise && !self.root_gumbel_applied && edge_len > 1 {
            let start = edge_start as usize;
            let end = start + edge_len as usize;
            if self.cfg.use_dirichlet_noise {
                let dir_alpha = (10.0 / (edge_len as f32)).clamp(0.15, 1.5);
                let mut noise = [0.0f32; 64];
                let n_clamped = (edge_len as usize).min(64);
                let mut n_sum = 0.0f32;
                for item in noise.iter_mut().take(n_clamped) {
                    let g = sample_gamma_unit(dir_alpha, &mut self.rng);
                    *item = g;
                    n_sum += g;
                }
                if n_sum > 0.0 && n_sum.is_finite() {
                    let inv_n = 1.0 / n_sum;
                    for i in 0..n_clamped {
                        self.edges[start + i].prior =
                            0.75 * self.edges[start + i].prior + 0.25 * (noise[i] * inv_n);
                    }
                }
            } else {
                let mut g_max = f32::NEG_INFINITY;
                for i in start..end {
                    let g = sample_gumbel(&mut self.rng);
                    let s = self.edges[i].prior.max(1e-12).ln() + g;
                    self.edges[i].prior = s;
                    if s > g_max {
                        g_max = s;
                    }
                }
                let mut g_sum = 0.0f32;
                for i in start..end {
                    let p = (self.edges[i].prior - g_max).exp();
                    self.edges[i].prior = p;
                    g_sum += p;
                }
                if g_sum > 0.0 && g_sum.is_finite() {
                    let inv_g = 1.0 / g_sum;
                    for i in start..end {
                        self.edges[i].prior *= inv_g;
                    }
                }
            }
            self.root_gumbel_applied = true;
        }

        let node = &mut self.nodes[node_idx as usize];
        node.edge_start = edge_start;
        node.edge_len = edge_len;
        node.v_init = v_init;
        node.v_win_init = v_win_init;
        if node.visits == 0 {
            node.visits = 1;
            node.w_vec = v_init;
            node.w_win_vec = v_win_init;
        }
        node.evaluated = true;
        node.expanded = true;
        if is_root {
            self.root_v = v_init;
            self.root_v_win = v_win_init;
            self.root_expanded = true;
        }
    }

    async fn expand_root(&mut self, net: &impl MacroEvaluator) {
        if self.root_expanded || self.nodes.is_empty() {
            return;
        }
        let kind = self.nodes[0].kind;
        match kind {
            MacroNodeKind::Terminal => {
                let (v, v_win) = self.terminal_pair(&self.nodes[0].state);
                self.nodes[0].v_init = v;
                self.nodes[0].v_win_init = v_win;
                self.nodes[0].w_vec = v;
                self.nodes[0].w_win_vec = v_win;
                self.nodes[0].visits = 1;
                self.nodes[0].evaluated = true;
                self.nodes[0].expanded = true;
                self.root_v = v;
                self.root_v_win = v_win;
                self.root_expanded = true;
            }
            MacroNodeKind::ChooseSpirit => {
                self.expand_choose_spirit(0, net, true).await;
            }
            MacroNodeKind::TurnStart => {
                let st = self.nodes[0].state;
                let (w, k) = if st.config.num_players >= 3 {
                    (
                        (self.cfg.w_root as usize).max(10),
                        (self.cfg.k_root as usize).max(24),
                    )
                } else {
                    (
                        (self.cfg.w_root as usize).max(1),
                        (self.cfg.k_root as usize).max(1),
                    )
                };
                let strat = self.cfg.stratify_holes_ply1;
                let (root_v, root_v_win) = self.run_turn_beam(st, w, k, 1.1, strat, true, net).await;
                self.commit_edges_to_node(0, root_v, root_v_win, true);
            }
            MacroNodeKind::RefillChance => {
                let st = self.nodes[0].state;
                let (v, v_win) = self.eval_afterstate_cached(&st, net).await;
                self.nodes[0].v_init = v;
                self.nodes[0].v_win_init = v_win;
                self.nodes[0].w_vec = v;
                self.nodes[0].w_win_vec = v_win;
                self.nodes[0].visits = 1;
                self.nodes[0].evaluated = true;
                self.nodes[0].expanded = true;
                self.root_v = v;
                self.root_v_win = v_win;
                self.root_expanded = true;
            }
        }
    }

    fn select_edge_puct(&self, node_idx: u32) -> u32 {
        let node = &self.nodes[node_idx as usize];
        let start = node.edge_start as usize;
        let end = start + node.edge_len as usize;
        let ap = node.state.active_player as usize;
        let sqrt_n = (node.visits.max(1) as f32).sqrt();
        let parent_q = if node.visits > 0 {
            node.w_vec[ap] / (node.visits as f32)
        } else {
            node.v_init[ap]
        };
        let fpu_red = if node_idx == 0 {
            self.cfg.fpu_reduction_root
        } else {
            self.cfg.fpu_reduction_int
        };
        let fpu_q = if fpu_red > 0.0 {
            let mut explored_p = 0.0f32;
            for ei in start..end {
                if self.edges[ei].visits > 0 {
                    explored_p += self.edges[ei].prior;
                }
            }
            parent_q - fpu_red * explored_p.clamp(0.0, 1.0).sqrt()
        } else {
            parent_q
        };
        let c_puct = self.cfg.c_puct;

        let mut best_idx = start;
        let mut best_score = f32::NEG_INFINITY;
        for ei in start..end {
            let e = &self.edges[ei];
            let q = if e.visits > 0 {
                e.w_vec[ap] / (e.visits as f32)
            } else {
                fpu_q
            };
            let u = c_puct * e.prior * sqrt_n / (1.0 + e.visits as f32);
            let s = q + u;
            if s > best_score {
                best_score = s;
                best_idx = ei;
            }
        }
        best_idx as u32
    }

    fn materialize_edge_child(&mut self, parent_idx: u32, edge_idx: u32) -> u32 {
        let existing = self.edges[edge_idx as usize].child;
        if existing != UNMATERIALIZED {
            return existing;
        }
        let mut st = self.nodes[parent_idx as usize].state;
        let parent_kind = self.nodes[parent_idx as usize].kind;
        let parent_depth = self.nodes[parent_idx as usize].depth_turns;
        let seq = self.edges[edge_idx as usize].seq;
        for &a in seq.as_slice() {
            st.apply_action(a);
        }
        let child_depth = if parent_kind == MacroNodeKind::TurnStart {
            parent_depth.saturating_add(1)
        } else {
            parent_depth
        };
        if self.cfg.use_transpositions && st.phase == Phase::AwaitingRefill {
            let (h1, h2) = st.obs_hash_128();
            let d_salt = (child_depth as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            if let Some(tt_idx) = self.node_tt.get(h1 ^ d_salt, h2) {
                self.edges[edge_idx as usize].child = tt_idx;
                return tt_idx;
            }
            let child_idx = self.nodes.len() as u32;
            self.nodes.push(MacroNode::new(st, child_depth));
            let _ = self.node_tt.insert(h1 ^ d_salt, h2, child_idx);
            self.edges[edge_idx as usize].child = child_idx;
            return child_idx;
        }
        let child_idx = self.nodes.len() as u32;
        self.nodes.push(MacroNode::new(st, child_depth));
        self.edges[edge_idx as usize].child = child_idx;
        child_idx
    }

    fn backprop(&mut self, leaf_u: [f32; MAX_PLAYERS], leaf_win: [f32; MAX_PLAYERS]) {
        for p in &self.path {
            let node = &mut self.nodes[p.node_idx as usize];
            node.visits += 1;
            for seat in 0..MAX_PLAYERS {
                node.w_vec[seat] += leaf_u[seat];
                node.w_win_vec[seat] += leaf_win[seat];
            }
            if p.edge_idx != NO_EDGE {
                let edge = &mut self.edges[p.edge_idx as usize];
                edge.visits += 1;
                for seat in 0..MAX_PLAYERS {
                    edge.w_vec[seat] += leaf_u[seat];
                    edge.w_win_vec[seat] += leaf_win[seat];
                }
            }
        }
    }

    async fn run_one_sim(&mut self, net: &impl MacroEvaluator) {
        self.path.clear();
        let mut cur = 0u32;
        let mut turn_depth = 0u8;

        let (leaf_u, leaf_win) = loop {
            turn_depth = turn_depth.max(self.nodes[cur as usize].depth_turns);
            let kind = self.nodes[cur as usize].kind;
            match kind {
                MacroNodeKind::Terminal => {
                    if !self.nodes[cur as usize].evaluated {
                        let (u, w) = self.terminal_pair(&self.nodes[cur as usize].state);
                        self.nodes[cur as usize].v_init = u;
                        self.nodes[cur as usize].v_win_init = w;
                        self.nodes[cur as usize].evaluated = true;
                        self.nodes[cur as usize].expanded = true;
                    }
                    self.path.push(PathEntry {
                        node_idx: cur,
                        edge_idx: NO_EDGE,
                    });
                    break (
                        self.nodes[cur as usize].v_init,
                        self.nodes[cur as usize].v_win_init,
                    );
                }
                MacroNodeKind::RefillChance => {
                    if !self.nodes[cur as usize].evaluated {
                        let st = self.nodes[cur as usize].state;
                        let (u, w) = self.eval_afterstate_cached(&st, net).await;
                        self.nodes[cur as usize].v_init = u;
                        self.nodes[cur as usize].v_win_init = w;
                        self.nodes[cur as usize].evaluated = true;
                        self.path.push(PathEntry {
                            node_idx: cur,
                            edge_idx: NO_EDGE,
                        });
                        break (u, w);
                    }

                    let visits = self.nodes[cur as usize].visits;
                    let max_refill = if self.root_state.config.num_players >= 3 {
                        self.cfg.max_refill_children.max(3)
                    } else {
                        self.cfg.max_refill_children
                    };
                    let k_allowed = refill_k_allowed(
                        visits,
                        max_refill,
                        self.cfg.refill_pw_c,
                        self.cfg.refill_pw_alpha,
                    )
                    .max(1);
                    let refill_len = self.nodes[cur as usize].refill_len as usize;

                    self.path.push(PathEntry {
                        node_idx: cur,
                        edge_idx: NO_EDGE,
                    });

                    if refill_len < k_allowed {
                        let mut st = self.nodes[cur as usize].state;
                        let depth = self.nodes[cur as usize].depth_turns;
                        if self.cfg.use_crn_refills
                            && (depth as usize) < CRN_MAX_DEPTH
                            && refill_len < MAX_REFILL_CHILDREN
                        {
                            let d = depth as usize;
                            let tok_ord = self.crn_table.tokens[d][refill_len];
                            let card_ord = self.crn_table.cards[d][refill_len];
                            let sanc_ord = self.crn_table.sancs[d][refill_len];
                            st.apply_crn_refill(&tok_ord, &card_ord, &sanc_ord, &mut self.rng);
                        } else {
                            st.apply_refill(&mut self.rng);
                        }
                        let child_idx = self.nodes.len() as u32;
                        self.nodes.push(MacroNode::new(st, depth));
                        let node = &mut self.nodes[cur as usize];
                        node.refill_children[refill_len] = child_idx;
                        node.refill_len = (refill_len + 1) as u8;
                        cur = child_idx;
                    } else {
                        let slot = self.rng.gen_range(refill_len);
                        cur = self.nodes[cur as usize].refill_children[slot];
                    }
                }
                MacroNodeKind::ChooseSpirit => {
                    if !self.nodes[cur as usize].expanded {
                        self.expand_choose_spirit(cur, net, false).await;
                        self.path.push(PathEntry {
                            node_idx: cur,
                            edge_idx: NO_EDGE,
                        });
                        break (
                            self.nodes[cur as usize].v_init,
                            self.nodes[cur as usize].v_win_init,
                        );
                    }
                    if self.nodes[cur as usize].edge_len == 0 {
                        self.path.push(PathEntry {
                            node_idx: cur,
                            edge_idx: NO_EDGE,
                        });
                        break (
                            self.nodes[cur as usize].v_init,
                            self.nodes[cur as usize].v_win_init,
                        );
                    }
                    let ei = self.select_edge_puct(cur);
                    self.path.push(PathEntry {
                        node_idx: cur,
                        edge_idx: ei,
                    });
                    cur = self.materialize_edge_child(cur, ei);
                }
                MacroNodeKind::TurnStart => {
                    // Exact internal terminal shortcut: final player in final round needs 0 NN evals!
                    if cur != 0
                        && self.cfg.use_endgame_solver
                        && !self.nodes[cur as usize].evaluated
                        && is_final_hero_turn(&self.nodes[cur as usize].state)
                        && turns_after_hero(&self.nodes[cur as usize].state) == 0
                    {
                        let st = self.nodes[cur as usize].state;
                        let exact = solve_final_turn(&st, 1, 384, false);
                        if let Some(et) = exact.first() {
                            let mut term = et.end_state;
                            if term.phase == Phase::AwaitingRefill {
                                term.apply_refill(&mut self.rng);
                            }
                            let (u, w) = self.terminal_pair(&term);
                            self.nodes[cur as usize].v_init = u;
                            self.nodes[cur as usize].v_win_init = w;
                            self.nodes[cur as usize].evaluated = true;
                            self.nodes[cur as usize].expanded = true;
                            self.path.push(PathEntry {
                                node_idx: cur,
                                edge_idx: NO_EDGE,
                            });
                            break (u, w);
                        }
                    }

                    if !self.nodes[cur as usize].evaluated {
                        let st = self.nodes[cur as usize].state;
                        let (u, w, _) = self.eval_decision_cached(&st, net, false).await;
                        self.nodes[cur as usize].v_init = u;
                        self.nodes[cur as usize].v_win_init = w;
                        self.nodes[cur as usize].evaluated = true;
                        self.path.push(PathEntry {
                            node_idx: cur,
                            edge_idx: NO_EDGE,
                        });
                        break (u, w);
                    }
                    if !self.nodes[cur as usize].expanded {
                        let st = self.nodes[cur as usize].state;
                        let depth = self.nodes[cur as usize].depth_turns;
                        let (w, k, cp) = if self.root_state.config.num_players >= 3
                            && self.cfg.eval_budget <= 1000
                        {
                            (1usize, 1usize, self.cfg.conf_prune_deep)
                        } else if depth <= 1 {
                            (
                                (self.cfg.w_int_d1 as usize).max(1),
                                (self.cfg.k_int_d1 as usize).max(1),
                                self.cfg.conf_prune_d1,
                            )
                        } else {
                            (
                                (self.cfg.w_int_deep as usize).max(1),
                                (self.cfg.k_int_deep as usize).max(1),
                                self.cfg.conf_prune_deep,
                            )
                        };
                        let (v_init, v_win_init) =
                            self.run_turn_beam(st, w, k, cp, 0, false, net).await;
                        self.commit_edges_to_node(cur, v_init, v_win_init, false);
                    }
                    if self.nodes[cur as usize].edge_len == 0 {
                        self.path.push(PathEntry {
                            node_idx: cur,
                            edge_idx: NO_EDGE,
                        });
                        break (
                            self.nodes[cur as usize].v_init,
                            self.nodes[cur as usize].v_win_init,
                        );
                    }
                    let ei = self.select_edge_puct(cur);
                    self.path.push(PathEntry {
                        node_idx: cur,
                        edge_idx: ei,
                    });
                    cur = self.materialize_edge_child(cur, ei);
                }
            }
        };

        let sim_turns = (turn_depth.max(1)) as u32;
        self.sims_done += 1;
        self.sum_sim_turns += sim_turns as u64;
        if turn_depth > self.max_turn_depth {
            self.max_turn_depth = turn_depth;
        }
        if sim_turns >= 2 {
            self.cnt_ge_2t += 1;
        }
        if sim_turns >= 3 {
            self.cnt_ge_3t += 1;
        }
        if sim_turns >= 4 {
            self.cnt_ge_4t += 1;
        }
        self.backprop(leaf_u, leaf_win);
        self.dag_indexed = false;
    }

    /// Runs up to `max_evals` worth of search (or completes immediately if budget/sims cap reached).
    /// Returns `true` when finished.
    pub fn step_evals(&mut self, net: &HarmoniesNet, max_evals: u32) -> bool {
        run_local(self.step_with(net, max_evals))
    }

    pub async fn step_with(&mut self, net: &impl MacroEvaluator, max_evals: u32) -> bool {
        if self.single_action_fast.is_some()
            || self.nodes.is_empty()
            || self.nodes[0].kind == MacroNodeKind::Terminal
        {
            return true;
        }
        if !self.root_expanded {
            self.expand_root(net).await;
            if self.nn_evals >= self.cfg.eval_budget || self.sims_done >= self.cfg.max_sims {
                return true;
            }
        }
        if self.nodes[0].edge_len <= 1 {
            return true;
        }
        let target_evals = self
            .nn_evals
            .saturating_add(max_evals)
            .min(self.cfg.eval_budget);
        while self.nn_evals < target_evals && self.sims_done < self.cfg.max_sims {
            self.run_one_sim(net).await;
        }
        self.nn_evals >= self.cfg.eval_budget || self.sims_done >= self.cfg.max_sims
    }

    pub fn finish(&mut self, net: &HarmoniesNet) -> MacroSearchAdvice {
        let budget = self.cfg.eval_budget;
        let _ = self.step_evals(net, budget);
        self.snapshot_macro()
    }

    fn compute_root_completed_q(&self) -> (usize, f32, [f32; 64]) {
        let mut probs = [0.0f32; 64];
        let node = &self.nodes[0];
        let start = node.edge_start as usize;
        let len = (node.edge_len as usize).min(64);
        if len == 0 {
            return (0, 0.0, probs);
        }
        let ap = self.root_state.active_player as usize;
        let mut sum_n = 0u32;
        let mut sum_w = 0.0f32;
        for i in 0..len {
            let e = &self.edges[start + i];
            sum_n += e.visits;
            sum_w += e.w_vec[ap];
        }
        let v_mix = (node.v_init[ap] + sum_w) / (1.0 + sum_n as f32);
        let tau = self.cfg.tau_macro.max(1e-3);
        let c_scale = self.cfg.c_scale;

        let mut max_s = f32::NEG_INFINITY;
        let damp = self.cfg.c_scale_visit_damp;
        for i in 0..len {
            let e = &self.edges[start + i];
            let q = if e.visits > 0 {
                e.w_vec[ap] / (e.visits as f32)
            } else {
                v_mix
            };
            let cs = if damp > 0.0 {
                let n = e.visits as f32;
                c_scale * (n / (n + damp))
            } else {
                c_scale
            };
            let s = e.log_p / tau + cs * (q - v_mix);
            probs[i] = s;
            if s > max_s {
                max_s = s;
            }
        }
        let mut sum_p = 0.0f32;
        for i in 0..len {
            let p = (probs[i] - max_s).exp();
            probs[i] = p;
            sum_p += p;
        }
        if sum_p > 0.0 && sum_p.is_finite() {
            let inv = 1.0 / sum_p;
            for i in 0..len {
                probs[i] *= inv;
            }
        }

        let mut best_i = 0usize;
        let mut best_key = (0u32, f32::NEG_INFINITY, f32::NEG_INFINITY);
        for i in 0..len {
            let e = &self.edges[start + i];
            let q = if e.visits > 0 {
                e.w_vec[ap] / (e.visits as f32)
            } else {
                v_mix
            };
            let key = (e.visits, q, e.prior);
            if key.0 > best_key.0
                || (key.0 == best_key.0
                    && (key.1 > best_key.1 || (key.1 == best_key.1 && key.2 > best_key.2)))
            {
                best_key = key;
                best_i = i;
            }
        }
        (best_i, v_mix, probs)
    }

    pub fn snapshot_macro(&self) -> MacroSearchAdvice {
        if let Some(sole) = self.single_action_fast {
            let mut seq = MacroSeq::new();
            seq.push(sole);
            return MacroSearchAdvice {
                best_seq: seq,
                best_idx: 0,
                top_turns: vec![MacroTurnCandidate {
                    seq,
                    visits: 1,
                    prior: 1.0,
                    log_p: 0.0,
                    q_hero: self.root_v[self.root_state.active_player as usize],
                    v_after: 0.0,
                    improved_prob: 1.0,
                }],
                root_v: self.root_v,
                nn_evals: self.nn_evals,
                sims_done: self.sims_done,
                mean_sim_turns: 1.0,
                max_turn_depth: 1,
                frac_ge_2t: 0.0,
                frac_ge_3t: 0.0,
                frac_ge_4t: 0.0,
            };
        }

        if self.nodes.is_empty() || self.nodes[0].edge_len == 0 {
            return MacroSearchAdvice {
                best_seq: MacroSeq::new(),
                best_idx: 0,
                top_turns: Vec::new(),
                root_v: self.root_v,
                nn_evals: self.nn_evals,
                sims_done: self.sims_done,
                mean_sim_turns: 0.0,
                max_turn_depth: 0,
                frac_ge_2t: 0.0,
                frac_ge_3t: 0.0,
                frac_ge_4t: 0.0,
            };
        }

        let node = &self.nodes[0];
        let start = node.edge_start as usize;
        let len = node.edge_len as usize;
        let ap = self.root_state.active_player as usize;
        let (best_idx, v_mix, probs) = self.compute_root_completed_q();

        let mut top_turns = Vec::with_capacity(len);
        for i in 0..len {
            let e = &self.edges[start + i];
            let q_hero = if e.visits > 0 {
                e.w_vec[ap] / (e.visits as f32)
            } else {
                v_mix
            };
            let v_after = if e.child != UNMATERIALIZED && self.nodes[e.child as usize].evaluated {
                self.nodes[e.child as usize].v_init[ap]
            } else {
                q_hero
            };
            top_turns.push(MacroTurnCandidate {
                seq: e.seq,
                visits: e.visits,
                prior: e.prior,
                log_p: e.log_p,
                q_hero,
                v_after,
                improved_prob: if i < 64 { probs[i] } else { 0.0 },
            });
        }

        let root_v = if node.visits > 0 {
            let inv = 1.0 / (node.visits as f32);
            let mut rv = [0.0f32; MAX_PLAYERS];
            for s in 0..MAX_PLAYERS {
                rv[s] = node.w_win_vec[s] * inv;
            }
            rv
        } else {
            self.root_v_win
        };

        let sd = self.sims_done.max(1) as f32;
        MacroSearchAdvice {
            best_seq: self.edges[start + best_idx].seq,
            best_idx,
            top_turns,
            root_v,
            nn_evals: self.nn_evals,
            sims_done: self.sims_done,
            mean_sim_turns: (self.sum_sim_turns as f32) / sd,
            max_turn_depth: self.max_turn_depth,
            frac_ge_2t: (self.cnt_ge_2t as f32) / sd,
            frac_ge_3t: (self.cnt_ge_3t as f32) / sd,
            frac_ge_4t: (self.cnt_ge_4t as f32) / sd,
        }
    }

    fn ensure_dag_indexed(&mut self) {
        if self.dag_indexed || self.nodes.is_empty() {
            return;
        }
        self.dag_state_head.clear();
        self.dag_edge_stats.clear();

        let start = self.nodes[0].edge_start as usize;
        let len = self.nodes[0].edge_len as usize;
        for i in 0..len {
            let e = self.edges[start + i];
            if e.visits == 0 {
                continue;
            }
            let mut st = self.root_state;
            for &a in e.seq.as_slice() {
                if st.phase == Phase::TurnPlay || st.phase == Phase::ChooseSpirit {
                    let (h1, h2) = st.obs_hash_128();
                    if let Some(head_idx) = self.dag_state_head.get(h1, h2) {
                        let mut found = false;
                        let mut cur = head_idx;
                        while cur != NO_EDGE {
                            let s = &mut self.dag_edge_stats[cur as usize];
                            if s.action == a {
                                s.visits += e.visits;
                                for p in 0..MAX_PLAYERS {
                                    s.w_vec[p] += e.w_vec[p];
                                    s.w_win_vec[p] += e.w_win_vec[p];
                                }
                                found = true;
                                break;
                            }
                            cur = s.next;
                        }
                        if !found {
                            let new_idx = self.dag_edge_stats.len() as u32;
                            self.dag_edge_stats.push(DagEdgeStat {
                                action: a,
                                next: head_idx,
                                visits: e.visits,
                                w_vec: e.w_vec,
                                w_win_vec: e.w_win_vec,
                            });
                            let _ = self.dag_state_head.insert(h1, h2, new_idx);
                        }
                    } else {
                        let new_idx = self.dag_edge_stats.len() as u32;
                        self.dag_edge_stats.push(DagEdgeStat {
                            action: a,
                            next: NO_EDGE,
                            visits: e.visits,
                            w_vec: e.w_vec,
                            w_win_vec: e.w_win_vec,
                        });
                        let _ = self.dag_state_head.insert(h1, h2, new_idx);
                    }
                }
                st.apply_action(a);
            }
        }
        self.dag_indexed = true;
    }

    /// Computes Beam-DAG Completed-Q micro-step policy `pi_dag` (`[f32; NUM_ACTIONS]`) and
    /// player-relative backed-up multi-turn value `[f32; MAX_PLAYERS]` for any micro-state
    /// along the turn. Reuses cached `RootBeamDag` logits (`0` extra NN evals on beam states).
    pub fn marginalize_step(
        &mut self,
        step_state: &GameState,
        net: &HarmoniesNet,
    ) -> ([f32; NUM_ACTIONS], [f32; MAX_PLAYERS]) {
        run_local(self.marginalize_with(step_state, net))
    }

    pub async fn marginalize_with(
        &mut self,
        step_state: &GameState,
        net: &impl MacroEvaluator,
    ) -> ([f32; NUM_ACTIONS], [f32; MAX_PLAYERS]) {
        self.ensure_dag_indexed();
        let (h1, h2) = step_state.obs_hash_128();
        let (v_dec, v_win_dec, raw_logits) = if let Some(idx) = self.root_dag_index.get(h1, h2) {
            let e = &self.root_dag_entries[idx as usize];
            (e.v_dec, e.v_win_dec, e.logits)
        } else {
            self.eval_decision_cached(step_state, net, true).await
        };

        let ap = step_state.active_player as usize;
        let np = step_state.config.num_players as usize;
        let mask = step_state.canonical_actions();

        let mut n_a = [0u32; NUM_ACTIONS];
        let mut w_a = [0.0f32; NUM_ACTIONS];
        let mut total_n = 0u32;
        let mut total_w = 0.0f32;
        let mut total_w_win = [0.0f32; MAX_PLAYERS];

        if let Some(head_idx) = self.dag_state_head.get(h1, h2) {
            let mut cur = head_idx;
            while cur != NO_EDGE {
                let s = &self.dag_edge_stats[cur as usize];
                let ai = s.action as usize;
                if ai < NUM_ACTIONS && mask.contains(s.action) {
                    n_a[ai] += s.visits;
                    w_a[ai] += s.w_vec[ap];
                    total_n += s.visits;
                    total_w += s.w_vec[ap];
                    for p in 0..MAX_PLAYERS {
                        total_w_win[p] += s.w_win_vec[p];
                    }
                }
                cur = s.next;
            }
        }

        let denom = 1.0 + total_n as f32;
        let v_mix = (v_dec[ap] + total_w) / denom;
        let c_scale = self.cfg.c_scale;
        let damp = self.cfg.c_scale_visit_damp;

        let mut pi = [0.0f32; NUM_ACTIONS];
        let mut max_l = f32::NEG_INFINITY;
        for a in mask.iter() {
            let ai = a as usize;
            let q_hat = if n_a[ai] > 0 {
                w_a[ai] / (n_a[ai] as f32)
            } else {
                v_mix
            };
            let cs = if damp > 0.0 {
                let n = n_a[ai] as f32;
                c_scale * (n / (n + damp))
            } else {
                c_scale
            };
            let s = raw_logits[ai] + cs * (q_hat - v_mix);
            pi[ai] = s;
            if s > max_l {
                max_l = s;
            }
        }
        let mut sum_p = 0.0f32;
        for a in mask.iter() {
            let ai = a as usize;
            let p = (pi[ai] - max_l).exp();
            pi[ai] = p;
            sum_p += p;
        }
        if sum_p > 0.0 && sum_p.is_finite() {
            let inv = 1.0 / sum_p;
            for a in mask.iter() {
                pi[a as usize] *= inv;
            }
        }

        // Value targets always remain pure calibrated win probabilities (never contaminated by score margin).
        let mut v_rel = [0.0f32; MAX_PLAYERS];
        for r in 0..np {
            let seat = (ap + r) % np;
            v_rel[r] = (v_win_dec[seat] + total_w_win[seat]) / denom;
        }
        (pi, v_rel)
    }

    /// Returns player-relative backed-up pure win probabilities `[f32; MAX_PLAYERS]` for the
    /// afterstate reached by root edge `idx` (for variance-reduced `v_after` Reanalyze training).
    pub fn edge_afterstate_v_win_rel(&self, idx: usize) -> Option<[f32; MAX_PLAYERS]> {
        if self.nodes.is_empty() || self.nodes[0].edge_len == 0 {
            return None;
        }
        let start = self.nodes[0].edge_start as usize;
        let len = self.nodes[0].edge_len as usize;
        let e = &self.edges[start + idx.min(len - 1)];
        let ap = self.root_state.active_player as usize;
        let np = self.root_state.config.num_players as usize;
        let mut v_rel = [0.0f32; MAX_PLAYERS];
        if e.visits > 0 {
            let inv = 1.0 / (e.visits as f32);
            for r in 0..np {
                let seat = (ap + r) % np;
                v_rel[r] = e.w_win_vec[seat] * inv;
            }
            Some(v_rel)
        } else if e.child != UNMATERIALIZED && self.nodes[e.child as usize].evaluated {
            let ch = &self.nodes[e.child as usize];
            for r in 0..np {
                let seat = (ap + r) % np;
                v_rel[r] = ch.v_win_init[seat];
            }
            Some(v_rel)
        } else {
            None
        }
    }

    /// Samples (or greedily picks) a root macro candidate index `k*` for Reanalyze self-play.
    pub fn sample_root_turn(&self, temperature: f32, greedy: bool, rng: &mut Rng) -> usize {
        if self.nodes.is_empty() || self.nodes[0].edge_len == 0 {
            return 0;
        }
        let (best_idx, _, probs) = self.compute_root_completed_q();
        if greedy || temperature <= 1e-4 {
            return best_idx;
        }
        let len = (self.nodes[0].edge_len as usize).min(64);
        let inv_t = 1.0f64 / (temperature as f64);
        let mut max_lp = f64::NEG_INFINITY;
        for i in 0..len {
            if probs[i] > 0.0 {
                let lp = (probs[i] as f64).ln() * inv_t;
                if lp > max_lp {
                    max_lp = lp;
                }
            }
        }
        if !max_lp.is_finite() {
            return best_idx;
        }
        let mut weights = [0.0f64; 64];
        let mut sum = 0.0f64;
        for i in 0..len {
            if probs[i] > 0.0 {
                let w = ((probs[i] as f64).ln() * inv_t - max_lp).exp();
                weights[i] = w;
                sum += w;
            }
        }
        if sum <= 0.0 || !sum.is_finite() {
            return best_idx;
        }
        let u = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64)) * sum;
        let mut acc = 0.0f64;
        for i in 0..len {
            acc += weights[i];
            if u <= acc {
                return i;
            }
        }
        best_idx
    }

    pub fn edge_seq(&self, idx: usize) -> MacroSeq {
        if self.nodes.is_empty() || self.nodes[0].edge_len == 0 {
            return MacroSeq::new();
        }
        let start = self.nodes[0].edge_start as usize;
        let len = self.nodes[0].edge_len as usize;
        self.edges[start + idx.min(len - 1)].seq
    }
}

/// Option B + Option C turn-level Macro-PUCT bot with plan-cached micro-step re-entry.
pub struct MacroSearchBot<'a> {
    net: &'a HarmoniesNet,
    cfg: MacroSearchConfig,
    session: Option<MacroSearchSession>,
    active_plan: MacroSeq,
    plan_hashes: [(u64, u64); MAX_MACRO_SEQ],
    plan_pos: usize,
    plan_valid: bool,
    pub total_turns: u32,
    pub total_nn_evals: u64,
    pub total_sims: u64,
    pub sum_mean_sim_turns: f64,
    pub sum_max_turn_depth: f64,
    pub sum_frac_ge_2t: f64,
    pub sum_frac_ge_3t: f64,
    pub sum_frac_ge_4t: f64,
}

impl<'a> MacroSearchBot<'a> {
    pub fn new(net: &'a HarmoniesNet, cfg: MacroSearchConfig) -> Self {
        Self {
            net,
            cfg,
            session: None,
            active_plan: MacroSeq::new(),
            plan_hashes: [(0, 0); MAX_MACRO_SEQ],
            plan_pos: 0,
            plan_valid: false,
            total_turns: 0,
            total_nn_evals: 0,
            total_sims: 0,
            sum_mean_sim_turns: 0.0,
            sum_max_turn_depth: 0.0,
            sum_frac_ge_2t: 0.0,
            sum_frac_ge_3t: 0.0,
            sum_frac_ge_4t: 0.0,
        }
    }

    #[inline]
    pub fn reset_plan(&mut self) {
        self.plan_valid = false;
        self.plan_pos = 0;
        self.active_plan = MacroSeq::new();
    }

    fn cache_plan(&mut self, state: &GameState, seq: MacroSeq) {
        self.active_plan = seq;
        self.plan_pos = 0;
        self.plan_valid = !seq.is_empty();
        let mut st = *state;
        for (i, &a) in seq.as_slice().iter().enumerate() {
            if i >= MAX_MACRO_SEQ {
                break;
            }
            self.plan_hashes[i] = st.obs_hash_128();
            if st.phase == Phase::GameOver || st.phase == Phase::AwaitingRefill {
                break;
            }
            st.apply_action(a);
        }
    }
}

impl<'a> Bot for MacroSearchBot<'a> {
    fn select_action(&mut self, state: &GameState, rng: &mut Rng) -> u16 {
        let mask = state.canonical_actions();
        if mask.count() == 1 {
            let sole = mask.iter().next().unwrap();
            if self.plan_valid
                && self.plan_pos < self.active_plan.len as usize
                && self.active_plan.actions[self.plan_pos] == sole
                && state.obs_hash_128() == self.plan_hashes[self.plan_pos]
            {
                self.plan_pos += 1;
            } else {
                self.plan_valid = false;
            }
            return sole;
        }

        if self.cfg.reuse_turn_plan
            && self.plan_valid
            && self.plan_pos < self.active_plan.len as usize
        {
            let planned = self.active_plan.actions[self.plan_pos];
            if state.obs_hash_128() == self.plan_hashes[self.plan_pos] && mask.contains(planned) {
                self.plan_pos += 1;
                return planned;
            }
            self.plan_valid = false;
        }

        let seed = rng.next_u64();
        let adv = if let Some(ref mut sess) = self.session {
            sess.reset_to(*state, None, self.net, seed);
            sess.finish(self.net)
        } else {
            let mut sess = MacroSearchSession::new(*state, self.net, self.cfg, seed);
            let adv = sess.finish(self.net);
            self.session = Some(sess);
            adv
        };

        self.total_turns += 1;
        self.total_nn_evals += adv.nn_evals as u64;
        self.total_sims += adv.sims_done as u64;
        self.sum_mean_sim_turns += adv.mean_sim_turns as f64;
        self.sum_max_turn_depth += adv.max_turn_depth as f64;
        self.sum_frac_ge_2t += adv.frac_ge_2t as f64;
        self.sum_frac_ge_3t += adv.frac_ge_3t as f64;
        self.sum_frac_ge_4t += adv.frac_ge_4t as f64;

        let chosen = if !adv.best_seq.is_empty() && mask.contains(adv.best_seq.actions[0]) {
            if self.cfg.reuse_turn_plan {
                self.cache_plan(state, adv.best_seq);
                self.plan_pos = 1;
            }
            adv.best_seq.actions[0]
        } else {
            mask.iter().next().unwrap()
        };
        chosen
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::BoardSide;
    use crate::nn::Hrm1Config;
    use crate::state::GameConfig;

    fn tiny_net() -> HarmoniesNet {
        HarmoniesNet::init_random(Hrm1Config::base(), 12345)
    }

    fn tiny_net_v1() -> HarmoniesNet {
        HarmoniesNet::init_random(Hrm1Config::base(), 54321)
    }

    #[test]
    fn beam_rows_match_individual_decisions() {
        for int8 in [false, true] {
            let net = tiny_net().with_int8(int8);
            let mut batch = BeamBatch::new(net.config());
            let mut scratch = net.make_scratch();
            let mut rng = Rng::new(53);
            for obs in &mut batch.obs {
                let state = GameState::new_game(GameConfig::new(2, BoardSide::SideA, false), &mut rng);
                encode_obs_into_version(&state, true, false, net.obs_version(), obs);
            }
            for n in 2..=4 {
                net.beam_decisions(&mut batch, n, true);
                for i in 0..n {
                    let mut expected = NnOutput::zeroed();
                    net.forward_into_mode(&batch.obs[i], false, EvalMode::Decision { need_pmf: true },
                                          &mut scratch, &mut expected);
                    let got = &batch.out[i];
                    for (a, b) in got.policy_logits.iter().chain(&got.v_dec_win).chain(got.pmf_dec.as_flattened())
                        .zip(expected.policy_logits.iter().chain(&expected.v_dec_win).chain(expected.pmf_dec.as_flattened()))
                    {
                        assert!((a - b).abs() < 1e-5, "{a} vs {b}");
                    }
                }
            }
        }
    }

    #[test]
    fn macro_search_determinism_and_zero_alloc_reuse() {
        let net = tiny_net();
        let cfg = MacroSearchConfig {
            eval_budget: 60,
            max_sims: 120,
            ..MacroSearchConfig::reanalyze_fast()
        };
        let mut rng = Rng::new(77);
        let st = GameState::new_game(GameConfig::new(2, BoardSide::SideA, false), &mut rng);

        let mut s1 = MacroSearchSession::new(st, &net, cfg, 999);
        let a1 = s1.finish(&net);
        let mut s2 = MacroSearchSession::new(st, &net, cfg, 999);
        let a2 = s2.finish(&net);

        assert_eq!(a1.best_seq, a2.best_seq);
        assert_eq!(a1.nn_evals, a2.nn_evals);
        assert_eq!(a1.sims_done, a2.sims_done);
        assert_eq!(a1.top_turns.len(), a2.top_turns.len());
        for (x, y) in a1.top_turns.iter().zip(a2.top_turns.iter()) {
            assert_eq!(x.seq, y.seq);
            assert_eq!(x.visits, y.visits);
            assert_eq!(x.q_hero.to_bits(), y.q_hero.to_bits());
            assert_eq!(x.improved_prob.to_bits(), y.improved_prob.to_bits());
        }

        // Warm up once, then verify flat capacity across 200 turns.
        let mut sess = MacroSearchSession::new(st, &net, cfg, 1);
        let mut sim_rng = Rng::new(2026);
        let mut cur = st;
        for step in 0..10 {
            if cur.phase == Phase::GameOver {
                cur = GameState::new_game(GameConfig::new(2, BoardSide::SideA, false), &mut sim_rng);
            }
            if cur.phase == Phase::AwaitingRefill {
                cur.apply_refill(&mut sim_rng);
                continue;
            }
            sess.reset_to(cur, None, &net, 100 + step);
            let adv = sess.finish(&net);
            for &a in adv.best_seq.as_slice() {
                if cur.phase == Phase::TurnPlay || cur.phase == Phase::ChooseSpirit {
                    cur.apply_action(a);
                }
            }
        }
        let cap_warmup = sess.arena_capacities();
        for step in 0..200 {
            if cur.phase == Phase::GameOver {
                cur = GameState::new_game(GameConfig::new(2, BoardSide::SideA, false), &mut sim_rng);
            }
            if cur.phase == Phase::AwaitingRefill {
                cur.apply_refill(&mut sim_rng);
                continue;
            }
            sess.reset_to(cur, None, &net, 500 + step);
            let adv = sess.finish(&net);
            for &a in adv.best_seq.as_slice() {
                if cur.phase == Phase::TurnPlay || cur.phase == Phase::ChooseSpirit {
                    cur.apply_action(a);
                }
            }
        }
        let cap_after = sess.arena_capacities();
        assert_eq!(cap_warmup, cap_after, "arena capacities grew after warmup");
    }

    #[test]
    fn macro_search_mid_turn_reentry_and_dag_validity() {
        let net = tiny_net();
        let cfg = MacroSearchConfig {
            eval_budget: 80,
            max_sims: 160,
            ..MacroSearchConfig::reanalyze_std()
        };
        let mut rng = Rng::new(314);
        let mut st = GameState::new_game(GameConfig::new(2, BoardSide::SideA, false), &mut rng);

        // Advance into mid-turn states (hand_remaining 3, 2, 1) and test MacroSearchBot re-entry.
        let pick = st
            .canonical_actions()
            .iter()
            .find(|&a| (a as usize) >= PICK_GROUP_BASE && (a as usize) < DRAFT_RIVER_BASE)
            .unwrap();
        st.apply_action(pick);

        for target_rem in [3u8, 2, 1] {
            while st.hand_remaining() > target_rem && st.phase == Phase::TurnPlay {
                let a = st.canonical_actions().iter().next().unwrap();
                st.apply_action(a);
            }
            assert_eq!(st.hand_remaining(), target_rem);
            let mut bot = MacroSearchBot::new(&net, cfg);
            let mut cur = st;
            let mut steps = 0usize;
            while cur.phase == Phase::TurnPlay && steps < MAX_MACRO_SEQ {
                let mask = cur.canonical_actions();
                let a = bot.select_action(&cur, &mut rng);
                assert!(mask.contains(a), "illegal action chosen at rem={target_rem}");
                cur.apply_action(a);
                steps += 1;
            }
            assert!(
                cur.phase == Phase::AwaitingRefill || cur.phase == Phase::GameOver,
                "did not complete turn from rem={target_rem}"
            );
        }

        // Beam-DAG Completed-Q distribution validity on turn-start.
        let start = GameState::new_game(GameConfig::new(2, BoardSide::SideA, false), &mut rng);
        let mut sess = MacroSearchSession::new(start, &net, cfg, 42);
        let adv = sess.finish(&net);
        let (pi, v_rel) = sess.marginalize_step(&start, &net);
        let legal = start.canonical_actions();
        let mut sum = 0.0f32;
        for a in 0..NUM_ACTIONS {
            assert!(pi[a].is_finite());
            if legal.contains(a as u16) {
                assert!(pi[a] >= 0.0);
                sum += pi[a];
            } else {
                assert_eq!(pi[a], 0.0);
            }
        }
        assert!((sum - 1.0).abs() < 1e-4, "pi_dag sum={sum}");
        assert!(v_rel[0].is_finite() && v_rel[1].is_finite());
        assert!(!adv.best_seq.is_empty());
    }

    #[test]
    fn macro_search_variants_spirit_and_v1_compat() {
        let net_v2 = tiny_net();
        let net_v1 = tiny_net_v1();
        let cfg = MacroSearchConfig {
            eval_budget: 40,
            max_sims: 80,
            ..MacroSearchConfig::reanalyze_fast()
        };
        let configs = [
            GameConfig::new(1, BoardSide::SideA, false),
            GameConfig::new(2, BoardSide::SideB, true),
            GameConfig::crescendo(3, BoardSide::SideC, true),
            GameConfig::with_expansions(4, BoardSide::SideD, true, true, true, true),
        ];
        for (i, gcfg) in configs.iter().enumerate() {
            let mut rng = Rng::new(1000 + i as u64);
            let mut st = GameState::new_game(*gcfg, &mut rng);
            let net = if i == 0 { &net_v1 } else { &net_v2 };
            let mut bot = MacroSearchBot::new(net, cfg);
            for _ in 0..4 {
                if st.phase == Phase::GameOver {
                    break;
                }
                if st.phase == Phase::AwaitingRefill {
                    st.apply_refill(&mut rng);
                    continue;
                }
                let mask = st.canonical_actions();
                let a = bot.select_action(&st, &mut rng);
                assert!(mask.contains(a));
                st.apply_action(a);
            }
        }
    }
}
