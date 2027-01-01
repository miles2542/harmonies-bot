use crate::action::{
    ActionMask, DRAFT_RIVER_BASE, DRAFT_SANCTUARY_BASE, END_TURN_ACTION, NUM_ACTIONS,
    PICK_GROUP_BASE, PLACE_TOKEN_BASE, SETTLE_CUBE_BASE, STORE_SANCTUARY_CUBE_BASE,
};
use crate::bot::Bot;
use crate::nn::{
    EvalMode, HarmoniesNet, NnOutput, NnScratch, SCORE_PMF_BINS, SCORE_PMF_MIN, SCORE_PMF_STEP,
};
use crate::obs::{encode_obs_into_version, ObsV1};
use crate::state::{GameState, Phase, Rng, MAX_PLAYERS};

#[derive(Copy, Clone, Debug)]
pub struct SearchConfig {
    pub sims: u32,
    pub num_worlds: u32,
    pub c_puct: f32,
    pub c_scale: f32,
    pub max_root_children: usize,
    pub max_internal_children: usize,
    pub cross_turn_lookahead: bool,
    pub max_refill_children: u8,
    pub add_gumbel_noise: bool,
    pub use_canonical_mask: bool,
    pub reuse_subtree: bool,
    pub min_new_sims: u32,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            sims: 64,
            num_worlds: 1,
            c_puct: 1.5,
            c_scale: 50.0,
            max_root_children: 24,
            max_internal_children: 10,
            cross_turn_lookahead: true,
            max_refill_children: 2,
            add_gumbel_noise: false,
            use_canonical_mask: true,
            reuse_subtree: true,
            min_new_sims: 0,
        }
    }
}

#[derive(Copy, Clone, Debug)]
pub struct SearchCandidate {
    pub action: u16,
    pub visits: u32,
    pub prior: f32,
    pub q_hero: f32,
    pub improved_prob: f32,
}

#[derive(Clone, Debug)]
pub struct SearchAdvice {
    pub best_action: u16,
    pub root_v: [f32; MAX_PLAYERS],
    pub completed_q_policy: [f32; NUM_ACTIONS],
    pub candidates: Vec<SearchCandidate>,
    pub sims_done: u32,
    pub nn_evals: u32,
}

#[inline]
fn action_family(a: u16) -> usize {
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
    } else if idx == END_TURN_ACTION {
        7
    } else {
        8
    }
}

#[inline]
fn next_uniform_open(rng: &mut Rng) -> f32 {
    let u = ((rng.next_u64() >> 40) as f32 + 0.5) * (1.0 / ((1u32 << 24) as f32));
    u.clamp(1e-7, 1.0 - 1e-7)
}

#[inline]
fn sample_gumbel(rng: &mut Rng) -> f32 {
    let u = next_uniform_open(rng);
    -(-u.ln()).ln()
}

/// Converts player-relative `NnOutput` into an absolute-seat value vector `[f32; MAX_PLAYERS]`.
#[inline]
pub fn eval_value_vec(state: &GameState, out: &NnOutput, is_afterstate: bool) -> [f32; MAX_PLAYERS] {
    let mut v = [0.0f32; MAX_PLAYERS];
    let np = state.config.num_players as usize;
    if np == 1 {
        let exp_score = if out.has_exp_scores {
            if is_afterstate {
                out.exp_after[0]
            } else {
                out.exp_dec[0]
            }
        } else {
            let pmf = if is_afterstate {
                &out.pmf_after[0]
            } else {
                &out.pmf_dec[0]
            };
            pmf_expected_score(pmf)
        };
        v[0] = (exp_score / 150.0).clamp(0.0, 2.0);
        return v;
    }

    let logits = if is_afterstate {
        &out.v_after_win
    } else {
        &out.v_dec_win
    };
    let mut max_l = f32::NEG_INFINITY;
    for r in 0..np {
        if logits[r] > max_l {
            max_l = logits[r];
        }
    }
    let mut probs = [0.0f32; MAX_PLAYERS];
    let mut sum = 0.0f32;
    for r in 0..np {
        let p = (logits[r] - max_l).exp();
        probs[r] = p;
        sum += p;
    }
    let inv = if sum > 0.0 && sum.is_finite() {
        1.0 / sum
    } else {
        1.0 / (np as f32)
    };
    let ap = state.active_player as usize;
    for rel in 0..np {
        let abs_seat = (ap + rel) % np;
        v[abs_seat] = probs[rel] * inv;
    }
    v
}

#[inline]
pub fn pmf_expected_score(pmf: &[f32; SCORE_PMF_BINS]) -> f32 {
    let mut max_l = f32::NEG_INFINITY;
    for &l in pmf {
        if l > max_l {
            max_l = l;
        }
    }
    let mut sum = 0.0f32;
    let mut exp_score = 0.0f32;
    for b in 0..SCORE_PMF_BINS {
        let p = (pmf[b] - max_l).exp();
        sum += p;
        exp_score += p * (SCORE_PMF_MIN + SCORE_PMF_STEP * b as f32);
    }
    if sum > 0.0 && sum.is_finite() {
        exp_score / sum
    } else {
        0.0
    }
}

/// Converts player-relative Score-PMF expected scores into absolute-seat `[f32; MAX_PLAYERS]`.
#[inline]
pub fn eval_expected_scores(
    state: &GameState,
    out: &NnOutput,
    is_afterstate: bool,
) -> [f32; MAX_PLAYERS] {
    let mut sc = [0.0f32; MAX_PLAYERS];
    let np = state.config.num_players as usize;
    let ap = state.active_player as usize;
    if out.has_exp_scores {
        let src = if is_afterstate {
            &out.exp_after
        } else {
            &out.exp_dec
        };
        for rel in 0..np {
            sc[(ap + rel) % np] = src[rel];
        }
    } else {
        let src = if is_afterstate {
            &out.pmf_after
        } else {
            &out.pmf_dec
        };
        for rel in 0..np {
            sc[(ap + rel) % np] = pmf_expected_score(&src[rel]);
        }
    }
    sc
}

/// Exact terminal scores with small continuous `score_aux` tiebreaker (`+0.05 * cubes`).
#[inline]
pub fn terminal_scores(state: &GameState) -> [f32; MAX_PLAYERS] {
    let mut sc = [0.0f32; MAX_PLAYERS];
    let np = state.config.num_players as usize;
    for p in 0..np {
        let sb = state.score_player(p);
        sc[p] = sb.total as f32 + 0.05 * sb.cubes_placed as f32;
    }
    sc
}

/// Seat-relative competitive margin `S_p - max_{q != p} S_q` (zero-sum in 2P).
#[inline]
pub fn compute_margin_vec(scores: &[f32; MAX_PLAYERS], np: usize) -> [f32; MAX_PLAYERS] {
    let mut m = [0.0f32; MAX_PLAYERS];
    if np <= 1 {
        return m;
    }
    for p in 0..np {
        let mut best_opp = f32::NEG_INFINITY;
        for q in 0..np {
            if q != p && scores[q] > best_opp {
                best_opp = scores[q];
            }
        }
        m[p] = scores[p] - best_opp;
    }
    m
}

/// Dynamic score-lead utility combining win probability with bounded competitive margin terms.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn score_lead_utility(
    v_win: &[f32; MAX_PLAYERS],
    scores: &[f32; MAX_PLAYERS],
    root_margins: &[f32; MAX_PLAYERS],
    np: usize,
    win_weight: f32,
    c_static: f32,
    s_static: f32,
    c_dyn: f32,
    s_dyn: f32,
    c_abs: f32,
) -> [f32; MAX_PLAYERS] {
    if np <= 1
        || ((win_weight - 1.0).abs() < 1e-7
            && c_static == 0.0
            && c_dyn == 0.0
            && c_abs == 0.0)
    {
        return *v_win;
    }
    const TWO_OVER_PI: f32 = core::f32::consts::FRAC_2_PI;
    let margins = compute_margin_vec(scores, np);
    let inv_s_stat = 1.0 / s_static.max(1.0);
    let inv_s_dyn = 1.0 / s_dyn.max(1.0);
    let mut u = [0.0f32; MAX_PLAYERS];
    for p in 0..np {
        let mut val = win_weight * v_win[p];
        if c_static != 0.0 {
            val += c_static * TWO_OVER_PI * (margins[p] * inv_s_stat).atan();
        }
        if c_dyn != 0.0 {
            val += c_dyn * TWO_OVER_PI * ((margins[p] - root_margins[p]) * inv_s_dyn).atan();
        }
        if c_abs != 0.0 {
            val += c_abs * (scores[p] / 150.0);
        }
        u[p] = val;
    }
    u
}

#[inline]
pub fn terminal_value_vec(state: &GameState) -> [f32; MAX_PLAYERS] {
    let mut v = [0.0f32; MAX_PLAYERS];
    let np = state.config.num_players as usize;
    if np == 1 {
        v[0] = (state.score_player(0).total as f32 / 150.0).clamp(0.0, 2.0);
        return v;
    }
    let wmask = state.winners_mask();
    let share = 1.0f32 / (wmask.count_ones().max(1) as f32);
    for p in 0..np {
        if (wmask & (1u8 << p)) != 0 {
            v[p] = share;
        }
    }
    v
}

fn select_pruned_children(
    mask: &ActionMask,
    logits: &[f32; NUM_ACTIONS],
    max_children: usize,
    preserve_families: bool,
) -> Vec<(u16, f32)> {
    let mut items: Vec<(u16, f32)> = Vec::with_capacity(mask.count() as usize);
    let mut max_l = f32::NEG_INFINITY;
    for a in mask.iter() {
        let l = logits[a as usize];
        if l > max_l {
            max_l = l;
        }
        items.push((a, l));
    }
    if items.is_empty() {
        return Vec::new();
    }
    let mut sum_exp = 0.0f32;
    for &mut (_, ref mut l) in &mut items {
        let p = (*l - max_l).exp();
        *l = p;
        sum_exp += p;
    }
    let inv = if sum_exp > 0.0 && sum_exp.is_finite() {
        1.0 / sum_exp
    } else {
        1.0 / (items.len() as f32)
    };
    for &mut (_, ref mut p) in &mut items {
        *p *= inv;
    }

    items.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    if items.len() <= max_children {
        return items;
    }

    let mut chosen: Vec<(u16, f32)> = Vec::with_capacity(max_children + 9);
    let mut included = [false; NUM_ACTIONS];

    if preserve_families {
        let mut best_per_family: [Option<(u16, f32)>; 9] = [None; 9];
        for &(a, p) in &items {
            let fam = action_family(a);
            if best_per_family[fam].is_none() {
                best_per_family[fam] = Some((a, p));
            }
        }
        for opt in best_per_family.into_iter().flatten() {
            included[opt.0 as usize] = true;
            chosen.push(opt);
        }
    }

    for &(a, p) in &items {
        if chosen.len() >= max_children {
            break;
        }
        if !included[a as usize] {
            included[a as usize] = true;
            chosen.push((a, p));
        }
    }

    chosen.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    // Renormalize kept priors so PUCT scaling remains consistent.
    let kept_sum: f32 = chosen.iter().map(|&(_, p)| p).sum();
    if kept_sum > 0.0 && kept_sum.is_finite() {
        let inv_kept = 1.0 / kept_sum;
        for &mut (_, ref mut p) in &mut chosen {
            *p *= inv_kept;
        }
    }
    chosen
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
enum NodeKind {
    Decision,
    RefillChance,
    Terminal,
}

#[derive(Clone, Debug)]
struct Edge {
    action: u16,
    prior: f32,
    child: Option<usize>,
    visits: u32,
    w_vec: [f32; MAX_PLAYERS],
}

#[derive(Clone, Debug)]
struct Node {
    state: GameState,
    kind: NodeKind,
    visits: u32,
    w_vec: [f32; MAX_PLAYERS],
    v_init: [f32; MAX_PLAYERS],
    expanded: bool,
    edges: Vec<Edge>,
    refill_children: Vec<usize>,
}

impl Node {
    fn new_unexpanded(state: GameState) -> Self {
        let kind = match state.phase {
            Phase::GameOver => NodeKind::Terminal,
            Phase::AwaitingRefill => NodeKind::RefillChance,
            Phase::ChooseSpirit | Phase::TurnPlay => NodeKind::Decision,
        };
        Self {
            state,
            kind,
            visits: 0,
            w_vec: [0.0; MAX_PLAYERS],
            v_init: [0.0; MAX_PLAYERS],
            expanded: false,
            edges: Vec::new(),
            refill_children: Vec::new(),
        }
    }
}

const NN_CACHE_SIZE: usize = 256;

#[derive(Clone)]
struct NnCacheEntry {
    gen: u32,
    h1: u64,
    h2: u64,
    is_afterstate: bool,
    v_vec: [f32; MAX_PLAYERS],
    policy_logits: [f32; NUM_ACTIONS],
}

impl NnCacheEntry {
    fn empty() -> Self {
        Self {
            gen: 0,
            h1: 0,
            h2: 0,
            is_afterstate: false,
            v_vec: [0.0; MAX_PLAYERS],
            policy_logits: [0.0; NUM_ACTIONS],
        }
    }
}

struct NnEvalCache {
    entries: Vec<NnCacheEntry>,
    gen: u32,
}

impl NnEvalCache {
    fn new() -> Self {
        Self {
            entries: vec![NnCacheEntry::empty(); NN_CACHE_SIZE],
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
    fn get(&self, h1: u64, h2: u64, is_afterstate: bool) -> Option<&NnCacheEntry> {
        let idx = (h1 as usize) & (NN_CACHE_SIZE - 1);
        let e = &self.entries[idx];
        if e.gen == self.gen && e.h1 == h1 && e.h2 == h2 && e.is_afterstate == is_afterstate {
            Some(e)
        } else {
            None
        }
    }

    #[inline]
    fn put(
        &mut self,
        h1: u64,
        h2: u64,
        is_afterstate: bool,
        v_vec: [f32; MAX_PLAYERS],
        policy_logits: Option<&[f32; NUM_ACTIONS]>,
    ) {
        let idx = (h1 as usize) & (NN_CACHE_SIZE - 1);
        let e = &mut self.entries[idx];
        e.gen = self.gen;
        e.h1 = h1;
        e.h2 = h2;
        e.is_afterstate = is_afterstate;
        e.v_vec = v_vec;
        if let Some(pl) = policy_logits {
            e.policy_logits = *pl;
        }
    }
}

struct WorldTree {
    nodes: Vec<Node>,
    rng: Rng,
}

impl WorldTree {
    /// Compacts the reachable subtree rooted at `new_root` into `nodes[0..]`.
    fn compact_from(&mut self, new_root: usize) {
        let old_len = self.nodes.len();
        let mut remap = vec![usize::MAX; old_len];
        let mut order: Vec<usize> = Vec::with_capacity(old_len.min(64));
        remap[new_root] = 0;
        order.push(new_root);

        let mut head = 0usize;
        while head < order.len() {
            let old_idx = order[head];
            head += 1;
            let node = &self.nodes[old_idx];
            for e in &node.edges {
                if let Some(c) = e.child {
                    if remap[c] == usize::MAX {
                        remap[c] = order.len();
                        order.push(c);
                    }
                }
            }
            for &c in &node.refill_children {
                if remap[c] == usize::MAX {
                    remap[c] = order.len();
                    order.push(c);
                }
            }
        }

        let mut old_slots: Vec<Option<Node>> = self.nodes.drain(..).map(Some).collect();
        self.nodes.reserve(order.len());
        for &old_idx in &order {
            let mut node = old_slots[old_idx].take().unwrap();
            for e in &mut node.edges {
                if let Some(c) = e.child {
                    e.child = Some(remap[c]);
                }
            }
            for c in &mut node.refill_children {
                *c = remap[*c];
            }
            self.nodes.push(node);
        }
    }
}

pub struct SearchSession {
    root_state: GameState,
    cfg: SearchConfig,
    root_mask: ActionMask,
    root_logits: [f32; NUM_ACTIONS],
    root_v: [f32; MAX_PLAYERS],
    root_actions: Vec<(u16, f32)>,
    worlds: Vec<WorldTree>,
    scratch: NnScratch,
    obs: ObsV1,
    out: NnOutput,
    nn_cache: NnEvalCache,
    path_nodes: Vec<(usize, Option<usize>)>,
    sims_done: u32,
    target_total_sims: u32,
    nn_evals: u32,
    cache_hits: u32,
    reused_last_advance: bool,
    single_action_fast: Option<u16>,
}

impl SearchSession {
    pub fn new(state: GameState, net: &HarmoniesNet, cfg: SearchConfig, seed: u64) -> Self {
        let scratch = net.make_scratch();
        Self::new_with_scratch_and_obs(state, None, net, cfg, seed, scratch)
    }

    /// Creates a search session reusing a caller-owned `NnScratch` and optional pre-encoded root `ObsV1`.
    pub fn new_with_scratch_and_obs(
        state: GameState,
        root_obs: Option<&ObsV1>,
        net: &HarmoniesNet,
        cfg: SearchConfig,
        seed: u64,
        mut scratch: NnScratch,
    ) -> Self {
        let root_mask = if cfg.use_canonical_mask {
            state.canonical_actions()
        } else {
            state.legal_actions()
        };
        let mut obs = ObsV1::zeroed();
        let mut out = NnOutput::zeroed();
        let mut nn_cache = NnEvalCache::new();

        // Single-legal-action fast path: 0 wasted sims & 0 NN evals.
        if root_mask.count() == 1 {
            let sole = root_mask.nth_set(0).unwrap();
            return Self {
                root_state: state,
                cfg,
                root_mask,
                root_logits: [0.0; NUM_ACTIONS],
                root_v: [0.0; MAX_PLAYERS],
                root_actions: vec![(sole, 1.0)],
                worlds: Vec::new(),
                scratch,
                obs,
                out,
                nn_cache,
                path_nodes: Vec::new(),
                sims_done: 0,
                target_total_sims: 0,
                nn_evals: 0,
                cache_hits: 0,
                reused_last_advance: false,
                single_action_fast: Some(sole),
            };
        }

        let need_pmf = state.config.num_players == 1;
        if let Some(pre_obs) = root_obs {
            net.forward_into_mode(
                pre_obs,
                false,
                EvalMode::Decision { need_pmf },
                &mut scratch,
                &mut out,
            );
        } else {
            encode_obs_into_version(
                &state,
                cfg.use_canonical_mask,
                false,
                net.obs_version(),
                &mut obs,
            );
            net.forward_into_mode(
                &obs,
                false,
                EvalMode::Decision { need_pmf },
                &mut scratch,
                &mut out,
            );
        }
        let root_v = eval_value_vec(&state, &out, false);
        let root_logits = out.policy_logits;
        let (h1, h2) = state.obs_hash_128();
        nn_cache.put(h1, h2, false, root_v, Some(&root_logits));
        let mut select_logits = root_logits;

        let mut gumbel_rng = Rng::new(seed ^ 0x517c_c1b7_2722_0a95);
        if cfg.add_gumbel_noise {
            for a in root_mask.iter() {
                select_logits[a as usize] += sample_gumbel(&mut gumbel_rng);
            }
        }

        let root_actions =
            select_pruned_children(&root_mask, &select_logits, cfg.max_root_children, true);

        let num_worlds = cfg.num_worlds.max(1);
        let node_cap = (cfg.sims as usize).saturating_add(4);
        let mut worlds = Vec::with_capacity(num_worlds as usize);
        for w in 0..num_worlds {
            let mut root = Node::new_unexpanded(state);
            root.expanded = true;
            root.v_init = root_v;
            root.visits = 1;
            root.w_vec = root_v;
            root.edges = root_actions
                .iter()
                .map(|&(action, prior)| Edge {
                    action,
                    prior,
                    child: None,
                    visits: 0,
                    w_vec: [0.0; MAX_PLAYERS],
                })
                .collect();
            let w_seed = seed ^ ((w as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let mut nodes = Vec::with_capacity(node_cap);
            nodes.push(root);
            worlds.push(WorldTree {
                nodes,
                rng: Rng::new(w_seed),
            });
        }

        Self {
            root_state: state,
            cfg,
            root_mask,
            root_logits,
            root_v,
            root_actions,
            worlds,
            scratch,
            obs,
            out,
            nn_cache,
            path_nodes: Vec::with_capacity(24),
            sims_done: 0,
            target_total_sims: cfg.sims.saturating_mul(num_worlds),
            nn_evals: 1,
            cache_hits: 0,
            reused_last_advance: false,
            single_action_fast: None,
        }
    }

    /// Resets this session to a new root state while reusing all owned buffers (`NnScratch`,
    /// `WorldTree` capacities, and `NnEvalCache`).
    pub fn reset_to(
        &mut self,
        state: GameState,
        root_obs: Option<&ObsV1>,
        net: &HarmoniesNet,
        seed: u64,
    ) {
        self.root_state = state;
        self.root_mask = if self.cfg.use_canonical_mask {
            state.canonical_actions()
        } else {
            state.legal_actions()
        };
        self.reused_last_advance = false;
        self.cache_hits = 0;
        self.nn_cache.clear();

        if self.root_mask.count() == 1 {
            let sole = self.root_mask.nth_set(0).unwrap();
            self.root_logits = [0.0; NUM_ACTIONS];
            self.root_v = [0.0; MAX_PLAYERS];
            self.root_actions.clear();
            self.root_actions.push((sole, 1.0));
            for w in &mut self.worlds {
                w.nodes.clear();
            }
            self.sims_done = 0;
            self.target_total_sims = 0;
            self.nn_evals = 0;
            self.single_action_fast = Some(sole);
            return;
        }

        let need_pmf = state.config.num_players == 1;
        if let Some(pre_obs) = root_obs {
            net.forward_into_mode(
                pre_obs,
                false,
                EvalMode::Decision { need_pmf },
                &mut self.scratch,
                &mut self.out,
            );
        } else {
            encode_obs_into_version(
                &state,
                self.cfg.use_canonical_mask,
                false,
                net.obs_version(),
                &mut self.obs,
            );
            net.forward_into_mode(
                &self.obs,
                false,
                EvalMode::Decision { need_pmf },
                &mut self.scratch,
                &mut self.out,
            );
        }
        let root_v = eval_value_vec(&state, &self.out, false);
        let root_logits = self.out.policy_logits;
        let (h1, h2) = state.obs_hash_128();
        self.nn_cache.put(h1, h2, false, root_v, Some(&root_logits));

        let mut select_logits = root_logits;
        let mut gumbel_rng = Rng::new(seed ^ 0x517c_c1b7_2722_0a95);
        if self.cfg.add_gumbel_noise {
            for a in self.root_mask.iter() {
                select_logits[a as usize] += sample_gumbel(&mut gumbel_rng);
            }
        }
        self.root_actions = select_pruned_children(
            &self.root_mask,
            &select_logits,
            self.cfg.max_root_children,
            true,
        );
        self.root_v = root_v;
        self.root_logits = root_logits;

        let num_worlds = self.cfg.num_worlds.max(1) as usize;
        let node_cap = (self.cfg.sims as usize).saturating_add(4);
        if self.worlds.len() != num_worlds {
            self.worlds.clear();
            self.worlds.reserve(num_worlds);
            for w in 0..num_worlds {
                let w_seed = seed ^ ((w as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
                self.worlds.push(WorldTree {
                    nodes: Vec::with_capacity(node_cap),
                    rng: Rng::new(w_seed),
                });
            }
        }

        for (w, wt) in self.worlds.iter_mut().enumerate() {
            wt.nodes.clear();
            wt.rng = Rng::new(seed ^ ((w as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15)));
            let mut root = Node::new_unexpanded(state);
            root.expanded = true;
            root.v_init = root_v;
            root.visits = 1;
            root.w_vec = root_v;
            root.edges = self
                .root_actions
                .iter()
                .map(|&(action, prior)| Edge {
                    action,
                    prior,
                    child: None,
                    visits: 0,
                    w_vec: [0.0; MAX_PLAYERS],
                })
                .collect();
            wt.nodes.push(root);
        }

        self.sims_done = 0;
        self.target_total_sims = self.cfg.sims.saturating_mul(num_worlds as u32);
        self.nn_evals = 1;
        self.single_action_fast = None;
    }

    /// Advances the search tree across a deterministic intra-turn `action` to `next_state`,
    /// reusing the matching child subtree when valid (widening its children up to
    /// `max_root_children`, applying fresh root Gumbel noise when configured, and enforcing
    /// `min_new_sims`). Falls back to a clean `reset_to` across refills, player changes,
    /// unexpanded children, or single-action states. Returns `true` if a subtree was reused.
    pub fn advance(
        &mut self,
        action: u16,
        next_state: GameState,
        next_obs: Option<&ObsV1>,
        net: &HarmoniesNet,
        seed: u64,
    ) -> bool {
        let can_reuse = self.cfg.reuse_subtree
            && self.single_action_fast.is_none()
            && !self.worlds.is_empty()
            && self.root_state.phase == Phase::TurnPlay
            && next_state.phase == Phase::TurnPlay
            && next_state.active_player == self.root_state.active_player;

        if !can_reuse {
            self.reset_to(next_state, next_obs, net, seed);
            return false;
        }

        let next_mask = if self.cfg.use_canonical_mask {
            next_state.canonical_actions()
        } else {
            next_state.legal_actions()
        };
        if next_mask.count() <= 1 {
            self.reset_to(next_state, next_obs, net, seed);
            return false;
        }

        // Verify that every world has an expanded Decision child matching `next_state`.
        let mut child_indices: Vec<usize> = Vec::with_capacity(self.worlds.len());
        for w in &self.worlds {
            if w.nodes.is_empty() {
                self.reset_to(next_state, next_obs, net, seed);
                return false;
            }
            let found = w.nodes[0]
                .edges
                .iter()
                .find(|e| e.action == action)
                .and_then(|e| e.child);
            match found {
                Some(c_idx)
                    if w.nodes[c_idx].expanded
                        && w.nodes[c_idx].kind == NodeKind::Decision
                        && w.nodes[c_idx].state == next_state =>
                {
                    child_indices.push(c_idx);
                }
                _ => {
                    self.reset_to(next_state, next_obs, net, seed);
                    return false;
                }
            }
        }

        // Compact each world's subtree to promote the chosen child to index 0.
        for (w, &c_idx) in self.worlds.iter_mut().zip(child_indices.iter()) {
            w.compact_from(c_idx);
        }

        // Obtain unmasked policy logits & initial value for the promoted root (cache hit or 1 eval).
        let (h1, h2) = next_state.obs_hash_128();
        let (root_v, root_logits, root_eval_cost) =
            if let Some(cached) = self.nn_cache.get(h1, h2, false) {
                self.cache_hits = 1;
                (cached.v_vec, cached.policy_logits, 0u32)
            } else {
                self.cache_hits = 0;
                let need_pmf = next_state.config.num_players == 1;
                if let Some(pre_obs) = next_obs {
                    net.forward_into_mode(
                        pre_obs,
                        false,
                        EvalMode::Decision { need_pmf },
                        &mut self.scratch,
                        &mut self.out,
                    );
                } else {
                    encode_obs_into_version(
                        &next_state,
                        self.cfg.use_canonical_mask,
                        false,
                        net.obs_version(),
                        &mut self.obs,
                    );
                    net.forward_into_mode(
                        &self.obs,
                        false,
                        EvalMode::Decision { need_pmf },
                        &mut self.scratch,
                        &mut self.out,
                    );
                }
                let rv = eval_value_vec(&next_state, &self.out, false);
                let rl = self.out.policy_logits;
                self.nn_cache.put(h1, h2, false, rv, Some(&rl));
                (rv, rl, 1u32)
            };

        // Re-select root children up to `max_root_children` (widening from `max_internal_children`)
        // with fresh Gumbel noise when enabled.
        let mut select_logits = root_logits;
        let mut gumbel_rng = Rng::new(seed ^ 0x517c_c1b7_2722_0a95);
        if self.cfg.add_gumbel_noise {
            for a in next_mask.iter() {
                select_logits[a as usize] += sample_gumbel(&mut gumbel_rng);
            }
        }
        let mut widened = select_pruned_children(
            &next_mask,
            &select_logits,
            self.cfg.max_root_children,
            true,
        );

        // Preserve any already-visited legal edge that fresh Gumbel noise might have pushed out
        // of top `max_root_children` so root visit/value sums stay exact.
        let mut in_widened = [false; NUM_ACTIONS];
        for &(a, _) in &widened {
            in_widened[a as usize] = true;
        }
        let mut added_extra = false;
        for w in &self.worlds {
            for e in &w.nodes[0].edges {
                if e.visits > 0 && next_mask.contains(e.action) && !in_widened[e.action as usize] {
                    in_widened[e.action as usize] = true;
                    widened.push((e.action, e.prior.max(1e-6)));
                    added_extra = true;
                }
            }
        }
        if added_extra {
            let sum_p: f32 = widened.iter().map(|&(_, p)| p).sum();
            if sum_p > 0.0 && sum_p.is_finite() {
                let inv = 1.0 / sum_p;
                for &mut (_, ref mut p) in &mut widened {
                    *p *= inv;
                }
            }
        }

        // Merge widened root action list with each world's promoted root edges.
        let mut min_reused_visits = u32::MAX;
        for w in &mut self.worlds {
            let root = &mut w.nodes[0];
            let old_edges = std::mem::take(&mut root.edges);
            let mut new_edges = Vec::with_capacity(widened.len());
            for &(act, prior) in &widened {
                if let Some(old) = old_edges.iter().find(|e| e.action == act) {
                    new_edges.push(Edge {
                        action: act,
                        prior,
                        child: old.child,
                        visits: old.visits,
                        w_vec: old.w_vec,
                    });
                } else {
                    new_edges.push(Edge {
                        action: act,
                        prior,
                        child: None,
                        visits: 0,
                        w_vec: [0.0; MAX_PLAYERS],
                    });
                }
            }
            root.edges = new_edges;
            let reused_w = root.visits.saturating_sub(1);
            if reused_w < min_reused_visits {
                min_reused_visits = reused_w;
            }
        }
        if min_reused_visits == u32::MAX {
            min_reused_visits = 0;
        }

        let min_floor = if self.cfg.min_new_sims > 0 {
            self.cfg.min_new_sims
        } else if self.cfg.sims > 0 {
            (self.cfg.sims / 4).max(1)
        } else {
            0
        };
        let new_sims_per_world = if self.cfg.sims == 0 {
            0
        } else {
            self.cfg
                .sims
                .saturating_sub(min_reused_visits)
                .max(min_floor)
        };

        let num_worlds = self.worlds.len() as u32;
        self.root_state = next_state;
        self.root_mask = next_mask;
        self.root_logits = root_logits;
        self.root_v = root_v;
        self.root_actions = widened;
        self.sims_done = 0;
        self.target_total_sims = new_sims_per_world.saturating_mul(num_worlds);
        self.nn_evals = root_eval_cost;
        self.single_action_fast = None;
        self.reused_last_advance = true;
        true
    }

    #[inline]
    pub fn cache_hits(&self) -> u32 {
        self.cache_hits
    }

    #[inline]
    pub fn reused_last_advance(&self) -> bool {
        self.reused_last_advance
    }

    /// Reclaims the owned `NnScratch` so callers can reuse it across sequential searches.
    pub fn into_scratch(self) -> NnScratch {
        self.scratch
    }

    #[inline]
    pub fn is_finished(&self) -> bool {
        self.single_action_fast.is_some() || self.sims_done >= self.target_total_sims
    }

    /// Runs up to `max_sims` simulations across worlds. Returns `true` when finished.
    pub fn step_sims(&mut self, net: &HarmoniesNet, max_sims: u32) -> bool {
        if self.is_finished() {
            return true;
        }
        let num_worlds = self.worlds.len();
        let to_run = max_sims.min(self.target_total_sims - self.sims_done);

        for _ in 0..to_run {
            let w_idx = (self.sims_done as usize) % num_worlds;
            self.run_one_sim(w_idx, net);
            self.sims_done += 1;
        }
        self.is_finished()
    }

    fn run_one_sim(&mut self, w_idx: usize, net: &HarmoniesNet) {
        self.path_nodes.clear();
        let mut cur = 0usize;
        let need_pmf = self.root_state.config.num_players == 1;

        let leaf_v = loop {
            let kind = self.worlds[w_idx].nodes[cur].kind;
            match kind {
                NodeKind::Terminal => {
                    let v = terminal_value_vec(&self.worlds[w_idx].nodes[cur].state);
                    self.path_nodes.push((cur, None));
                    break v;
                }
                NodeKind::RefillChance => {
                    if !self.worlds[w_idx].nodes[cur].expanded {
                        let st = self.worlds[w_idx].nodes[cur].state;
                        let (h1, h2) = st.obs_hash_128();
                        let v_after = if let Some(cached) = self.nn_cache.get(h1, h2, true) {
                            self.cache_hits += 1;
                            cached.v_vec
                        } else {
                            encode_obs_into_version(
                                &st,
                                self.cfg.use_canonical_mask,
                                true,
                                net.obs_version(),
                                &mut self.obs,
                            );
                            net.forward_into_mode(
                                &self.obs,
                                false,
                                EvalMode::Afterstate { need_pmf },
                                &mut self.scratch,
                                &mut self.out,
                            );
                            self.nn_evals += 1;
                            let v = eval_value_vec(&st, &self.out, true);
                            self.nn_cache.put(h1, h2, true, v, None);
                            v
                        };
                        let node = &mut self.worlds[w_idx].nodes[cur];
                        node.v_init = v_after;
                        node.expanded = true;
                        self.path_nodes.push((cur, None));
                        break v_after;
                    }
                    if !self.cfg.cross_turn_lookahead || self.cfg.max_refill_children == 0 {
                        let v_after = self.worlds[w_idx].nodes[cur].v_init;
                        self.path_nodes.push((cur, None));
                        break v_after;
                    }
                    self.path_nodes.push((cur, None));
                    let cur_children = self.worlds[w_idx].nodes[cur].refill_children.len();
                    if cur_children < self.cfg.max_refill_children as usize {
                        let mut next_st = self.worlds[w_idx].nodes[cur].state;
                        next_st.apply_refill(&mut self.worlds[w_idx].rng);
                        let child_idx = self.worlds[w_idx].nodes.len();
                        self.worlds[w_idx].nodes.push(Node::new_unexpanded(next_st));
                        self.worlds[w_idx].nodes[cur]
                            .refill_children
                            .push(child_idx);
                        cur = child_idx;
                    } else {
                        // Pick least-visited refill child for balanced coverage.
                        let mut best_child = self.worlds[w_idx].nodes[cur].refill_children[0];
                        let mut min_v = self.worlds[w_idx].nodes[best_child].visits;
                        for &c_idx in &self.worlds[w_idx].nodes[cur].refill_children[1..] {
                            let cv = self.worlds[w_idx].nodes[c_idx].visits;
                            if cv < min_v {
                                min_v = cv;
                                best_child = c_idx;
                            }
                        }
                        cur = best_child;
                    }
                }
                NodeKind::Decision => {
                    if !self.worlds[w_idx].nodes[cur].expanded {
                        let st = self.worlds[w_idx].nodes[cur].state;
                        let mask = if self.cfg.use_canonical_mask {
                            st.canonical_actions()
                        } else {
                            st.legal_actions()
                        };
                        let (h1, h2) = st.obs_hash_128();
                        let (v_dec, pruned) =
                            if let Some(cached) = self.nn_cache.get(h1, h2, false) {
                                self.cache_hits += 1;
                                let p = select_pruned_children(
                                    &mask,
                                    &cached.policy_logits,
                                    self.cfg.max_internal_children,
                                    false,
                                );
                                (cached.v_vec, p)
                            } else {
                                encode_obs_into_version(
                                    &st,
                                    self.cfg.use_canonical_mask,
                                    false,
                                    net.obs_version(),
                                    &mut self.obs,
                                );
                                net.forward_into_mode(
                                    &self.obs,
                                    false,
                                    EvalMode::Decision { need_pmf },
                                    &mut self.scratch,
                                    &mut self.out,
                                );
                                self.nn_evals += 1;
                                let v = eval_value_vec(&st, &self.out, false);
                                self.nn_cache
                                    .put(h1, h2, false, v, Some(&self.out.policy_logits));
                                let p = select_pruned_children(
                                    &mask,
                                    &self.out.policy_logits,
                                    self.cfg.max_internal_children,
                                    false,
                                );
                                (v, p)
                            };
                        let node = &mut self.worlds[w_idx].nodes[cur];
                        node.v_init = v_dec;
                        node.expanded = true;
                        node.edges = pruned
                            .into_iter()
                            .map(|(action, prior)| Edge {
                                action,
                                prior,
                                child: None,
                                visits: 0,
                                w_vec: [0.0; MAX_PLAYERS],
                            })
                            .collect();
                        self.path_nodes.push((cur, None));
                        break v_dec;
                    }

                    let node = &self.worlds[w_idx].nodes[cur];
                    if node.edges.is_empty() {
                        self.path_nodes.push((cur, None));
                        break node.v_init;
                    }
                    let ap = node.state.active_player as usize;
                    let sqrt_n = (node.visits.max(1) as f32).sqrt();
                    let fpu = node.v_init[ap];
                    let c_puct = self.cfg.c_puct;

                    let mut best_edge = 0usize;
                    let mut best_score = f32::NEG_INFINITY;
                    for (ei, e) in node.edges.iter().enumerate() {
                        let q = if e.visits > 0 {
                            e.w_vec[ap] / (e.visits as f32)
                        } else {
                            fpu
                        };
                        let u = c_puct * e.prior * sqrt_n / (1.0 + e.visits as f32);
                        let sc = q + u;
                        if sc > best_score {
                            best_score = sc;
                            best_edge = ei;
                        }
                    }

                    self.path_nodes.push((cur, Some(best_edge)));
                    if let Some(child_idx) = self.worlds[w_idx].nodes[cur].edges[best_edge].child {
                        cur = child_idx;
                    } else {
                        let act = self.worlds[w_idx].nodes[cur].edges[best_edge].action;
                        let mut next_st = self.worlds[w_idx].nodes[cur].state;
                        next_st.apply_action(act);
                        let child_idx = self.worlds[w_idx].nodes.len();
                        self.worlds[w_idx].nodes.push(Node::new_unexpanded(next_st));
                        self.worlds[w_idx].nodes[cur].edges[best_edge].child = Some(child_idx);
                        cur = child_idx;
                    }
                }
            }
        };

        let np = self.root_state.config.num_players as usize;
        for &(node_idx, edge_opt) in &self.path_nodes {
            let node = &mut self.worlds[w_idx].nodes[node_idx];
            node.visits += 1;
            for p in 0..np {
                node.w_vec[p] += leaf_v[p];
            }
            if let Some(ei) = edge_opt {
                let edge = &mut node.edges[ei];
                edge.visits += 1;
                for p in 0..np {
                    edge.w_vec[p] += leaf_v[p];
                }
            }
        }
    }

    pub fn finish(&mut self, net: &HarmoniesNet) -> SearchAdvice {
        while !self.is_finished() {
            let rem = self.target_total_sims.saturating_sub(self.sims_done).max(1);
            self.step_sims(net, rem);
        }
        self.snapshot()
    }

    pub fn snapshot(&self) -> SearchAdvice {
        if let Some(sole) = self.single_action_fast {
            let mut pol = [0.0f32; NUM_ACTIONS];
            pol[sole as usize] = 1.0;
            return SearchAdvice {
                best_action: sole,
                root_v: self.root_v,
                completed_q_policy: pol,
                candidates: vec![SearchCandidate {
                    action: sole,
                    visits: 1,
                    prior: 1.0,
                    q_hero: self.root_v[self.root_state.active_player as usize],
                    improved_prob: 1.0,
                }],
                sims_done: 0,
                nn_evals: 0,
            };
        }

        let hero = self.root_state.active_player as usize;
        let num_root = self.root_actions.len();
        let mut agg_visits = vec![0u32; num_root];
        let mut agg_w_hero = vec![0.0f32; num_root];

        for w in &self.worlds {
            let root = &w.nodes[0];
            for (i, e) in root.edges.iter().enumerate() {
                agg_visits[i] += e.visits;
                agg_w_hero[i] += e.w_vec[hero];
            }
        }

        let total_visits: u32 = agg_visits.iter().sum();
        let mut weighted_q_sum = self.root_v[hero];
        for i in 0..num_root {
            if agg_visits[i] > 0 {
                weighted_q_sum += agg_w_hero[i];
            }
        }
        let v_mix = weighted_q_sum / (1.0 + total_visits as f32);

        // Map action -> completed Q for root edges
        let mut q_by_action = [v_mix; NUM_ACTIONS];
        for (i, &(act, _)) in self.root_actions.iter().enumerate() {
            if agg_visits[i] > 0 {
                q_by_action[act as usize] = agg_w_hero[i] / (agg_visits[i] as f32);
            }
        }

        // Compute legal_softmax(raw_prior_logits + c_scale * (Q_completed - v_mix))
        let mut completed_q_policy = [0.0f32; NUM_ACTIONS];
        let mut max_l = f32::NEG_INFINITY;
        for a in self.root_mask.iter() {
            let adv = q_by_action[a as usize] - v_mix;
            let l = self.root_logits[a as usize] + self.cfg.c_scale * adv;
            if l > max_l {
                max_l = l;
            }
        }
        let mut sum_exp = 0.0f32;
        for a in self.root_mask.iter() {
            let adv = q_by_action[a as usize] - v_mix;
            let l = self.root_logits[a as usize] + self.cfg.c_scale * adv;
            let p = (l - max_l).exp();
            completed_q_policy[a as usize] = p;
            sum_exp += p;
        }
        if sum_exp > 0.0 && sum_exp.is_finite() {
            let inv = 1.0 / sum_exp;
            for a in self.root_mask.iter() {
                completed_q_policy[a as usize] *= inv;
            }
        } else {
            let inv = 1.0 / (self.root_mask.count().max(1) as f32);
            for a in self.root_mask.iter() {
                completed_q_policy[a as usize] = inv;
            }
        }

        let mut candidates: Vec<SearchCandidate> = Vec::with_capacity(num_root);
        for (i, &(act, prior)) in self.root_actions.iter().enumerate() {
            let visits = agg_visits[i];
            let q_hero = if visits > 0 {
                agg_w_hero[i] / (visits as f32)
            } else {
                v_mix
            };
            candidates.push(SearchCandidate {
                action: act,
                visits,
                prior,
                q_hero,
                improved_prob: completed_q_policy[act as usize],
            });
        }

        candidates.sort_by(|a, b| {
            b.visits
                .cmp(&a.visits)
                .then_with(|| b.improved_prob.total_cmp(&a.improved_prob))
                .then_with(|| b.prior.total_cmp(&a.prior))
                .then_with(|| a.action.cmp(&b.action))
        });

        let best_action = candidates
            .first()
            .map(|c| c.action)
            .unwrap_or_else(|| self.root_mask.nth_set(0).unwrap());

        let np = self.root_state.config.num_players as usize;
        let has_backed_up_visits = !self.worlds.is_empty()
            && (self.sims_done > 0 || self.worlds.iter().any(|w| w.nodes[0].visits > 1));
        let backed_up_root_v = if !has_backed_up_visits {
            self.root_v
        } else {
            let mut total_root_visits: u64 = 0;
            let mut sum_w = [0.0f64; MAX_PLAYERS];
            for w in &self.worlds {
                let root = &w.nodes[0];
                total_root_visits += root.visits as u64;
                for p in 0..np {
                    sum_w[p] += root.w_vec[p] as f64;
                }
            }
            if total_root_visits > 0 {
                let inv = 1.0f64 / (total_root_visits as f64);
                let mut v = [0.0f32; MAX_PLAYERS];
                for p in 0..np {
                    v[p] = (sum_w[p] * inv) as f32;
                }
                v
            } else {
                self.root_v
            }
        };

        SearchAdvice {
            best_action,
            root_v: backed_up_root_v,
            completed_q_policy,
            candidates,
            sims_done: self.sims_done,
            nn_evals: self.nn_evals,
        }
    }
}

/// Tree-search bot backed by `SearchSession` with scratch and intra-turn subtree reuse.
pub struct SearchBot<'a> {
    net: &'a HarmoniesNet,
    cfg: SearchConfig,
    session: Option<SearchSession>,
    last_action: Option<u16>,
}

impl<'a> SearchBot<'a> {
    pub fn new(net: &'a HarmoniesNet, cfg: SearchConfig) -> Self {
        Self {
            net,
            cfg,
            session: None,
            last_action: None,
        }
    }
}

impl<'a> Bot for SearchBot<'a> {
    fn select_action(&mut self, state: &GameState, rng: &mut Rng) -> u16 {
        let seed = rng.next_u64();
        let adv = if let Some(ref mut sess) = self.session {
            if let Some(prev_act) = self.last_action {
                sess.advance(prev_act, *state, None, self.net, seed);
            } else {
                sess.reset_to(*state, None, self.net, seed);
            }
            sess.finish(self.net)
        } else {
            let mut sess = SearchSession::new(*state, self.net, self.cfg, seed);
            let adv = sess.finish(self.net);
            self.session = Some(sess);
            adv
        };
        self.last_action = Some(adv.best_action);
        adv.best_action
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bot::GreedyTurnBot;
    use crate::geometry::BoardSide;
    use crate::nn::Hrm1Config;
    use crate::state::GameConfig;

    #[test]
    fn snapshot_returns_backed_up_root_value() {
        let net = HarmoniesNet::init_random(Hrm1Config::base(), 0x1234_5678);
        let mut rng = Rng::new(0xDEAD_BEEF);
        let mut greedy = GreedyTurnBot;

        // 2P non-trivial mid-game position
        let cfg_2p = GameConfig::with_expansions(2, BoardSide::SideB, false, true, false, false);
        let mut st = GameState::new_game(cfg_2p, &mut rng);
        for _ in 0..18 {
            if st.phase == Phase::AwaitingRefill {
                st.apply_refill(&mut rng);
            } else if st.phase != Phase::GameOver {
                let a = greedy.select_action(&st, &mut rng);
                st.apply_action(a);
            }
        }
        while st.phase == Phase::AwaitingRefill {
            st.apply_refill(&mut rng);
        }

        let scfg0 = SearchConfig {
            sims: 0,
            num_worlds: 1,
            ..SearchConfig::default()
        };
        let sess0 = SearchSession::new(st, &net, scfg0, 777);
        let raw_0ply = sess0.snapshot().root_v;

        let scfg = SearchConfig {
            sims: 32,
            num_worlds: 2,
            ..SearchConfig::default()
        };
        let mut sess = SearchSession::new(st, &net, scfg, 777);
        let adv = sess.finish(&net);

        let mut expected = [0.0f32; MAX_PLAYERS];
        let mut total_v = 0u64;
        for w in &sess.worlds {
            total_v += w.nodes[0].visits as u64;
            for p in 0..2 {
                expected[p] += w.nodes[0].w_vec[p];
            }
        }
        for p in 0..2 {
            expected[p] /= total_v as f32;
            assert!(
                (adv.root_v[p] - expected[p]).abs() < 1e-5,
                "root_v[{p}] mismatch: got {} expected {}",
                adv.root_v[p],
                expected[p]
            );
        }
        let sum2: f32 = adv.root_v[0] + adv.root_v[1];
        assert!((sum2 - 1.0).abs() < 1e-4, "2P root_v sum={sum2}");
        let diff_0ply = (adv.root_v[0] - raw_0ply[0]).abs() + (adv.root_v[1] - raw_0ply[1]).abs();
        assert!(
            diff_0ply > 1e-6,
            "backed-up root_v should differ from raw 0-ply root_v (diff={diff_0ply})"
        );

        // 4P sum ~ 1.0
        let cfg_4p = GameConfig::crescendo(4, BoardSide::SideC, false);
        let st4 = GameState::new_game(cfg_4p, &mut rng);
        let mut sess4 = SearchSession::new(st4, &net, scfg, 888);
        let adv4 = sess4.finish(&net);
        let sum4: f32 = adv4.root_v[..4].iter().sum();
        assert!((sum4 - 1.0).abs() < 1e-4, "4P root_v sum={sum4}");

        // 1P Solo finite and in [0.0, 2.0]
        let cfg_1p = GameConfig::new(1, BoardSide::SideA, false);
        let st1 = GameState::new_game(cfg_1p, &mut rng);
        let mut sess1 = SearchSession::new(st1, &net, scfg, 999);
        let adv1 = sess1.finish(&net);
        assert!(
            adv1.root_v[0].is_finite() && (0.0..=2.0).contains(&adv1.root_v[0]),
            "1P root_v out of range: {}",
            adv1.root_v[0]
        );
    }

    #[test]
    fn subtree_reuse_widens_root_and_resets_across_refill() {
        let net = HarmoniesNet::init_random(Hrm1Config::base(), 0x55AA_1234);
        let mut rng = Rng::new(0x1357_2468);
        let cfg_2p = GameConfig::with_expansions(2, BoardSide::SideB, false, true, false, false);
        let mut st = GameState::new_game(cfg_2p, &mut rng);

        // Pick a group so we enter a high-branching PlaceToken state (>10 legal moves).
        let scfg = SearchConfig {
            sims: 48,
            num_worlds: 1,
            max_root_children: 24,
            max_internal_children: 10,
            add_gumbel_noise: true,
            reuse_subtree: true,
            min_new_sims: 0,
            ..SearchConfig::default()
        };
        let mut sess = SearchSession::new(st, &net, scfg, 101);
        let adv1 = sess.finish(&net);
        let act1 = adv1.best_action;
        st.apply_action(act1);
        assert_eq!(st.phase, Phase::TurnPlay);

        // Advance into the chosen child: should reuse the subtree and widen from <=10 to >10
        // (up to min(legal_count, 24)).
        let legal_cnt = st.canonical_actions().count() as usize;
        let reused = sess.advance(act1, st, None, &net, 202);
        assert!(reused, "expected intra-turn subtree reuse after PickGroup");
        assert!(sess.reused_last_advance());
        let expected_edges = legal_cnt.min(scfg.max_root_children);
        assert!(
            sess.worlds[0].nodes[0].edges.len() >= expected_edges,
            "promoted root should be widened to at least {expected_edges}, got {}",
            sess.worlds[0].nodes[0].edges.len()
        );
        // Should enforce min_new_sims floor (sims/4 = 12).
        assert!(
            sess.target_total_sims >= scfg.sims / 4,
            "target_total_sims={} below min_new_sims floor",
            sess.target_total_sims
        );
        let adv2 = sess.finish(&net);
        assert!(adv2.nn_evals <= sess.target_total_sims + 1);

        // Finish the turn to AwaitingRefill, apply refill, and verify strict reset boundary.
        let mut cur = st;
        let mut last_a = adv2.best_action;
        cur.apply_action(last_a);
        let mut greedy = GreedyTurnBot;
        while cur.phase == Phase::TurnPlay {
            last_a = greedy.select_action(&cur, &mut rng);
            cur.apply_action(last_a);
        }
        assert_eq!(cur.phase, Phase::AwaitingRefill);
        cur.apply_refill(&mut rng);
        let reused_after_refill = sess.advance(last_a, cur, None, &net, 303);
        assert!(
            !reused_after_refill,
            "subtree must strictly reset across RefillChance / player change"
        );
    }

    #[test]
    fn obs_hash_128_ignores_last_placed_key_and_distinguishes_obs() {
        let mut rng = Rng::new(0x9876_5432);
        let cfg = GameConfig::with_expansions(2, BoardSide::SideB, false, true, false, false);
        let mut st_a = GameState::new_game(cfg, &mut rng);
        let pick = st_a.canonical_actions().nth_set(0).unwrap();
        st_a.apply_action(pick);

        let mut st_b = st_a;
        st_b.last_placed_key = 7;
        assert_eq!(
            st_a.obs_hash_128(),
            st_b.obs_hash_128(),
            "obs_hash_128 must ignore last_placed_key"
        );

        let mut st_c = st_a;
        st_c.discarded_tokens[0] = st_c.discarded_tokens[0].wrapping_add(1);
        assert_ne!(
            st_a.obs_hash_128(),
            st_c.obs_hash_128(),
            "obs_hash_128 must include discarded_tokens"
        );

        // Verify unmasked NN output is bit-identical when only last_placed_key differs.
        let net = HarmoniesNet::init_random(Hrm1Config::base(), 0xAAAA_BBBB);
        let mut scratch = net.make_scratch();
        let obs_a = crate::obs::encode_obs_v1(&st_a, true, false);
        let obs_b = crate::obs::encode_obs_v1(&st_b, true, false);
        let out_a = net.forward(&obs_a, false, &mut scratch);
        let out_b = net.forward(&obs_b, false, &mut scratch);
        assert_eq!(out_a.policy_logits, out_b.policy_logits);
        assert_eq!(out_a.v_dec_win, out_b.v_dec_win);
    }
}
