use crate::action::{
    ActionMask, DRAFT_RIVER_BASE, DRAFT_SANCTUARY_BASE, END_TURN_ACTION, NUM_ACTIONS,
    PICK_GROUP_BASE, PLACE_TOKEN_BASE, SETTLE_CUBE_BASE, STORE_SANCTUARY_CUBE_BASE,
};
use crate::bot::Bot;
use crate::nn::{
    EvalMode, HarmoniesNet, NnOutput, NnScratch, SCORE_PMF_BINS, SCORE_PMF_MIN, SCORE_PMF_STEP,
};
use crate::obs::{encode_obs_v1_into, ObsV1};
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
        let pmf = if is_afterstate {
            &out.pmf_after[0]
        } else {
            &out.pmf_dec[0]
        };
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
            v[0] = (exp_score / sum / 150.0).clamp(0.0, 2.0);
        }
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

struct WorldTree {
    nodes: Vec<Node>,
    rng: Rng,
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
    path_nodes: Vec<(usize, Option<usize>)>,
    sims_done: u32,
    target_total_sims: u32,
    nn_evals: u32,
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
                path_nodes: Vec::new(),
                sims_done: 0,
                target_total_sims: 0,
                nn_evals: 0,
                single_action_fast: Some(sole),
            };
        }

        let need_pmf = state.config.num_players == 1;
        if let Some(pre_obs) = root_obs {
            net.forward_into_mode(
                pre_obs,
                true,
                EvalMode::Decision { need_pmf },
                &mut scratch,
                &mut out,
            );
        } else {
            encode_obs_v1_into(&state, cfg.use_canonical_mask, false, &mut obs);
            net.forward_into_mode(
                &obs,
                true,
                EvalMode::Decision { need_pmf },
                &mut scratch,
                &mut out,
            );
        }
        let root_v = eval_value_vec(&state, &out, false);
        let root_logits = out.policy_logits;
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
            path_nodes: Vec::with_capacity(24),
            sims_done: 0,
            target_total_sims: cfg.sims.saturating_mul(num_worlds),
            nn_evals: 1,
            single_action_fast: None,
        }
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
                        encode_obs_v1_into(&st, self.cfg.use_canonical_mask, true, &mut self.obs);
                        net.forward_into_mode(
                            &self.obs,
                            false,
                            EvalMode::Afterstate { need_pmf },
                            &mut self.scratch,
                            &mut self.out,
                        );
                        self.nn_evals += 1;
                        let v_after = eval_value_vec(&st, &self.out, true);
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
                        encode_obs_v1_into(&st, self.cfg.use_canonical_mask, false, &mut self.obs);
                        net.forward_into_mode(
                            &self.obs,
                            true,
                            EvalMode::Decision { need_pmf },
                            &mut self.scratch,
                            &mut self.out,
                        );
                        self.nn_evals += 1;
                        let v_dec = eval_value_vec(&st, &self.out, false);
                        let pruned = select_pruned_children(
                            &mask,
                            &self.out.policy_logits,
                            self.cfg.max_internal_children,
                            false,
                        );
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
        let backed_up_root_v = if self.sims_done == 0 || self.worlds.is_empty() {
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

/// Tree-search bot backed by `SearchSession`.
pub struct SearchBot<'a> {
    net: &'a HarmoniesNet,
    cfg: SearchConfig,
}

impl<'a> SearchBot<'a> {
    pub fn new(net: &'a HarmoniesNet, cfg: SearchConfig) -> Self {
        Self { net, cfg }
    }
}

impl<'a> Bot for SearchBot<'a> {
    fn select_action(&mut self, state: &GameState, rng: &mut Rng) -> u16 {
        let seed = rng.next_u64();
        let mut session = SearchSession::new(*state, self.net, self.cfg, seed);
        session.finish(self.net).best_action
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
        let mut sess0 = SearchSession::new(st, &net, scfg0, 777);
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
}
