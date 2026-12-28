#![allow(unsafe_code)]

use std::sync::atomic::{AtomicBool, Ordering};

use harmonies_core::{
    encode_obs_into, BoardSide, Bot, GameConfig, GameState, GreedyTurnBot, HarmoniesNet, NnOutput,
    ObsV1, Phase, Rng, HRM1_VERSION_V1, MAX_PLAYERS, NUM_ACTIONS, OBS_CARD_DIM, OBS_CARD_DIM_V1,
    OBS_CARD_SLOTS, OBS_GLOBAL_DIM, OBS_HEX_COUNT, OBS_HEX_DIM, OBS_HEX_DIM_V1, OBS_HOLE_COUNT,
    OBS_HOLE_DIM, OBS_OPP_ACTIVE_CARDS, OBS_OPP_COUNT, OBS_OPP_DIM, SCORE_PMF_BINS,
};
use numpy::{
    PyArray1, PyArray2, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

/// Disjoint-chunk mutable pointer wrapper for lock-free parallel Rayon writes into NumPy buffers.
#[derive(Copy, Clone)]
struct SyncPtr<T>(*mut T);
unsafe impl<T> Send for SyncPtr<T> {}
unsafe impl<T> Sync for SyncPtr<T> {}

impl<T> SyncPtr<T> {
    #[inline]
    unsafe fn slice_mut(&self, offset: usize, len: usize) -> &mut [T] {
        std::slice::from_raw_parts_mut(self.0.add(offset), len)
    }

    #[inline]
    unsafe fn write(&self, offset: usize, val: T) {
        *self.0.add(offset) = val;
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ModeMix {
    player_cdf: [(u8, f64); 4],
    side_cdf: [(BoardSide, f64); 4],
    profile_cdf: [(u8, f64); 5], // 0=base, 1=spirit, 2=arena_b_pulse, 3=crescendo_full, 4=custom
    custom_flags: [bool; 4],     // [nature_spirit, pulse, whispers, sanctuaries]
    side_explicit: bool,
}

impl Default for ModeMix {
    fn default() -> Self {
        Self {
            player_cdf: [(1, 0.05), (2, 0.60), (3, 0.80), (4, 1.00)],
            side_cdf: [
                (BoardSide::SideA, 0.25),
                (BoardSide::SideB, 0.60),
                (BoardSide::SideC, 0.80),
                (BoardSide::SideD, 1.00),
            ],
            profile_cdf: [(0, 0.10), (1, 0.25), (2, 0.50), (3, 1.00), (4, 1.00)],
            custom_flags: [true, true, true, true],
            side_explicit: false,
        }
    }
}

fn normalize_cdf<T: Copy, const N: usize>(items: &[(T, f64); N]) -> PyResult<[(T, f64); N]> {
    let mut sum = 0.0f64;
    for &(_, w) in items {
        if !w.is_finite() || w < 0.0 {
            return Err(PyValueError::new_err("mode_mix weights must be finite and >= 0"));
        }
        sum += w;
    }
    if sum <= 0.0 {
        return Err(PyValueError::new_err("mode_mix weights must have positive sum"));
    }
    let mut out = *items;
    let mut acc = 0.0f64;
    for i in 0..N {
        acc += items[i].1 / sum;
        out[i].1 = if i + 1 == N { 1.0 } else { acc };
    }
    Ok(out)
}

impl ModeMix {
    pub(crate) fn from_py_dict(dict: &Bound<'_, PyDict>) -> PyResult<Self> {
        let mut mix = Self::default();
        if let Some(p_obj) = dict.get_item("players")? {
            let p_dict = p_obj.downcast::<PyDict>()?;
            let mut weights = [(1u8, 0.0), (2u8, 0.0), (3u8, 0.0), (4u8, 0.0)];
            for (k, v) in p_dict.iter() {
                let np: u8 = k.extract()?;
                if !(1..=4).contains(&np) {
                    return Err(PyValueError::new_err(format!("invalid player count {np}")));
                }
                weights[(np - 1) as usize].1 = v.extract::<f64>()?;
            }
            mix.player_cdf = normalize_cdf(&weights)?;
        }
        if let Some(s_obj) = dict.get_item("sides")? {
            let s_dict = s_obj.downcast::<PyDict>()?;
            let mut weights = [
                (BoardSide::SideA, 0.0),
                (BoardSide::SideB, 0.0),
                (BoardSide::SideC, 0.0),
                (BoardSide::SideD, 0.0),
            ];
            for (k, v) in s_dict.iter() {
                let idx: usize = if let Ok(s) = k.extract::<String>() {
                    match s.to_ascii_uppercase().as_str() {
                        "A" | "SIDEA" | "SIDE_A" => 0,
                        "B" | "SIDEB" | "SIDE_B" => 1,
                        "C" | "SIDEC" | "SIDE_C" => 2,
                        "D" | "SIDED" | "SIDE_D" => 3,
                        _ => return Err(PyValueError::new_err(format!("invalid side '{s}'"))),
                    }
                } else {
                    let i: usize = k.extract()?;
                    if i >= 4 {
                        return Err(PyValueError::new_err(format!("invalid side index {i}")));
                    }
                    i
                };
                weights[idx].1 = v.extract::<f64>()?;
            }
            mix.side_cdf = normalize_cdf(&weights)?;
            mix.side_explicit = true;
        }
        if let Some(pr_obj) = dict.get_item("profiles")? {
            let pr_dict = pr_obj.downcast::<PyDict>()?;
            let mut weights = [(0u8, 0.0), (1, 0.0), (2, 0.0), (3, 0.0), (4, 0.0)];
            for (k, v) in pr_dict.iter() {
                let name: String = k.extract()?;
                let idx = match name.as_str() {
                    "base" => 0,
                    "spirit" => 1,
                    "arena_b_pulse" => 2,
                    "crescendo_full" => 3,
                    "custom" => 4,
                    _ => return Err(PyValueError::new_err(format!("unknown profile '{name}'"))),
                };
                weights[idx].1 = v.extract::<f64>()?;
            }
            mix.profile_cdf = normalize_cdf(&weights)?;
        }
        if let Some(cf_obj) = dict.get_item("custom_flags")? {
            let cf = cf_obj.downcast::<PyDict>()?;
            for (i, key) in ["nature_spirit", "pulse", "whispers", "sanctuaries"]
                .iter()
                .enumerate()
            {
                if let Some(val) = cf.get_item(*key)? {
                    mix.custom_flags[i] = val.extract::<bool>()?;
                }
            }
        }
        Ok(mix)
    }

    pub(crate) fn sample(&self, rng: &mut Rng) -> GameConfig {
        let u_p = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        let mut num_players = self.player_cdf[3].0;
        for &(np, c) in &self.player_cdf {
            if u_p <= c {
                num_players = np;
                break;
            }
        }

        let u_s = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        let mut side = self.side_cdf[3].0;
        for &(sd, c) in &self.side_cdf {
            if u_s <= c {
                side = sd;
                break;
            }
        }

        let u_pr = ((rng.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        let mut profile = self.profile_cdf[4].0;
        for &(pr, c) in &self.profile_cdf {
            if u_pr <= c {
                profile = pr;
                break;
            }
        }

        match profile {
            0 => GameConfig::new(num_players, side, false),
            1 => GameConfig::new(num_players, side, true),
            2 => {
                let s = if self.side_explicit {
                    side
                } else {
                    BoardSide::SideB
                };
                GameConfig::with_expansions(num_players, s, false, true, false, false)
            }
            3 => GameConfig::crescendo(num_players, side, true),
            _ => GameConfig::with_expansions(
                num_players,
                side,
                self.custom_flags[0],
                self.custom_flags[1],
                self.custom_flags[2],
                self.custom_flags[3],
            ),
        }
    }
}

struct EnvSlot {
    state: GameState,
    rng: Rng,
    episode_turns: i32,
    episode_id: i64,
}

#[derive(Copy, Clone)]
struct ObsWritePtrs {
    hero_hex: SyncPtr<f32>,
    card_ids: SyncPtr<u8>,
    card_feats: SyncPtr<f32>,
    opp_card_ids: SyncPtr<u8>,
    opp_feats: SyncPtr<f32>,
    holes: SyncPtr<f32>,
    global_feats: SyncPtr<f32>,
    side_idx: SyncPtr<u8>,
    active_seats: SyncPtr<u8>,
    action_mask: Option<SyncPtr<u8>>,
}

impl ObsWritePtrs {
    #[inline]
    unsafe fn write_obs(&self, env_idx: usize, obs: &ObsV1) {
        let hex_flat: &[f32] = std::slice::from_raw_parts(
            obs.hero_hex.as_ptr() as *const f32,
            OBS_HEX_COUNT * OBS_HEX_DIM,
        );
        self.hero_hex
            .slice_mut(env_idx * OBS_HEX_COUNT * OBS_HEX_DIM, OBS_HEX_COUNT * OBS_HEX_DIM)
            .copy_from_slice(hex_flat);

        self.card_ids
            .slice_mut(env_idx * OBS_CARD_SLOTS, OBS_CARD_SLOTS)
            .copy_from_slice(&obs.card_ids);

        let cf_flat: &[f32] = std::slice::from_raw_parts(
            obs.card_feats.as_ptr() as *const f32,
            OBS_CARD_SLOTS * OBS_CARD_DIM,
        );
        self.card_feats
            .slice_mut(env_idx * OBS_CARD_SLOTS * OBS_CARD_DIM, OBS_CARD_SLOTS * OBS_CARD_DIM)
            .copy_from_slice(cf_flat);

        let oci_flat: &[u8] = std::slice::from_raw_parts(
            obs.opp_card_ids.as_ptr() as *const u8,
            OBS_OPP_COUNT * OBS_OPP_ACTIVE_CARDS,
        );
        self.opp_card_ids
            .slice_mut(
                env_idx * OBS_OPP_COUNT * OBS_OPP_ACTIVE_CARDS,
                OBS_OPP_COUNT * OBS_OPP_ACTIVE_CARDS,
            )
            .copy_from_slice(oci_flat);

        let of_flat: &[f32] = std::slice::from_raw_parts(
            obs.opp_feats.as_ptr() as *const f32,
            OBS_OPP_COUNT * OBS_OPP_DIM,
        );
        self.opp_feats
            .slice_mut(env_idx * OBS_OPP_COUNT * OBS_OPP_DIM, OBS_OPP_COUNT * OBS_OPP_DIM)
            .copy_from_slice(of_flat);

        let holes_flat: &[f32] = std::slice::from_raw_parts(
            obs.holes.as_ptr() as *const f32,
            OBS_HOLE_COUNT * OBS_HOLE_DIM,
        );
        self.holes
            .slice_mut(env_idx * OBS_HOLE_COUNT * OBS_HOLE_DIM, OBS_HOLE_COUNT * OBS_HOLE_DIM)
            .copy_from_slice(holes_flat);

        self.global_feats
            .slice_mut(env_idx * OBS_GLOBAL_DIM, OBS_GLOBAL_DIM)
            .copy_from_slice(&obs.global_feats);

        self.side_idx.write(env_idx, obs.side_idx);
        self.active_seats.write(env_idx, obs.active_seats);

        if let Some(am) = self.action_mask {
            am.slice_mut(env_idx * NUM_ACTIONS, NUM_ACTIONS)
                .copy_from_slice(&obs.action_mask);
        }
    }
}

fn check_shape(actual: &[usize], expected: &[usize], name: &str) -> PyResult<()> {
    if actual != expected {
        return Err(PyValueError::new_err(format!(
            "{name} shape {actual:?} != expected {expected:?}"
        )));
    }
    Ok(())
}

fn check_c_contig_shape<'py>(
    arr: &impl PyUntypedArrayMethods<'py>,
    expected: &[usize],
    name: &str,
) -> PyResult<()> {
    check_shape(arr.shape(), expected, name)?;
    if !arr.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{name} must be C-contiguous"
        )));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn extract_obs_write_ptrs<'py>(
    n: usize,
    hero_hex: &Bound<'py, PyArray3<f32>>,
    card_ids: &Bound<'py, PyArray2<u8>>,
    card_feats: &Bound<'py, PyArray3<f32>>,
    opp_card_ids: &Bound<'py, PyArray3<u8>>,
    opp_feats: &Bound<'py, PyArray3<f32>>,
    holes: &Bound<'py, PyArray3<f32>>,
    global_feats: &Bound<'py, PyArray2<f32>>,
    side_idx: &Bound<'py, PyArray1<u8>>,
    active_seats: &Bound<'py, PyArray1<u8>>,
    action_mask: Option<&Bound<'py, PyArray2<u8>>>,
) -> PyResult<ObsWritePtrs> {
    check_c_contig_shape(hero_hex, &[n, OBS_HEX_COUNT, OBS_HEX_DIM], "hero_hex")?;
    check_c_contig_shape(card_ids, &[n, OBS_CARD_SLOTS], "card_ids")?;
    check_c_contig_shape(card_feats, &[n, OBS_CARD_SLOTS, OBS_CARD_DIM], "card_feats")?;
    check_c_contig_shape(
        opp_card_ids,
        &[n, OBS_OPP_COUNT, OBS_OPP_ACTIVE_CARDS],
        "opp_card_ids",
    )?;
    check_c_contig_shape(opp_feats, &[n, OBS_OPP_COUNT, OBS_OPP_DIM], "opp_feats")?;
    check_c_contig_shape(holes, &[n, OBS_HOLE_COUNT, OBS_HOLE_DIM], "holes")?;
    check_c_contig_shape(global_feats, &[n, OBS_GLOBAL_DIM], "global_feats")?;
    check_c_contig_shape(side_idx, &[n], "side_idx")?;
    check_c_contig_shape(active_seats, &[n], "active_seats")?;

    let am_ptr = if let Some(am) = action_mask {
        check_c_contig_shape(am, &[n, NUM_ACTIONS], "action_mask")?;
        Some(SyncPtr(unsafe { am.as_slice_mut()? }.as_mut_ptr()))
    } else {
        None
    };

    Ok(ObsWritePtrs {
        hero_hex: SyncPtr(unsafe { hero_hex.as_slice_mut()? }.as_mut_ptr()),
        card_ids: SyncPtr(unsafe { card_ids.as_slice_mut()? }.as_mut_ptr()),
        card_feats: SyncPtr(unsafe { card_feats.as_slice_mut()? }.as_mut_ptr()),
        opp_card_ids: SyncPtr(unsafe { opp_card_ids.as_slice_mut()? }.as_mut_ptr()),
        opp_feats: SyncPtr(unsafe { opp_feats.as_slice_mut()? }.as_mut_ptr()),
        holes: SyncPtr(unsafe { holes.as_slice_mut()? }.as_mut_ptr()),
        global_feats: SyncPtr(unsafe { global_feats.as_slice_mut()? }.as_mut_ptr()),
        side_idx: SyncPtr(unsafe { side_idx.as_slice_mut()? }.as_mut_ptr()),
        active_seats: SyncPtr(unsafe { active_seats.as_slice_mut()? }.as_mut_ptr()),
        action_mask: am_ptr,
    })
}

fn extract_actions_vec(actions: &Bound<'_, PyAny>, n: usize) -> PyResult<Vec<u16>> {
    if let Ok(a_u16) = actions.extract::<PyReadonlyArray1<'_, u16>>() {
        if a_u16.shape() != [n] {
            return Err(PyValueError::new_err("actions shape mismatch"));
        }
        return Ok(a_u16.as_slice()?.to_vec());
    }
    if let Ok(a_i32) = actions.extract::<PyReadonlyArray1<'_, i32>>() {
        if a_i32.shape() != [n] {
            return Err(PyValueError::new_err("actions shape mismatch"));
        }
        let mut out = Vec::with_capacity(n);
        for &v in a_i32.as_slice()? {
            if v < 0 || v >= NUM_ACTIONS as i32 {
                return Err(PyValueError::new_err(format!("action {v} out of range")));
            }
            out.push(v as u16);
        }
        return Ok(out);
    }
    if let Ok(a_i64) = actions.extract::<PyReadonlyArray1<'_, i64>>() {
        if a_i64.shape() != [n] {
            return Err(PyValueError::new_err("actions shape mismatch"));
        }
        let mut out = Vec::with_capacity(n);
        for &v in a_i64.as_slice()? {
            if v < 0 || v >= NUM_ACTIONS as i64 {
                return Err(PyValueError::new_err(format!("action {v} out of range")));
            }
            out.push(v as u16);
        }
        return Ok(out);
    }
    Err(PyValueError::new_err(
        "actions must be a 1D numpy array of uint16, int32, or int64",
    ))
}

#[pyclass]
pub struct HarmoniesVecEnv {
    envs: Vec<EnvSlot>,
    mode_mix: ModeMix,
    use_canonical_mask: bool,
    auto_step_forced: bool,
}

#[pymethods]
impl HarmoniesVecEnv {
    #[new]
    #[pyo3(signature = (num_envs, seed, mode_mix=None, use_canonical_mask=true, auto_step_forced=true))]
    fn new(
        num_envs: usize,
        seed: u64,
        mode_mix: Option<&Bound<'_, PyDict>>,
        use_canonical_mask: bool,
        auto_step_forced: bool,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        let mix = match mode_mix {
            Some(d) => ModeMix::from_py_dict(d)?,
            None => ModeMix::default(),
        };

        let mut envs = Vec::with_capacity(num_envs);
        for i in 0..num_envs {
            let env_seed = seed ^ ((i as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let mut rng = Rng::new(env_seed);
            let cfg = mix.sample(&mut rng);
            let state = GameState::new_game(cfg, &mut rng);
            envs.push(EnvSlot {
                state,
                rng,
                episode_turns: 0,
                episode_id: 0,
            });
        }

        Ok(Self {
            envs,
            mode_mix: mix,
            use_canonical_mask,
            auto_step_forced,
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    /// Parallel zero-copy write of all `num_envs` current observations into caller's NumPy buffers.
    #[allow(clippy::too_many_arguments)]
    fn encode_into<'py>(
        &self,
        py: Python<'py>,
        hero_hex: &Bound<'py, PyArray3<f32>>,
        card_ids: &Bound<'py, PyArray2<u8>>,
        card_feats: &Bound<'py, PyArray3<f32>>,
        opp_card_ids: &Bound<'py, PyArray3<u8>>,
        opp_feats: &Bound<'py, PyArray3<f32>>,
        holes: &Bound<'py, PyArray3<f32>>,
        global_feats: &Bound<'py, PyArray2<f32>>,
        side_idx: &Bound<'py, PyArray1<u8>>,
        active_seats: &Bound<'py, PyArray1<u8>>,
        action_mask: &Bound<'py, PyArray2<u8>>,
    ) -> PyResult<()> {
        let n = self.envs.len();
        let ptrs = extract_obs_write_ptrs(
            n,
            hero_hex,
            card_ids,
            card_feats,
            opp_card_ids,
            opp_feats,
            holes,
            global_feats,
            side_idx,
            active_seats,
            Some(action_mask),
        )?;
        let use_canon = self.use_canonical_mask;
        let envs = &self.envs;

        py.allow_threads(move || {
            envs.par_iter()
                .enumerate()
                .for_each_init(ObsV1::zeroed, |obs, (i, slot)| {
                    let is_after = slot.state.phase == Phase::AwaitingRefill;
                    encode_obs_into(&slot.state, use_canon, is_after, obs);
                    unsafe {
                        ptrs.write_obs(i, obs);
                    }
                });
        });
        Ok(())
    }

    /// Parallel zero-copy step of all `num_envs` environments with afterstate capture and auto-reset.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        actions,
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
        done,
        win_targets,
        final_scores,
        final_cat_scores,
        final_cubes,
        episode_turns,
        has_afterstate=None,
        afterstate_seat=None,
        after_hero_hex=None,
        after_card_ids=None,
        after_card_feats=None,
        after_opp_card_ids=None,
        after_opp_feats=None,
        after_holes=None,
        after_global_feats=None,
        after_side_idx=None,
        after_active_seats=None
    ))]
    fn step_into<'py>(
        &mut self,
        py: Python<'py>,
        actions: &Bound<'py, PyAny>,
        hero_hex: &Bound<'py, PyArray3<f32>>,
        card_ids: &Bound<'py, PyArray2<u8>>,
        card_feats: &Bound<'py, PyArray3<f32>>,
        opp_card_ids: &Bound<'py, PyArray3<u8>>,
        opp_feats: &Bound<'py, PyArray3<f32>>,
        holes: &Bound<'py, PyArray3<f32>>,
        global_feats: &Bound<'py, PyArray2<f32>>,
        side_idx: &Bound<'py, PyArray1<u8>>,
        active_seats: &Bound<'py, PyArray1<u8>>,
        action_mask: &Bound<'py, PyArray2<u8>>,
        done: &Bound<'py, PyArray1<u8>>,
        win_targets: &Bound<'py, PyArray2<f32>>,
        final_scores: &Bound<'py, PyArray2<f32>>,
        final_cat_scores: &Bound<'py, PyArray3<f32>>,
        final_cubes: &Bound<'py, PyArray2<f32>>,
        episode_turns: &Bound<'py, PyArray1<i32>>,
        has_afterstate: Option<&Bound<'py, PyArray1<u8>>>,
        afterstate_seat: Option<&Bound<'py, PyArray1<u8>>>,
        after_hero_hex: Option<&Bound<'py, PyArray3<f32>>>,
        after_card_ids: Option<&Bound<'py, PyArray2<u8>>>,
        after_card_feats: Option<&Bound<'py, PyArray3<f32>>>,
        after_opp_card_ids: Option<&Bound<'py, PyArray3<u8>>>,
        after_opp_feats: Option<&Bound<'py, PyArray3<f32>>>,
        after_holes: Option<&Bound<'py, PyArray3<f32>>>,
        after_global_feats: Option<&Bound<'py, PyArray2<f32>>>,
        after_side_idx: Option<&Bound<'py, PyArray1<u8>>>,
        after_active_seats: Option<&Bound<'py, PyArray1<u8>>>,
    ) -> PyResult<()> {
        let n = self.envs.len();
        let action_vec = extract_actions_vec(actions, n)?;

        let obs_ptrs = extract_obs_write_ptrs(
            n,
            hero_hex,
            card_ids,
            card_feats,
            opp_card_ids,
            opp_feats,
            holes,
            global_feats,
            side_idx,
            active_seats,
            Some(action_mask),
        )?;

        check_c_contig_shape(done, &[n], "done")?;
        check_c_contig_shape(win_targets, &[n, MAX_PLAYERS], "win_targets")?;
        check_c_contig_shape(final_scores, &[n, MAX_PLAYERS], "final_scores")?;
        check_c_contig_shape(final_cat_scores, &[n, MAX_PLAYERS, 9], "final_cat_scores")?;
        check_c_contig_shape(final_cubes, &[n, MAX_PLAYERS], "final_cubes")?;
        check_c_contig_shape(episode_turns, &[n], "episode_turns")?;

        let done_ptr = SyncPtr(unsafe { done.as_slice_mut()? }.as_mut_ptr());
        let win_ptr = SyncPtr(unsafe { win_targets.as_slice_mut()? }.as_mut_ptr());
        let score_ptr = SyncPtr(unsafe { final_scores.as_slice_mut()? }.as_mut_ptr());
        let cat_ptr = SyncPtr(unsafe { final_cat_scores.as_slice_mut()? }.as_mut_ptr());
        let cubes_ptr = SyncPtr(unsafe { final_cubes.as_slice_mut()? }.as_mut_ptr());
        let turns_ptr = SyncPtr(unsafe { episode_turns.as_slice_mut()? }.as_mut_ptr());

        let after_bundle: Option<(SyncPtr<u8>, SyncPtr<u8>, ObsWritePtrs)> =
            if let Some(ha) = has_afterstate {
                check_c_contig_shape(ha, &[n], "has_afterstate")?;
                let seat_arr = afterstate_seat.ok_or_else(|| {
                    PyValueError::new_err("afterstate_seat required when has_afterstate is set")
                })?;
                check_c_contig_shape(seat_arr, &[n], "afterstate_seat")?;
                let a_ptrs = extract_obs_write_ptrs(
                    n,
                    after_hero_hex.ok_or_else(|| PyValueError::new_err("after_hero_hex required"))?,
                    after_card_ids.ok_or_else(|| PyValueError::new_err("after_card_ids required"))?,
                    after_card_feats
                        .ok_or_else(|| PyValueError::new_err("after_card_feats required"))?,
                    after_opp_card_ids
                        .ok_or_else(|| PyValueError::new_err("after_opp_card_ids required"))?,
                    after_opp_feats
                        .ok_or_else(|| PyValueError::new_err("after_opp_feats required"))?,
                    after_holes.ok_or_else(|| PyValueError::new_err("after_holes required"))?,
                    after_global_feats
                        .ok_or_else(|| PyValueError::new_err("after_global_feats required"))?,
                    after_side_idx.ok_or_else(|| PyValueError::new_err("after_side_idx required"))?,
                    after_active_seats
                        .ok_or_else(|| PyValueError::new_err("after_active_seats required"))?,
                    None,
                )?;
                Some((
                    SyncPtr(unsafe { ha.as_slice_mut()? }.as_mut_ptr()),
                    SyncPtr(unsafe { seat_arr.as_slice_mut()? }.as_mut_ptr()),
                    a_ptrs,
                ))
            } else {
                None
            };

        let use_canon = self.use_canonical_mask;
        let auto_forced = self.auto_step_forced;
        let mix = &self.mode_mix;
        let envs = &mut self.envs;
        let illegal_flag = AtomicBool::new(false);

        py.allow_threads(|| {
            envs.par_iter_mut().enumerate().for_each_init(
                || (ObsV1::zeroed(), ObsV1::zeroed()),
                |(obs, after_obs), (i, slot)| {
                    unsafe {
                        done_ptr.write(i, 0);
                        turns_ptr.write(i, slot.episode_turns);
                        if let Some((ha_ptr, seat_ptr, _)) = after_bundle {
                            ha_ptr.write(i, 0);
                            seat_ptr.write(i, 0);
                        }
                    }

                    let act = action_vec[i];
                    let legal = if use_canon {
                        slot.state.canonical_actions()
                    } else {
                        slot.state.legal_actions()
                    };
                    if !legal.contains(act) {
                        illegal_flag.store(true, Ordering::Relaxed);
                        return;
                    }

                    slot.state.apply_action(act);
                    let mut captured_afterstate = false;

                    loop {
                        match slot.state.phase {
                            Phase::AwaitingRefill => {
                                if !captured_afterstate {
                                    if let Some((ha_ptr, seat_ptr, a_ptrs)) = after_bundle {
                                        encode_obs_into(&slot.state, use_canon, true, after_obs);
                                        unsafe {
                                            ha_ptr.write(i, 1);
                                            seat_ptr.write(i, slot.state.active_player);
                                            a_ptrs.write_obs(i, after_obs);
                                        }
                                    }
                                    captured_afterstate = true;
                                }
                                slot.episode_turns += 1;
                                slot.state.apply_refill(&mut slot.rng);
                            }
                            Phase::GameOver => {
                                let np = slot.state.config.num_players as usize;
                                let mut w_t = [0.0f32; MAX_PLAYERS];
                                let mut f_sc = [0.0f32; MAX_PLAYERS];
                                let mut f_cat = [0.0f32; MAX_PLAYERS * 9];
                                let mut f_cub = [0.0f32; MAX_PLAYERS];

                                if np == 1 {
                                    let sb = slot.state.score_player(0);
                                    w_t[0] = sb.total as f32 / 150.0;
                                    f_sc[0] = sb.total as f32;
                                    f_cub[0] = sb.cubes_placed as f32;
                                    write_cat_row(&mut f_cat[0..9], &sb);
                                } else {
                                    let wmask = slot.state.winners_mask();
                                    let wcnt = wmask.count_ones().max(1) as f32;
                                    let share = 1.0f32 / wcnt;
                                    for p in 0..np {
                                        let sb = slot.state.score_player(p);
                                        if (wmask & (1u8 << p)) != 0 {
                                            w_t[p] = share;
                                        }
                                        f_sc[p] = sb.total as f32;
                                        f_cub[p] = sb.cubes_placed as f32;
                                        write_cat_row(&mut f_cat[p * 9..(p + 1) * 9], &sb);
                                    }
                                }

                                unsafe {
                                    done_ptr.write(i, 1);
                                    win_ptr
                                        .slice_mut(i * MAX_PLAYERS, MAX_PLAYERS)
                                        .copy_from_slice(&w_t);
                                    score_ptr
                                        .slice_mut(i * MAX_PLAYERS, MAX_PLAYERS)
                                        .copy_from_slice(&f_sc);
                                    cat_ptr
                                        .slice_mut(i * MAX_PLAYERS * 9, MAX_PLAYERS * 9)
                                        .copy_from_slice(&f_cat);
                                    cubes_ptr
                                        .slice_mut(i * MAX_PLAYERS, MAX_PLAYERS)
                                        .copy_from_slice(&f_cub);
                                    turns_ptr.write(i, slot.episode_turns);
                                }

                                // Auto-reset with next sampled curriculum config.
                                let next_cfg = mix.sample(&mut slot.rng);
                                slot.state = GameState::new_game(next_cfg, &mut slot.rng);
                                slot.episode_turns = 0;
                                slot.episode_id += 1;
                                break;
                            }
                            Phase::ChooseSpirit | Phase::TurnPlay => {
                                if auto_forced {
                                    let m = if use_canon {
                                        slot.state.canonical_actions()
                                    } else {
                                        slot.state.legal_actions()
                                    };
                                    if m.count() == 1 {
                                        let sole = m.nth_set(0).unwrap();
                                        slot.state.apply_action(sole);
                                        continue;
                                    }
                                }
                                break;
                            }
                        }
                    }

                    encode_obs_into(&slot.state, use_canon, false, obs);
                    unsafe {
                        obs_ptrs.write_obs(i, obs);
                    }
                },
            );
        });

        if illegal_flag.load(Ordering::Relaxed) {
            return Err(PyValueError::new_err(
                "one or more environments received an illegal action",
            ));
        }
        Ok(())
    }

    fn active_players<'py>(&self, py: Python<'py>) -> PyResult<Py<PyArray1<i32>>> {
        let vals: Vec<i32> = self
            .envs
            .iter()
            .map(|e| e.state.active_player as i32)
            .collect();
        Ok(PyArray1::from_vec(py, vals).unbind())
    }

    fn episode_ids<'py>(&self, py: Python<'py>) -> PyResult<Py<PyArray1<i64>>> {
        let vals: Vec<i64> = self.envs.iter().map(|e| e.episode_id).collect();
        Ok(PyArray1::from_vec(py, vals).unbind())
    }

    fn env_num_players<'py>(&self, py: Python<'py>) -> PyResult<Py<PyArray1<u8>>> {
        let vals: Vec<u8> = self
            .envs
            .iter()
            .map(|e| e.state.config.num_players)
            .collect();
        Ok(PyArray1::from_vec(py, vals).unbind())
    }

    /// Runs `GreedyTurnBot` in parallel on the specified environment indices (for PFSP external anchor).
    fn select_greedy_actions<'py>(
        &self,
        py: Python<'py>,
        env_indices: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<Py<PyArray1<u16>>> {
        let idxs = env_indices.as_slice()?.to_vec();
        let n_envs = self.envs.len();
        for &idx in &idxs {
            if idx < 0 || (idx as usize) >= n_envs {
                return Err(PyValueError::new_err(format!("env index {idx} out of range")));
            }
        }
        let states: Vec<(GameState, u64)> = idxs
            .iter()
            .map(|&idx| {
                let e = &self.envs[idx as usize];
                (
                    e.state,
                    (idx as u64 + 1)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        ^ (e.episode_id as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
                        ^ (e.episode_turns as u64),
                )
            })
            .collect();
        let actions: Vec<u16> = py.allow_threads(move || {
            states
                .into_par_iter()
                .map(|(st, seed)| {
                    let mut bot = GreedyTurnBot;
                    let mut rng = Rng::new(seed);
                    bot.select_action(&st, &mut rng)
                })
                .collect()
        });
        Ok(PyArray1::from_vec(py, actions).unbind())
    }

    fn config_summary<'py>(&self, py: Python<'py>) -> PyResult<Vec<Py<PyDict>>> {
        let mut out = Vec::with_capacity(self.envs.len());
        for e in &self.envs {
            let c = e.state.config;
            let d = PyDict::new(py);
            d.set_item("num_players", c.num_players)?;
            d.set_item(
                "side",
                match c.side {
                    BoardSide::SideA => "A",
                    BoardSide::SideB => "B",
                    BoardSide::SideC => "C",
                    BoardSide::SideD => "D",
                },
            )?;
            d.set_item("nature_spirit", c.nature_spirit)?;
            d.set_item("pulse", c.pulse)?;
            d.set_item("whispers", c.whispers)?;
            d.set_item("sanctuaries", c.sanctuaries)?;
            out.push(d.unbind());
        }
        Ok(out)
    }
}

#[inline]
pub(crate) fn write_cat_row(dst: &mut [f32], sb: &harmonies_core::ScoreBreakdown) {
    dst[0] = sb.trees as f32;
    dst[1] = sb.mountains as f32;
    dst[2] = sb.fields as f32;
    dst[3] = sb.buildings as f32;
    dst[4] = sb.water as f32;
    dst[5] = sb.animals as f32;
    dst[6] = sb.spirit as f32;
    dst[7] = sb.whispers as f32;
    dst[8] = sb.sanctuaries as f32;
}

/// Evaluates an `HRM1` `f16` binary weight blob on a batch of `ObsV1` NumPy arrays using Rust
/// `HarmoniesNet` in parallel across Rayon threads (for exact PyTorch <-> Rust parity verification).
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    weights_bytes,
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
    mask_illegal=true,
    use_int8=false,
    num_threads=0
))]
pub fn rust_hrm1_forward_batch<'py>(
    py: Python<'py>,
    weights_bytes: &[u8],
    hero_hex: PyReadonlyArray3<'py, f32>,
    card_ids: PyReadonlyArray2<'py, u8>,
    card_feats: PyReadonlyArray3<'py, f32>,
    opp_card_ids: PyReadonlyArray3<'py, u8>,
    opp_feats: PyReadonlyArray3<'py, f32>,
    holes: PyReadonlyArray3<'py, f32>,
    global_feats: PyReadonlyArray2<'py, f32>,
    side_idx: PyReadonlyArray1<'py, u8>,
    active_seats: PyReadonlyArray1<'py, u8>,
    action_mask: PyReadonlyArray2<'py, u8>,
    mask_illegal: bool,
    use_int8: bool,
    num_threads: usize,
) -> PyResult<Py<PyDict>> {
    let net = HarmoniesNet::from_hrm1_bytes(weights_bytes)
        .map_err(PyValueError::new_err)?
        .with_int8(use_int8);
    let b = side_idx.shape()[0];

    let hh_dim = hero_hex.shape().get(2).copied().unwrap_or(0);
    let cf_dim = card_feats.shape().get(2).copied().unwrap_or(0);
    let allow_v1_dims = net.version() == HRM1_VERSION_V1;
    if !(hh_dim == OBS_HEX_DIM || (allow_v1_dims && hh_dim == OBS_HEX_DIM_V1)) {
        check_shape(hero_hex.shape(), &[b, OBS_HEX_COUNT, OBS_HEX_DIM], "hero_hex")?;
    } else {
        check_shape(hero_hex.shape(), &[b, OBS_HEX_COUNT, hh_dim], "hero_hex")?;
    }
    check_shape(card_ids.shape(), &[b, OBS_CARD_SLOTS], "card_ids")?;
    if !(cf_dim == OBS_CARD_DIM || (allow_v1_dims && cf_dim == OBS_CARD_DIM_V1)) {
        check_shape(card_feats.shape(), &[b, OBS_CARD_SLOTS, OBS_CARD_DIM], "card_feats")?;
    } else {
        check_shape(card_feats.shape(), &[b, OBS_CARD_SLOTS, cf_dim], "card_feats")?;
    }
    check_shape(
        opp_card_ids.shape(),
        &[b, OBS_OPP_COUNT, OBS_OPP_ACTIVE_CARDS],
        "opp_card_ids",
    )?;
    check_shape(opp_feats.shape(), &[b, OBS_OPP_COUNT, OBS_OPP_DIM], "opp_feats")?;
    check_shape(holes.shape(), &[b, OBS_HOLE_COUNT, OBS_HOLE_DIM], "holes")?;
    check_shape(global_feats.shape(), &[b, OBS_GLOBAL_DIM], "global_feats")?;
    check_shape(side_idx.shape(), &[b], "side_idx")?;
    check_shape(active_seats.shape(), &[b], "active_seats")?;
    check_shape(action_mask.shape(), &[b, NUM_ACTIONS], "action_mask")?;

    let hh = hero_hex.as_slice()?;
    let ci = card_ids.as_slice()?;
    let cf = card_feats.as_slice()?;
    let oci = opp_card_ids.as_slice()?;
    let of = opp_feats.as_slice()?;
    let ho = holes.as_slice()?;
    let gf = global_feats.as_slice()?;
    let si = side_idx.as_slice()?;
    let acs = active_seats.as_slice()?;
    let am = action_mask.as_slice()?;

    let mut obs_vec: Vec<ObsV1> = Vec::with_capacity(b);
    for i in 0..b {
        let mut o = ObsV1::zeroed();
        for h in 0..OBS_HEX_COUNT {
            let s = (i * OBS_HEX_COUNT + h) * hh_dim;
            o.hero_hex[h][..hh_dim].copy_from_slice(&hh[s..s + hh_dim]);
        }
        o.card_ids
            .copy_from_slice(&ci[i * OBS_CARD_SLOTS..(i + 1) * OBS_CARD_SLOTS]);
        for s_idx in 0..OBS_CARD_SLOTS {
            let s = (i * OBS_CARD_SLOTS + s_idx) * cf_dim;
            o.card_feats[s_idx][..cf_dim].copy_from_slice(&cf[s..s + cf_dim]);
        }
        for k in 0..OBS_OPP_COUNT {
            let s_ci = (i * OBS_OPP_COUNT + k) * OBS_OPP_ACTIVE_CARDS;
            o.opp_card_ids[k].copy_from_slice(&oci[s_ci..s_ci + OBS_OPP_ACTIVE_CARDS]);
            let s_of = (i * OBS_OPP_COUNT + k) * OBS_OPP_DIM;
            o.opp_feats[k].copy_from_slice(&of[s_of..s_of + OBS_OPP_DIM]);
        }
        for g in 0..OBS_HOLE_COUNT {
            let s = (i * OBS_HOLE_COUNT + g) * OBS_HOLE_DIM;
            o.holes[g].copy_from_slice(&ho[s..s + OBS_HOLE_DIM]);
        }
        o.global_feats
            .copy_from_slice(&gf[i * OBS_GLOBAL_DIM..(i + 1) * OBS_GLOBAL_DIM]);
        o.side_idx = si[i];
        o.active_seats = acs[i];
        o.action_mask
            .copy_from_slice(&am[i * NUM_ACTIONS..(i + 1) * NUM_ACTIONS]);
        obs_vec.push(o);
    }

    let outputs: Result<Vec<NnOutput>, String> = py.allow_threads(|| {
        let run = || {
            obs_vec
                .par_iter()
                .map_init(|| net.make_scratch(), |scratch, o| net.forward(o, mask_illegal, scratch))
                .collect()
        };
        if num_threads > 0 {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(num_threads)
                .build()
                .map_err(|e| format!("failed to build rayon pool: {e}"))?;
            Ok(pool.install(run))
        } else {
            Ok(run())
        }
    });
    let outputs = outputs.map_err(PyValueError::new_err)?;

    let mut pol_flat = Vec::with_capacity(b * NUM_ACTIONS);
    let mut v_dec_flat = Vec::with_capacity(b * MAX_PLAYERS);
    let mut pmf_dec_flat = Vec::with_capacity(b * MAX_PLAYERS * SCORE_PMF_BINS);
    let mut v_after_flat = Vec::with_capacity(b * MAX_PLAYERS);
    let mut pmf_after_flat = Vec::with_capacity(b * MAX_PLAYERS * SCORE_PMF_BINS);

    for out in &outputs {
        pol_flat.extend_from_slice(&out.policy_logits);
        v_dec_flat.extend_from_slice(&out.v_dec_win);
        for p in 0..MAX_PLAYERS {
            pmf_dec_flat.extend_from_slice(&out.pmf_dec[p]);
        }
        v_after_flat.extend_from_slice(&out.v_after_win);
        for p in 0..MAX_PLAYERS {
            pmf_after_flat.extend_from_slice(&out.pmf_after[p]);
        }
    }

    let d = PyDict::new(py);
    d.set_item(
        "policy_logits",
        PyArray1::from_vec(py, pol_flat).reshape([b, NUM_ACTIONS])?,
    )?;
    d.set_item(
        "v_dec_win",
        PyArray1::from_vec(py, v_dec_flat).reshape([b, MAX_PLAYERS])?,
    )?;
    d.set_item(
        "pmf_dec",
        PyArray1::from_vec(py, pmf_dec_flat).reshape([b, MAX_PLAYERS, SCORE_PMF_BINS])?,
    )?;
    d.set_item(
        "v_after_win",
        PyArray1::from_vec(py, v_after_flat).reshape([b, MAX_PLAYERS])?,
    )?;
    d.set_item(
        "pmf_after",
        PyArray1::from_vec(py, pmf_after_flat).reshape([b, MAX_PLAYERS, SCORE_PMF_BINS])?,
    )?;
    Ok(d.unbind())
}
