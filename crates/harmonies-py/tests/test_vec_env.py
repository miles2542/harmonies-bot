from __future__ import annotations

import numpy as np
import pytest

import harmonies_py as hp


def alloc_obs_buffers(n: int) -> dict[str, np.ndarray]:
    return {
        "hero_hex": np.zeros((n, 26, 40), dtype=np.float32),
        "card_ids": np.zeros((n, 14), dtype=np.uint8),
        "card_feats": np.zeros((n, 14, 16), dtype=np.float32),
        "opp_card_ids": np.zeros((n, 3, 4), dtype=np.uint8),
        "opp_feats": np.zeros((n, 3, 48), dtype=np.float32),
        "holes": np.zeros((n, 5, 8), dtype=np.float32),
        "global_feats": np.zeros((n, 64), dtype=np.float32),
        "side_idx": np.zeros((n,), dtype=np.uint8),
        "active_seats": np.zeros((n,), dtype=np.uint8),
        "action_mask": np.zeros((n, 283), dtype=np.uint8),
    }


def alloc_step_buffers(n: int) -> dict[str, np.ndarray]:
    return {
        "done": np.zeros((n,), dtype=np.uint8),
        "win_targets": np.zeros((n, 4), dtype=np.float32),
        "final_scores": np.zeros((n, 4), dtype=np.float32),
        "final_cat_scores": np.zeros((n, 4, 9), dtype=np.float32),
        "final_cubes": np.zeros((n, 4), dtype=np.float32),
        "episode_turns": np.zeros((n,), dtype=np.int32),
        "has_afterstate": np.zeros((n,), dtype=np.uint8),
        "afterstate_seat": np.zeros((n,), dtype=np.uint8),
        "after_hero_hex": np.zeros((n, 26, 40), dtype=np.float32),
        "after_card_ids": np.zeros((n, 14), dtype=np.uint8),
        "after_card_feats": np.zeros((n, 14, 16), dtype=np.float32),
        "after_opp_card_ids": np.zeros((n, 3, 4), dtype=np.uint8),
        "after_opp_feats": np.zeros((n, 3, 48), dtype=np.float32),
        "after_holes": np.zeros((n, 5, 8), dtype=np.float32),
        "after_global_feats": np.zeros((n, 64), dtype=np.float32),
        "after_side_idx": np.zeros((n,), dtype=np.uint8),
        "after_active_seats": np.zeros((n,), dtype=np.uint8),
    }


def test_static_tables_and_curriculum_coverage() -> None:
    props = hp.static_card_props_v1()
    assert props.shape == (73, 22)
    assert props.dtype == np.float32
    assert np.all(props[0] == 0.0)
    assert np.all(np.isfinite(props))

    nbs = hp.neighbors_table()
    assert nbs.shape == (4, 26, 6)
    assert list(hp.hex_counts()) == [23, 25, 26, 25]

    env = hp.HarmoniesVecEnv(
        num_envs=128,
        seed=2026,
        mode_mix={
            "players": {1: 0.2, 2: 0.3, 3: 0.25, 4: 0.25},
            "sides": {"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25},
            "profiles": {
                "base": 0.25,
                "spirit": 0.25,
                "arena_b_pulse": 0.25,
                "crescendo_full": 0.25,
            },
        },
    )
    cfgs = env.config_summary()
    assert len(cfgs) == 128
    assert {c["num_players"] for c in cfgs} == {1, 2, 3, 4}
    assert {c["side"] for c in cfgs} == {"A", "B", "C", "D"}
    assert any(c["pulse"] for c in cfgs)
    assert any(c["whispers"] and c["sanctuaries"] for c in cfgs)


def test_vec_env_rollout_afterstates_and_terminals() -> None:
    n = 64
    env = hp.HarmoniesVecEnv(num_envs=n, seed=1337, use_canonical_mask=True, auto_step_forced=True)
    obs = alloc_obs_buffers(n)
    step = alloc_step_buffers(n)
    env.encode_into(**obs)

    rng = np.random.default_rng(7)
    total_dones = 0
    total_afterstates = 0
    saw_multiplayer_done = False

    for _ in range(250):
        mask = obs["action_mask"]
        legal_counts = mask.sum(axis=1)
        assert np.all(legal_counts >= 1), "every active state must have >= 1 legal action"

        # Vectorized uniform random legal action pick
        actions = np.empty((n,), dtype=np.uint16)
        for i in range(n):
            legal_ids = np.flatnonzero(mask[i])
            actions[i] = int(legal_ids[rng.integers(0, len(legal_ids))])

        prev_seats = obs["active_seats"].copy()
        env.step_into(actions, **obs, **step)

        assert np.all(np.isfinite(obs["hero_hex"]))
        assert np.all(np.isfinite(obs["card_feats"]))
        assert np.all(np.isfinite(obs["opp_feats"]))
        assert np.all(np.isfinite(obs["holes"]))
        assert np.all(np.isfinite(obs["global_feats"]))

        # Verify afterstate captures have is_afterstate == 1.0
        after_idxs = np.flatnonzero(step["has_afterstate"])
        total_afterstates += len(after_idxs)
        if len(after_idxs) > 0:
            assert np.all(step["after_global_feats"][after_idxs, 14] == 1.0)
            assert np.all(np.isfinite(step["after_hero_hex"][after_idxs]))

        # Verify terminal win_targets & 9-category score sums
        done_idxs = np.flatnonzero(step["done"])
        total_dones += len(done_idxs)
        for idx in done_idxs:
            np_prev = int(prev_seats[idx])
            assert step["episode_turns"][idx] > 0
            if np_prev >= 2:
                saw_multiplayer_done = True
                w = step["win_targets"][idx, :np_prev]
                assert np.isclose(w.sum(), 1.0, atol=1e-5), f"win_targets sum != 1: {w}"
                assert np.all(step["win_targets"][idx, np_prev:] == 0.0)
            else:
                assert step["win_targets"][idx, 0] >= 0.0
            for p in range(np_prev):
                cat_sum = step["final_cat_scores"][idx, p].sum()
                assert np.isclose(cat_sum, step["final_scores"][idx, p], atol=1e-4)

    assert total_afterstates > 500, f"expected many afterstates, got {total_afterstates}"
    assert total_dones >= 5, f"expected completed episodes, got {total_dones}"
    assert saw_multiplayer_done


def test_illegal_action_raises_value_error() -> None:
    n = 4
    env = hp.HarmoniesVecEnv(num_envs=n, seed=99)
    obs = alloc_obs_buffers(n)
    step = alloc_step_buffers(n)
    env.encode_into(**obs)

    bad_actions = np.zeros((n,), dtype=np.uint16)
    for i in range(n):
        illegal = np.flatnonzero(obs["action_mask"][i] == 0)
        bad_actions[i] = int(illegal[0])

    with pytest.raises(ValueError):
        env.step_into(bad_actions, **obs, **step)


def test_episode_ids_env_num_players_and_greedy_actions() -> None:
    n = 16
    env = hp.HarmoniesVecEnv(num_envs=n, seed=42)
    ep0 = env.episode_ids()
    np_arr = env.env_num_players()
    assert ep0.shape == (n,) and ep0.dtype == np.int64
    assert np.all(ep0 == 0)
    assert np_arr.shape == (n,) and np_arr.dtype == np.uint8
    assert np.all((np_arr >= 1) & (np_arr <= 4))

    obs = alloc_obs_buffers(n)
    step = alloc_step_buffers(n)
    env.encode_into(**obs)
    idxs = np.arange(n, dtype=np.int64)
    g_acts = env.select_greedy_actions(idxs)
    assert g_acts.shape == (n,) and g_acts.dtype == np.uint16
    for i in range(n):
        assert obs["action_mask"][i, int(g_acts[i])] == 1


def test_rust_arena_eval_greedy_vs_random() -> None:
    res = hp.rust_arena_eval(
        hero_spec="greedy",
        opp_spec="random",
        config_name="2p-arena",
        num_seeds=10,
        base_seed=42,
    )
    assert res["games_played"] == 20
    assert res["hero_win_rate"] > 0.90
    assert res["hero_mean_score"] > 65.0
    assert res["elo_delta"] > 100.0
    res2 = hp.rust_arena_eval(
        hero_spec="greedy",
        opp_spec="random",
        config_name="2p-arena",
        num_seeds=10,
        base_seed=42,
    )
    assert res["hero_win_rate"] == res2["hero_win_rate"]
    assert res["hero_mean_score"] == res2["hero_mean_score"]
