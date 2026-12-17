from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numba
import numpy as np
from lifelines import KaplanMeierFitter
from scipy.special import erf, logit
from scipy.stats import norm

from .state import CORE_BIO_NAMES, CORE_ENDPOINTS, PHYSIO_BOUNDS, FitOnlyPreprocessor, PatientBatch

@numba.njit
def _fenwick_add(bit, idx, val):
    n = len(bit)
    while idx < n:
        bit[idx] += val
        idx += idx & (-idx)

@numba.njit
def _fenwick_sum(bit, idx):
    s = 0.0
    while idx > 0:
        s += bit[idx]
        idx -= idx & (-idx)
    return s

@numba.njit
def fast_harrell_c(times: np.ndarray, events: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-times)
    t_s = times[order]
    e_s = events[order]
    r_s = scores[order]
    uniq = np.unique(r_s)
    m = len(uniq)
    ranks = np.searchsorted(uniq, r_s) + 1
    bit = np.zeros(m + 2, dtype=np.float64)
    num = 0.0
    den = 0.0
    n = len(t_s)
    i = 0
    while i < n:
        j = i
        while j < n and t_s[j] == t_s[i]:
            j += 1
        total_longer = _fenwick_sum(bit, m)
        for k in range(i, j):
            if e_s[k] == 1:
                rk = ranks[k]
                less = _fenwick_sum(bit, rk - 1)
                eq = _fenwick_sum(bit, rk) - less
                num += less + 0.5 * eq
                den += total_longer
        for k in range(i, j):
            if e_s[k] == 1:
                for l in range(i, j):
                    if e_s[l] == 0:
                        den += 1.0
                        if r_s[k] > r_s[l]:
                            num += 1.0
                        elif r_s[k] == r_s[l]:
                            num += 0.5
        for k in range(i, j):
            _fenwick_add(bit, ranks[k], 1.0)
        i = j
    return num / den if den > 0 else 0.5

@numba.njit(parallel=True)
def fast_particle_energy_score(z_part: np.ndarray, al_part: np.ndarray, yo_z: np.ndarray) -> float:
    n_obs = z_part.shape[0]
    m_tot = z_part.shape[1]
    d_dim = z_part.shape[2]
    es_out = np.zeros(n_obs, dtype=np.float64)
    valid = np.zeros(n_obs, dtype=np.int8)
    for i in numba.prange(n_obs):
        m_al = 0
        term1_sum = 0.0
        for m in range(m_tot):
            if al_part[i, m]:
                m_al += 1
                s2 = 0.0
                for d in range(d_dim):
                    df = float(z_part[i, m, d]) - float(yo_z[i, d])
                    s2 += df * df
                term1_sum += np.sqrt(s2)
        if m_al == 0:
            continue
        valid[i] = 1
        pair_sum = 0.0
        for m1 in range(m_tot):
            if not al_part[i, m1]:
                continue
            for m2 in range(m1 + 1, m_tot):
                if not al_part[i, m2]:
                    continue
                s2 = 0.0
                for d in range(d_dim):
                    df = float(z_part[i, m1, d]) - float(z_part[i, m2, d])
                    s2 += df * df
                pair_sum += np.sqrt(s2)
        es_out[i] = (term1_sum / float(m_al)) - (pair_sum / float(m_al * m_al))
    tot = 0.0
    cnt = 0
    for i in range(n_obs):
        if valid[i] == 1:
            tot += es_out[i]
            cnt += 1
    return tot / float(cnt) if cnt > 0 else 1.5

@dataclass
class PreparedEvalCache:
    n: int
    ep_masks: Dict[str, np.ndarray]
    ipcw_weights: Dict[str, np.ndarray]
    ipcw_targets: Dict[str, np.ndarray]
    obs_cif_horizons: Dict[str, np.ndarray]
    c_times: Dict[str, np.ndarray]
    c_events: Dict[str, np.ndarray]
    cooccur_w5: np.ndarray
    cooccur_y5: np.ndarray

def prepare_eval_cache(batch: PatientBatch) -> PreparedEvalCache:
    ep_masks, ipcw_w, ipcw_y, obs_cif, c_t, c_e = {}, {}, {}, {}, {}, {}
    horizons_days = np.array([1, 2, 3, 4, 5], dtype=float) * 365.25

    for ep in CORE_ENDPOINTS:
        mask = batch.at_risk[ep]
        ep_masks[ep] = mask
        t = batch.t_days[ep][mask]
        st = batch.status[ep][mask]
        cens_obs = (st == 0).astype(int)
        km_c = KaplanMeierFitter()
        km_c.fit(durations=np.minimum(t, 5.2 * 365.25), event_observed=cens_obs)
        sf_idx = km_c.survival_function_.index.values
        sf_val = np.clip(km_c.survival_function_["KM_estimate"].values, 0.03, 1.0)

        def g_at(tv):
            pos = np.clip(np.searchsorted(sf_idx, tv, side="right") - 1, 0, len(sf_val) - 1)
            return sf_val[pos]

        g_ti = g_at(np.maximum(t - 1e-3, 0.0))
        W = np.zeros((len(t), 5), dtype=np.float64)
        Y = np.zeros((len(t), 5), dtype=np.float64)
        cif_h = np.zeros(5, dtype=np.float64)

        for h_i, tau in enumerate(horizons_days):
            g_tau = float(g_at(np.array([tau]))[0])
            ev_by_tau = (t <= tau) & (st == 1)
            comp_by_tau = (t <= tau) & (st == 2)
            surv_past_tau = t > tau

            w_h = np.zeros(len(t), dtype=np.float64)
            w_h[ev_by_tau | comp_by_tau] = 1.0 / g_ti[ev_by_tau | comp_by_tau]
            w_h[surv_past_tau] = 1.0 / g_tau
            y_h = ev_by_tau.astype(np.float64)
            W[:, h_i] = w_h
            Y[:, h_i] = y_h
            cif_h[h_i] = float(np.mean(w_h * y_h))

        ipcw_w[ep] = W
        ipcw_y[ep] = Y
        obs_cif[ep] = cif_h
        c_t[ep] = np.minimum(t, 5.0 * 365.25)
        c_e[ep] = ((t <= 5.0 * 365.25) & (st == 1)).astype(np.int32)

    fu = batch.fu_days
    dth = batch.death_days
    tau5 = 5.0 * 365.25
    ev_times = np.column_stack([
        np.where(batch.at_risk[ep] & (batch.status[ep] == 1), batch.t_days[ep], np.inf)
        for ep in CORE_ENDPOINTS
    ])
    t_2nd = np.sort(ev_times, axis=1)[:, 1]
    has_2nd = np.isfinite(t_2nd)
    has_dth = np.isfinite(dth) & (dth <= fu)
    t_co = np.where(has_2nd, t_2nd, np.where(has_dth, dth, fu))
    st_co = np.where(has_2nd, 1, np.where(has_dth, 2, 0))
    cens_co = (st_co == 0) & (t_co < tau5)

    km_co = KaplanMeierFitter()
    km_co.fit(durations=np.minimum(t_co, 5.2 * 365.25), event_observed=cens_co.astype(int))
    s_i = km_co.survival_function_.index.values
    s_v = np.clip(km_co.survival_function_["KM_estimate"].values, 0.03, 1.0)
    g5 = float(s_v[np.clip(np.searchsorted(s_i, tau5, side="right") - 1, 0, len(s_v) - 1)])
    gt = s_v[np.clip(np.searchsorted(s_i, np.maximum(t_co - 1e-3, 0.0), side="right") - 1, 0, len(s_v) - 1)]

    ev5 = (t_co <= tau5) & (st_co == 1)
    comp5 = (t_co <= tau5) & (st_co == 2)
    surv5 = (~ev5) & (~comp5) & (t_co >= tau5)
    y_ge2 = ev5.astype(float)
    w_ge2 = np.where(ev5 | comp5, 1.0 / gt, np.where(surv5, 1.0 / g5, 0.0))

    return PreparedEvalCache(
        n=batch.n,
        ep_masks=ep_masks,
        ipcw_weights=ipcw_w,
        ipcw_targets=ipcw_y,
        obs_cif_horizons=obs_cif,
        c_times=c_t,
        c_events=c_e,
        cooccur_w5=w_ge2,
        cooccur_y5=y_ge2,
    )

def verify_rollout_safety(rollout_out: dict, batch: PatientBatch) -> Tuple[bool, str]:
    if int(rollout_out.get("post_death_violations", 0)) != 0:
        return False, "post_death_event"
    for ep in CORE_ENDPOINTS:
        p = rollout_out["cif_pred"][ep]
        if not np.all(np.isfinite(p)):
            return False, f"nonfinite_prob:{ep}"
        if float(np.min(p)) < -1e-7 or float(np.max(p)) > 1.0 + 1e-7:
            return False, f"prob_out_of_range:{ep}"
        if p.shape[1] >= 2 and float(np.min(np.diff(p, axis=1))) < -1e-5:
            return False, f"non_monotonic_cif:{ep}"
    if "bio_mean" in rollout_out and rollout_out["bio_mean"] is not None:
        bm = rollout_out["bio_mean"]
        if not np.all(np.isfinite(bm)):
            return False, "nonfinite_biomarker_mean"
        for j, bname in enumerate(CORE_BIO_NAMES):
            lo_p, hi_p = PHYSIO_BOUNDS[bname]
            if float(np.min(bm[:, :, j])) < lo_p - 1.0 or float(np.max(bm[:, :, j])) > hi_p + 1.0:
                return False, f"physio_bound_exceeded:{bname}"
    return True, "ok"

def gaussian_crps(mu: np.ndarray, sd: np.ndarray, y: np.ndarray) -> np.ndarray:
    s = np.maximum(sd, 1e-4)
    z = (y - mu) / s
    return s * (z * erf(z * 0.7071067811865475) + 0.7978845608028654 * np.exp(-0.5 * z * z) - 0.5641895835477563)

def evaluate_rollout_comprehensive(
    rollout_out: dict,
    batch: PatientBatch,
    cache: PreparedEvalCache,
    preproc: FitOnlyPreprocessor,
    complexity_score: float = 0.20,
    v0_reference: Optional[dict] = None,
    has_trajectory_outputs: bool = True,
) -> dict:
    ok, safety_msg = verify_rollout_safety(rollout_out, batch)
    if not ok:
        raise RuntimeError(safety_msg)

    ep_metrics = {}
    ibs_per_ep = []
    cal_err_per_ep = []
    oe_err_per_ep = []
    patient_ibs_contrib = {}

    for ep in CORE_ENDPOINTS:
        mask = cache.ep_masks[ep]
        P = np.clip(rollout_out["cif_pred"][ep][mask], 1e-7, 1.0 - 1e-7)
        W = cache.ipcw_weights[ep]
        Y = cache.ipcw_targets[ep]

        sq = W * ((Y - P) ** 2)
        bs_horizons = np.mean(sq, axis=0)
        trap_weights = np.array([1.0, 1.0, 1.0, 1.0, 0.5], dtype=np.float64) / 5.0
        pat_ibs = sq @ trap_weights
        ibs_5y = float(np.mean(pat_ibs))
        ibs_per_ep.append(ibs_5y)
        patient_ibs_contrib[ep] = pat_ibs

        p5 = P[:, 4]
        c_idx = float(fast_harrell_c(cache.c_times[ep], cache.c_events[ep], p5))
        obs5 = float(cache.obs_cif_horizons[ep][4])
        pred5 = float(np.mean(p5))
        oe_5y = obs5 / max(pred5, 1e-7)
        abs_rel_cal = abs(pred5 - obs5) / max(obs5, 1e-4)

        w5 = W[:, 4]
        y5 = Y[:, 4]
        valid_w = w5 > 0
        lp = logit(np.clip(p5[valid_w], 1e-6, 1.0 - 1e-6))
        yv = y5[valid_w]
        wv = w5[valid_w]
        lp_c = lp - np.average(lp, weights=wv)
        var_lp = float(np.average(lp_c ** 2, weights=wv))
        if var_lp > 1e-6:
            b0 = float(np.log(np.clip(oe_5y, 0.05, 20.0)))
            b1 = 1.0
            for _ in range(5):
                q = np.clip(1.0 / (1.0 + np.exp(-(b0 + b1 * lp))), 1e-6, 1.0 - 1e-6)
                wt = wv * q * (1.0 - q)
                g0 = float(np.sum(wv * (q - yv)))
                g1 = float(np.sum(wv * (q - yv) * lp))
                h00 = float(np.sum(wt)) + 1e-3
                h01 = float(np.sum(wt * lp))
                h11 = float(np.sum(wt * lp * lp)) + 1e-3
                det = max(h00 * h11 - h01 * h01, 1e-6)
                b0 -= (h11 * g0 - h01 * g1) / det
                b1 -= (-h01 * g0 + h00 * g1) / det
            cal_slope = float(np.clip(b1, 0.05, 5.0))
        else:
            cal_slope = 1.0
        cal_err_per_ep.append(0.5 * min(abs_rel_cal, 2.0) + 0.5 * min(abs(cal_slope - 1.0), 2.0))
        oe_err_per_ep.append(min(abs_rel_cal, 2.0))

        qs = np.quantile(p5, np.linspace(0.0, 1.0, 11))
        qs[0] -= 1e-9
        qs[-1] += 1e-9
        deciles = []
        for d_i in range(10):
            in_d = (p5 > qs[d_i]) & (p5 <= qs[d_i + 1])
            if np.sum(in_d) >= 20:
                deciles.append({
                    "decile": d_i + 1,
                    "n": int(np.sum(in_d)),
                    "pred_5y_pct": round(100.0 * float(np.mean(p5[in_d])), 4),
                    "obs_ipcw_5y_pct": round(100.0 * float(np.mean(W[in_d, 4] * Y[in_d, 4])), 4),
                })

        ep_metrics[ep] = {
            "n_at_risk": int(np.sum(mask)),
            "events_5y": int(np.sum(cache.c_events[ep])),
            "obs_5y_cif_pct": round(100.0 * obs5, 4),
            "pred_5y_cif_pct": round(100.0 * pred5, 4),
            "oe_ratio_5y": round(float(oe_5y), 4),
            "calibration_slope_5y": round(cal_slope, 4),
            "c_index_5y": round(c_idx, 4),
            "brier_1y": round(float(bs_horizons[0]), 6),
            "brier_3y": round(float(bs_horizons[2]), 6),
            "brier_5y": round(float(bs_horizons[4]), 6),
            "ibs_5y": round(ibs_5y, 6),
            "deciles_5y": deciles,
        }

    macro_ibs_5y = float(np.mean(ibs_per_ep))
    mean_c_5y = float(np.mean([ep_metrics[ep]["c_index_5y"] for ep in CORE_ENDPOINTS]))
    L_cal = float(np.mean(cal_err_per_ep))
    L_oe = float(np.mean(oe_err_per_ep))

    bio_summary = {}
    if has_trajectory_outputs and rollout_out.get("bio_mean") is not None:
        bm = rollout_out["bio_mean"]
        bsd = rollout_out["bio_sd"]
        q025 = rollout_out["bio_q025"]
        q975 = rollout_out["bio_q975"]

        z_crps_all = []
        cov95_all = []
        energy_list = []

        for yr in [1, 2, 3, 4, 5]:
            if yr not in batch.y_obs:
                continue
            yo = batch.y_obs[yr]
            t_idx = yr - 1
            alive_yr = (~np.isfinite(batch.death_days)) | (batch.death_days > yr * 365.25)

            yr_crps = []
            yr_mae = {}
            yr_cov = []
            for j, bname in enumerate(CORE_BIO_NAMES):
                obs_j = yo[:, j]
                mj = alive_yr & np.isfinite(obs_j)
                n_obs = int(np.sum(mj))
                if n_obs < 30:
                    continue
                sd_scale = preproc.bio_sd[j]
                mu_z = (bm[mj, t_idx, j] - preproc.bio_mean[j]) / sd_scale
                sd_z = bsd[mj, t_idx, j] / sd_scale
                y_z = (obs_j[mj] - preproc.bio_mean[j]) / sd_scale
                c_vec = gaussian_crps(mu_z, sd_z, y_z)
                yr_crps.append(float(np.mean(c_vec)))
                in_pi = (obs_j[mj] >= q025[mj, t_idx, j]) & (obs_j[mj] <= q975[mj, t_idx, j])
                yr_cov.append(float(np.mean(in_pi)))
                if yr in (1, 3, 5):
                    yr_mae[bname] = {
                        "n_obs": n_obs,
                        "mae_raw": round(float(np.mean(np.abs(bm[mj, t_idx, j] - obs_j[mj]))), 4),
                        "rmse_raw": round(float(np.sqrt(np.mean((bm[mj, t_idx, j] - obs_j[mj]) ** 2))), 4),
                        "crps_std": round(float(np.mean(c_vec)), 4),
                        "pi95_coverage": round(float(np.mean(in_pi)), 4),
                    }
            if yr_crps:
                z_crps_all.extend(yr_crps)
                cov95_all.extend(yr_cov)
                if yr in (1, 3, 5):
                    bio_summary[f"year_{yr}"] = yr_mae

            joint_ok = alive_yr & np.all(np.isfinite(yo), axis=1)
            if int(np.sum(joint_ok)) >= 50:
                yo_z = (yo[joint_ok] - preproc.bio_mean[None, :]) / preproc.bio_sd[None, :]
                zp = rollout_out.get("bio_z_particles")
                ap = rollout_out.get("bio_alive_particles")
                if zp is not None and ap is not None:
                    energy_list.append(float(fast_particle_energy_score(zp[joint_ok, t_idx], ap[joint_ok, t_idx], yo_z)))
                else:
                    mu_jz = (bm[joint_ok, t_idx, :] - preproc.bio_mean[None, :]) / preproc.bio_sd[None, :]
                    sd_jz = bsd[joint_ok, t_idx, :] / preproc.bio_sd[None, :]
                    diff_sq = np.sum((mu_jz - yo_z) ** 2 + sd_jz ** 2, axis=1)
                    spread_sq = np.sum(2.0 * (sd_jz ** 2), axis=1)
                    es = np.sqrt(np.maximum(diff_sq, 1e-6)) - 0.5 * np.sqrt(np.maximum(spread_sq, 1e-6))
                    energy_list.append(float(np.mean(es)))

        L_bio = float(np.mean(z_crps_all)) if z_crps_all else 0.50
        mean_cov95 = float(np.mean(cov95_all)) if cov95_all else np.nan
        mean_energy = float(np.mean(energy_list)) if energy_list else 1.50
        p_ge2 = np.clip(rollout_out.get("cooccur_ge2_5y", np.zeros(batch.n)), 0.0, 1.0)
        cooccur_brier = float(np.mean(cache.cooccur_w5 * ((cache.cooccur_y5 - p_ge2) ** 2)))
        L_joint = 0.70 * (mean_energy / 2.0) + 0.30 * (cooccur_brier * 100.0)
    else:
        L_bio = np.nan
        mean_cov95 = np.nan
        mean_energy = np.nan
        cooccur_brier = np.nan
        L_joint = np.nan

    if v0_reference is not None and np.isfinite(L_bio):
        r_ev = macro_ibs_5y / max(v0_reference["macro_ibs_5y"], 1e-7)
        v0_c = float(v0_reference.get("mean_c_5y", mean_c_5y))
        r_disc = (1.0 - mean_c_5y) / max(1.0 - v0_c, 0.05)
        r_bi = L_bio / max(v0_reference["L_bio"], 1e-7)
        r_jt = L_joint / max(v0_reference["L_joint"], 1e-7)
        v0_oe = float(v0_reference.get("L_oe", v0_reference.get("L_cal", 0.05)))
        cal_pen = 0.08 * max(0.0, L_oe - v0_oe)
        v0_comp = float(v0_reference.get("complexity_score", 0.20))
        comp_pen = 0.0035 * max(0.0, float(complexity_score) - v0_comp)
        J_obj = 0.45 * r_ev + 0.15 * r_disc + 0.25 * r_bi + 0.15 * r_jt + cal_pen + comp_pen
    else:
        J_obj = macro_ibs_5y

    return {
        "primary_macro_ibs_5y": round(macro_ibs_5y, 6),
        "macro_ibs_5y_raw": macro_ibs_5y,
        "mean_c_index_5y": round(mean_c_5y, 4),
        "mean_c_index_5y_raw": mean_c_5y,
        "L_bio_crps_std": round(float(L_bio), 5) if np.isfinite(L_bio) else None,
        "pi95_mean_coverage": round(float(mean_cov95), 4) if np.isfinite(mean_cov95) else None,
        "multivariate_energy_score": round(float(mean_energy), 4) if np.isfinite(mean_energy) else None,
        "multidisease_cooccur_ge2_brier_5y": round(float(cooccur_brier), 6) if np.isfinite(cooccur_brier) else None,
        "L_joint_raw": float(L_joint) if np.isfinite(L_joint) else None,
        "L_cal_raw": round(float(L_cal), 5),
        "L_oe_raw": round(float(L_oe), 5),
        "complexity_score": round(float(complexity_score), 4),
        "search_objective_J": round(float(J_obj), 6),
        "endpoints": ep_metrics,
        "biomarker_trajectories": bio_summary,
        "_patient_ibs_contrib": patient_ibs_contrib,
    }

def paired_bootstrap_macro_ibs(
    eval_a: dict,
    eval_b: dict,
    cache: PreparedEvalCache,
    n_boot: int = 1000,
    seed: int = 20261210,
) -> dict:
    rng = np.random.default_rng(seed)
    N = cache.n
    diff_full_by_ep = np.zeros((N, 4), dtype=np.float64)
    for j, ep in enumerate(CORE_ENDPOINTS):
        mask = cache.ep_masks[ep]
        scale = float(N) / max(float(np.sum(mask)), 1.0)
        da = eval_a["_patient_ibs_contrib"][ep]
        db = eval_b["_patient_ibs_contrib"][ep]
        diff_full_by_ep[mask, j] = (da - db) * scale

    point_ep_diffs = {
        ep: float(np.mean(eval_a["_patient_ibs_contrib"][ep]) - np.mean(eval_b["_patient_ibs_contrib"][ep]))
        for ep in CORE_ENDPOINTS
    }
    point_macro_diff = float(np.mean(list(point_ep_diffs.values())))

    boot_macro = np.empty(n_boot, dtype=np.float64)
    boot_eps = np.empty((n_boot, 4), dtype=np.float64)
    b_chunk = 100
    for s in range(0, n_boot, b_chunk):
        e = min(n_boot, s + b_chunk)
        m = e - s
        w_mat = rng.poisson(1.0, size=(m, N)).astype(np.float64)
        w_mat /= np.sum(w_mat, axis=1, keepdims=True)
        ep_means = w_mat @ diff_full_by_ep
        boot_eps[s:e] = ep_means
        boot_macro[s:e] = np.mean(ep_means, axis=1)

    ci_lo, ci_hi = np.quantile(boot_macro, [0.025, 0.975])
    se = max(float(np.std(boot_macro, ddof=1)), 1e-10)
    z_stat = point_macro_diff / se
    p_two = float(2.0 * norm.sf(abs(z_stat)))

    ep_cis = {}
    for j, ep in enumerate(CORE_ENDPOINTS):
        lo_j, hi_j = np.quantile(boot_eps[:, j], [0.025, 0.975])
        ep_cis[ep] = {
            "delta_ibs_5y": round(point_ep_diffs[ep], 6),
            "ci95": [round(float(lo_j), 6), round(float(hi_j), 6)],
        }

    return {
        "delta_macro_ibs_5y": round(point_macro_diff, 6),
        "ci95": [round(float(ci_lo), 6), round(float(ci_hi), 6)],
        "se": round(se, 6),
        "p_value_twosided": p_two,
        "per_endpoint": ep_cis,
    }
