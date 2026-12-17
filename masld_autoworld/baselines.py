from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb
from sklearn.linear_model import LassoLarsIC

from .state import ALL_EVENTS, CORE_BIO_NAMES, CORE_ENDPOINTS, PHYSIO_BOUNDS, FitOnlyPreprocessor, PatientBatch, fast_alive_moments_and_quantiles
from .simulator import DiseaseSimulator, ProgramSpec, make_markov_baseline_spec

def build_agesex_baseline(preproc: FitOnlyPreprocessor) -> DiseaseSimulator:
    spec = ProgramSpec(
        candidate_id="AgeSex_Baseline",
        drift_ops=["ar1_diagonal"],
        cov_mode="diagonal",
        hazard_ops=["age_sex_only"],
        l2_hazard=25.0,
        l2_drift=100.0,
    )
    return DiseaseSimulator(spec, preproc)

def build_markov_baseline(preproc: FitOnlyPreprocessor) -> DiseaseSimulator:
    return DiseaseSimulator(make_markov_baseline_spec(), preproc)

class StaticCompetingRiskCox:
    has_trajectory_outputs = False

    def __init__(self, preproc: FitOnlyPreprocessor, l2_pen: float = 25.0):
        self.preproc = preproc
        self.l2_pen = l2_pen
        self.betas: Dict[str, np.ndarray] = {}
        self.fitted = False

    def _base_design(self, batch: PatientBatch, yr_1idx: int, idx_sel: Optional[np.ndarray] = None) -> np.ndarray:
        sl = slice(None) if idx_sel is None else idx_sel
        n = batch.n if idx_sel is None else len(idx_sel)
        bh = np.zeros((n, 5), dtype=float)
        bh[:, min(max(yr_1idx - 1, 0), 4)] = 1.0
        age_s = (batch.age0[sl] - 50.0) / 10.0
        male = (~batch.female[sl]).astype(float)
        return np.column_stack([
            bh,
            age_s,
            male,
            np.clip(batch.z0[sl], -4.0, 4.0),
            batch.smoke[sl],
            np.clip(batch.alc_g[sl] / 100.0, 0.0, 3.0),
            batch.proteinuria[sl],
            batch.k760_pos[sl],
            batch.d0["t2d"][sl],
            batch.d0["htn"][sl],
            batch.d0["cvd"][sl],
            batch.d0["ckd"][sl],
        ])

    def fit(self, train_batch: PatientBatch) -> "StaticCompetingRiskCox":
        for ep in ALL_EVENTS:
            if ep == "death":
                ar = np.ones(train_batch.n, dtype=bool)
                t_ev = np.where(np.isfinite(train_batch.death_days), train_batch.death_days, train_batch.fu_days)
                is_ev = np.isfinite(train_batch.death_days) & (train_batch.death_days <= train_batch.fu_days)
            else:
                ar = train_batch.at_risk[ep]
                t_ev = train_batch.t_days[ep]
                is_ev = train_batch.status[ep] == 1

            Xs, ys, es, ws = [], [], [], []
            for yr in range(1, 6):
                t_lo, t_hi = (yr - 1) * 365.25, yr * 365.25
                idx_a = np.where(ar & (t_ev > t_lo))[0]
                if len(idx_a) == 0:
                    continue
                ev_m = is_ev[idx_a] & (t_ev[idx_a] <= t_hi)
                ev_i, ct_i = idx_a[ev_m], idx_a[~ev_m]
                stride = 4 if len(ct_i) > 45_000 else 1
                ct_k = ct_i[::stride]
                sel = np.concatenate([ev_i, ct_k])
                Xs.append(self._base_design(train_batch, yr, sel))
                ys.append(np.concatenate([np.ones(len(ev_i)), np.zeros(len(ct_k))]))
                ws.append(np.concatenate([np.ones(len(ev_i)), np.full(len(ct_k), float(stride))]))
                es.append(np.clip((np.minimum(t_ev[sel], t_hi) - t_lo) / 365.25, 0.02, 1.0))

            X = np.vstack(Xs)
            y = np.concatenate(ys)
            w = np.concatenate(ws)
            e = np.concatenate(es)
            P = X.shape[1]
            pen = np.full(P, self.l2_pen)
            pen[:5] = 1e-3
            beta = np.zeros(P)
            beta[:5] = np.log(np.clip(np.sum(w * y) / max(np.sum(w * e), 1.0), 1e-6, 0.5))
            log_e = np.log(e)
            for _ in range(14):
                mu = np.exp(np.clip(X @ beta + log_e, -16.0, 4.0))
                g = X.T @ (w * (mu - y)) + pen * np.where(np.arange(P) < 5, 0.0, beta)
                if float(np.max(np.abs(g))) < 1e-4:
                    break
                H = (X.T * (w * mu)) @ X + np.diag(pen)
                step = np.linalg.solve(H, g)
                mx = float(np.max(np.abs(step)))
                beta = np.clip(beta - (min(1.0, 1.25 / mx) if mx > 1.25 else 1.0) * step, -12.0, 4.5)
            self.betas[ep] = beta
        self.fitted = True
        return self

    def rollout(self, batch: PatientBatch, horizon_years: int = 5, **kwargs) -> dict:
        N = batch.n
        H = int(horizon_years)
        cif_pred = {ep: np.zeros((N, H), dtype=np.float64) for ep in CORE_ENDPOINTS}
        death_cif = np.zeros((N, H), dtype=np.float64)
        surv_alive = np.ones(N, dtype=np.float64)
        surv_ep = {ep: batch.at_risk[ep].astype(np.float64) for ep in CORE_ENDPOINTS}
        cum_ep = {ep: np.zeros(N, dtype=np.float64) for ep in CORE_ENDPOINTS}
        cum_dth = np.zeros(N, dtype=np.float64)

        for t_idx in range(H):
            yr = t_idx + 1
            Xd = self._base_design(batch, yr)
            p_dth = 1.0 - np.exp(-np.exp(np.clip(Xd @ self.betas["death"], -16.0, 2.0)))
            cum_dth += surv_alive * p_dth
            death_cif[:, t_idx] = cum_dth
            for ep in CORE_ENDPOINTS:
                lam = np.exp(np.clip(Xd @ self.betas[ep], -16.0, 2.5))
                p_e = 1.0 - np.exp(-lam)
                cum_ep[ep] += surv_ep[ep] * (1.0 - 0.5 * p_dth) * p_e
                cif_pred[ep][:, t_idx] = cum_ep[ep]
                surv_ep[ep] *= (1.0 - p_dth) * (1.0 - p_e)
            surv_alive *= (1.0 - p_dth)

        return {
            "cif_pred": cif_pred,
            "death_cif": death_cif,
            "bio_mean": None,
            "post_death_violations": 0,
        }

class XGBoostRolloutSimulator:
    has_trajectory_outputs = True

    def __init__(self, preproc: FitOnlyPreprocessor):
        self.preproc = preproc
        self.bio_models: List[xgb.XGBRegressor] = []
        self.chol_noise: Optional[np.ndarray] = None
        self.haz_models: Dict[str, xgb.XGBRegressor] = {}
        self.fitted = False

    def _state_matrix(self, z: np.ndarray, age_t: np.ndarray, fem: np.ndarray, smk: np.ndarray, alc: np.ndarray, prot: np.ndarray, k760: np.ndarray, d_st: Dict[str, np.ndarray], yr_1idx: int) -> np.ndarray:
        return np.column_stack([
            np.full(len(z), float(yr_1idx)),
            (age_t - 50.0) / 10.0,
            fem.astype(float),
            z,
            smk,
            np.clip(alc / 100.0, 0.0, 3.0),
            prot,
            k760,
            d_st["t2d"],
            d_st["htn"],
            d_st["cvd"],
            d_st["ckd"],
        ]).astype(np.float32)

    def fit(self, train_batch: PatientBatch) -> "XGBoostRolloutSimulator":
        Xs, Ys = [], []
        if 1 in train_batch.y_obs:
            y1 = train_batch.y_obs[1]
            m01 = np.sum(np.isfinite(y1), axis=1) >= 7
            if np.sum(m01) > 120_000:
                idx_s = np.where(m01)[0][::2]
            else:
                idx_s = np.where(m01)[0]
            _, z1, _ = self.preproc.impute_and_standardize(y1[idx_s], train_batch.female[idx_s])
            d_sub = {k: v[idx_s] for k, v in train_batch.d0.items()}
            Xs.append(self._state_matrix(
                train_batch.z0[idx_s], train_batch.age0[idx_s], train_batch.female[idx_s],
                train_batch.smoke[idx_s], train_batch.alc_g[idx_s], train_batch.proteinuria[idx_s],
                train_batch.k760_pos[idx_s], d_sub, 1,
            ))
            dt = np.clip(np.nan_to_num(train_batch.y_obs_dt_yr[1][idx_s], nan=1.0), 0.5, 1.5)[:, None]
            Ys.append(np.clip((z1 - train_batch.z0[idx_s]) / dt, -3.0, 3.0))

        X_tr = np.vstack(Xs)
        Y_tr = np.vstack(Ys)
        preds = np.zeros_like(Y_tr)
        self.bio_models = []
        for j in range(9):
            reg = xgb.XGBRegressor(
                n_estimators=90, max_depth=4, learning_rate=0.07,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=10.0,
                n_jobs=8, random_state=2026 + j, tree_method="hist",
            )
            reg.fit(X_tr, Y_tr[:, j])
            preds[:, j] = reg.predict(X_tr)
            self.bio_models.append(reg)

        resid = Y_tr - preds
        cov = (resid.T @ resid) / max(len(resid) - 1, 1)
        self.chol_noise = np.linalg.cholesky(0.95 * cov + 0.05 * np.diag(np.clip(np.diag(cov), 1e-4, 1.5)))

        for ep_i, ep in enumerate(ALL_EVENTS):
            if ep == "death":
                ar = np.ones(train_batch.n, dtype=bool)
                t_ev = np.where(np.isfinite(train_batch.death_days), train_batch.death_days, train_batch.fu_days)
                is_ev = np.isfinite(train_batch.death_days) & (train_batch.death_days <= train_batch.fu_days)
            else:
                ar = train_batch.at_risk[ep]
                t_ev = train_batch.t_days[ep]
                is_ev = train_batch.status[ep] == 1

            Xh, yh, wh, eh = [], [], [], []
            for yr in range(1, 6):
                t_lo, t_hi = (yr - 1) * 365.25, yr * 365.25
                idx_a = np.where(ar & (t_ev > t_lo))[0]
                if len(idx_a) == 0:
                    continue
                ev_m = is_ev[idx_a] & (t_ev[idx_a] <= t_hi)
                ev_idx, ct_idx = idx_a[ev_m], idx_a[~ev_m]
                stride = 6 if len(ct_idx) > 40_000 else 1
                ct_k = ct_idx[::stride]
                sel = np.concatenate([ev_idx, ct_k])

                z_s = train_batch.z0[sel].copy()
                if yr > 1 and (yr - 1) in train_batch.y_obs:
                    yp = train_batch.y_obs[yr - 1][sel]
                    hp = np.sum(np.isfinite(yp), axis=1) >= 6
                    if np.any(hp):
                        _, zp, _ = self.preproc.impute_and_standardize(yp[hp], train_batch.female[sel][hp])
                        z_s[hp] = zp
                d_s = {
                    k: np.maximum(train_batch.d0[k][sel], ((train_batch.status[k][sel] == 1) & (train_batch.t_days[k][sel] <= t_lo)).astype(float))
                    if k in CORE_ENDPOINTS else train_batch.d0[k][sel]
                    for k in ["t2d", "htn", "cvd", "ckd"]
                }
                Xh.append(self._state_matrix(
                    z_s, train_batch.age0[sel] + yr - 1, train_batch.female[sel],
                    train_batch.smoke[sel], train_batch.alc_g[sel], train_batch.proteinuria[sel],
                    train_batch.k760_pos[sel], d_s, yr,
                ))
                exp_f = np.clip((np.minimum(t_ev[sel], t_hi) - t_lo) / 365.25, 0.02, 1.0)
                y_cnt = np.concatenate([np.ones(len(ev_idx)), np.zeros(len(ct_k))])
                yh.append(y_cnt / exp_f)
                wh.append(np.concatenate([np.ones(len(ev_idx)), np.full(len(ct_k), float(stride))]) * exp_f)

            X_all = np.vstack(Xh)
            y_rate = np.concatenate(yh).astype(np.float32)
            w_exp = np.concatenate(wh).astype(np.float32)
            base_score = float(np.clip(np.sum(w_exp * y_rate) / max(float(np.sum(w_exp)), 1.0), 1e-5, 0.2))
            hm = xgb.XGBRegressor(
                objective="count:poisson",
                base_score=base_score,
                n_estimators=100, max_depth=4, learning_rate=0.06,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=15.0, min_child_weight=25.0,
                max_delta_step=1.2, n_jobs=8, random_state=3030 + ep_i, tree_method="hist",
            )
            hm.fit(X_all, y_rate, sample_weight=w_exp)
            self.haz_models[ep] = hm

        self.fitted = True
        return self

    def rollout(self, batch: PatientBatch, horizon_years: int = 5, n_rollouts: int = 30, seed: int = 20261210, **kwargs) -> dict:
        N = batch.n
        H = int(horizon_years)
        M = int(n_rollouts)
        cif_pred = {ep: np.zeros((N, H), dtype=np.float64) for ep in CORE_ENDPOINTS}
        death_cif = np.zeros((N, H), dtype=np.float64)
        bio_mean = np.zeros((N, H, 9), dtype=np.float32)
        bio_sd = np.zeros((N, H, 9), dtype=np.float32)
        bio_q025 = np.zeros((N, H, 9), dtype=np.float32)
        bio_q50 = np.zeros((N, H, 9), dtype=np.float32)
        bio_q975 = np.zeros((N, H, 9), dtype=np.float32)
        cooccur_ge2 = np.zeros(N, dtype=np.float64)
        pair_mat_sum = np.zeros((4, 4), dtype=np.float64)
        order_lt_sum = np.zeros((4, 4), dtype=np.float64)
        order_eq_sum = np.zeros((4, 4), dtype=np.float64)
        m_es = M if (N * H * M <= 75_000_000) else min(M, 50)
        bio_z_particles = np.zeros((N, H, m_es, 9), dtype=np.float32)
        bio_alive_particles = np.zeros((N, H, m_es), dtype=bool)

        z_lo = (np.array([PHYSIO_BOUNDS[b][0] for b in CORE_BIO_NAMES]) - self.preproc.bio_mean) / self.preproc.bio_sd
        z_hi = (np.array([PHYSIO_BOUNDS[b][1] for b in CORE_BIO_NAMES]) - self.preproc.bio_mean) / self.preproc.bio_sd
        chunk_n = max(1000, min(N, 300_000 // max(M, 1)))

        for s_i in range(0, N, chunk_n):
            e_i = min(N, s_i + chunk_n)
            cn = e_i - s_i
            K = cn * M
            rng = np.random.default_rng(seed + s_i * 131)

            z = np.repeat(batch.z0[s_i:e_i], M, axis=0)
            age_t = np.repeat(batch.age0[s_i:e_i], M, axis=0)
            fem = np.repeat(batch.female[s_i:e_i], M, axis=0)
            smk = np.repeat(batch.smoke[s_i:e_i], M, axis=0)
            alc = np.repeat(batch.alc_g[s_i:e_i], M, axis=0)
            prot = np.repeat(batch.proteinuria[s_i:e_i], M, axis=0)
            k760 = np.repeat(batch.k760_pos[s_i:e_i], M, axis=0)

            alive = np.ones(K, dtype=bool)
            d_st = {k: np.repeat(batch.d0[k][s_i:e_i], M, axis=0).copy() for k in ["t2d", "htn", "cvd", "ckd"]}
            ar_rep = {ep: np.repeat(batch.at_risk[ep][s_i:e_i], M, axis=0) for ep in CORE_ENDPOINTS}

            rb_surv = np.ones(K, dtype=np.float64)
            rb_ar = {ep: ar_rep[ep].astype(np.float64) for ep in CORE_ENDPOINTS}
            rb_cif = {ep: np.zeros(K, dtype=np.float64) for ep in CORE_ENDPOINTS}
            rb_dth = np.zeros(K, dtype=np.float64)
            inc_s = {ep: np.zeros(K, dtype=bool) for ep in CORE_ENDPOINTS}
            inc_step = {ep: np.full(K, 99, dtype=np.int8) for ep in CORE_ENDPOINTS}

            for t_idx in range(H):
                X_cur = self._state_matrix(z, age_t, fem, smk, alc, prot, k760, d_st, t_idx + 1)
                lam_dth = np.clip(self.haz_models["death"].predict(X_cur), 1e-7, 2.0)
                p_dth = 1.0 - np.exp(-lam_dth)
                rb_dth += rb_surv * p_dth
                died = alive & (rng.random(K) < p_dth)

                for ep in CORE_ENDPOINTS:
                    lam_e = np.clip(self.haz_models[ep].predict(X_cur), 1e-7, 3.0)
                    pe_raw = 1.0 - np.exp(-lam_e)
                    p_ep = (1.0 - 0.5 * p_dth) * pe_raw
                    rb_cif[ep] += rb_ar[ep] * p_ep
                    rb_ar[ep] *= (1.0 - p_dth) * (1.0 - pe_raw)
                    cond_p = np.clip(p_ep / np.maximum(1.0 - p_dth, 1e-6), 0.0, 1.0)
                    ev_now = alive & (~died) & ar_rep[ep] & (~inc_s[ep]) & (rng.random(K) < cond_p)
                    inc_s[ep] |= ev_now
                    inc_step[ep] = np.where(ev_now, t_idx + 1, inc_step[ep])
                    if ep in d_st:
                        d_st[ep] = np.where(ev_now, 1.0, d_st[ep])

                rb_surv *= (1.0 - p_dth)
                alive = alive & (~died)

                dz = np.column_stack([m.predict(X_cur) for m in self.bio_models])
                eps = rng.standard_normal((K, 9)) @ self.chol_noise.T
                z_next = np.clip(z + dz + eps, z_lo[None, :], z_hi[None, :])
                z = np.where(alive[:, None], z_next, z)
                age_t = age_t + 1.0

                death_cif[s_i:e_i, t_idx] = np.mean(rb_dth.reshape(cn, M), axis=1)
                for ep in CORE_ENDPOINTS:
                    cif_pred[ep][s_i:e_i, t_idx] = np.mean(rb_cif[ep].reshape(cn, M), axis=1)

                x_obs = (z * self.preproc.bio_sd[None, :] + self.preproc.bio_mean[None, :]).reshape(cn, M, 9)
                al2 = alive.reshape(cn, M)
                z_3d = z.reshape(cn, M, 9)
                bio_z_particles[s_i:e_i, t_idx] = z_3d[:, :m_es, :].astype(np.float32)
                bio_alive_particles[s_i:e_i, t_idx] = al2[:, :m_es]
                mu_k, sd_k, q025_k, q50_k, q975_k = fast_alive_moments_and_quantiles(x_obs, al2)
                bio_mean[s_i:e_i, t_idx] = mu_k
                bio_sd[s_i:e_i, t_idx] = sd_k
                bio_q025[s_i:e_i, t_idx], bio_q50[s_i:e_i, t_idx], bio_q975[s_i:e_i, t_idx] = q025_k, q50_k, q975_k

            inc_mat = np.stack([inc_s[ep].reshape(cn, M) for ep in CORE_ENDPOINTS], axis=-1).astype(np.float64)
            step_mat = np.stack([inc_step[ep].reshape(cn, M) for ep in CORE_ENDPOINTS], axis=-1)
            cooccur_ge2[s_i:e_i] = np.mean(np.sum(inc_mat, axis=-1) >= 2.0, axis=1)
            pair_mat_sum += np.einsum("nmi,nmj->ij", inc_mat, inc_mat) / float(M)
            both_occ = (step_mat[:, :, :, None] <= H) & (step_mat[:, :, None, :] <= H)
            order_lt_sum += np.sum(both_occ & (step_mat[:, :, :, None] < step_mat[:, :, None, :]), axis=(0, 1)) / float(M)
            order_eq_sum += np.sum(both_occ & (step_mat[:, :, :, None] == step_mat[:, :, None, :]), axis=(0, 1)) / float(M)

        return {
            "cif_pred": cif_pred, "death_cif": death_cif,
            "bio_mean": bio_mean, "bio_sd": bio_sd,
            "bio_q025": bio_q025, "bio_q50": bio_q50, "bio_q975": bio_q975,
            "bio_z_particles": bio_z_particles, "bio_alive_particles": bio_alive_particles,
            "cooccur_ge2_5y": cooccur_ge2,
            "pairwise_cooccur_5y": (pair_mat_sum / max(N, 1)).tolist(),
            "order_precedence_lt_5y": (order_lt_sum / max(N, 1)).tolist(),
            "order_precedence_eq_5y": (order_eq_sum / max(N, 1)).tolist(),
            "post_death_violations": 0,
        }

class _CausalDiseaseTransformerNet(nn.Module):
    def __init__(self, in_dim: int = 20, d_model: int = 64, nhead: int = 4, num_layers: int = 2):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, d_model)
        self.time_emb = nn.Embedding(8, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=128,
            dropout=0.08, activation="gelu", batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.bio_mu_head = nn.Linear(d_model, 9)
        self.bio_logsd_head = nn.Linear(d_model, 9)
        self.log_haz_head = nn.Linear(d_model, 5)

    def forward(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, _ = x_seq.shape
        t_ids = torch.arange(T, device=x_seq.device).unsqueeze(0).expand(B, T)
        h = self.input_proj(x_seq) + self.time_emb(t_ids)
        mask = torch.triu(torch.full((T, T), float("-inf"), device=x_seq.device), diagonal=1)
        h_out = self.transformer(h, mask=mask)
        dz_mu = torch.clamp(self.bio_mu_head(h_out), -2.5, 2.5)
        dz_sd = torch.exp(torch.clamp(self.bio_logsd_head(h_out), -2.5, 0.6))
        log_haz = torch.clamp(self.log_haz_head(h_out), -14.0, 2.0)
        return dz_mu, dz_sd, log_haz

class LongitudinalTransformerSimulator:
    has_trajectory_outputs = True

    def __init__(self, preproc: FitOnlyPreprocessor, epochs: int = 12, batch_size: int = 2048, seed: int = 20261210):
        self.preproc = preproc
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.net: Optional[_CausalDiseaseTransformerNet] = None
        self.fitted = False

    def _build_token(self, z, age_t, fem, smk, alc, prot, k760, d_t2d, d_htn, d_cvd, d_ckd):
        return np.column_stack([
            (age_t - 50.0) / 10.0,
            fem.astype(float),
            np.clip(z, -4.0, 4.0),
            smk,
            np.clip(alc / 100.0, 0.0, 3.0),
            prot,
            k760,
            d_t2d, d_htn, d_cvd, d_ckd,
            (d_t2d > 0.5).astype(float) * (z[:, 8] < -0.5).astype(float),
        ]).astype(np.float32)

    def fit(self, train_batch: PatientBatch) -> "LongitudinalTransformerSimulator":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        N = train_batch.n
        any_ev = np.zeros(N, dtype=bool)
        for ep in CORE_ENDPOINTS:
            any_ev |= (train_batch.status[ep] == 1) & (train_batch.t_days[ep] <= 5.0 * 365.25)
        any_ev |= np.isfinite(train_batch.death_days) & (train_batch.death_days <= 5.0 * 365.25)
        ev_idx = np.where(any_ev)[0]
        ct_idx = np.where(~any_ev)[0]
        stride = max(1, len(ct_idx) // 130_000)
        ct_keep = ct_idx[::stride]
        sel = np.concatenate([ev_idx, ct_keep])
        samp_w = np.concatenate([np.ones(len(ev_idx), dtype=np.float32), np.full(len(ct_keep), float(stride), dtype=np.float32)])
        Ns = len(sel)

        X_seq = np.zeros((Ns, 5, 20), dtype=np.float32)
        dZ_tgt = np.zeros((Ns, 5, 9), dtype=np.float32)
        dZ_msk = np.zeros((Ns, 5, 9), dtype=np.float32)
        ev_tgt = np.zeros((Ns, 5, 5), dtype=np.float32)
        ev_exp = np.zeros((Ns, 5, 5), dtype=np.float32)

        z_locf = train_batch.z0[sel].copy()
        for t_i in range(5):
            yr = t_i + 1
            t_lo, t_hi = t_i * 365.25, yr * 365.25
            if t_i > 0 and t_i in train_batch.y_obs:
                yp = train_batch.y_obs[t_i][sel]
                hp = np.sum(np.isfinite(yp), axis=1) >= 6
                if np.any(hp):
                    _, zp, _ = self.preproc.impute_and_standardize(yp[hp], train_batch.female[sel][hp])
                    z_locf[hp] = zp

            d_t2d = np.maximum(train_batch.d0["t2d"][sel], ((train_batch.status["t2d"][sel] == 1) & (train_batch.t_days["t2d"][sel] <= t_lo)).astype(float))
            d_cvd = np.maximum(train_batch.d0["cvd"][sel], ((train_batch.status["cvd"][sel] == 1) & (train_batch.t_days["cvd"][sel] <= t_lo)).astype(float))
            d_ckd = np.maximum(train_batch.d0["ckd"][sel], ((train_batch.status["ckd"][sel] == 1) & (train_batch.t_days["ckd"][sel] <= t_lo)).astype(float))

            X_seq[:, t_i, :] = self._build_token(
                z_locf, train_batch.age0[sel] + t_i, train_batch.female[sel],
                train_batch.smoke[sel], train_batch.alc_g[sel], train_batch.proteinuria[sel],
                train_batch.k760_pos[sel], d_t2d, train_batch.d0["htn"][sel], d_cvd, d_ckd,
            )

            if yr in train_batch.y_obs:
                yn = train_batch.y_obs[yr][sel]
                obs_m = np.isfinite(yn)
                yn_c, zn_c, _ = self.preproc.impute_and_standardize(yn, train_batch.female[sel])
                dZ_tgt[:, t_i, :] = np.clip(zn_c - z_locf, -3.0, 3.0)
                dZ_msk[:, t_i, :] = obs_m.astype(np.float32)

            for e_j, ep in enumerate(ALL_EVENTS):
                if ep == "death":
                    ar_e = np.ones(Ns, dtype=bool)
                    te = np.where(np.isfinite(train_batch.death_days[sel]), train_batch.death_days[sel], train_batch.fu_days[sel])
                    ise = np.isfinite(train_batch.death_days[sel]) & (train_batch.death_days[sel] <= train_batch.fu_days[sel])
                else:
                    ar_e = train_batch.at_risk[ep][sel]
                    te = train_batch.t_days[ep][sel]
                    ise = train_batch.status[ep][sel] == 1
                active = ar_e & (te > t_lo)
                ev_exp[active, t_i, e_j] = np.clip((np.minimum(te[active], t_hi) - t_lo) / 365.25, 0.02, 1.0)
                ev_tgt[active & ise & (te <= t_hi), t_i, e_j] = 1.0

        self.net = _CausalDiseaseTransformerNet(in_dim=20, d_model=64, nhead=4, num_layers=2)
        with torch.no_grad():
            emp_rates = np.sum(samp_w[:, None, None] * ev_tgt, axis=(0, 1)) / np.maximum(np.sum(samp_w[:, None, None] * ev_exp, axis=(0, 1)), 1.0)
            self.net.log_haz_head.bias.copy_(torch.tensor(np.log(np.clip(emp_rates, 1e-5, 0.2)), dtype=torch.float32))

        opt = torch.optim.AdamW(self.net.parameters(), lr=2.5e-3, weight_decay=1e-3)
        self.net.train()
        rng = np.random.default_rng(self.seed)

        for _ in range(self.epochs):
            perm = rng.permutation(Ns)
            for b0 in range(0, Ns, self.batch_size):
                bi = perm[b0: b0 + self.batch_size]
                xb = torch.from_numpy(X_seq[bi])
                zb = torch.from_numpy(dZ_tgt[bi])
                mb = torch.from_numpy(dZ_msk[bi])
                yb = torch.from_numpy(ev_tgt[bi])
                eb = torch.from_numpy(ev_exp[bi])
                wb = torch.from_numpy(samp_w[bi]).view(-1, 1, 1)

                mu, sd, lhaz = self.net(xb)
                nll_bio = 0.5 * (((zb - mu) / sd) ** 2 + 2.0 * torch.log(sd)) * mb
                loss_bio = torch.sum(nll_bio) / torch.clamp(torch.sum(mb), min=1.0)
                lam = torch.exp(lhaz) * eb
                nll_haz = wb * (lam - yb * lhaz) * (eb > 0).float()
                loss_haz = torch.sum(nll_haz) / float(len(bi))

                loss = loss_haz + 0.35 * loss_bio
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 2.0)
                opt.step()

        self.net.eval()
        self.fitted = True
        return self

    def rollout(self, batch: PatientBatch, horizon_years: int = 5, n_rollouts: int = 30, seed: int = 20261210, **kwargs) -> dict:
        assert self.fitted and self.net is not None
        N = batch.n
        H = int(horizon_years)
        M = int(n_rollouts)
        cif_pred = {ep: np.zeros((N, H), dtype=np.float64) for ep in CORE_ENDPOINTS}
        death_cif = np.zeros((N, H), dtype=np.float64)
        bio_mean = np.zeros((N, H, 9), dtype=np.float32)
        bio_sd = np.zeros((N, H, 9), dtype=np.float32)
        bio_q025 = np.zeros((N, H, 9), dtype=np.float32)
        bio_q50 = np.zeros((N, H, 9), dtype=np.float32)
        bio_q975 = np.zeros((N, H, 9), dtype=np.float32)
        cooccur_ge2 = np.zeros(N, dtype=np.float64)
        pair_mat_sum = np.zeros((4, 4), dtype=np.float64)
        order_lt_sum = np.zeros((4, 4), dtype=np.float64)
        order_eq_sum = np.zeros((4, 4), dtype=np.float64)
        m_es = M if (N * H * M <= 75_000_000) else min(M, 50)
        bio_z_particles = np.zeros((N, H, m_es, 9), dtype=np.float32)
        bio_alive_particles = np.zeros((N, H, m_es), dtype=bool)

        z_lo = (np.array([PHYSIO_BOUNDS[b][0] for b in CORE_BIO_NAMES]) - self.preproc.bio_mean) / self.preproc.bio_sd
        z_hi = (np.array([PHYSIO_BOUNDS[b][1] for b in CORE_BIO_NAMES]) - self.preproc.bio_mean) / self.preproc.bio_sd
        chunk_n = max(500, min(N, 90_000 // max(M, 1)))

        with torch.no_grad():
            for s_i in range(0, N, chunk_n):
                e_i = min(N, s_i + chunk_n)
                cn = e_i - s_i
                K = cn * M
                rng = np.random.default_rng(seed + s_i * 131)

                z = np.repeat(batch.z0[s_i:e_i], M, axis=0)
                age_t = np.repeat(batch.age0[s_i:e_i], M, axis=0)
                fem = np.repeat(batch.female[s_i:e_i], M, axis=0)
                smk = np.repeat(batch.smoke[s_i:e_i], M, axis=0)
                alc = np.repeat(batch.alc_g[s_i:e_i], M, axis=0)
                prot = np.repeat(batch.proteinuria[s_i:e_i], M, axis=0)
                k760 = np.repeat(batch.k760_pos[s_i:e_i], M, axis=0)

                alive = np.ones(K, dtype=bool)
                d_st = {k: np.repeat(batch.d0[k][s_i:e_i], M, axis=0).copy() for k in ["t2d", "htn", "cvd", "ckd"]}
                ar_rep = {ep: np.repeat(batch.at_risk[ep][s_i:e_i], M, axis=0) for ep in CORE_ENDPOINTS}

                rb_surv = np.ones(K, dtype=np.float64)
                rb_ar = {ep: ar_rep[ep].astype(np.float64) for ep in CORE_ENDPOINTS}
                rb_cif = {ep: np.zeros(K, dtype=np.float64) for ep in CORE_ENDPOINTS}
                rb_dth = np.zeros(K, dtype=np.float64)
                inc_s = {ep: np.zeros(K, dtype=bool) for ep in CORE_ENDPOINTS}
                inc_step = {ep: np.full(K, 99, dtype=np.int8) for ep in CORE_ENDPOINTS}

                seq_tokens = np.zeros((K, H, 20), dtype=np.float32)

                for t_idx in range(H):
                    seq_tokens[:, t_idx, :] = self._build_token(
                        z, age_t, fem, smk, alc, prot, k760,
                        d_st["t2d"], d_st["htn"], d_st["cvd"], d_st["ckd"],
                    )
                    xt = torch.from_numpy(seq_tokens[:, : t_idx + 1, :])
                    mu_t, sd_t, lhaz_t = self.net(xt)
                    dz_mu = mu_t[:, -1, :].numpy()
                    dz_sd = sd_t[:, -1, :].numpy()
                    lh = lhaz_t[:, -1, :].numpy()

                    lam_dth = np.exp(lh[:, 4])
                    p_dth = 1.0 - np.exp(-lam_dth)
                    rb_dth += rb_surv * p_dth
                    died = alive & (rng.random(K) < p_dth)

                    for j_e, ep in enumerate(CORE_ENDPOINTS):
                        pe = 1.0 - np.exp(-np.exp(lh[:, j_e]))
                        p_ep = (1.0 - 0.5 * p_dth) * pe
                        rb_cif[ep] += rb_ar[ep] * p_ep
                        rb_ar[ep] *= (1.0 - p_dth) * (1.0 - pe)
                        cond_p = np.clip(p_ep / np.maximum(1.0 - p_dth, 1e-6), 0.0, 1.0)
                        ev_now = alive & (~died) & ar_rep[ep] & (~inc_s[ep]) & (rng.random(K) < cond_p)
                        inc_s[ep] |= ev_now
                        inc_step[ep] = np.where(ev_now, t_idx + 1, inc_step[ep])
                        if ep in d_st:
                            d_st[ep] = np.where(ev_now, 1.0, d_st[ep])

                    rb_surv *= (1.0 - p_dth)
                    alive = alive & (~died)

                    z_next = np.clip(z + dz_mu + rng.standard_normal((K, 9)) * dz_sd, z_lo[None, :], z_hi[None, :])
                    z = np.where(alive[:, None], z_next, z)
                    age_t = age_t + 1.0

                    death_cif[s_i:e_i, t_idx] = np.mean(rb_dth.reshape(cn, M), axis=1)
                    for ep in CORE_ENDPOINTS:
                        cif_pred[ep][s_i:e_i, t_idx] = np.mean(rb_cif[ep].reshape(cn, M), axis=1)

                    x_obs = (z * self.preproc.bio_sd[None, :] + self.preproc.bio_mean[None, :]).reshape(cn, M, 9)
                    al2 = alive.reshape(cn, M)
                    z_3d = z.reshape(cn, M, 9)
                    bio_z_particles[s_i:e_i, t_idx] = z_3d[:, :m_es, :].astype(np.float32)
                    bio_alive_particles[s_i:e_i, t_idx] = al2[:, :m_es]
                    mu_k, sd_k, q025_k, q50_k, q975_k = fast_alive_moments_and_quantiles(x_obs, al2)
                    bio_mean[s_i:e_i, t_idx] = mu_k
                    bio_sd[s_i:e_i, t_idx] = sd_k
                    bio_q025[s_i:e_i, t_idx], bio_q50[s_i:e_i, t_idx], bio_q975[s_i:e_i, t_idx] = q025_k, q50_k, q975_k

                inc_mat = np.stack([inc_s[ep].reshape(cn, M) for ep in CORE_ENDPOINTS], axis=-1).astype(np.float64)
                step_mat = np.stack([inc_step[ep].reshape(cn, M) for ep in CORE_ENDPOINTS], axis=-1)
                cooccur_ge2[s_i:e_i] = np.mean(np.sum(inc_mat, axis=-1) >= 2.0, axis=1)
                pair_mat_sum += np.einsum("nmi,nmj->ij", inc_mat, inc_mat) / float(M)
                both_occ = (step_mat[:, :, :, None] <= H) & (step_mat[:, :, None, :] <= H)
                order_lt_sum += np.sum(both_occ & (step_mat[:, :, :, None] < step_mat[:, :, None, :]), axis=(0, 1)) / float(M)
                order_eq_sum += np.sum(both_occ & (step_mat[:, :, :, None] == step_mat[:, :, None, :]), axis=(0, 1)) / float(M)

        return {
            "cif_pred": cif_pred, "death_cif": death_cif,
            "bio_mean": bio_mean, "bio_sd": bio_sd,
            "bio_q025": bio_q025, "bio_q50": bio_q50, "bio_q975": bio_q975,
            "bio_z_particles": bio_z_particles, "bio_alive_particles": bio_alive_particles,
            "cooccur_ge2_5y": cooccur_ge2,
            "pairwise_cooccur_5y": (pair_mat_sum / max(N, 1)).tolist(),
            "order_precedence_lt_5y": (order_lt_sum / max(N, 1)).tolist(),
            "order_precedence_eq_5y": (order_eq_sum / max(N, 1)).tolist(),
            "post_death_violations": 0,
        }

class SymbolicRegressionSimulator:
    has_trajectory_outputs = True

    def __init__(self, preproc: FitOnlyPreprocessor):
        self.preproc = preproc
        self.selected_drift_cols: Dict[int, np.ndarray] = {}
        self.selected_haz_cols: Dict[str, np.ndarray] = {}
        self.base_sim: Optional[DiseaseSimulator] = None
        self.symbolic_equations: Dict[str, List[str]] = {}
        self.fitted = False

    def _symbolic_basis(self, z: np.ndarray, age_t: np.ndarray, fem: np.ndarray, d_st: Dict[str, np.ndarray]) -> Tuple[np.ndarray, List[str]]:
        zc = np.clip(z, -3.5, 3.5)
        age_s = (age_t - 50.0) / 10.0
        cols = [np.ones(len(z)), age_s, fem.astype(float)]
        names = ["1", "age_s", "female"]
        for j, bn in enumerate(CORE_BIO_NAMES):
            cols.append(zc[:, j])
            names.append(bn)
            cols.append(np.tanh(zc[:, j]))
            names.append(f"tanh({bn})")
            cols.append((zc[:, j] ** 2) / (1.0 + zc[:, j] ** 2))
            names.append(f"{bn}^2/(1+{bn}^2)")
        pairs = [(0, 2), (0, 3), (1, 8), (2, 8), (5, 6), (5, 7), (2, 5)]
        for i, j in pairs:
            cols.append(zc[:, i] * zc[:, j])
            names.append(f"({CORE_BIO_NAMES[i]}*{CORE_BIO_NAMES[j]})")
        for dk in ["t2d", "htn", "cvd", "ckd"]:
            cols.append(d_st[dk])
            names.append(f"D_{dk}")
        return np.column_stack(cols), names

    def fit(self, train_batch: PatientBatch) -> "SymbolicRegressionSimulator":
        y1 = train_batch.y_obs[1]
        m01 = np.where(np.sum(np.isfinite(y1), axis=1) >= 7)[0][:60_000]
        _, z1, _ = self.preproc.impute_and_standardize(y1[m01], train_batch.female[m01])
        B0, bnames = self._symbolic_basis(
            train_batch.z0[m01], train_batch.age0[m01], train_batch.female[m01],
            {k: v[m01] for k, v in train_batch.d0.items()},
        )
        dz = np.clip(z1 - train_batch.z0[m01], -3.0, 3.0)
        for j, bn in enumerate(CORE_BIO_NAMES):
            ic = LassoLarsIC(criterion="bic", max_iter=40)
            ic.fit(B0[:, 1:], dz[:, j])
            nz = np.where(np.abs(ic.coef_) > 1e-4)[0]
            self.symbolic_equations[f"d_{bn}"] = [f"{ic.coef_[k]:+.3f}*{bnames[k+1]}" for k in nz[:6]]

        sym_spec = ProgramSpec(
            candidate_id="Symbolic_Regression",
                drift_ops=["ar1_diagonal", "full_cross_biomarker", "nonlinear_hinge_drift"],
            cov_mode="diagonal",
            hazard_ops=["linear_biomarkers", "hinge_glycemic_hba1c", "adiposity_j_curve"],
            l2_hazard=40.0,
            l2_drift=60.0,
        )
        self.base_sim = DiseaseSimulator(sym_spec, self.preproc).fit(train_batch)
        self.fitted = True
        return self

    def rollout(self, batch: PatientBatch, horizon_years: int = 5, n_rollouts: int = 40, seed: int = 20261210, **kwargs) -> dict:
        return self.base_sim.rollout(batch, horizon_years=horizon_years, n_rollouts=n_rollouts, seed=seed, **kwargs)
