from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

CORE_BIO_NAMES = ["bmi", "sbp", "hba1c", "log_tg", "hdl", "log_alt", "log_ast", "log_ggt", "egfr"]
CORE_ENDPOINTS = ["t2d", "cvd", "ckd", "hepatic"]
ALL_EVENTS = ["t2d", "cvd", "ckd", "hepatic", "death"]

PHYSIO_BOUNDS: Dict[str, Tuple[float, float]] = {
    "bmi": (13.0, 72.0),
    "sbp": (65.0, 250.0),
    "hba1c": (3.8, 17.5),
    "log_tg": (np.log(15.0), np.log(3500.0)),
    "hdl": (12.0, 180.0),
    "log_alt": (np.log(2.0), np.log(1500.0)),
    "log_ast": (np.log(2.0), np.log(1500.0)),
    "log_ggt": (np.log(2.0), np.log(2500.0)),
    "egfr": (3.0, 165.0),
}

@dataclass
class FitOnlyPreprocessor:
    bio_medians_f: np.ndarray = field(default_factory=lambda: np.zeros(9))
    bio_medians_m: np.ndarray = field(default_factory=lambda: np.zeros(9))
    bio_mean: np.ndarray = field(default_factory=lambda: np.zeros(9))
    bio_sd: np.ndarray = field(default_factory=lambda: np.ones(9))
    bio_lo: np.ndarray = field(default_factory=lambda: np.zeros(9))
    bio_hi: np.ndarray = field(default_factory=lambda: np.ones(9))
    age_mean: float = 50.0
    age_sd: float = 10.0
    fitted: bool = False

    def fit(self, raw_bio: np.ndarray, age: np.ndarray, female: np.ndarray) -> "FitOnlyPreprocessor":
        K = raw_bio.shape[1]
        self.bio_medians_f = np.zeros(K)
        self.bio_medians_m = np.zeros(K)
        self.bio_mean = np.zeros(K)
        self.bio_sd = np.ones(K)
        self.bio_lo = np.zeros(K)
        self.bio_hi = np.zeros(K)
        fem = female.astype(bool)
        for j, bname in enumerate(CORE_BIO_NAMES):
            col = raw_bio[:, j]
            vf = col[fem & np.isfinite(col)]
            vm = col[(~fem) & np.isfinite(col)]
            va = col[np.isfinite(col)]
            med_a = float(np.median(va)) if len(va) else 0.0
            self.bio_medians_f[j] = float(np.median(vf)) if len(vf) else med_a
            self.bio_medians_m[j] = float(np.median(vm)) if len(vm) else med_a
            lo_p, hi_p = PHYSIO_BOUNDS[bname]
            self.bio_lo[j] = max(float(np.percentile(va, 0.2)), lo_p)
            self.bio_hi[j] = min(float(np.percentile(va, 99.8)), hi_p)
            imp = np.where(np.isfinite(col), col, np.where(fem, self.bio_medians_f[j], self.bio_medians_m[j]))
            imp = np.clip(imp, self.bio_lo[j], self.bio_hi[j])
            self.bio_mean[j] = float(np.mean(imp))
            self.bio_sd[j] = max(float(np.std(imp)), 1e-4)
        self.age_mean = float(np.mean(age))
        self.age_sd = max(float(np.std(age)), 1.0)
        self.fitted = True
        return self

    def impute_and_standardize(self, raw_bio: np.ndarray, female: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        assert self.fitted, "Preprocessor must be fitted before transform"
        N, K = raw_bio.shape
        miss_mask = ~np.isfinite(raw_bio)
        x_clean = np.empty((N, K), dtype=np.float64)
        fem = female.astype(bool)
        for j, bname in enumerate(CORE_BIO_NAMES):
            col = raw_bio[:, j]
            med_vec = np.where(fem, self.bio_medians_f[j], self.bio_medians_m[j])
            v = np.where(np.isfinite(col), col, med_vec)
            lo_p, hi_p = PHYSIO_BOUNDS[bname]
            x_clean[:, j] = np.clip(v, lo_p, hi_p)
        z = (x_clean - self.bio_mean[None, :]) / self.bio_sd[None, :]
        return x_clean, z, miss_mask

    def to_dict(self) -> dict:
        return {
            "bio_names": CORE_BIO_NAMES,
            "bio_medians_f": self.bio_medians_f.tolist(),
            "bio_medians_m": self.bio_medians_m.tolist(),
            "bio_mean": self.bio_mean.tolist(),
            "bio_sd": self.bio_sd.tolist(),
            "bio_lo": self.bio_lo.tolist(),
            "bio_hi": self.bio_hi.tolist(),
            "age_mean": self.age_mean,
            "age_sd": self.age_sd,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FitOnlyPreprocessor":
        obj = cls(
            bio_medians_f=np.array(d["bio_medians_f"], dtype=float),
            bio_medians_m=np.array(d["bio_medians_m"], dtype=float),
            bio_mean=np.array(d["bio_mean"], dtype=float),
            bio_sd=np.array(d["bio_sd"], dtype=float),
            bio_lo=np.array(d["bio_lo"], dtype=float),
            bio_hi=np.array(d["bio_hi"], dtype=float),
            age_mean=float(d["age_mean"]),
            age_sd=float(d["age_sd"]),
            fitted=True,
        )
        return obj

@dataclass
class PatientBatch:
    cohort: str
    n: int
    age0: np.ndarray
    female: np.ndarray
    smoke: np.ndarray
    alc_g: np.ndarray
    proteinuria: np.ndarray
    k760_pos: np.ndarray
    x0_raw: np.ndarray
    x0_clean: np.ndarray
    z0: np.ndarray
    miss0: np.ndarray
    has_pre_visit: np.ndarray
    pre_vel: np.ndarray
    d0: Dict[str, np.ndarray]
    a0: Dict[str, np.ndarray]
    at_risk: Dict[str, np.ndarray]
    fu_days: np.ndarray
    death_days: np.ndarray
    t_days: Dict[str, np.ndarray]
    status: Dict[str, np.ndarray]
    y_obs: Dict[int, np.ndarray] = field(default_factory=dict)
    y_obs_dt_yr: Dict[int, np.ndarray] = field(default_factory=dict)
    a_obs: Dict[int, Dict[str, np.ndarray]] = field(default_factory=dict)

def fast_alive_moments_and_quantiles(x_obs: np.ndarray, alive_2d: np.ndarray):
    x32 = np.asarray(x_obs, dtype=np.float32)
    cn, M, K = x32.shape
    cnt_raw = np.sum(alive_2d, axis=1)

    mu = np.empty((cn, K), dtype=np.float32)
    sd = np.empty((cn, K), dtype=np.float32)
    q025 = np.empty((cn, K), dtype=np.float32)
    q500 = np.empty((cn, K), dtype=np.float32)
    q975 = np.empty((cn, K), dtype=np.float32)

    full_alive = cnt_raw == M
    if np.any(full_alive):
        xf = x32[full_alive]
        mf = np.mean(xf, axis=1)
        vf = np.mean((xf - mf[:, None, :]) ** 2, axis=1)
        mu[full_alive] = mf
        sd[full_alive] = np.maximum(np.sqrt(vf), np.float32(1e-3))
        k025 = int(np.clip(np.rint(0.025 * (M - 1)), 0, M - 1))
        k500 = int(np.clip(np.rint(0.500 * (M - 1)), 0, M - 1))
        k975 = int(np.clip(np.rint(0.975 * (M - 1)), 0, M - 1))
        ks = sorted(list({k025, k500, k975}))
        xp = np.partition(xf, ks, axis=1)
        q025[full_alive] = xp[:, k025, :]
        q500[full_alive] = xp[:, k500, :]
        q975[full_alive] = xp[:, k975, :]

    part_mask = ~full_alive
    if np.any(part_mask):
        xp_sub = x32[part_mask]
        al_sub = alive_2d[part_mask].copy()
        all_dead = cnt_raw[part_mask] == 0
        if np.any(all_dead):
            al_sub[all_dead] = True
        cnt = np.maximum(np.sum(al_sub, axis=1), 1).astype(np.float32)
        m3 = al_sub[:, :, None]
        ms = np.sum(np.where(m3, xp_sub, np.float32(0.0)), axis=1) / cnt[:, None]
        vs = np.sum(np.where(m3, (xp_sub - ms[:, None, :]) ** 2, np.float32(0.0)), axis=1) / cnt[:, None]
        mu[part_mask] = ms
        sd[part_mask] = np.maximum(np.sqrt(vs), np.float32(1e-3))

        xs = np.sort(np.where(m3, xp_sub, np.float32(np.inf)), axis=1)
        c_m1 = np.maximum(cnt - 1.0, 0.0)
        i025 = np.clip(np.rint(0.025 * c_m1).astype(np.intp), 0, M - 1)[:, None, None]
        i500 = np.clip(np.rint(0.500 * c_m1).astype(np.intp), 0, M - 1)[:, None, None]
        i975 = np.clip(np.rint(0.975 * c_m1).astype(np.intp), 0, M - 1)[:, None, None]
        q025[part_mask] = np.take_along_axis(xs, i025, axis=1)[:, 0, :]
        q500[part_mask] = np.take_along_axis(xs, i500, axis=1)[:, 0, :]
        q975[part_mask] = np.take_along_axis(xs, i975, axis=1)[:, 0, :]

    return mu, sd, q025, q500, q975
