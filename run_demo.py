import numpy as np

from masld_autoworld import (
    CORE_ENDPOINTS,
    DiseaseSimulator,
    FitOnlyPreprocessor,
    PatientBatch,
    make_markov_baseline_spec,
    make_masld_autoworld_spec,
)
from masld_autoworld.baselines import StaticCompetingRiskCox
from masld_autoworld.metrics import evaluate_rollout_comprehensive, prepare_eval_cache, verify_rollout_safety

def make_synthetic_cohort(n: int, seed: int, preproc: FitOnlyPreprocessor = None) -> PatientBatch:
    rng = np.random.default_rng(seed)
    age0 = rng.uniform(35.0, 72.0, size=n)
    female = rng.random(n) < 0.36
    smoke = (rng.random(n) < 0.22).astype(float)
    alc_g = rng.uniform(0.0, 120.0, size=n)
    prot = (rng.random(n) < 0.08).astype(float)
    k760 = (rng.random(n) < 0.15).astype(float)

    bmi = rng.normal(28.5, 3.8, size=n)
    sbp = rng.normal(131.0, 15.0, size=n)
    hba1c = rng.normal(5.88, 0.75, size=n)
    log_tg = rng.normal(np.log(160.0), 0.45, size=n)
    hdl = rng.normal(49.0, 11.0, size=n)
    log_alt = rng.normal(np.log(37.0), 0.48, size=n)
    log_ast = 0.65 * log_alt + rng.normal(1.25, 0.32, size=n)
    log_ggt = 0.50 * log_alt + rng.normal(2.1, 0.48, size=n)
    egfr = np.clip(98.0 - 0.55 * (age0 - 45.0) + rng.normal(0.0, 14.0, size=n), 24.0, 130.0)
    x0 = np.column_stack([bmi, sbp, hba1c, log_tg, hdl, log_alt, log_ast, log_ggt, egfr])

    d0 = {
        "t2d": ((hba1c >= 6.5) | (rng.random(n) < 0.12)).astype(float),
        "htn": ((sbp >= 140.0) | (rng.random(n) < 0.25)).astype(float),
        "cvd": (rng.random(n) < 0.05).astype(float),
        "ckd": (egfr < 60.0).astype(float),
    }
    a0 = {
        "dm": (d0["t2d"] * (rng.random(n) < 0.60)).astype(float),
        "htn": (d0["htn"] * (rng.random(n) < 0.50)).astype(float),
        "lip": (rng.random(n) < 0.22).astype(float),
    }
    at_risk = {
        "t2d": d0["t2d"] < 0.5,
        "cvd": d0["cvd"] < 0.5,
        "ckd": (d0["ckd"] < 0.5) & (egfr >= 60.0),
        "hepatic": np.ones(n, dtype=bool),
    }

    fu_days = rng.uniform(2.5 * 365.25, 5.5 * 365.25, size=n)
    death_days = np.full(n, np.nan)
    ev_days = {ep: np.full(n, np.nan) for ep in CORE_ENDPOINTS}
    y_obs, y_obs_dt = {}, {}
    x_cur = x0.copy()
    d_cur = {k: v.copy() for k, v in d0.items()}
    alive = np.ones(n, dtype=bool)
    sd_ref = np.std(x0, axis=0)

    for yr in range(1, 6):
        age_s = (age0 + yr - 1 - 50.0) / 10.0
        low_egf = (x_cur[:, 8] < 60.0).astype(float)
        lam_dth = np.exp(-5.3 + 0.50 * age_s + 0.7 * d_cur["t2d"] * low_egf)
        lam_t2d = np.exp(-3.5 + 1.4 * np.maximum(0.0, x_cur[:, 2] - 5.9))
        lam_cvd = np.exp(-4.2 + 0.45 * age_s + 1.2 * (d_cur["t2d"] * low_egf))
        lam_ckd = np.exp(-4.1 + 0.40 * age_s + 0.06 * np.maximum(0.0, 75.0 - x_cur[:, 8]))
        lam_hep = np.exp(-5.0 + 0.40 * age_s + 1.1 * (d_cur["t2d"] * low_egf))

        d_now = alive & (rng.random(n) < (1.0 - np.exp(-lam_dth)))
        t_stamp = (yr - 0.5) * 365.25
        death_days[d_now & (t_stamp <= fu_days)] = t_stamp
        alive = alive & (~d_now)

        for ep, lam in [("t2d", lam_t2d), ("cvd", lam_cvd), ("ckd", lam_ckd), ("hepatic", lam_hep)]:
            hit = alive & at_risk[ep] & np.isnan(ev_days[ep]) & (rng.random(n) < (1.0 - np.exp(-lam)))
            ev_days[ep][hit & (t_stamp <= fu_days)] = t_stamp
            if ep in d_cur:
                d_cur[ep] = np.where(hit, 1.0, d_cur[ep])

        x_cur = x_cur - 0.15 * (x_cur - x0) + rng.normal(0.0, 0.18, size=(n, 9)) * sd_ref[None, :]
        obs_mask = alive & ((yr * 365.25) <= fu_days)
        y_obs[yr] = np.where(obs_mask[:, None], x_cur, np.nan)
        y_obs_dt[yr] = np.where(obs_mask, float(yr), np.nan)

    t_days, status = {}, {}
    for ep in CORE_ENDPOINTS:
        t_c = np.where(np.isfinite(death_days) & (death_days <= fu_days), death_days, fu_days)
        has_e = at_risk[ep] & np.isfinite(ev_days[ep]) & (ev_days[ep] <= t_c)
        has_d = np.isfinite(death_days) & (death_days <= fu_days) & (~has_e)
        t_days[ep] = np.where(has_e, ev_days[ep], t_c)
        st = np.zeros(n, dtype=np.int8)
        st[has_d] = 2
        st[has_e] = 1
        status[ep] = st

    pp = preproc if preproc is not None else FitOnlyPreprocessor().fit(x0, age0, female)
    x_clean, z0, miss0 = pp.impute_and_standardize(x0, female)
    return PatientBatch(
        cohort="synthetic",
        n=n,
        age0=age0,
        female=female,
        smoke=smoke,
        alc_g=alc_g,
        proteinuria=prot,
        k760_pos=k760,
        x0_raw=x0,
        x0_clean=x_clean,
        z0=z0,
        miss0=miss0.astype(float),
        has_pre_visit=np.zeros(n),
        pre_vel=np.zeros((n, 4)),
        d0=d0,
        a0=a0,
        at_risk=at_risk,
        fu_days=fu_days,
        death_days=death_days,
        t_days=t_days,
        status=status,
        y_obs=y_obs,
        y_obs_dt_yr=y_obs_dt,
        a_obs={},
    )

def main() -> None:
    train_batch = make_synthetic_cohort(n=1500, seed=11)
    preproc = FitOnlyPreprocessor().fit(train_batch.x0_raw, train_batch.age0, train_batch.female)
    train_batch.x0_clean, train_batch.z0, _ = preproc.impute_and_standardize(train_batch.x0_raw, train_batch.female)
    val_batch = make_synthetic_cohort(n=750, seed=22, preproc=preproc)
    cache = prepare_eval_cache(val_batch)

    models = [
        ("MASLD-AutoWorld", DiseaseSimulator(make_masld_autoworld_spec(), preproc), True),
        ("Multistate Markov", DiseaseSimulator(make_markov_baseline_spec(), preproc), True),
        ("Competing-Risk Cox", StaticCompetingRiskCox(preproc), False),
    ]

    print(f"{'Model':<22} {'5y Macro-IBS':>14} {'Mean C-index':>14} {'Bio CRPS':>12}")
    print("-" * 66)
    for label, model, has_traj in models:
        model.fit(train_batch)
        if has_traj:
            out = model.rollout(val_batch, horizon_years=5, n_rollouts=50, seed=42)
            cplx = model.spec.complexity_score()
        else:
            out = model.rollout(val_batch, horizon_years=5)
            cplx = 0.20
        ok, msg = verify_rollout_safety(out, val_batch)
        if not ok:
            raise RuntimeError(f"{label} failed safety check: {msg}")
        res = evaluate_rollout_comprehensive(
            out, val_batch, cache, preproc, complexity_score=cplx, has_trajectory_outputs=has_traj
        )
        crps_str = f"{res['L_bio_crps_std']:.4f}" if res["L_bio_crps_std"] is not None else "n/a"
        print(f"{label:<22} {res['primary_macro_ibs_5y']:>14.5f} {res['mean_c_index_5y']:>14.4f} {crps_str:>12}")

if __name__ == "__main__":
    main()
