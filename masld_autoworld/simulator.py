from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy.special import expit

from .state import (
    ALL_EVENTS,
    CORE_BIO_NAMES,
    CORE_ENDPOINTS,
    PHYSIO_BOUNDS,
    FitOnlyPreprocessor,
    PatientBatch,
    fast_alive_moments_and_quantiles,
)

GLOBAL_HAZARD_FLAGS = {
    "age_sex_only",
    "linear_biomarkers",
    "piecewise_annual_baseline",
    "baseline_memory_hazard",
    "domain_grouped_prior",
}

ALLOWLIST_DRIFT_OPS = {
    "ar1_diagonal",
    "full_cross_biomarker",
    "baseline_setpoint_anchor",
    "pre_velocity_momentum",
    "disease_to_bio_feedback",
    "treatment_moderation",
    "nonlinear_hinge_drift",
}

ALLOWLIST_COV_MODES = {
    "diagonal",
    "full_cholesky",
    "heteroskedastic_cholesky",
    "anchored_horizon_cholesky",
}

ALLOWLIST_HAZARD_OPS = {
    "age_sex_only",
    "linear_biomarkers",
    "piecewise_annual_baseline",
    "baseline_memory_hazard",
    "hinge_glycemic_hba1c",
    "fine_glycemic_bridge_spline",
    "hinge_renal_egfr",
    "fine_renal_filtration_spline",
    "tyg_atherogenic_proxy",
    "sbp_vascular_hinge",
    "hinge_transaminase_injury",
    "ast_alt_fibrosis_proxy",
    "t2d_x_low_egfr_synergy",
    "t2d_duration_semi_markov",
    "cvd_ckd_bidirectional",
    "proteinuria_x_t2d",
    "adiposity_j_curve",
    "pre_velocity_hazard",
    "sex_x_age_heterogeneity",
    "domain_grouped_prior",
}

ORGAN_ROUTABLE_HAZARD_OPS = sorted(list(ALLOWLIST_HAZARD_OPS - GLOBAL_HAZARD_FLAGS))

ORDERED_HAZARD_BLOCKS = [
    "baseline_memory_hazard",
    "hinge_glycemic_hba1c",
    "fine_glycemic_bridge_spline",
    "hinge_renal_egfr",
    "fine_renal_filtration_spline",
    "tyg_atherogenic_proxy",
    "sbp_vascular_hinge",
    "hinge_transaminase_injury",
    "ast_alt_fibrosis_proxy",
    "t2d_x_low_egfr_synergy",
    "t2d_duration_semi_markov",
    "cvd_ckd_bidirectional",
    "proteinuria_x_t2d",
    "adiposity_j_curve",
    "pre_velocity_hazard",
    "sex_x_age_heterogeneity",
]

@dataclass
class ProgramSpec:
    candidate_id: str
    drift_ops: List[str] = field(default_factory=lambda: ["ar1_diagonal"])
    cov_mode: str = "diagonal"
    hazard_ops: List[str] = field(default_factory=lambda: ["linear_biomarkers"])
    ep_hazard_ops: Optional[Dict[str, List[str]]] = None
    l2_hazard: float = 25.0
    l2_drift: float = 50.0

    def normalized(self) -> "ProgramSpec":
        self.drift_ops = sorted(list(dict.fromkeys(self.drift_ops)))
        ep_map = getattr(self, "ep_hazard_ops", None)
        if ep_map is not None:
            g_ops = [o for o in self.hazard_ops if o in GLOBAL_HAZARD_FLAGS]
            if "linear_biomarkers" not in g_ops and "age_sex_only" not in g_ops:
                g_ops.append("linear_biomarkers")
            clean_ep: Dict[str, List[str]] = {}
            union_organ: Set[str] = set()
            for ep in ALL_EVENTS:
                raw_list = ep_map.get(ep, [])
                kept = sorted(list({o for o in raw_list if o not in GLOBAL_HAZARD_FLAGS}))
                clean_ep[ep] = kept
                union_organ.update(kept)
            self.ep_hazard_ops = clean_ep
            self.hazard_ops = sorted(list(set(g_ops) | union_organ))
        else:
            self.ep_hazard_ops = None
            self.hazard_ops = sorted(list(dict.fromkeys(self.hazard_ops)))
        return self

    def ops_for_endpoint(self, endpoint: str) -> Set[str]:
        g_ops = {o for o in self.hazard_ops if o in GLOBAL_HAZARD_FLAGS}
        ep_map = getattr(self, "ep_hazard_ops", None)
        if ep_map is None:
            return set(self.hazard_ops)
        return g_ops | set(ep_map.get(endpoint, []))

    def complexity_score(self) -> float:
        self.normalized()
        n_drift = float(len(self.drift_ops))
        cov_u = 0.0 if self.cov_mode == "diagonal" else (1.0 if self.cov_mode == "full_cholesky" else 1.5)
        base_h = 1.0 if ("linear_biomarkers" in self.hazard_ops or "age_sex_only" in self.hazard_ops) else 0.0
        global_extra = 0.5 * sum(
            1 for f in ("piecewise_annual_baseline", "baseline_memory_hazard", "domain_grouped_prior")
            if f in self.hazard_ops
        )
        ep_map = getattr(self, "ep_hazard_ops", None)
        if ep_map is None:
            organ_u = float(sum(1 for o in self.hazard_ops if o not in GLOBAL_HAZARD_FLAGS))
        else:
            organ_u = 0.20 * float(sum(len(v) for v in ep_map.values()))
        return float(0.10 * (n_drift + cov_u + base_h + global_extra + organ_u))

def validate_program_spec(spec: ProgramSpec) -> Tuple[bool, str]:
    if spec.cov_mode not in ALLOWLIST_COV_MODES:
        return False, f"invalid_cov_mode:{spec.cov_mode}"
    bad_d = set(spec.drift_ops) - ALLOWLIST_DRIFT_OPS
    if bad_d:
        return False, f"unknown_drift_ops:{sorted(bad_d)}"
    bad_h = set(spec.hazard_ops) - ALLOWLIST_HAZARD_OPS
    if bad_h:
        return False, f"unknown_hazard_ops:{sorted(bad_h)}"
    ep_map = getattr(spec, "ep_hazard_ops", None)
    if ep_map is not None:
        for ep, ops in ep_map.items():
            if ep not in ALL_EVENTS:
                return False, f"unknown_endpoint:{ep}"
            bad_ep = set(ops) - ALLOWLIST_HAZARD_OPS
            if bad_ep:
                return False, f"unknown_endpoint_ops:{sorted(bad_ep)}"
    if spec.l2_hazard <= 0 or spec.l2_drift <= 0:
        return False, "non_positive_regularization"
    return True, "ok"

def make_markov_baseline_spec() -> ProgramSpec:
    return ProgramSpec(
        candidate_id="Multistate_Markov",
        drift_ops=["ar1_diagonal"],
        cov_mode="diagonal",
        hazard_ops=["linear_biomarkers"],
        ep_hazard_ops=None,
        l2_hazard=25.0,
        l2_drift=50.0,
    ).normalized()

def make_masld_autoworld_spec() -> ProgramSpec:
    return ProgramSpec(
        candidate_id="MASLD_AutoWorld",
        drift_ops=[
            "ar1_diagonal",
            "baseline_setpoint_anchor",
            "full_cross_biomarker",
            "pre_velocity_momentum",
            "treatment_moderation",
        ],
        cov_mode="anchored_horizon_cholesky",
        hazard_ops=[
            "linear_biomarkers",
            "piecewise_annual_baseline",
            "baseline_memory_hazard",
            "adiposity_j_curve",
            "ast_alt_fibrosis_proxy",
            "cvd_ckd_bidirectional",
            "fine_glycemic_bridge_spline",
            "fine_renal_filtration_spline",
            "hinge_glycemic_hba1c",
            "hinge_transaminase_injury",
            "pre_velocity_hazard",
            "proteinuria_x_t2d",
            "sbp_vascular_hinge",
            "sex_x_age_heterogeneity",
            "t2d_duration_semi_markov",
            "t2d_x_low_egfr_synergy",
            "tyg_atherogenic_proxy",
        ],
        ep_hazard_ops={
            "t2d": [
                "adiposity_j_curve",
                "fine_glycemic_bridge_spline",
                "hinge_glycemic_hba1c",
                "sex_x_age_heterogeneity",
                "tyg_atherogenic_proxy",
            ],
            "cvd": [
                "cvd_ckd_bidirectional",
                "sbp_vascular_hinge",
                "sex_x_age_heterogeneity",
                "t2d_x_low_egfr_synergy",
            ],
            "ckd": [
                "fine_renal_filtration_spline",
                "proteinuria_x_t2d",
                "t2d_duration_semi_markov",
            ],
            "hepatic": [
                "adiposity_j_curve",
                "ast_alt_fibrosis_proxy",
                "hinge_transaminase_injury",
                "pre_velocity_hazard",
            ],
            "death": [
                "t2d_x_low_egfr_synergy",
            ],
        },
        l2_hazard=38.0,
        l2_drift=50.0,
    ).normalized()

class DiseaseSimulator:
    def __init__(self, spec: ProgramSpec, preproc: FitOnlyPreprocessor):
        self.spec = spec.normalized()
        self.preproc = preproc
        self.W_drift: Optional[np.ndarray] = None
        self.chol_noise: Optional[np.ndarray] = None
        self.chol_noise_post: Optional[np.ndarray] = None
        self.rx_weights: Dict[str, np.ndarray] = {}
        self.hazard_weights: Dict[str, np.ndarray] = {}
        self.hazard_feat_domains: Dict[str, List[str]] = {}
        self.linear_bio_offset: Dict[str, int] = {}
        self.fitted: bool = False

    def _raw_from_z(self, z: np.ndarray) -> np.ndarray:
        return z * self.preproc.bio_sd[None, :] + self.preproc.bio_mean[None, :]

    @staticmethod
    def _single_hazard_op_matrix(
        op: str,
        endpoint: str,
        z_c: np.ndarray,
        z0_c: np.ndarray,
        x_raw: np.ndarray,
        x0_raw: np.ndarray,
        age_s: np.ndarray,
        female_f: np.ndarray,
        proteinuria: np.ndarray,
        d_state: Dict[str, np.ndarray],
        dur_state: Dict[str, np.ndarray],
        pre_vel: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], List[str]]:
        if op == "baseline_memory_hazard":
            return (z0_c - z_c), ["METAB", "CARDIO", "METAB", "METAB", "METAB", "ACT", "ACT", "ACT", "CARDIO"]
        if op == "hinge_glycemic_hba1c":
            h1 = np.clip(np.maximum(0.0, x_raw[:, 2] - 5.7), 0.0, 5.0)
            h2 = np.clip(np.maximum(0.0, x_raw[:, 2] - 6.2), 0.0, 5.0)
            return np.column_stack([h1, h2]), ["METAB", "METAB"]
        if op == "fine_glycemic_bridge_spline":
            g1 = np.clip(np.maximum(0.0, x_raw[:, 2] - 5.5), 0.0, 4.0)
            g2 = np.clip(np.maximum(0.0, x_raw[:, 2] - 5.9), 0.0, 4.0)
            g3 = np.clip(np.maximum(0.0, x_raw[:, 2] - 6.2), 0.0, 4.0)
            g0 = np.clip(np.maximum(0.0, x0_raw[:, 2] - 5.8), 0.0, 4.0)
            return np.column_stack([g1, g2, g3, g0]), ["METAB", "METAB", "METAB", "METAB"]
        if op == "hinge_renal_egfr":
            r1 = np.clip(np.maximum(0.0, 75.0 - x_raw[:, 8]) / 15.0, 0.0, 4.0)
            r2 = (x_raw[:, 8] < 60.0).astype(float)
            return np.column_stack([r1, r2]), ["CARDIO", "CARDIO"]
        if op == "fine_renal_filtration_spline":
            rf1 = np.clip(np.maximum(0.0, 78.0 - x_raw[:, 8]) / 12.0, 0.0, 4.0)
            rf2 = np.clip(np.maximum(0.0, 66.0 - x_raw[:, 8]) / 8.0, 0.0, 4.0)
            rf0 = np.clip(np.maximum(0.0, 76.0 - x0_raw[:, 8]) / 12.0, 0.0, 4.0)
            return np.column_stack([rf1, rf2, rf0]), ["CARDIO", "CARDIO", "CARDIO"]
        if op == "tyg_atherogenic_proxy":
            tyg = np.clip(z_c[:, 3] - 0.7 * z_c[:, 4], -3.0, 4.0)
            ggt_h = np.clip(np.maximum(0.0, x_raw[:, 7] - np.log(50.0)), 0.0, 3.5)
            return np.column_stack([tyg, ggt_h]), ["METAB", "ACT"]
        if op == "sbp_vascular_hinge":
            sbp_h = np.clip(np.maximum(0.0, x_raw[:, 1] - 135.0) / 20.0, 0.0, 4.0)
            return np.column_stack([sbp_h, sbp_h * np.maximum(age_s, 0.0)]), ["CARDIO", "CARDIO"]
        if op == "hinge_transaminase_injury":
            a1 = np.clip(np.maximum(0.0, x_raw[:, 5] - np.log(46.0)), 0.0, 3.5)
            a2 = np.clip(np.maximum(0.0, x_raw[:, 6] - np.log(40.0)), 0.0, 3.5)
            return np.column_stack([a1, a2]), ["ACT", "ACT"]
        if op == "ast_alt_fibrosis_proxy":
            fib_num = np.clip(x_raw[:, 6] - 0.5 * x_raw[:, 5] - 1.75, -2.5, 3.0)
            fib_num0 = np.clip(x0_raw[:, 6] - 0.5 * x0_raw[:, 5] - 1.75, -2.5, 3.0)
            return np.column_stack([fib_num, fib_num * np.maximum(age_s, -1.5), fib_num0]), ["ACT", "ACT", "ACT"]
        if op == "t2d_x_low_egfr_synergy":
            if endpoint == "t2d":
                return None, []
            low_egf = (x_raw[:, 8] < 60.0).astype(float)
            egf_def = np.clip(np.maximum(0.0, 68.0 - x_raw[:, 8]) / 15.0, 0.0, 4.0)
            return np.column_stack([d_state["t2d"] * low_egf, d_state["t2d"] * egf_def]), ["CARDIO", "CARDIO"]
        if op == "t2d_duration_semi_markov":
            cols_d, dom_d = [], []
            if endpoint != "t2d":
                cols_d.append(np.log1p(np.clip(dur_state["t2d"], 0.0, 10.0))[:, None])
                dom_d.append("METAB")
            if endpoint != "ckd":
                cols_d.append(np.log1p(np.clip(dur_state["ckd"], 0.0, 10.0))[:, None])
                dom_d.append("CARDIO")
            return (np.hstack(cols_d) if cols_d else None), dom_d
        if op == "cvd_ckd_bidirectional":
            if endpoint not in ("cvd", "ckd"):
                return (d_state["cvd"] * d_state["ckd"])[:, None], ["CARDIO"]
            if endpoint == "cvd":
                return (d_state["ckd"] * np.maximum(age_s, -1.0))[:, None], ["CARDIO"]
            return (d_state["cvd"] * d_state["htn"])[:, None], ["CARDIO"]
        if op == "proteinuria_x_t2d":
            egf_def = np.clip(np.maximum(0.0, 75.0 - x_raw[:, 8]) / 15.0, 0.0, 4.0)
            if endpoint != "t2d":
                return np.column_stack([proteinuria * d_state["t2d"], proteinuria * egf_def]), ["CARDIO", "CARDIO"]
            return (proteinuria * egf_def)[:, None], ["CARDIO"]
        if op == "adiposity_j_curve":
            hi_bmi = np.clip(np.maximum(0.0, x_raw[:, 0] - 27.5) / 5.0, 0.0, 4.0)
            lo_bmi = np.clip(np.maximum(0.0, 21.5 - x_raw[:, 0]) / 3.0, 0.0, 3.0)
            return np.column_stack([hi_bmi, lo_bmi]), ["METAB", "METAB"]
        if op == "pre_velocity_hazard":
            return np.clip(pre_vel[:, [0, 2]], -3.0, 3.0), ["ACT", "ACT"]
        if op == "sex_x_age_heterogeneity":
            return np.column_stack([female_f * age_s, female_f * np.clip(z_c[:, 0], -3.0, 3.0)]), ["DEMO", "METAB"]
        raise ValueError(f"Unknown hazard operator: {op}")

    def _eval_drift_dz(
        self,
        z: np.ndarray,
        z0: np.ndarray,
        age_t: np.ndarray,
        female: np.ndarray,
        d_state: Dict[str, np.ndarray],
        a_state: Dict[str, np.ndarray],
        pre_vel: np.ndarray,
        t_step: int,
    ) -> np.ndarray:
        W = self.W_drift
        age_s = (age_t - 50.0) / 10.0
        fem_f = female.astype(float)
        dz = z @ W[3:12] + W[0][None, :] + age_s[:, None] * W[1][None, :] + fem_f[:, None] * W[2][None, :]
        p = 12
        ops = set(self.spec.drift_ops)
        if "baseline_setpoint_anchor" in ops:
            if t_step > 0:
                dz = dz + (z0 - z) @ W[p : p + 9]
            p += 9
        if "pre_velocity_momentum" in ops:
            decay = float(np.exp(-0.65 * t_step))
            dz = dz + (pre_vel * decay) @ W[p : p + 4]
            p += 4
        if "disease_to_bio_feedback" in ops:
            dz = dz + (
                d_state["t2d"][:, None] * W[p][None, :]
                + d_state["htn"][:, None] * W[p + 1][None, :]
                + d_state["cvd"][:, None] * W[p + 2][None, :]
                + d_state["ckd"][:, None] * W[p + 3][None, :]
            )
            p += 4
        if "treatment_moderation" in ops:
            dz = dz + (
                a_state["dm"][:, None] * W[p][None, :]
                + a_state["htn"][:, None] * W[p + 1][None, :]
                + a_state["lip"][:, None] * W[p + 2][None, :]
            )
            p += 3
        if "nonlinear_hinge_drift" in ops:
            x_raw = self._raw_from_z(z)
            h_hba = np.tanh(np.maximum(0.0, x_raw[:, 2] - 6.0) / 1.5)
            h_egf = np.tanh(np.maximum(0.0, 70.0 - x_raw[:, 8]) / 20.0)
            h_bmi = np.tanh(np.maximum(0.0, x_raw[:, 0] - 27.5) / 5.0)
            dz = dz + (
                h_hba[:, None] * W[p][None, :]
                + h_egf[:, None] * W[p + 1][None, :]
                + h_bmi[:, None] * W[p + 2][None, :]
            )
            p += 3
        assert p == W.shape[0]
        return dz

    def _eval_all_hazard_etas(
        self,
        z: np.ndarray,
        z0: np.ndarray,
        age_t: np.ndarray,
        female: np.ndarray,
        smoke: np.ndarray,
        alc_g: np.ndarray,
        proteinuria: np.ndarray,
        k760_pos: np.ndarray,
        d_state: Dict[str, np.ndarray],
        dur_state: Dict[str, np.ndarray],
        pre_vel: np.ndarray,
        t_year_1idx: int,
    ) -> Dict[str, np.ndarray]:
        n = z.shape[0]
        ops_by_ep = {ep: self.spec.ops_for_endpoint(ep) for ep in ALL_EVENTS}
        any_ops = set().union(*ops_by_ep.values())
        hw = self.hazard_weights
        etas: Dict[str, np.ndarray] = {}
        pos: Dict[str, int] = {}

        b_idx = min(max(t_year_1idx - 1, 0), 4)
        for ep in ALL_EVENTS:
            if "piecewise_annual_baseline" in ops_by_ep[ep]:
                etas[ep] = np.full(n, float(hw[ep][b_idx]), dtype=np.float64)
                pos[ep] = 5
            else:
                etas[ep] = np.full(n, float(hw[ep][0]), dtype=np.float64)
                pos[ep] = 1

        age_s = (age_t - 50.0) / 10.0
        fem_b = female.astype(bool)
        male_f = (~fem_b).astype(float)
        for ep in ALL_EVENTS:
            w = hw[ep]
            p = pos[ep]
            etas[ep] += age_s * w[p] + male_f * w[p + 1]
            pos[ep] = p + 2

        if any_ops <= {"age_sex_only"}:
            return etas

        female_f = fem_b.astype(float)
        x_raw = self._raw_from_z(z)
        x0_raw = self._raw_from_z(z0) if (any_ops & {"baseline_memory_hazard", "fine_glycemic_bridge_spline", "fine_renal_filtration_spline", "ast_alt_fibrosis_proxy"}) else x_raw
        z_c = np.clip(z, -4.0, 4.0)

        if "linear_biomarkers" in any_ops:
            alc_s = np.clip(alc_g / 100.0, 0.0, 3.0)
            for ep in ALL_EVENTS:
                if "linear_biomarkers" not in ops_by_ep[ep]:
                    continue
                w = hw[ep]
                p = pos[ep]
                etas[ep] += z_c @ w[p : p + 9]
                p += 9
                etas[ep] += (
                    smoke * w[p]
                    + alc_s * w[p + 1]
                    + proteinuria * w[p + 2]
                    + k760_pos * w[p + 3]
                    + d_state["htn"] * w[p + 4]
                )
                p += 5
                if ep != "t2d":
                    etas[ep] += d_state["t2d"] * w[p]
                    p += 1
                if ep != "cvd":
                    etas[ep] += d_state["cvd"] * w[p]
                    p += 1
                if ep != "ckd":
                    etas[ep] += d_state["ckd"] * w[p]
                    p += 1
                pos[ep] = p

        if "baseline_memory_hazard" in any_ops:
            z_diff = np.clip(z0, -4.0, 4.0) - z_c
            for ep in ALL_EVENTS:
                if "baseline_memory_hazard" in ops_by_ep[ep]:
                    w = hw[ep]; p = pos[ep]
                    etas[ep] += z_diff @ w[p : p + 9]
                    pos[ep] = p + 9

        if "hinge_glycemic_hba1c" in any_ops:
            h1 = np.clip(np.maximum(0.0, x_raw[:, 2] - 5.7), 0.0, 5.0)
            h2 = np.clip(np.maximum(0.0, x_raw[:, 2] - 6.2), 0.0, 5.0)
            for ep in ALL_EVENTS:
                if "hinge_glycemic_hba1c" in ops_by_ep[ep]:
                    w = hw[ep]; p = pos[ep]
                    etas[ep] += h1 * w[p] + h2 * w[p + 1]
                    pos[ep] = p + 2

        if "fine_glycemic_bridge_spline" in any_ops:
            g1 = np.clip(np.maximum(0.0, x_raw[:, 2] - 5.5), 0.0, 4.0)
            g2 = np.clip(np.maximum(0.0, x_raw[:, 2] - 5.9), 0.0, 4.0)
            g3 = np.clip(np.maximum(0.0, x_raw[:, 2] - 6.2), 0.0, 4.0)
            g0 = np.clip(np.maximum(0.0, x0_raw[:, 2] - 5.8), 0.0, 4.0)
            for ep in ALL_EVENTS:
                if "fine_glycemic_bridge_spline" in ops_by_ep[ep]:
                    w = hw[ep]; p = pos[ep]
                    etas[ep] += g1 * w[p] + g2 * w[p + 1] + g3 * w[p + 2] + g0 * w[p + 3]
                    pos[ep] = p + 4

        if "hinge_renal_egfr" in any_ops:
            r1 = np.clip(np.maximum(0.0, 75.0 - x_raw[:, 8]) / 15.0, 0.0, 4.0)
            r2 = (x_raw[:, 8] < 60.0).astype(float)
            for ep in ALL_EVENTS:
                if "hinge_renal_egfr" in ops_by_ep[ep]:
                    w = hw[ep]; p = pos[ep]
                    etas[ep] += r1 * w[p] + r2 * w[p + 1]
                    pos[ep] = p + 2

        if "fine_renal_filtration_spline" in any_ops:
            rf1 = np.clip(np.maximum(0.0, 78.0 - x_raw[:, 8]) / 12.0, 0.0, 4.0)
            rf2 = np.clip(np.maximum(0.0, 66.0 - x_raw[:, 8]) / 8.0, 0.0, 4.0)
            rf0 = np.clip(np.maximum(0.0, 76.0 - x0_raw[:, 8]) / 12.0, 0.0, 4.0)
            for ep in ALL_EVENTS:
                if "fine_renal_filtration_spline" in ops_by_ep[ep]:
                    w = hw[ep]; p = pos[ep]
                    etas[ep] += rf1 * w[p] + rf2 * w[p + 1] + rf0 * w[p + 2]
                    pos[ep] = p + 3

        if "tyg_atherogenic_proxy" in any_ops:
            tyg = np.clip(z_c[:, 3] - 0.7 * z_c[:, 4], -3.0, 4.0)
            ggt_h = np.clip(np.maximum(0.0, x_raw[:, 7] - np.log(50.0)), 0.0, 3.5)
            for ep in ALL_EVENTS:
                if "tyg_atherogenic_proxy" in ops_by_ep[ep]:
                    w = hw[ep]; p = pos[ep]
                    etas[ep] += tyg * w[p] + ggt_h * w[p + 1]
                    pos[ep] = p + 2

        if "sbp_vascular_hinge" in any_ops:
            sbp_h = np.clip(np.maximum(0.0, x_raw[:, 1] - 135.0) / 20.0, 0.0, 4.0)
            sbp_age = sbp_h * np.maximum(age_s, 0.0)
            for ep in ALL_EVENTS:
                if "sbp_vascular_hinge" in ops_by_ep[ep]:
                    w = hw[ep]; p = pos[ep]
                    etas[ep] += sbp_h * w[p] + sbp_age * w[p + 1]
                    pos[ep] = p + 2

        if "hinge_transaminase_injury" in any_ops:
            a1 = np.clip(np.maximum(0.0, x_raw[:, 5] - np.log(46.0)), 0.0, 3.5)
            a2 = np.clip(np.maximum(0.0, x_raw[:, 6] - np.log(40.0)), 0.0, 3.5)
            for ep in ALL_EVENTS:
                if "hinge_transaminase_injury" in ops_by_ep[ep]:
                    w = hw[ep]; p = pos[ep]
                    etas[ep] += a1 * w[p] + a2 * w[p + 1]
                    pos[ep] = p + 2

        if "ast_alt_fibrosis_proxy" in any_ops:
            fib_num = np.clip(x_raw[:, 6] - 0.5 * x_raw[:, 5] - 1.75, -2.5, 3.0)
            fib_age = fib_num * np.maximum(age_s, -1.5)
            fib_num0 = np.clip(x0_raw[:, 6] - 0.5 * x0_raw[:, 5] - 1.75, -2.5, 3.0)
            for ep in ALL_EVENTS:
                if "ast_alt_fibrosis_proxy" in ops_by_ep[ep]:
                    w = hw[ep]; p = pos[ep]
                    etas[ep] += fib_num * w[p] + fib_age * w[p + 1] + fib_num0 * w[p + 2]
                    pos[ep] = p + 3

        if "t2d_x_low_egfr_synergy" in any_ops:
            low_egf = (x_raw[:, 8] < 60.0).astype(float)
            egf_def68 = np.clip(np.maximum(0.0, 68.0 - x_raw[:, 8]) / 15.0, 0.0, 4.0)
            s1 = d_state["t2d"] * low_egf
            s2 = d_state["t2d"] * egf_def68
            for ep in ALL_EVENTS:
                if ep != "t2d" and "t2d_x_low_egfr_synergy" in ops_by_ep[ep]:
                    w = hw[ep]; p = pos[ep]
                    etas[ep] += s1 * w[p] + s2 * w[p + 1]
                    pos[ep] = p + 2

        if "t2d_duration_semi_markov" in any_ops:
            lt2d = np.log1p(np.clip(dur_state["t2d"], 0.0, 10.0))
            lckd = np.log1p(np.clip(dur_state["ckd"], 0.0, 10.0))
            for ep in ALL_EVENTS:
                if "t2d_duration_semi_markov" in ops_by_ep[ep]:
                    w = hw[ep]; p = pos[ep]
                    if ep != "t2d":
                        etas[ep] += lt2d * w[p]
                        p += 1
                    if ep != "ckd":
                        etas[ep] += lckd * w[p]
                        p += 1
                    pos[ep] = p

        if "cvd_ckd_bidirectional" in any_ops:
            c_both = d_state["cvd"] * d_state["ckd"]
            c_cvd = d_state["ckd"] * np.maximum(age_s, -1.0)
            c_ckd = d_state["cvd"] * d_state["htn"]
            for ep in ALL_EVENTS:
                if "cvd_ckd_bidirectional" in ops_by_ep[ep]:
                    w = hw[ep]; p = pos[ep]
                    if ep not in ("cvd", "ckd"):
                        etas[ep] += c_both * w[p]
                    elif ep == "cvd":
                        etas[ep] += c_cvd * w[p]
                    else:
                        etas[ep] += c_ckd * w[p]
                    pos[ep] = p + 1

        if "proteinuria_x_t2d" in any_ops:
            egf_def75 = np.clip(np.maximum(0.0, 75.0 - x_raw[:, 8]) / 15.0, 0.0, 4.0)
            pt1 = proteinuria * d_state["t2d"]
            pt2 = proteinuria * egf_def75
            for ep in ALL_EVENTS:
                if "proteinuria_x_t2d" in ops_by_ep[ep]:
                    w = hw[ep]; p = pos[ep]
                    if ep != "t2d":
                        etas[ep] += pt1 * w[p] + pt2 * w[p + 1]
                        pos[ep] = p + 2
                    else:
                        etas[ep] += pt2 * w[p]
                        pos[ep] = p + 1

        if "adiposity_j_curve" in any_ops:
            hi_bmi = np.clip(np.maximum(0.0, x_raw[:, 0] - 27.5) / 5.0, 0.0, 4.0)
            lo_bmi = np.clip(np.maximum(0.0, 21.5 - x_raw[:, 0]) / 3.0, 0.0, 3.0)
            for ep in ALL_EVENTS:
                if "adiposity_j_curve" in ops_by_ep[ep]:
                    w = hw[ep]; p = pos[ep]
                    etas[ep] += hi_bmi * w[p] + lo_bmi * w[p + 1]
                    pos[ep] = p + 2

        if "pre_velocity_hazard" in any_ops:
            pv0 = np.clip(pre_vel[:, 0], -3.0, 3.0)
            pv2 = np.clip(pre_vel[:, 2], -3.0, 3.0)
            for ep in ALL_EVENTS:
                if "pre_velocity_hazard" in ops_by_ep[ep]:
                    w = hw[ep]; p = pos[ep]
                    etas[ep] += pv0 * w[p] + pv2 * w[p + 1]
                    pos[ep] = p + 2

        if "sex_x_age_heterogeneity" in any_ops:
            sa1 = female_f * age_s
            sa2 = female_f * np.clip(z_c[:, 0], -3.0, 3.0)
            for ep in ALL_EVENTS:
                if "sex_x_age_heterogeneity" in ops_by_ep[ep]:
                    w = hw[ep]; p = pos[ep]
                    etas[ep] += sa1 * w[p] + sa2 * w[p + 1]
                    pos[ep] = p + 2

        for ep in ALL_EVENTS:
            assert pos[ep] == len(hw[ep]), f"Hazard cursor mismatch for {ep}: {pos[ep]} != {len(hw[ep])}"
        return etas

    def _ensure_train_cache(self, train_batch: PatientBatch) -> dict:
        cache = getattr(train_batch, "_sim_fit_cache_v3", None)
        if cache is not None:
            return cache

        d_base_l, d_anc_l, d_pv_l, d_dis_l, d_rx_l, d_hng_l, Y_dr_l, step_l = [], [], [], [], [], [], [], []

        def _append_drift_slice(zk, z0k, agk, fmk, dk, ak, pvk, tk, dz_k):
            n = len(zk)
            age_s = (agk - 50.0) / 10.0
            fem_f = fmk.astype(float)
            d_base_l.append(np.column_stack([np.ones(n), age_s, fem_f, zk]))
            d_anc_l.append((z0k - zk) * (1.0 if tk > 0 else 0.0))
            d_pv_l.append(pvk * float(np.exp(-0.65 * tk)))
            d_dis_l.append(np.column_stack([dk["t2d"], dk["htn"], dk["cvd"], dk["ckd"]]))
            d_rx_l.append(np.column_stack([ak["dm"], ak["htn"], ak["lip"]]))
            xr = self._raw_from_z(zk)
            d_hng_l.append(np.column_stack([
                np.tanh(np.maximum(0.0, xr[:, 2] - 6.0) / 1.5),
                np.tanh(np.maximum(0.0, 70.0 - xr[:, 8]) / 20.0),
                np.tanh(np.maximum(0.0, xr[:, 0] - 27.5) / 5.0),
            ]))
            Y_dr_l.append(dz_k)
            step_l.append(np.full(n, tk, dtype=int))

        if 1 in train_batch.y_obs:
            y1 = train_batch.y_obs[1]
            m01 = np.where(np.sum(np.isfinite(y1), axis=1) >= 7)[0]
            if len(m01) > 140_000:
                m01 = m01[::2]
            if len(m01):
                _, z1_c, _ = self.preproc.impute_and_standardize(y1[m01], train_batch.female[m01])
                d0_sub = {k: v[m01] for k, v in train_batch.d0.items()}
                a0_sub = {k: v[m01] for k, v in train_batch.a0.items()}
                dt01 = np.clip(np.nan_to_num(train_batch.y_obs_dt_yr[1][m01], nan=1.0), 0.5, 1.5)[:, None]
                _append_drift_slice(
                    train_batch.z0[m01], train_batch.z0[m01], train_batch.age0[m01], train_batch.female[m01],
                    d0_sub, a0_sub, train_batch.pre_vel[m01], 0,
                    np.clip((z1_c - train_batch.z0[m01]) / dt01, -3.0, 3.0),
                )

        for k in range(1, 5):
            if k in train_batch.y_obs and (k + 1) in train_batch.y_obs:
                yk = train_batch.y_obs[k]
                yn = train_batch.y_obs[k + 1]
                mk = np.where((np.sum(np.isfinite(yk), axis=1) >= 7) & (np.sum(np.isfinite(yn), axis=1) >= 7))[0]
                if len(mk) > 90_000:
                    mk = mk[::2]
                if len(mk):
                    _, zk, _ = self.preproc.impute_and_standardize(yk[mk], train_batch.female[mk])
                    _, zn, _ = self.preproc.impute_and_standardize(yn[mk], train_batch.female[mk])
                    dk_days = k * 365.25
                    d_k = {
                        "t2d": np.maximum(train_batch.d0["t2d"][mk], ((train_batch.status["t2d"][mk] == 1) & (train_batch.t_days["t2d"][mk] <= dk_days)).astype(float)),
                        "htn": train_batch.d0["htn"][mk],
                        "cvd": np.maximum(train_batch.d0["cvd"][mk], ((train_batch.status["cvd"][mk] == 1) & (train_batch.t_days["cvd"][mk] <= dk_days)).astype(float)),
                        "ckd": np.maximum(train_batch.d0["ckd"][mk], ((train_batch.status["ckd"][mk] == 1) & (train_batch.t_days["ckd"][mk] <= dk_days)).astype(float)),
                    }
                    a_k = {
                        c: np.nan_to_num(train_batch.a_obs.get(k, {}).get(c, train_batch.a0[c])[mk], nan=train_batch.a0[c][mk])
                        for c in ["dm", "htn", "lip"]
                    }
                    dt_kn = np.clip(np.nan_to_num(train_batch.y_obs_dt_yr[k + 1][mk] - train_batch.y_obs_dt_yr[k][mk], nan=1.0), 0.5, 1.6)[:, None]
                    _append_drift_slice(
                        zk, train_batch.z0[mk], train_batch.age0[mk] + k, train_batch.female[mk],
                        d_k, a_k, train_batch.pre_vel[mk], k,
                        np.clip((zn - zk) / dt_kn, -3.0, 3.0),
                    )

        drift_blocks = {
            "base": np.vstack(d_base_l),
            "baseline_setpoint_anchor": np.vstack(d_anc_l),
            "pre_velocity_momentum": np.vstack(d_pv_l),
            "disease_to_bio_feedback": np.vstack(d_dis_l),
            "treatment_moderation": np.vstack(d_rx_l),
            "nonlinear_hinge_drift": np.vstack(d_hng_l),
            "Y_dr": np.vstack(Y_dr_l),
            "step_tags": np.concatenate(step_l),
        }

        rx_w = {}
        for c, z_idx in [("dm", 2), ("htn", 1), ("lip", 3)]:
            if 1 in train_batch.a_obs:
                y_rx1 = train_batch.a_obs[1][c]
                m_rx = (train_batch.a0[c] == 0) & np.isfinite(y_rx1)
                if np.sum(m_rx) >= 200:
                    Frx = np.column_stack([
                        np.ones(np.sum(m_rx)),
                        (train_batch.age0[m_rx] - 50.0) / 10.0,
                        train_batch.z0[m_rx, z_idx],
                        train_batch.d0["t2d"][m_rx],
                    ])
                    yr = y_rx1[m_rx]
                    p_bar = np.clip(np.mean(yr), 1e-4, 0.5)
                    w = np.array([np.log(p_bar / (1.0 - p_bar)), 0.1, 0.6, 0.4])
                    for _ in range(5):
                        p = np.clip(expit(Frx @ w), 1e-5, 1.0 - 1e-5)
                        g = Frx.T @ (p - yr) + 10.0 * np.array([0.0, w[1], w[2], w[3]])
                        H = (Frx.T * (p * (1.0 - p))) @ Frx + np.diag([1e-4, 10.0, 10.0, 10.0])
                        w = w - np.linalg.solve(H, g)
                    rx_w[c] = w
                    continue
            rx_w[c] = np.array([-4.0, 0.05, 0.5, 0.3])

        z_locf_yr = {1: train_batch.z0}
        cur_z = train_batch.z0.copy()
        for prev_k in range(1, 5):
            if prev_k in train_batch.y_obs:
                yp = train_batch.y_obs[prev_k]
                has_p = np.sum(np.isfinite(yp), axis=1) >= 6
                if np.any(has_p):
                    _, zp, _ = self.preproc.impute_and_standardize(yp[has_p], train_batch.female[has_p])
                    cur_z = cur_z.copy()
                    cur_z[has_p] = zp
            z_locf_yr[prev_k + 1] = cur_z

        py_blocks_by_ep = {}
        for ep in ALL_EVENTS:
            if ep == "death":
                at_risk_base = np.ones(train_batch.n, dtype=bool)
                t_ev_days = np.where(np.isfinite(train_batch.death_days), train_batch.death_days, train_batch.fu_days)
                is_ev = np.isfinite(train_batch.death_days) & (train_batch.death_days <= train_batch.fu_days)
            else:
                at_risk_base = train_batch.at_risk[ep]
                t_ev_days = train_batch.t_days[ep]
                is_ev = train_batch.status[ep] == 1

            yr_l, z_l, z0_l, age_l, fem_l, smk_l, alc_l, prot_l, k760_l, pvel_l = [], [], [], [], [], [], [], [], [], []
            d_l = {dn: [] for dn in ("t2d", "htn", "cvd", "ckd")}
            dur_l = {dn: [] for dn in ("t2d", "cvd", "ckd")}
            y_l, e_l, w_l = [], [], []

            for yr in range(1, 6):
                t_lo, t_hi = (yr - 1) * 365.25, yr * 365.25
                idx_all = np.where(at_risk_base & (t_ev_days > t_lo))[0]
                if len(idx_all) == 0:
                    continue
                ev_mask = is_ev[idx_all] & (t_ev_days[idx_all] <= t_hi)
                ev_idx = idx_all[ev_mask]
                ctrl_idx = idx_all[~ev_mask]
                stride = 35 if len(ctrl_idx) > 30_000 else 1
                ctrl_keep = ctrl_idx[::stride]
                sel = np.concatenate([ev_idx, ctrl_keep])

                bh_yr = np.zeros((len(sel), 5), dtype=float)
                bh_yr[:, yr - 1] = 1.0
                yr_l.append(bh_yr)
                z_l.append(z_locf_yr[yr][sel])
                z0_l.append(train_batch.z0[sel])
                age_l.append(train_batch.age0[sel] + (yr - 1.0))
                fem_l.append(train_batch.female[sel])
                smk_l.append(train_batch.smoke[sel])
                alc_l.append(train_batch.alc_g[sel])
                prot_l.append(train_batch.proteinuria[sel])
                k760_l.append(train_batch.k760_pos[sel])
                pvel_l.append(train_batch.pre_vel[sel])
                y_l.append(np.concatenate([np.ones(len(ev_idx)), np.zeros(len(ctrl_keep))]))
                w_l.append(np.concatenate([np.ones(len(ev_idx)), np.full(len(ctrl_keep), float(stride))]))
                e_l.append(np.clip((np.minimum(t_ev_days[sel], t_hi) - t_lo) / 365.25, 0.02, 1.0))

                for dname in ["t2d", "cvd", "ckd"]:
                    base_d = train_batch.d0[dname][sel]
                    inc_before = (train_batch.status[dname][sel] == 1) & (train_batch.t_days[dname][sel] <= t_lo)
                    d_now = np.maximum(base_d, inc_before.astype(float))
                    d_l[dname].append(d_now)
                    onset_yr = np.where(base_d > 0.5, 0.0, np.where(inc_before, train_batch.t_days[dname][sel] / 365.25, yr - 1.0))
                    dur_l[dname].append(np.where(d_now > 0.5, np.maximum((yr - 1.0) - onset_yr, 0.5), 0.0))
                d_l["htn"].append(train_batch.d0["htn"][sel])

            z_cat = np.vstack(z_l)
            z0_cat = np.vstack(z0_l)
            age_cat = np.concatenate(age_l)
            fem_cat = np.concatenate(fem_l)
            smk_cat = np.concatenate(smk_l)
            alc_cat = np.clip(np.concatenate(alc_l) / 100.0, 0.0, 3.0)
            prot_cat = np.concatenate(prot_l)
            k760_cat = np.concatenate(k760_l)
            pvel_cat = np.vstack(pvel_l)
            d_cat = {k: np.concatenate(v) for k, v in d_l.items()}
            dur_cat = {k: np.concatenate(v) for k, v in dur_l.items()}

            age_s = (age_cat - 50.0) / 10.0
            fem_b = fem_cat.astype(bool)
            male_f = (~fem_b).astype(float)
            female_f = fem_b.astype(float)
            x_raw = self._raw_from_z(z_cat)
            x0_raw = self._raw_from_z(z0_cat)
            z_c = np.clip(z_cat, -4.0, 4.0)
            z0_c = np.clip(z0_cat, -4.0, 4.0)

            lin_cols = [z_c, np.column_stack([smk_cat, alc_cat, prot_cat, k760_cat, d_cat["htn"]])]
            lin_doms = ["METAB", "CARDIO", "METAB", "METAB", "METAB", "ACT", "ACT", "ACT", "CARDIO", "COEXP", "COEXP", "CARDIO", "ACT", "CARDIO"]
            if ep != "t2d":
                lin_cols.append(d_cat["t2d"][:, None]); lin_doms.append("METAB")
            if ep != "cvd":
                lin_cols.append(d_cat["cvd"][:, None]); lin_doms.append("CARDIO")
            if ep != "ckd":
                lin_cols.append(d_cat["ckd"][:, None]); lin_doms.append("CARDIO")

            opt_blocks = {}
            opt_doms = {}
            for op in ORDERED_HAZARD_BLOCKS:
                mat_o, dom_o = self._single_hazard_op_matrix(
                    op, ep, z_c, z0_c, x_raw, x0_raw, age_s, female_f, prot_cat, d_cat, dur_cat, pvel_cat,
                )
                if mat_o is not None:
                    opt_blocks[op] = mat_o
                    opt_doms[op] = dom_o

            py_blocks_by_ep[ep] = {
                "base_pw": np.vstack(yr_l),
                "base_1": np.ones((len(z_cat), 1), dtype=float),
                "demo": np.column_stack([age_s, male_f]),
                "linear_biomarkers": np.hstack(lin_cols),
                "linear_doms": lin_doms,
                "opt_blocks": opt_blocks,
                "opt_doms": opt_doms,
                "y": np.concatenate(y_l),
                "e": np.concatenate(e_l),
                "w": np.concatenate(w_l),
            }

        c_stride = max(1, train_batch.n // 6_000)
        cs = slice(None, None, c_stride)
        cal_sub = PatientBatch(
            cohort=f"{train_batch.cohort}_fit_cal",
            n=len(train_batch.age0[cs]),
            age0=train_batch.age0[cs],
            female=train_batch.female[cs],
            smoke=train_batch.smoke[cs],
            alc_g=train_batch.alc_g[cs],
            proteinuria=train_batch.proteinuria[cs],
            k760_pos=train_batch.k760_pos[cs],
            x0_raw=train_batch.x0_raw[cs],
            x0_clean=train_batch.x0_clean[cs],
            z0=train_batch.z0[cs],
            miss0=train_batch.miss0[cs],
            has_pre_visit=train_batch.has_pre_visit[cs],
            pre_vel=train_batch.pre_vel[cs],
            d0={k: v[cs] for k, v in train_batch.d0.items()},
            a0={k: v[cs] for k, v in train_batch.a0.items()},
            at_risk={k: v[cs] for k, v in train_batch.at_risk.items()},
            fu_days=train_batch.fu_days[cs],
            death_days=train_batch.death_days[cs],
            t_days={k: v[cs] for k, v in train_batch.t_days.items()},
            status={k: v[cs] for k, v in train_batch.status.items()},
        )
        cal_obs_cif = {}
        horizons_d = np.array([1, 2, 3, 4, 5], dtype=float) * 365.25
        for ep in CORE_ENDPOINTS:
            m_ar = train_batch.at_risk[ep]
            t_ar = train_batch.t_days[ep][m_ar]
            s_ar = train_batch.status[ep][m_ar]
            t_clip = np.minimum(t_ar, 5.2 * 365.25)
            cens_ind = (s_ar == 0).astype(np.float64)
            ut, inv = np.unique(np.round(t_clip, 1), return_inverse=True)
            d_c = np.bincount(inv, weights=cens_ind, minlength=len(ut))
            n_tot = np.bincount(inv, minlength=len(ut)).astype(np.float64)
            n_risk = np.maximum(len(t_clip) - np.concatenate([[0.0], np.cumsum(n_tot)[:-1]]), 1.0)
            g_ut = np.clip(np.cumprod(1.0 - d_c / n_risk), 0.03, 1.0)
            pos_i = np.clip(np.searchsorted(ut, np.maximum(t_ar - 1e-3, 0.0), side="right") - 1, 0, len(g_ut) - 1)
            g_ti = g_ut[pos_i]
            cif_ep = np.zeros(5, dtype=np.float64)
            for h_i, tau in enumerate(horizons_d):
                ev_t = (t_ar <= tau) & (s_ar == 1)
                cif_ep[h_i] = float(np.sum(1.0 / g_ti[ev_t])) / max(len(t_ar), 1)
            cal_obs_cif[ep] = np.maximum.accumulate(np.clip(cif_ep, 1e-6, 0.95))

        cache = {
            "drift_blocks": drift_blocks,
            "rx_weights": rx_w,
            "py_blocks_by_ep": py_blocks_by_ep,
            "cal_sub": cal_sub,
            "cal_obs_cif": cal_obs_cif,
        }
        setattr(train_batch, "_sim_fit_cache_v3", cache)
        return cache

    def fit(self, train_batch: PatientBatch, config: Optional[dict] = None) -> "DiseaseSimulator":
        ok, msg = validate_program_spec(self.spec)
        if not ok:
            raise ValueError(msg)

        fc = self._ensure_train_cache(train_batch)
        db = fc["drift_blocks"]

        d_ops = set(self.spec.drift_ops)
        dr_cols = [db["base"]]
        for d_name in ("baseline_setpoint_anchor", "pre_velocity_momentum", "disease_to_bio_feedback", "treatment_moderation", "nonlinear_hinge_drift"):
            if d_name in d_ops:
                dr_cols.append(db[d_name])
        X_dr = np.hstack(dr_cols) if len(dr_cols) > 1 else db["base"]
        Y_dr = db["Y_dr"]
        st_all = db["step_tags"]

        P_d = X_dr.shape[1]
        reg = np.eye(P_d) * float(self.spec.l2_drift)
        reg[0, 0] = 1e-4
        W = np.linalg.solve(X_dr.T @ X_dr + reg, X_dr.T @ Y_dr)

        has_anchor = "baseline_setpoint_anchor" in d_ops
        if "full_cross_biomarker" not in d_ops:
            for j in range(9):
                if has_anchor:
                    active = [0, 1, 2, 3 + j, 12 + j] + list(range(21, P_d))
                else:
                    active = [0, 1, 2, 3 + j] + list(range(12, P_d))
                Xa = X_dr[:, active]
                ra = np.eye(len(active)) * float(self.spec.l2_drift)
                ra[0, 0] = 1e-4
                wa = np.linalg.solve(Xa.T @ Xa + ra, Xa.T @ Y_dr[:, j])
                W[:, j] = 0.0
                W[active, j] = wa

        for j in range(9):
            W[3 + j, j] = float(np.clip(W[3 + j, j], -0.75, -0.005))
            if has_anchor:
                W[12 + j, j] = float(np.clip(W[12 + j, j], 0.0, 0.65))
        self.W_drift = W

        resid = Y_dr - X_dr @ W
        cov = (resid.T @ resid) / max(len(resid) - 1, 1)
        self.chol_noise_post = None
        if self.spec.cov_mode == "diagonal":
            self.chol_noise = np.diag(np.sqrt(np.clip(np.diag(cov), 1e-4, 1.5)))
        elif self.spec.cov_mode == "anchored_horizon_cholesky":
            m0 = st_all == 0
            mp = st_all > 0
            res0 = resid[m0] if np.sum(m0) >= 50 else resid
            resp = resid[mp] if np.sum(mp) >= 50 else resid
            cov0 = (res0.T @ res0) / max(len(res0) - 1, 1)
            covp = (resp.T @ resp) / max(len(resp) - 1, 1)
            c0_reg = 0.96 * cov0 + 0.04 * np.diag(np.clip(np.diag(cov0), 1e-4, 1.5))
            cp_reg = 0.96 * covp + 0.04 * np.diag(np.clip(np.diag(covp), 1e-4, 1.5))
            self.chol_noise = np.linalg.cholesky(c0_reg)
            self.chol_noise_post = 0.88 * np.linalg.cholesky(cp_reg)
        else:
            cov_reg = 0.96 * cov + 0.04 * np.diag(np.clip(np.diag(cov), 1e-4, 1.5))
            self.chol_noise = np.linalg.cholesky(cov_reg)

        self.rx_weights = {k: v.copy() for k, v in fc["rx_weights"].items()}

        for ep in ALL_EVENTS:
            pb = fc["py_blocks_by_ep"][ep]
            ep_ops = self.spec.ops_for_endpoint(ep)
            h_mats = []
            doms = []
            if "piecewise_annual_baseline" in ep_ops:
                h_mats.append(pb["base_pw"])
                doms.extend(["BASE"] * 5)
                cur_col = 5
            else:
                h_mats.append(pb["base_1"])
                doms.append("BASE")
                cur_col = 1

            h_mats.append(pb["demo"])
            doms.extend(["DEMO", "DEMO"])
            cur_col += 2

            if ep_ops == {"age_sex_only"}:
                self.linear_bio_offset[ep] = -1
            else:
                if "linear_biomarkers" in ep_ops:
                    self.linear_bio_offset[ep] = cur_col
                    h_mats.append(pb["linear_biomarkers"])
                    doms.extend(pb["linear_doms"])
                else:
                    self.linear_bio_offset[ep] = -1
                for op in ORDERED_HAZARD_BLOCKS:
                    if op in ep_ops and op in pb["opt_blocks"]:
                        h_mats.append(pb["opt_blocks"][op])
                        doms.extend(pb["opt_doms"][op])

            F_ep = np.hstack(h_mats)
            self.hazard_feat_domains[ep] = doms
            self.hazard_weights[ep] = self._fit_poisson_hazard_newton(
                F_ep, pb["y"], pb["e"], pb["w"], doms, endpoint=ep,
            )

        self.fitted = True

        cal_sub = fc["cal_sub"]
        cal_obs = fc["cal_obs_cif"]
        is_pw = "piecewise_annual_baseline" in self.spec.hazard_ops
        for _ in range(2):
            r_cal = self.rollout(cal_sub, horizon_years=5, n_rollouts=4, seed=20261210, compute_bio_summaries=False)
            for ep in CORE_ENDPOINTS:
                m_c = cal_sub.at_risk[ep]
                if not np.any(m_c):
                    continue
                pred_c = np.mean(r_cal["cif_pred"][ep][m_c], axis=0)
                obs_c = cal_obs[ep]
                if is_pw:
                    d_obs = np.diff(np.concatenate([[0.0], obs_c]))
                    d_prd = np.diff(np.concatenate([[0.0], pred_c]))
                    shifts = np.clip(np.log(np.maximum(d_obs, 1e-6) / np.maximum(d_prd, 1e-6)), -1.2, 1.2)
                    self.hazard_weights[ep][:5] += 0.95 * shifts
                else:
                    h_obs = -np.log(np.clip(1.0 - obs_c[4], 1e-4, 1.0))
                    h_prd = -np.log(np.clip(1.0 - pred_c[4], 1e-4, 1.0))
                    shift = float(np.clip(np.log(max(h_obs, 1e-6) / max(h_prd, 1e-6)), -1.2, 1.2))
                    self.hazard_weights[ep][0] += 0.95 * shift

        return self

    def _fit_poisson_hazard_newton(
        self,
        X: np.ndarray,
        y: np.ndarray,
        exposure: np.ndarray,
        weights: np.ndarray,
        dom_tags: List[str],
        endpoint: str = "t2d",
    ) -> np.ndarray:
        P = X.shape[1]
        n_base = sum(1 for d in dom_tags if d == "BASE")
        base_l2 = float(self.spec.l2_hazard)

        if "domain_grouped_prior" in self.spec.hazard_ops:
            ep_mult = {"t2d": 0.65, "ckd": 0.75, "cvd": 1.0, "death": 1.2, "hepatic": 1.55}.get(endpoint, 1.0)
            pen_vec = np.full(P, base_l2 * ep_mult, dtype=float)
            dom_mult = {"DEMO": 0.60, "CARDIO": 0.78, "ACT": 0.78, "METAB": 0.85, "COEXP": 1.30, "BASE": 1.0}
            for j, d in enumerate(dom_tags):
                if d != "BASE":
                    pen_vec[j] *= dom_mult.get(d, 1.0)
        else:
            pen_vec = np.full(P, base_l2, dtype=float)
        pen_vec[:n_base] = 1e-3

        tot_ev = max(float(np.sum(weights * y)), 1.0)
        tot_py = max(float(np.sum(weights * exposure)), 1.0)
        base_rate = np.clip(tot_ev / tot_py, 1e-6, 0.5)
        beta = np.zeros(P, dtype=float)
        beta[:n_base] = np.log(base_rate)
        log_exp = np.log(np.clip(exposure, 1e-3, 1.0))

        for _ in range(14):
            eta = np.clip(X @ beta + log_exp, -16.0, 4.0)
            mu = np.exp(eta)
            w_mu = weights * mu
            grad = X.T @ (weights * (mu - y)) + pen_vec * np.where(np.arange(P) < n_base, 0.0, beta)
            if float(np.max(np.abs(grad))) < 1e-4:
                break
            H = (X.T * w_mu) @ X + np.diag(pen_vec)
            try:
                step = np.linalg.solve(H, grad)
            except np.linalg.LinAlgError:
                step = np.linalg.lstsq(H + np.eye(P), grad, rcond=None)[0]
            max_s = float(np.max(np.abs(step)))
            alpha = min(1.0, 1.25 / max_s) if max_s > 1.25 else 1.0
            beta = np.clip(beta - alpha * step, -12.0, 4.5)
            if alpha * max_s < 5e-4:
                break

        if not np.all(np.isfinite(beta)):
            raise RuntimeError("Non-finite hazard parameter vector")
        return beta

    def initialize(self, batch: PatientBatch, n_rollouts: int) -> dict:
        N = batch.n
        M = n_rollouts
        return {
            "z": np.repeat(batch.z0[:, None, :], M, axis=1),
            "z0": np.repeat(batch.z0[:, None, :], M, axis=1),
            "age": np.repeat(batch.age0[:, None], M, axis=1),
            "alive": np.ones((N, M), dtype=bool),
            "d": {k: np.repeat(batch.d0[k][:, None], M, axis=1) for k in ["t2d", "htn", "cvd", "ckd"]},
            "inc": {k: np.zeros((N, M), dtype=bool) for k in ALL_EVENTS},
            "dur": {
                k: np.repeat(np.where(batch.d0[k] > 0.5, 1.0, 0.0)[:, None], M, axis=1)
                for k in ["t2d", "cvd", "ckd"]
            },
            "a": {k: np.repeat(batch.a0[k][:, None], M, axis=1) for k in ["dm", "htn", "lip"]},
        }

    def rollout(
        self,
        batch: PatientBatch,
        horizon_years: int = 5,
        n_rollouts: int = 40,
        seed: int = 20261210,
        store_sample_particles: int = 0,
        compute_bio_summaries: bool = True,
    ) -> dict:
        assert self.fitted, "Simulator must be fitted before rollout"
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
        post_death_violations = 0
        m_es = M if (N * H * M <= 75_000_000) else min(M, 50)
        bio_z_particles = np.zeros((N, H, m_es, 9), dtype=np.float32) if compute_bio_summaries else None
        bio_alive_particles = np.zeros((N, H, m_es), dtype=bool) if compute_bio_summaries else None

        chunk_n = max(1000, min(N, 450_000 // max(M, 1)))
        z_lo = (np.array([PHYSIO_BOUNDS[b][0] for b in CORE_BIO_NAMES]) - self.preproc.bio_mean) / self.preproc.bio_sd
        z_hi = (np.array([PHYSIO_BOUNDS[b][1] for b in CORE_BIO_NAMES]) - self.preproc.bio_mean) / self.preproc.bio_sd

        sample_particles = None
        for s_i in range(0, N, chunk_n):
            e_i = min(N, s_i + chunk_n)
            cn = e_i - s_i
            K_part = cn * M
            rng = np.random.default_rng(seed + s_i * 131)

            z0_rep = np.repeat(batch.z0[s_i:e_i], M, axis=0)
            z = z0_rep.copy()
            age_t = np.repeat(batch.age0[s_i:e_i], M, axis=0)
            fem = np.repeat(batch.female[s_i:e_i], M, axis=0)
            smk = np.repeat(batch.smoke[s_i:e_i], M, axis=0)
            alc = np.repeat(batch.alc_g[s_i:e_i], M, axis=0)
            prot = np.repeat(batch.proteinuria[s_i:e_i], M, axis=0)
            k760 = np.repeat(batch.k760_pos[s_i:e_i], M, axis=0)
            pvel = np.repeat(batch.pre_vel[s_i:e_i], M, axis=0)

            alive = np.ones(K_part, dtype=bool)
            d_st = {k: np.repeat(batch.d0[k][s_i:e_i], M, axis=0).copy() for k in ["t2d", "htn", "cvd", "ckd"]}
            dur_st = {k: np.where(d_st[k] > 0.5, 1.0, 0.0) for k in ["t2d", "cvd", "ckd"]}
            a_st = {k: np.repeat(batch.a0[k][s_i:e_i], M, axis=0).copy() for k in ["dm", "htn", "lip"]}
            ar_rep = {ep: np.repeat(batch.at_risk[ep][s_i:e_i], M, axis=0) for ep in CORE_ENDPOINTS}

            rb_surv_alive = np.ones(K_part, dtype=np.float64)
            rb_at_risk = {ep: ar_rep[ep].astype(np.float64) for ep in CORE_ENDPOINTS}
            rb_cif = {ep: np.zeros(K_part, dtype=np.float64) for ep in CORE_ENDPOINTS}
            rb_dth_cif = np.zeros(K_part, dtype=np.float64)
            inc_sampled = {ep: np.zeros(K_part, dtype=bool) for ep in CORE_ENDPOINTS}
            inc_step = {ep: np.full(K_part, 99, dtype=np.int8) for ep in CORE_ENDPOINTS}

            if store_sample_particles > 0 and s_i == 0:
                n_sp = min(store_sample_particles, cn)
                sample_particles = np.full((n_sp, M, H + 1, 9), np.nan, dtype=np.float32)
                x0_rep = (z[: n_sp * M] * self.preproc.bio_sd[None, :] + self.preproc.bio_mean[None, :]).reshape(n_sp, M, 9)
                sample_particles[:, :, 0, :] = x0_rep

            for t_idx in range(H):
                yr_1idx = t_idx + 1
                etas = self._eval_all_hazard_etas(z, z0_rep, age_t, fem, smk, alc, prot, k760, d_st, dur_st, pvel, yr_1idx)
                lam_dth = np.exp(np.clip(etas["death"], -16.0, 2.0))
                p_dth = 1.0 - np.exp(-lam_dth)

                p_eps = {}
                for ep in CORE_ENDPOINTS:
                    lam_ep = np.exp(np.clip(etas[ep], -16.0, 2.5))
                    p_eps[ep] = (1.0 - 0.5 * p_dth) * (1.0 - np.exp(-lam_ep))

                rb_dth_cif += rb_surv_alive * p_dth
                u_dth = rng.random(K_part)
                died_now = alive & (u_dth < p_dth)

                for ep in CORE_ENDPOINTS:
                    inc_prob_ep = rb_at_risk[ep] * p_eps[ep]
                    rb_cif[ep] += inc_prob_ep
                    rb_at_risk[ep] = rb_at_risk[ep] * (1.0 - p_dth) * (1.0 - np.clip(p_eps[ep] / np.maximum(1.0 - 0.5 * p_dth, 1e-6), 0.0, 1.0))

                    u_ep = rng.random(K_part)
                    cond_p = np.clip(p_eps[ep] / np.maximum(1.0 - p_dth, 1e-6), 0.0, 1.0)
                    ev_now = alive & (~died_now) & ar_rep[ep] & (~inc_sampled[ep]) & (u_ep < cond_p)
                    if np.any(ev_now & (~alive | died_now)):
                        post_death_violations += int(np.sum(ev_now & (~alive | died_now)))
                    inc_sampled[ep] |= ev_now
                    inc_step[ep] = np.where(ev_now, yr_1idx, inc_step[ep])
                    if ep in d_st:
                        d_st[ep] = np.where(ev_now, 1.0, d_st[ep])

                rb_surv_alive = rb_surv_alive * (1.0 - p_dth)
                alive = alive & (~died_now)

                for dk in ["t2d", "cvd", "ckd"]:
                    dur_st[dk] = np.where(alive & (d_st[dk] > 0.5), dur_st[dk] + 1.0, dur_st[dk])

                for c, z_idx in [("dm", 2), ("htn", 1), ("lip", 3)]:
                    w_rx = self.rx_weights[c]
                    p_init = expit(w_rx[0] + w_rx[1] * ((age_t - 50.0) / 10.0) + w_rx[2] * z[:, z_idx] + w_rx[3] * d_st["t2d"])
                    new_rx = alive & (a_st[c] < 0.5) & (rng.random(K_part) < p_init)
                    a_st[c] = np.where(new_rx, 1.0, a_st[c])

                dz_mean = self._eval_drift_dz(z, z0_rep, age_t, fem, d_st, a_st, pvel, t_step=t_idx)
                chol_post = getattr(self, "chol_noise_post", None)
                chol_use = self.chol_noise if (t_idx == 0 or chol_post is None) else chol_post
                eps = rng.standard_normal((K_part, 9)) @ chol_use.T
                if self.spec.cov_mode == "heteroskedastic_cholesky":
                    scale = 1.0 + 0.12 * np.clip(np.mean(np.abs(z), axis=1, keepdims=True), 0.0, 2.5)
                    eps = eps * scale
                z_next = np.clip(z + dz_mean + eps, z_lo[None, :], z_hi[None, :])
                z = np.where(alive[:, None], z_next, z)
                age_t = age_t + 1.0

                death_cif[s_i:e_i, t_idx] = np.mean(rb_dth_cif.reshape(cn, M), axis=1)
                for ep in CORE_ENDPOINTS:
                    cif_pred[ep][s_i:e_i, t_idx] = np.mean(rb_cif[ep].reshape(cn, M), axis=1)

                if compute_bio_summaries or sample_particles is not None:
                    x_obs = (z * self.preproc.bio_sd[None, :] + self.preproc.bio_mean[None, :]).reshape(cn, M, 9)
                    alive_2d = alive.reshape(cn, M)
                    if sample_particles is not None and s_i == 0:
                        x_obs_masked = np.where(alive_2d[:, :, None], x_obs, np.nan)
                        sample_particles[:, :, t_idx + 1, :] = x_obs_masked[: sample_particles.shape[0]]
                    if compute_bio_summaries:
                        z_3d = z.reshape(cn, M, 9)
                        bio_z_particles[s_i:e_i, t_idx] = z_3d[:, :m_es, :].astype(np.float32)
                        bio_alive_particles[s_i:e_i, t_idx] = alive_2d[:, :m_es]
                        mu_k, sd_k, q025_k, q50_k, q975_k = fast_alive_moments_and_quantiles(x_obs, alive_2d)
                        bio_mean[s_i:e_i, t_idx] = mu_k
                        bio_sd[s_i:e_i, t_idx] = sd_k
                        bio_q025[s_i:e_i, t_idx] = q025_k
                        bio_q50[s_i:e_i, t_idx] = q50_k
                        bio_q975[s_i:e_i, t_idx] = q975_k

            inc_mat = np.stack([inc_sampled[ep].reshape(cn, M) for ep in CORE_ENDPOINTS], axis=-1).astype(np.float64)
            step_mat = np.stack([inc_step[ep].reshape(cn, M) for ep in CORE_ENDPOINTS], axis=-1)
            n_inc = np.sum(inc_mat, axis=-1)
            cooccur_ge2[s_i:e_i] = np.mean(n_inc >= 2.0, axis=1)
            pair_mat_sum += np.einsum("nmi,nmj->ij", inc_mat, inc_mat) / float(M)
            both_occ = (step_mat[:, :, :, None] <= H) & (step_mat[:, :, None, :] <= H)
            order_lt_sum += np.sum(both_occ & (step_mat[:, :, :, None] < step_mat[:, :, None, :]), axis=(0, 1)) / float(M)
            order_eq_sum += np.sum(both_occ & (step_mat[:, :, :, None] == step_mat[:, :, None, :]), axis=(0, 1)) / float(M)

        return {
            "cif_pred": cif_pred,
            "death_cif": death_cif,
            "bio_mean": bio_mean,
            "bio_sd": bio_sd,
            "bio_q025": bio_q025,
            "bio_q50": bio_q50,
            "bio_q975": bio_q975,
            "bio_z_particles": bio_z_particles,
            "bio_alive_particles": bio_alive_particles,
            "cooccur_ge2_5y": cooccur_ge2,
            "pairwise_cooccur_5y": (pair_mat_sum / max(N, 1)).tolist(),
            "order_precedence_lt_5y": (order_lt_sum / max(N, 1)).tolist(),
            "order_precedence_eq_5y": (order_eq_sum / max(N, 1)).tolist(),
            "sample_particles": sample_particles,
            "post_death_violations": post_death_violations,
        }
