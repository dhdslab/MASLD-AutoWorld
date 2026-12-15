# MASLD-AutoWorld

Reference implementation for **A Patient-Level Multi-Organ World Model for Trajectory and Outcome Simulation in Metabolic Steatotic Liver Disease: A Multinational Cohort Study**.

`masld_autoworld` implements a coupled multi-organ state-space disease simulator for metabolic dysfunction-associated steatotic liver disease (MASLD), together with comparator baseline models and censoring-weighted longitudinal evaluation metrics.

## Layout

- `masld_autoworld/state.py` — baseline standardization (`FitOnlyPreprocessor`) and longitudinal batch container (`PatientBatch`).
- `masld_autoworld/simulator.py` — coupled 9-biomarker drift, treatment initiation, and organ-specific competing-risk hazard simulator (`DiseaseSimulator`).
- `masld_autoworld/baselines.py` — comparator baselines (competing-risk Cox, multistate Markov, gradient-boosted trees, causal transformer, and sparse symbolic regression).
- `masld_autoworld/metrics.py` — IPCW 5-year integrated Brier score, Harrell's C-index, continuous ranked probability score, multivariate energy score, and paired bootstrap inference.
- `run_demo.py` — synthetic fitting, 5-year stochastic rollout, and evaluation example.

## Usage

```bash
pip install -r requirements.txt
python run_demo.py
```

## License

MIT License.
