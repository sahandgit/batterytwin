# BatteryTwin | Electrothermal virtual sensing and model validation

An **AI-assisted, reproducible research/software portfolio prototype** exploring calibration of a lumped electrothermal battery model from simulated pulse-current measurements. It is not commercial battery software, experimental cell validation or a novel battery theory. Use this demonstration to assess engineering methodology, physics-constrained inference, numerical testing and uncertainty monitoring.

## Run

Python 3.10+:
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e '.[dev]'
pytest -q
batterytwin benchmark --output outputs
```
Alternatively, run `python -m batterytwin benchmark` from the source directory with NumPy, SciPy and Matplotlib installed; tests are also runnable with `python -m unittest discover -s tests -v`.

Outputs: [metrics.json](outputs/metrics.json), [trajectories.png](outputs/trajectories.png), [coverage.png](outputs/coverage.png).

![Nominal and shifted trajectories](outputs/trajectories.png)

## Physics and inference

Current I is positive in discharge. Charge fraction z, branch polarization voltages u₁,u₂, and temperature T evolve by

- dz/dt = −I/(3600 Q)
- duⱼ/dt = (I Rⱼ f(T,z) − uⱼ)/τⱼ
- C dT/dt = I²R₀f + u₁²/(R₁f) + u₂²/(R₂f) − (T−Tₐ)/Rth
- terminal voltage = OCV(z) − I R₀ f − u₁ − u₂

Q is in Ah, R in ohms, τ in seconds, C in J/K, Rth in K/W and temperature in °C. The simulation uses an illustrative nonlinear open-circuit voltage function and resistance multiplier f = exp[E(1/(T+273.15) − 1/298.15)](1+0.3(1−z)²), E in kelvin. These are deliberately simplified and not fitted to any specific chemistry.

The model uses frozen-coefficient analytical exponential steps for polarization and thermal dynamics, maintaining exact coulomb counting under constant current. Its nine positive parameters are estimated by bounded nonlinear least squares in log space, with channel weights of 8 mV and 0.20 °C. One-RC is a reduced-order ablation. The data-driven baseline is a regularized multiscale causal feature bank (charge, temperature, current, power proxies, exponential histories, interactions) with validation-selected ridge regularization; no measured future voltage or temperature enters either forecast.

## Data provenance and evaluation

All data are procedurally generated; no manufacturer or benchmark battery measurements are used. The independent RK4 reference implementation integrates continuous equations at 1 s substeps (10 substeps per observation) while the production-like surrogate uses one frozen-coefficient 10 s step. Nominal parameter vector is documented in `data.py`; independent cell-level lognormal parameter variations (2.5% nominal log standard deviation), measured voltage/temperature Gaussian noise (3 mV/0.08 °C), pulse currents and different initial SOCs produce 280 trajectories, 100 observations each.

| Train | Validation | Calibration | Nominal test | Shifted test |
|---:|---:|---:|---:|---:|
|30|10|80|80|80|

Splits use distinct seeds and entire independent trajectories. The shifted test uses cold ambient (2–10 °C vs nominal 19–33 °C), higher-current pulses, 8% lower capacity, 18% higher R₀/R₁ and 4% parameter variation, all kept outside fitting and calibration. Metrics are evaluated against latent simulated truth; uncertainty covers noisy measurements.

## Measured benchmark

Results of the fixed-seed CLI run (see machine-readable artifact):

| Model | Nominal voltage RMSE (mV) | Nominal temperature RMSE (°C) | Shifted voltage RMSE (mV) | Shifted temperature RMSE (°C) |
|---|---:|---:|---:|---:|
| Two-RC | 2.54 | 0.019 | 34.84 | 0.250 |
| One-RC | 3.82 | 0.024 | 33.94 | 0.230 |
| Ridge | 2.74 | 0.232 | 72.15 | 2.555 |

The nominal two-RC model reduces thermal RMSE by 91.7% relative to ridge and recovers Q≈2.980 Ah, R₀≈24.48 mΩ (nominal 3 Ah and 25 mΩ). A simpler one-RC model does slightly better under the chosen combined shift: higher complexity does not ensure robustness.

For uncertainty, calibration ranks the maximum scaled residual across both channels and all time points of each held-out trajectory. Nominal coverage target is 90%, using the finite-sample rank ceil[(n+1)(1−α)]. Under exchangeability it gives marginal simultaneous trajectory coverage, not a guarantee on a particular finite test sample or shifted distribution.

| Model | ID empirical simultaneous coverage | OOD coverage | Voltage / temperature band halfwidth |
|---|---:|---:|---:|
| Two-RC | 82.5% | 0% | ±12.81 mV / ±0.320 °C |
| One-RC | 85.0% | 0% | ±15.69 mV / ±0.392 °C |
| Ridge | 93.75% | 0% | ±32.06 mV / ±0.802 °C |

![Coverage failure under shift](outputs/coverage.png)

**Failure is meaningful:** nominal coverage estimates have finite-sample variability and the two-RC model did not achieve 90% empirical trajectory coverage on this held-out sample. Under cold/aged transfer all methods fail simultaneous coverage. A simple ambient-temperature support monitor flags 100% of OOD trajectories and 3.75% of nominal trajectories for rejection/recalibration. This monitor only detects known temperature range excursions and cannot detect arbitrary degradation or within-range shifts; it must not be interpreted as a safety guarantee.

## Engineering quality / limitations

- Reproducible, deterministic train/validation/calibration/test pipeline.
- Independent reference integration, analytic SOC conservation and convergence checks; tests also verify fit recovery, data separation, causal features and finite-sample conformal ranking.
- No claims of speedup, laboratory validation, or deployment readiness.
- Reference and candidate share the same structural assumptions; exact OCV and initial SOC are provided, which is optimistic. Cell chemistry, unknown initial polarization, sensor drift, heat of reaction, hysteresis, pack imbalance and real-world duty cycles are omitted.
- No electrochemical P2D/DFN fidelity, state estimator, degradation model, safety control or warranty recommendation; results cannot be extrapolated to actual cells.
- Suggested next step: independently licensed experimental pulse/cycling measurements, cell-held-out evaluation, temperature-conditioned uncertainty, and identification under charging/discharging and aging protocols.

## Method context and public references

Equivalent-circuit and electrothermal models are established engineering methods; the contribution here is their integrated, reproducible comparison and failure analysis, not claimed theoretical novelty.

- Gregory L. Plett, *Battery Management Systems, Volume I: Battery Modeling*, Artech House (2015), established ECM context.
- Bernardi, Pawlikowski & Newman, “A General Energy Balance for Battery Systems,” *Journal of the Electrochemical Society* 132 (1985), [DOI 10.1149/1.2113792](https://doi.org/10.1149/1.2113792). Our model uses only illustrative irreversible heat terms, not their complete energy balance.
- Angelopoulos & Bates, *A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification*, [arXiv:2107.07511](https://arxiv.org/abs/2107.07511), for split-conformal coverage assumptions.

Code and generated synthetic outputs: MIT license. AI-assisted implementation; all metrics in this repository are measured from the included reproducible pipeline.
