# TikTak.jl estimation roadmap

Local planning document. Checked items are implemented; unchecked items are
proposed. Keep the optimizer model-agnostic; build statistical estimation
utilities around the current search, journal, and result interfaces.

## Priority 1: Inference and identification

### Moment derivatives (shared foundation)

- [x] Add a public moment-Jacobian utility evaluated in original parameter units.
- [x] Support user-supplied Jacobians and bound-aware finite differences with
      parameter-specific step sizes; omit fixed parameters from differentiation.
- [x] Preserve common simulation draws across perturbations and report failed
      perturbations and sensitivity to differentiation step sizes. The model
      must fix its own draws; `moment_jacobian` checks reproducibility.
- [x] Validate against an analytic model such as the existing AR(1) example.

### Moment covariance and weighting matrices

- [x] Accept a supplied covariance matrix of empirical moments with explicit
      conventions for sample size and covariance normalization.
- [ ] Add optional covariance estimators for user-provided moment contributions,
      including IID, HAC, and clustered estimators where appropriate.
- [x] Provide diagonal and full inverse-covariance weights, with configurable
      regularization and diagnostics for ill-conditioned matrices.
- [x] Keep covariance and `MomentObjective.scales` consistent: if raw moment
      covariance is Ω and D = diag(scales), scaled covariance is D⁻¹ Ω D⁻¹.
- [x] Add a two-step estimation driver that updates weights and starts a new,
      versioned run using the first-stage estimate as a warm start. Changing
      weights must not reuse cached scalar losses from the previous criterion.

### Parameter uncertainty

- [x] Compute sandwich parameter covariance and standard errors from the moment
      Jacobian, moment-error covariance, and criterion weights.
- [ ] Distinguish sampling uncertainty from simulation uncertainty; support a
      supplied simulation contribution instead of assuming a universal correction.
      Simulation noise currently must be included in the supplied covariance.
- [ ] Add delta-method uncertainty for derived quantities. Wald intervals for
      parameters exist and are refused when the estimate is not regular.
- [x] Report rank deficiencies and binding bounds; make regularity assumptions
      explicit rather than producing ordinary Wald intervals unconditionally.
- [x] Validate covariance calculations against an analytic benchmark and an
      independent reference calculation.

### Identification and sensitivity

- [x] Report Jacobian rank, singular values, condition measures, and weakly
      identified parameter combinations with explicit normalization choices.
- [x] Summarize which moments respond to each parameter and how weights affect
      local parameter sensitivity.
- [ ] Add profile criteria that fix one parameter and reoptimize the others,
      using separate run directories and warm starts.
- [x] Label these as local diagnostics; distinguish identification, numerical
      convergence, and goodness of fit.

## Priority 2: Feasibility and estimation validation

### Structured parameter constraints

- [ ] Add transformations for probability simplexes, ordered parameters, and
      positive-definite covariance matrices, with forward and inverse maps.
- [ ] Define how transformed parameters interact with screening, warm starts,
      fixed parameters, bounds, saved specifications, and reported estimates.
- [ ] Consider a general nonlinear constraint interface for compatible local
      solvers, including feasibility checks for screening and mixed starts.
- [ ] Validate exact feasibility and transformation round trips; avoid relying
      on rejection sampling for equality-constrained parameter spaces.

### Simulation validation and bootstrap

- [ ] Add an optional simulation-design interface for fixed draws and replication
      seeds; keep its seed distinct from the Sobol screening seed.
- [ ] Reevaluate candidate estimates using larger simulations and independent
      draws in separate validation runs; report Monte Carlo error and stability.
- [ ] Add a bootstrap driver with user-supplied resampling, including block or
      cluster resampling when required by the data structure.
- [ ] Give each bootstrap replication its own identity, cache, budget, and
      checkpoint; report failed replications and convergence outcomes.
- [ ] Make bootstrap initialization configurable: warm-start local estimation
      can miss alternative minima, so retain an option for multistart searches.

## Priority 3: Optimization efficiency and search diagnostics

### Derivative and residual-aware local solvers

- [ ] Extend the local solver interface to accept gradients and residual
      Jacobians, with chain rules for parameter transformations.
- [ ] Add a nonlinear least-squares integration for smooth moment models.
- [ ] Separate derivative-compatible model evaluation from Float64 journal
      serialization so automatic differentiation can be supported deliberately.
- [ ] Account for derivative-related model calls in budgets and failure handling.
- [ ] Benchmark evaluation cost and solution accuracy against current
      derivative-free methods on both smooth and irregular economic objectives.

### Search robustness

- [x] Cluster completed local solutions using configurable parameter and loss
      tolerances; report distinct minima and rediscovery counts.
- [ ] Add optional rediscovery-based stopping without claiming global optimality.
- [ ] Summarize robustness across independent screening seeds. Boundary proximity
      and local solver outcomes are reported by `search_summary`.
- [x] Add named parameter and moment summaries showing targets, model moments,
      raw errors, scaled errors, and criterion contributions. For full weights,
      preserve cross-moment terms rather than attributing each squared transformed
      residual to a single original moment.

## Implementation order

Done: moment Jacobian, covariance conventions, sandwich inference,
identification diagnostics, search and fit summaries, moment-to-parameter
sensitivity summaries, inverse-covariance weights, and two-step estimation.

1. Profiles, simulation validation, and bootstrap.
2. Built-in covariance estimators, a separate simulation contribution, and
   delta-method uncertainty.
3. Structured constraints and derivative-aware solvers.
4. Optional rediscovery-based stopping and robustness across screening seeds.

For each feature, document assumptions and add focused numerical validation.
Preserve existing deterministic caching and resume semantics; changes to data,
draws, weights, transformations, or model accuracy require a new run identity.
