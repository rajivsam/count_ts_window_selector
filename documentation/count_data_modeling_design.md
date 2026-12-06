# Count Data Modeling Design

## 1. Status and purpose

This document is the authoritative statistical and software design for count time-window selection and modeling in this repository.

The repository now implements the active-window screen, Poisson Fano-factor selection, transformed-count GP/AR fitting for rejected Fano candidates, NB moment dispersion estimation, explicit underdispersion reporting, finite-sample tail correction, and the per-window variance report. The current GP/NB fallback uses scikit-learn and residual held-out-day classification. Exact count-likelihood GP fitting, mutual-information selection, automatic population-tail moment estimation, a separately selectable quasi-Poisson estimator, and the complete row-level residual/profile export for client tooling remain planned extensions.

The design has four objectives:

1. identify a recurring daily active period and reject unsuitable sparse or zero-heavy data;
2. estimate a fresh macro-horizon and micro-window pair $(H,W)$ at every rolling increment;
3. represent within-day behavior with a functional model informed by selected autoregressive dependence; and
4. report an auditable variance account that distinguishes Poisson equidispersion, quasi-Poisson overdispersion, NB overdispersion, and underdispersion.

A previous increment's $H$, $W$, model family, autoregressive order, GP parameters, or dispersion estimate is never authoritative for a later increment.

## 2. Non-negotiable invariants

- Timestamps are sorted and use one consistent timezone policy.
- Duplicate event timestamps are valid because multiple arrivals may occur at one recorded instant.
- Intervals are half-open: $[a,b)$.
- The base resolution is a regular interval, normally $\Delta=1$ hour.
- Zero-count base intervals are explicit observations.
- The active window is a validated recurring interval $A=[a_0,a_1)$ within a calendar date.
- A full day is represented as `[00:00, 24:00)`; ambiguous circular windows are invalid unless separately specified.
- Each day's active window starts a new micro-window partition. No micro-window or autoregressive history crosses inactive overnight time.
- The first and last incomplete calendar days are omitted or produce the configured boundary diagnostic.
- Model selection is performed independently for every candidate $(H,W)$ and independently at every rolling increment.
- Suitability failure is not a model failure: a sparse or zero-heavy candidate is rejected before Fano or dispersion modeling.
- Fano acceptance is evidence of count equidispersion at a scale. It is not proof of a homogeneous Poisson point process, independent increments, or a complete Gamma-Poisson mechanism.

## 3. Terminology and notation

| Symbol | Meaning |
|:--|:--|
| $T=(t_1,\ldots,t_N)$ | Ordered arrival timestamp stream |
| $\Delta$ | Base-resolution interval, normally one hour |
| $A=[a_0,a_1)$ | Approved recurring daily active window |
| $q$ | Positive integer number of base-resolution intervals in a micro-window |
| $W=q\Delta$ | Candidate micro-window width |
| $H$ | Candidate macro horizon in complete calendar days |
| $\mathcal H$ | User-supplied candidate horizons |
| $\mathcal W$ | User-supplied candidate micro-window widths |
| $s_R$ | Positive whole-day rolling step |
| $b_r$ | Calendar start date of increment $r$ |
| $B_{H,r}=[b_r,b_r+H)$ | Concrete H-day block at increment $r$ |
| $C_{d,j}$ | Base-resolution count on date $d$ in slot $j$ |
| $Y_{d,k}^{(W)}$ | Count in complete micro-window $k$ of width $W$ on date $d$ |
| $n_{H,W}$ | Number of complete pooled micro-windows in $B_{H,r}$ |
| $p$ | Selected autoregressive or Markov order in micro-window units |
| $g(t)$ | Functional within-day log-intensity representation |
| $\mu_i$ | Conditional mean count for observation $i$ |
| $F$ | Fano factor $S^2/\bar Y$ |
| $\phi$ | Quasi-Poisson dispersion factor |
| $\alpha$ | NB variance parameter, with $\alpha=1/r_{NB}$ |
| $M$ | Finite-sample upper intensity threshold used for variance decomposition |

## 4. System architecture

```mermaid
flowchart TD
    T[Arrival timestamp stream] --> A[Complete base-resolution grid]
    A --> S[Active-window screening]
    S -->|No qualifying active interval| X[Hurdle or zero-inflated path outside this design]
    S -->|User approves active interval| R[Rolling increment r]
    R --> P[Every candidate H and W]
    P --> U[Boundary, suitability, and coverage gates]
    U -->|Fails| RA[Candidate rejection audit]
    U -->|Passes| F[Daily-reset micro-window features]
    F --> AR[Select Markov order p]
    AR --> GP[Fit functional GP representation]
    GP --> V[Validate on held-out complete days]
    V -->|Fails| RA
    V -->|Passes| D[Residual dispersion classification]
    D -->|Equidispersed| PO[Poisson model]
    D -->|Overdispersed| OD[Quasi-Poisson and NB fitting]
    D -->|Underdispersed| UD[Report underdispersion and reject]
    OD --> FV[Finite-sample variance report]
    FV -->|Stable| QM[Quasi-Poisson or NB model]
    FV -->|Unstable| RA
    PO --> C[Candidate scoring]
    QM --> C
    C --> OUT[Select narrowest accepted W then H tie-break]
    OUT --> E[Export fitted means, residuals, predictions, uncertainty, and variance audit]
    E --> CL[Optional client-side residual and error profiling]
    E --> NEXT[Advance by roll_step and refit every component]
    RA --> DONE{Any valid candidate?}
    DONE -->|No| NR[no_reliable_pair]
    DONE -->|Yes| C
    NR --> NEXT
    NEXT --> R
```

## 5. Active-window screening

The active-window API builds a complete base-resolution profile for every complete calendar date. For slot $j$ across $D$ complete days, it calculates:

$$
\pi_j^{+}=\frac{1}{D}\sum_{d=1}^{D}\mathbf 1\{C_{d,j}>0\},
\qquad
\bar C_j=\frac{1}{D}\sum_{d=1}^{D}C_{d,j}.
$$

A slot is eligible for an active run when

$$
\pi_j^{+}\ge \pi_{\min}^{+}
\quad\text{and}\quad
\bar C_j\ge \bar C_{slot,\min}.
$$

The design defaults are:

$$
\pi_{\min}^{+}=0.80,
\qquad
z_{active,\max}=0.10.
$$

The first value means that a time-of-day slot must be non-zero on at least 80% of complete days before it can belong to a proposed active run. A proposed active run must also have at most 10% zero base-resolution intervals inside it:

$$
z_{active}
=
\frac{1}{D K_A}
\sum_{d=1}^{D}\sum_{j=1}^{K_A}\mathbf 1\{C_{d,j}=0\}
\le z_{active,\max}.
$$

If no qualifying contiguous active run exists, `select_active_window` must raise `ActiveWindowSelectionError`. The attached report includes the slot audit, candidate runs, complete-day count, inside/outside event totals, zero proportions, and a recommendation to investigate hurdle or zero-inflated models. The proposed active window is advisory; the caller explicitly approves and supplies it to later APIs.

## 6. Macro and micro extraction

For each date $d$ in a concrete macro block $B_{H,r}$, construct $K_A$ active base intervals:

$$
C_{d,j}
=
\sum_{\ell=1}^{N}
\mathbf 1\!
\left\{
 d+a_0+j\Delta\le t_\ell<d+a_0+(j+1)\Delta
\right\},
\quad j=0,\ldots,K_A-1.
$$

For a candidate $W=q\Delta$, the daily complete-window count is

$$
k_W=\left\lfloor\frac{K_A}{q}\right\rfloor,
\qquad
Y_{d,k}^{(W)}=
\sum_{j=kq}^{(k+1)q-1}C_{d,j},
\quad k=0,\ldots,k_W-1.
$$

The default remainder policy rejects $W$ when $K_A\bmod q\ne0$. If a discard policy is explicitly selected, only complete windows enter modeling and the discarded trailing duration is reported.

The macro-block sample is the daily-reset sequence

$$
\mathcal Y_{H,W,r}
=
\left\{
Y_{d,k}^{(W)}:
 d\in B_{H,r},\ k=0,\ldots,k_W-1
\right\},
\qquad
n_{H,W}=Hk_W.
$$

```mermaid
flowchart LR
    D1[Day d: active window begins] --> D1H[Hourly grid including zeros]
    D1H --> D1W[Complete W buckets]
    D1W --> RESET1[Reset micro partition and lag history]
    RESET1 --> D2[Day d+1: active window begins]
    D2 --> D2H[Hourly grid including zeros]
    D2H --> D2W[Complete W buckets]
    D2W --> POOL[Pool only complete buckets inside current H]
    IDLE[Inactive overnight period] -.-> RESET1
    IDLE -. no interpolation or lags .-> D2
```

## 7. Per-candidate suitability and coverage gates

For the active base-resolution sample in $B_{H,r}$:

$$
\bar C_{H,r}=\frac{1}{H K_A}
\sum_{d}\sum_j C_{d,j},
\qquad
z_{H,r}=\frac{1}{H K_A}
\sum_{d}\sum_j\mathbf 1\{C_{d,j}=0\}.
$$

A candidate horizon is eligible only when

$$
\bar C_{H,r}\ge\bar C_{\min}
\quad\text{and}\quad
z_{H,r}\le z_{\max}.
$$

The initial defaults remain

$$
\bar C_{\min}=5,
\qquad z_{\max}=0.10,
\qquad n_{\min}=30.
$$

A candidate $(H,W)$ is rejected before model fitting when:

- $B_{H,r}$ is incomplete;
- the active-window suitability check fails;
- $W$ is invalid, does not divide the active window under the selected policy, or exceeds the active-window duration;
- $n_{H,W}<n_{\min}$; or
- the minimum number of observations per validation fold is unavailable.

These rejections have distinct structured codes and are not attributed to overdispersion.

## 8. Poisson diagnostic

For a candidate sample $Y_1,\ldots,Y_n$, calculate

$$
\bar Y=\frac1n\sum_{i=1}^nY_i,
\qquad
S_Y^2=\frac1{n-1}\sum_{i=1}^n(Y_i-\bar Y)^2,
\qquad
\widehat F=\frac{S_Y^2}{\bar Y}.
$$

Under independent homogeneous-Poisson counts with $\nu=n-1$:

$$
\nu\widehat F\mathrel{\dot\sim}\chi^2_\nu,
$$

and the configured $100(1-\alpha)\%$ interval is

$$
\mathcal I_F
=
\left[
\frac{\chi^2_{\alpha/2,\nu}}{\nu},
\frac{\chi^2_{1-\alpha/2,\nu}}{\nu}
\right].
$$

The initial diagnostic outcome is:

| Condition | Direction | Next action |
|:--|:--|:--|
| $\widehat F\in\mathcal I_F$ | `equidispersed` | Continue Poisson branch |
| $\widehat F>\operatorname{upper}(\mathcal I_F)$ | `overdispersed` | Fit functional/AR model, then quasi-Poisson/NB residual model |
| $\widehat F<\operatorname{lower}(\mathcal I_F)$ | `underdispersed` | Report explicitly; reject unless an explicitly configured underdispersion model exists |

The Fano interval is a screening diagnostic on pooled observations. Final dispersion classification is conditional on the fitted functional and autoregressive structure.

## 9. Functional and Markov representation

### 9.1 Latent intensity model

A target count model has the form

$$
Y_{d,k}\mid\mu_{d,k}
\sim\mathcal F(\mu_{d,k}),
$$

where $\mathcal F$ is Poisson, quasi-Poisson, or NB, and

$$
\log\mu_{d,k}
=
g(\mathbf x_{d,k})
+
\sum_{j=1}^{p}
\beta_j\log(1+Y_{d,k-j}).
$$

The autoregressive sum is defined only within the same day. At the active-window start, lag features are unavailable and must be masked or reported explicitly; previous-day terminal values are never copied across the inactive overnight interval.

### 9.2 Feature translation from H, W, and Markov order

For every complete observation in a concrete $(H,W)$ block, build one feature row containing:

| Feature family | Representation | Depends on |
|:--|:--|:--|
| Time-of-day | normalized active-day position and optional sine/cosine coordinates | $W$ and active-window boundaries |
| Elapsed day | centered day index within $H$ | $H$ |
| Day identity | categorical or one-hot day-of-week/calendar indicator | Each complete date in $H$ |
| Seasonal date | optional week/month/holiday indicator, only when configured | Each date |
| Autoregressive state | $\log(1+Y_{t-1}),\ldots,\log(1+Y_{t-p})$ | Selected Markov order $p$ |
| Lag availability | mask for the first $p$ observations of each date | Day reset policy |
| Window width | $W$ or W-normalized elapsed rate, when pooling candidate widths | W |

The W choice controls the number, spacing, and duration represented by time-of-day rows. The H choice controls the available days, day-level variation, and validation folds. The selected Markov order $p$ controls the lag-feature dimension. A single GP fit is candidate-local: one $(H,W,p)$ representation is fitted for one increment.

```mermaid
flowchart TD
    H[Candidate H] --> DAYS[Complete dates and day features]
    W[Candidate W] --> BUCKETS[Daily-reset micro-window counts]
    P[Candidate Markov order p] --> LAGS[Same-day lag feature block]
    BUCKETS --> TOD[Time-of-day features]
    BUCKETS --> TARGET[Transformed count target]
    DAYS --> CAL[Calendar and elapsed-day features]
    TOD --> X[Candidate feature matrix X]
    CAL --> X
    LAGS --> X
    MASK[Daily boundary mask] --> LAGS
    X --> K[Composite GP kernel]
    K --> GP[scikit-learn GaussianProcessRegressor]
    TARGET --> GP
    GP --> MU[Fitted intensity mu-hat]
    GP --> SD[GP predictive uncertainty]
```

### 9.3 GP approximation selected for this project

The implementation target uses scikit-learn's `GaussianProcessRegressor` on a transformed count target, initially

$$
Z_i=\log(1+Y_i),
$$

with a held-out-day inverse transform and bias correction documented by the implementation. This is not an exact log-Gaussian Cox or Poisson GP likelihood; it is an operational Gaussian regression approximation. The limitation must be reported in every model result.

A baseline composite kernel is

$$
k
=
k_{\text{time-of-day}}
+
k_{\text{day}}
+
k_{\text{calendar}}
+
k_{\text{AR}}
+
k_{\text{noise}},
$$

for example, a periodic Exp-Sine-Squared component for time-of-day, Matérn/RBF components for smooth day and calendar effects, and an RBF or Matérn component over transformed lag features. Kernel choices, bounds, normalization, random restarts, and convergence status are reportable configuration.

### 9.4 Markov order selection

For $p=0,\ldots,p_{\max}$, fit candidate models on complete training days and compare their blocked validation criteria:

1. predictive log score or count-model deviance;
2. BIC/AIC with an explicit effective-parameter convention;
3. residual autocorrelation;
4. optional conditional mutual-information improvement.

The selected $p$ is the smallest order whose predictive improvement exceeds a configured threshold. Mutual information is an optional nonlinear-dependence diagnostic; it is not substituted for predictive validation until an estimator, lag policy, finite-sample bias correction, and minimum-sample rule are implemented.

### 9.5 Package validation versus client profiling

Validation must hold out complete days within each H block. Randomly holding out individual micro-windows leaks neighboring serial and functional information.

The package performs the **minimum validation required to select a model family safely**:

- verify GP optimization completed without a fatal convergence failure;
- calculate training and held-out transformed-scale error;
- calculate count-scale predictive deviance or equivalent;
- classify residual Pearson dispersion as equidispersed, overdispersed, or underdispersed;
- calculate residual autocorrelation at the selected AR order;
- calculate day-level prediction error; and
- reject non-finite, unidentifiable, or unstable dispersion and variance reports.

The package deliberately does **not** choose among client-specific downstream interpretations of the residuals. Detailed error profiling after GP fitting is an independent client responsibility. The package must expose stable fit artifacts or a profile reference, while the client decides which additional residual and domain diagnostics are relevant. A client may apply any additional analysis to the exported fit without rerunning H/W selection, including residual-versus-fitted plots, calibration plots, influence diagnostics, heteroscedasticity tests, nonlinear dependence profiling, mutual-information assessment, tail sensitivity analysis, alternative functional forms, and domain-specific stress tests.

The client must preserve the package's original increment identity and model parameters. Client-side profiling may challenge, annotate, or supersede a result in the client's domain, but it must not silently alter the package-returned `model_family`, selected H/W, or variance report.

### 9.6 Residual and prediction export contract

Every fitted candidate must expose enough data for independent client profiling. The package returns, or provides a reproducible serialized reference to:

- observation identifier, date, time-of-day, W, and active-window label;
- observed count $Y_i$ and transformed target $Z_i=\log(1+Y_i)$;
- fitted transformed mean, fitted transformed standard deviation, and count-scale $\widehat\mu_i$;
- inverse-transform/bias-correction metadata;
- training, held-out, or in-sample fold indicator;
- raw residual $Y_i-\widehat\mu_i$;
- Pearson residual $(Y_i-\widehat\mu_i)/\sqrt{\widehat\mu_i}$;
- deviance or predictive-score contribution where available;
- selected AR order and all lag masks;
- GP kernel name and fitted hyperparameters;
- prediction uncertainty;
- package-level residual dispersion summary; and
- every rejection/acceptance threshold used by the package.

This output is an audit artifact, not an additional model-selection stage. Clients can profile it independently, while the package remains reproducible and stateless across increments.

## 10. Model-family decision

After functional and Markov effects are represented, calculate residual dispersion. The model-family result is:

- `poisson`: Poisson residual variance-to-mean behavior is compatible and validation passes;
- `quasi_poisson`: overdispersion is stable, but a Poisson quasi-likelihood variance factor is used rather than a fully identified probability model;
- `negative_binomial`: overdispersion is stable and the NB parameterization passes identifiability and validation checks;
- `underdispersed`: the result is statistically below the Poisson variance reference and no underdispersion likelihood is configured; the candidate is reported and rejected;
- `no_reliable_pair`: all candidates for the increment fail one or more required gates.

```mermaid
flowchart TD
    Q[Every suitability and coverage gate passes?] -->|No| R[Reject candidate with explicit gate code]
    Q -->|Yes| G[Fit AR structure and GP on training days]
    G --> V{Held-out-day validation passes?}
    V -->|No| R
    V -->|Yes| F{Residual Fano direction}
    F -->|Inside interval| P[poisson]
    F -->|Above upper bound| E[Estimate phi and NB alpha]
    F -->|Below lower bound| U[underdispersed: report and reject]
    E --> N{Finite-sample NB or quasi-Poisson variance stable?}
    N -->|Yes, quasi likelihood only| QP[quasi_poisson]
    N -->|Yes, NB distribution identified| NB[negative_binomial]
    N -->|No| R
    P --> A[Valid candidate pair]
    QP --> A
    NB --> A
    U --> A{Other candidate pair valid?}
    R --> A
    A -->|No valid pair remains| NR[no_reliable_pair for increment]
    A -->|At least one| SELECT[Select W then H]
```

## 11. Sample variance accounting for one H/W sample

The library must provide a report for a specific evaluated $(H,W)$ sample without requiring a complete rolling run. The proposed API is:

```python
report_window_variance(
    data,
    active_window,
    start_date,
    horizon_window,
    window_size,
    base_resolution="1h",
    model_result=None,
    truncation_policy="empirical_quantile",
    truncation_quantiles=(0.90, 0.95, 0.975, 0.99),
    tail_policy="exact_empirical",
    min_tail_observations=10,
    confidence_level=0.95,
    bootstrap_replicates=500,
)
```

`model_result` is the fitted GP/AR result for the same $(H,W)$ sample. When it is omitted, the report returns raw sample statistics plus `model_adjusted_status="not_fitted"`; it must not fabricate $\widehat\mu_i$ or an NB bound.

### 11.1 Raw sample report

For the current complete sample $Y_1,\ldots,Y_n$:

$$
\bar Y=\frac1n\sum_iY_i,
\qquad
S_Y^2=\frac1{n-1}\sum_i(Y_i-\bar Y)^2,
\qquad
\widehat F=\frac{S_Y^2}{\bar Y}.
$$

Report:

- $H$, $W$, requested and actual bounds, and $n$;
- number of complete days and windows per day;
- sample mean, sample variance, standard deviation, and Fano factor;
- Fano lower and upper limits and direction;
- zero observation proportion;
- arithmetic and bootstrap intervals for $S_Y^2$ and $\widehat F$ when configured;
- raw sample count values, or a reproducible location/hash when the full values are too large.

The raw sample variance $S_Y^2$ is always reported even when the sample is later modeled as Poisson or NB. It is the direct, assumption-light description of the current macro/micro sample.

### 11.2 Conditional NB dispersion estimate

Given model-adjusted fitted means $\widehat\mu_i$, a moment residual estimate is

$$
\widehat\alpha_{mom}
=
\frac{
\sum_i\left[(Y_i-\widehat\mu_i)^2-\widehat\mu_i\right]
}{
\sum_i\widehat\mu_i^2
}.
$$

A positive estimate supports overdispersion, but must be accompanied by uncertainty and fit diagnostics. Use a residual degrees-of-freedom correction and/or a converged NB maximum-likelihood estimate where available. Do not report an NB fit when $\widehat\alpha\le0$, the denominator is zero, optimization fails, or a configured confidence threshold includes an unidentifiable boundary.

Report all estimates distinctly:

$$
\widehat r=\frac{1}{\widehat\alpha},
\qquad
\widehat p_i=\frac{\widehat r}{\widehat r+\widehat\mu_i},
\qquad
\widehat\phi_i
=
1+\widehat\alpha\widehat\mu_i.
$$

The pooled quasi-Poisson factor

$$
\widehat\phi_{QP}=\frac{\text{Pearson statistic}}{\text{residual degrees of freedom}}
$$

is retained as a separate estimator; it is not silently substituted for an NB shape parameter.

### 11.3 Law-of-total-variance estimate

With the GP intensity variation retained explicitly:

$$
\widehat V_{NB}
=
\frac1n\sum_i\left(\widehat\mu_i+\widehat\alpha\widehat\mu_i^2\right)
+
\widehat{\operatorname{Var}}(\widehat\mu),
$$

where the second term is the variance of the fitted conditional means across the actual sample. This estimate separates conditional NB variance from variation explained by changing intensity, day effects, and the functional representation.

For an iid interpretation within a stable block, the implementation additionally reports

$$
\widehat V_{NB,iid}
=
\bar\mu+\widehat\alpha\bar\mu^2.
$$

It must not replace $\widehat V_{NB}$ when the fitted means vary materially across time.

## 12. Finite-sample truncation and tail correction

### 12.1 Why the tail correction is needed

A direct quasi-Poisson inequality of the form

$$
\operatorname{Var}(Y_i\mid\mu_i)
\le\phi\,\mu_i
$$

cannot be global for an NB model with fixed $\alpha>0$ if $\mu_i$ is unbounded, because

$$
\frac{\operatorname{Var}(Y_i\mid\mu_i)}{\mu_i}
=1+\alpha\mu_i.
$$

For a finite data-driven threshold $M$, observations with $\widehat\mu_i\le M$ satisfy the bulk quasi-Poisson factor

$$
\phi(M)=1+\alpha M,
$$

but observations with $\widehat\mu_i>M$ require an additional contribution. Omitting that contribution produces only a conditional or high-probability statement on the event that no relevant intensity exceeds $M$.

Two sample-level statements are therefore distinct:

1. a **no-tail statement**, valid for a sample whose largest fitted mean is at most $M$; and
2. a **tail-corrected statement**, valid after retaining the empirical contribution of observations with $\widehat\mu_i>M$.

A threshold such as $M=\widehat Q_{0.99}(\widehat\mu)$ is not tail-free by construction. Approximately 1% of the current observations may exceed it, and the population tail probability is not known to be exactly 1%. The implementation must report both the observed tail and an estimated or assumed tail probability whenever the bound is interpreted beyond the current sample.

### 12.2 Default threshold selection

Choose candidate thresholds from training-day fitted intensities:

$$
\mathcal M
=
\{
\widehat Q_{0.90}(\widehat\mu),
\widehat Q_{0.95}(\widehat\mu),
\widehat Q_{0.975}(\widehat\mu),
\widehat Q_{0.99}(\widehat\mu),
\max_i\widehat\mu_i
\}.
$$

The default finite-sample reporting threshold is

$$
M=\widehat Q_{0.99}(\widehat\mu),
$$

which triggers the explicit tail path. The sample-conditional high-probability report instead uses

$$
M_{\max}=\max_i\widehat\mu_i,
$$

for which the observed sample has no empirical tail.

An alternative conservative threshold is

$$
M=\bar\mu+kS_{\widehat\mu},
\qquad k=3,
$$

but the percentile rule is preferred because it exposes its observed tail and is directly comparable across increments.

Threshold optimization may be enabled only after sufficient tail observations are available. For candidate $M$, calculate

$$
\text{Objective}(M)
=
\widehat V_{\mathrm{tail\text{-}corrected}}(M)
+
\lambda\,\widehat{\text{TailUncertainty}}(M),
$$

where $\lambda$ is configured and `TailUncertainty` is a cluster-bootstrap standard error or normalized interval width. If a threshold has fewer than `min_tail_observations`, it is not eligible for optimization and the predefined conservative rule is retained.

### 12.3 Exact empirical bulk-tail decomposition

Define

$$
B_M=\{i:\widehat\mu_i\le M\},
\qquad
T_M=\{i:\widehat\mu_i>M\}.
$$

The current sample's model-based conditional variance is

$$
\widehat V_{cond}
=
\frac1n\sum_i
\left(\widehat\mu_i+\widehat\alpha\widehat\mu_i^2\right).
$$

Split it exactly into the bulk and tail:

$$
\widehat V_{bulk}
=
\frac1n\sum_{i\in B_M}
\left(\widehat\mu_i+\widehat\alpha\widehat\mu_i^2\right),
$$

$$
\widehat V_{tail}
=
\frac1n\sum_{i\in T_M}
\left(\widehat\mu_i+\widehat\alpha\widehat\mu_i^2\right).
$$

Thus

$$
\widehat V_{NB}
=
\widehat V_{bulk}
+\widehat V_{tail}
+\widehat{\operatorname{Var}}(\widehat\mu).
$$

For every bulk observation,

$$
\widehat\mu_i+\widehat\alpha\widehat\mu_i^2
\le
(1+\widehat\alpha M)\widehat\mu_i.
$$

Therefore the quasi-Poisson bulk bound is

$$
\widehat V_{bulk,QP}(M)
=
\frac{1+\widehat\alpha M}{n}
\sum_{i\in B_M}\widehat\mu_i.
$$

The exact observed-tail contribution is retained rather than truncated:

$$
\widehat V_{tail,exact}(M)=\widehat V_{tail}.
$$

The tight tail-corrected empirical variance bound is

$$
\boxed{
\widehat V_{\mathrm{tight}}(M)
=
\widehat V_{bulk,QP}(M)
+
\widehat V_{tail,exact}(M)
+
\widehat{\operatorname{Var}}(\widehat\mu)
}.
$$

This is the primary reported finite-sample bound.

### 12.4 Simple plug-in form and tail correction

To retain the familiar expression based on the full sample mean,

$$
(1+\alpha M)\bar\mu,
$$

add the excess of the tail NB conditional variance above the uniform $\phi(M)$ slope:

$$
\widehat C_{tail,exact}(M)
=
\frac{\widehat\alpha}{n}
\sum_{i\in T_M}
\left(\widehat\mu_i^2-M\widehat\mu_i\right).
$$

Then the equivalent tight sample estimate is

$$
\boxed{
\widehat V_{\mathrm{tight}}(M)
=
(1+\widehat\alpha M)\bar\mu
+
\widehat{\operatorname{Var}}(\widehat\mu)
+
\widehat C_{tail,exact}(M)
}.
$$

The equality follows because the baseline $(1+\widehat\alpha M)\bar\mu$ already includes $(1+\widehat\alpha M)\widehat\mu_i/n$ for every tail observation. The tail-only correction must therefore be the excess

$$
\widehat\alpha(\widehat\mu_i^2-M\widehat\mu_i),
$$

not a second complete tail term.

A simpler, conservative alternative is permitted because it overcovers the omitted excess:

$$
\widehat C_{tail,conservative}(M)
=
\frac{\widehat\alpha}{n}
\sum_{i\in T_M}\widehat\mu_i^2,
$$

$$
\boxed{
\widehat V_{\mathrm{conservative}}(M)
=
(1+\widehat\alpha M)\bar\mu
+
\widehat{\operatorname{Var}}(\widehat\mu)
+
\widehat C_{tail,conservative}(M)
}.
$$

The conservative value is valid but intentionally not tight. It implicitly retains the $\widehat\alpha M\widehat\mu_i$ portion of the tail a second time. The report must label it as `conservative`, never as `exact`.

If the report uses observed mean $\bar Y$ rather than fitted mean $\bar\mu$ in a quasi-likelihood summary, it must report that substitution separately as a plug-in estimate:

$$
\widehat V_{QP,plug-in}(M)
=
(1+\widehat\alpha M)\bar Y
+\widehat{\operatorname{Var}}(\widehat\mu)
+\widehat C_{tail,exact}(M).
$$

The primary bound remains the one based on the modeled $\widehat\mu_i$, because it is the same distribution used to define the bulk and tail.

### 12.5 Sample-conditional and population-tail interpretations

When $M=M_{\max}$, the observed fitted sample has no tail. The report may state

$$
\widehat V_{sample}(M_{\max})
\le
(1+\widehat\alpha M_{\max})\bar\mu
+\widehat{\operatorname{Var}}(\widehat\mu).
$$

This is a sample-conditional empirical bound. It is not an out-of-sample population guarantee because $M_{\max}$ is itself random.

For a population interpretation with estimated tail mass $\widehat p_{tail}$ and an upper-tail moment estimate $U_2$,

$$
\widehat V_{population}(M)
\le
(1+\widehat\alpha M)\widehat{\mathbb E}[\mu]
+
\widehat{\operatorname{Var}}(\mu)
+
\widehat\alpha\widehat p_{tail}
\left(U_2-M\widehat{\mathbb E}[\mu\mid\mu>M]\right),
$$

or, using the simpler conservative population buffer,

$$
\widehat V_{population,conservative}(M)
\le
(1+\widehat\alpha M)\widehat{\mathbb E}[\mu]
+
\widehat{\operatorname{Var}}(\mu)
+
\widehat\alpha\widehat p_{tail}U_2.
$$

Here $U_2$ may be an estimated upper confidence bound for $\mathbb E[\mu^2\mid\mu>M]$, a justified fourth-moment bound, or an explicit finite truncation support. If no defensible $U_2$ or tail-probability bound is available, the design must report `population_bound_status="unidentified"`; the empirical sample bound remains available.

A 99th-percentile threshold does not justify setting $p_{tail}=0.01$ as a known fact. The value 0.01 is a nominal rank fraction; the corresponding population tail probability requires a quantile confidence procedure. Report both the nominal and estimated values.

### 12.6 Required variance report

For a selected $(H,W)$, the API result must provide a sample-based `variance_report` with these fields:

```text
window_identity
  macro_horizon
  micro_window
  active_window
  start_date
  end_date
  sample_size
  complete_day_count
  windows_per_day

raw_sample
  mean
  sample_variance
  sample_standard_deviation
  fano_factor
  fano_lower
  fano_upper
  dispersion_direction
  zero_observation_proportion

conditional_mean
  estimator
  fitted_mean_summary
  gp_predictive_variance_summary
  day_effect_summary
  autocorrelation_residual_summary

nb_fit
  alpha_moment
  alpha_likelihood
  alpha_confidence_interval
  size_r
  fitted_p_summary
  quasi_poisson_phi
  converged
  identifiability_passed

finite_sample_decomposition
  truncation_policy
  tail_policy
  selected_threshold_M
  selected_quantile
  no_observed_tail
  bulk_observation_count
  tail_observation_count
  bulk_observation_proportion
  tail_observation_proportion
  nominal_tail_fraction
  estimated_population_tail_probability
  bulk_intensity_mean
  tail_intensity_mean
  bulk_intensity_mass
  tail_intensity_mass
  bulk_conditional_variance
  tail_conditional_variance
  qp_bulk_dispersion_factor
  exact_tail_correction
  conservative_tail_correction
  fitted_intensity_variance
  direct_sample_variance
  nb_conditional_variance_estimate
  nb_total_variance_estimate
  tight_tail_corrected_bound
  conservative_tail_corrected_bound
  sample_conditional_maximum_bound
  qp_observed_mean_plugin_bound
  population_bound
  population_bound_status

uncertainty
  bootstrap_method
  bootstrap_replicates
  alpha_interval
  threshold_interval
  total_variance_interval
  tight_bound_interval
  conservative_bound_interval
  tail_uncertainty
  population_tail_probability_interval
  tail_second_moment_upper_bound
  threshold_sensitivity

validation
  held_out_day_score
  gp_status
  markov_order
  markov_selection_score
  residual_dispersion_direction
  model_family
  candidate_accepted
  rejection_codes
```

At minimum, the report must make these values directly comparable:

$$
S_Y^2,
\qquad
\widehat V_{NB},
\qquad
\widehat V_{\mathrm{tight}}(M),
\qquad
\widehat V_{\mathrm{conservative}}(M).
$$

The four quantities have distinct interpretations:

- $S_Y^2$ is the direct observed sample variance;
- $\widehat V_{NB}$ is the model-based current-sample estimate using the fitted NB conditional means;
- $\widehat V_{\mathrm{tight}}$ is the exact empirical tail-corrected quasi-Poisson bulk bound plus fitted intensity variation; and
- $\widehat V_{\mathrm{conservative}}$ is a deliberately looser tail-buffered bound.

For $M=M_{\max}$, `exact_tail_correction`, `conservative_tail_correction`, and the observed tail count are zero. This absence of an observed tail must not be interpreted as proof that the future population has no tail.

## 13. Uncertainty and finite-sample validation

Uncertainty intervals for $\alpha$, $M$, $S_Y^2$, $\widehat V_{NB}$, $\widehat V_{\mathrm{tight}}$, and $\widehat V_{\mathrm{conservative}}$ must use resampling that respects the data hierarchy:

1. resample complete operational days, not individual windows;
2. preserve within-day W ordering and active-window boundaries;
3. refit the selected Markov order or impose it with its stability reported;
4. refit GP hyperparameters only when computational and sample-size policy permits;
5. reselect M, bulk/tail membership, and all tail-correction terms in every replicate; and
6. report whether the nominal tail fraction remains supported by the bootstrap tail membership distribution.

The NB branch is accepted only when configured gates pass, for example:

- $\widehat\alpha$ is positive and finite;
- the confidence interval does not collapse onto an invalid boundary;
- held-out-day predictive diagnostics pass;
- both the tight and conservative tail-corrected estimates are stable across bootstrap replicates;
- the chosen M and the tight/conservative gap are stable across neighboring quantiles;
- tail estimates have enough supported observations;
- no single day dominates the tail correction; and
- any population-tail bound has a defensible tail-probability and second-moment estimate.

These thresholds are configuration, not universal constants. Defaults must be explicit and every rejection must identify observed and required values. If a population bound is not identifiable, the candidate can still return its empirical current-sample variance report with `population_bound_status="unidentified"`; it must not relabel that empirical report as a population guarantee.

## 14. Macro-horizon assessment and selection

A valid H is one over which the increment-local representation remains reliable. Do not select H from a pooled raw Fano value alone.

For each H candidate, report:

- suitability and coverage across all component days;
- selected W candidates and model families;
- AR-order stability across blocked validation folds;
- GP day-level error and uncertainty;
- conditional dispersion estimates and confidence intervals;
- finite-sample variance-bound stability;
- tail-threshold sensitivity; and
- evidence that one day or short sub-block does not dominate the estimate.

Selection remains deterministic:

1. Retain model-valid $(H,W)$ candidates.
2. Select the narrowest valid $W$.
3. Apply `prefer_shorter_horizon` or the explicitly configured longer-horizon tie-break among candidates supporting that $W$.

A candidate with an NB representation is not ranked as if it were a Fano-compatible Poisson result. The `model_family` field remains visible in the final selection.

## 15. Rolling algorithm over the dataset

The rendered control flow is:

$$
\begin{array}{ll}
\textbf{0.} & b_0\gets\text{first requested rolling date}.\\[2pt]
\textbf{1.} & \text{For each increment }r\text{ and every }(H,W),
\text{ validate the complete boundary, suitability, and coverage.}\\[2pt]
\textbf{2.} & \text{Build daily-reset W counts and same-day AR features; select }p^*.\\[2pt]
\textbf{3.} & \text{Fit the transformed-count GP and validate on held-out complete days.}\\[2pt]
\textbf{4.} & \text{Classify residual dispersion as equidispersed, overdispersed, or underdispersed.}\\[2pt]
\textbf{5.} & \text{Return Poisson for equidispersion; for overdispersion fit NB/quasi-Poisson}
\\[-1pt]
& \text{and compute the tail-corrected finite-sample variance report.}\\[2pt]
\textbf{6.} & \text{Export fitted means, residuals, fold masks, uncertainty, and validation diagnostics.}\\[2pt]
\textbf{7.} & \text{If any pair is valid, choose the narrowest }W\text{, then apply the H tie-break.}\\[2pt]
\textbf{8.} & \text{Otherwise return }\texttt{no\_reliable\_pair}\text{ with the complete rejection audit.}\\[2pt]
\textbf{9.} & b_{r+1}\gets b_r+s_R\text{; refit every component without carrying prior authority.}
\end{array}
$$

Standard Markdown does not natively render the LaTeX `algorithm` and `algorithmic` environments. The directly rendered array above is the readable version; the complete compilable source is retained below for PDF/manuscript generation.

<details>
<summary>Compilable LaTeX algorithm source</summary>

```latex
\begin{algorithm}
\caption{Rolling Count-Model Selection over Complete Active Windows}
\begin{algorithmic}[1]
\Require Arrival stream $T$, approved active interval $A$, base resolution $\Delta$
\Require Candidate horizons $\mathcal H$, micro-window widths $\mathcal W$, and roll step $s_R$
\Require Suitability, coverage, confidence, validation, bootstrap, and tail thresholds
\Ensure One increment-local result for every requested rolling start
\State $b_0 \gets$ first requested rolling date
\While{at least the shortest candidate horizon can be evaluated from $b_r$}
    \State $\mathcal P_r \gets \varnothing$
    \State $\mathcal A_r \gets \varnothing$
    \ForAll{$H \in \mathcal H$}
        \State $B_{H,r} \gets [b_r,b_r+H)$
        \If{$B_{H,r}$ is not completely covered}
            \State Append boundary rejection to $\mathcal A_r$
            \State \textbf{continue}
        \EndIf
        \State Construct zero-filled active-period base counts for every day in $B_{H,r}$
        \If{event-rate or zero-proportion suitability fails}
            \State Append suitability rejection to $\mathcal A_r$
            \State \textbf{continue}
        \EndIf
        \ForAll{$W \in \mathcal W$}
            \State Aggregate complete $W$ buckets independently on each date
            \State $n \gets$ number of complete pooled $W$ observations
            \If{alignment or $n<m_{\min}$ fails}
                \State Append coverage rejection to $\mathcal A_r$
                \State \textbf{continue}
            \EndIf
            \State Compute raw $\bar Y$, $S_Y^2$, $\widehat F$, and Fano interval
            \State Build time-of-day, day, calendar, and day-masked AR feature candidates
            \State Select Markov order $p^*$ using blocked-day validation
            \State Fit transformed-count GP with features corresponding to $W,H,p^*$
            \If{GP or held-out-day validation fails}
                \State Append fit-validation rejection to $\mathcal A_r$
                \State \textbf{continue}
            \EndIf
            \State Obtain $\widehat\mu_i$ and GP uncertainty for the current sample
            \State Compute residual dispersion direction and validation diagnostics
            \If{residuals are equidispersed}
                \State $family \gets \texttt{poisson}$
                \State $variance\_report \gets$ raw sample and Poisson GP report
            \ElsIf{residuals are underdispersed}
                \State Append \texttt{underdispersed} diagnostic for $(H,W)$
                \State Append unsupported-model rejection and \textbf{continue}
            \Else
                \State Estimate quasi-Poisson $\widehat\phi$ and NB $\widehat\alpha,\widehat r$
                \State Bootstrap by complete operational days
                \If{$\widehat\alpha$, fit identifiability, or uncertainty checks fail}
                    \State Append dispersion-fit rejection to $\mathcal A_r$
                    \State \textbf{continue}
                \EndIf
                \State Select finite-sample $M$ from training-day $\widehat\mu$ quantiles
                \State Compute bulk variance, exact tail variance, tail corrections,
                       $\widehat{\operatorname{Var}}(\widehat\mu)$,
                       $\widehat V_{tight}$, and $\widehat V_{conservative}$
                \State Compute the sample-conditional maximum-M bound and population-bound status
                \If{tail support, bound stability, or threshold sensitivity fails}
                    \State Append variance-bound rejection to $\mathcal A_r$
                    \State \textbf{continue}
                \EndIf
                \State $family \gets \texttt{quasi\_poisson}$ or $\texttt{negative\_binomial}$
                \State $variance\_report \gets$ sample-based finite-sample report
            \EndIf
            \State $\mathcal P_r \gets \mathcal P_r \cup \{(H,W,family,variance\_report)\}$
        \EndFor
    \EndFor
    \If{$\mathcal P_r=\varnothing$}
        \State Return \texttt{no\_reliable\_pair} with every rejection and diagnostic
    \Else
        \State $W_r^* \gets$ narrowest valid $W$ in $\mathcal P_r$
        \State $H_r^* \gets$ configured tie-break among valid pairs with $W_r^*$
        \State Return $H_r^*,W_r^*$, model family, GP/AR parameters, variance report,
               fitted means, residual profile, fold diagnostics, and daily table
    \EndIf
    \State $b_{r+1}\gets b_r+s_R$
\EndWhile
\end{algorithmic}
\end{algorithm}
```

</details>

The algorithm deliberately continues to later starts after `no_reliable_pair`; rejection at one increment does not authorize or invalidate a later increment. Detailed post-fit residual profiling is optional client work, not a hidden extension of this selection loop.

## 16. Rolling increment timeline

```mermaid
gantt
    dateFormat  YYYY-MM-DD
    axisFormat  %b %d
    section Increment 0
    Fresh fit: H0, W0, p0, GP0, dispersion0 :a0, 2019-02-16, 30d
    section Increment 1
    Fresh fit: H1, W1, p1, GP1, dispersion1 :a1, 2019-02-17, 30d
    section Interpretation
    Overlap is operational, not independent replication :crit, 2019-02-17, 29d
```

If $s_R<H$, neighboring increments overlap. Their diagnostics are not independent replications and must not be counted as such in uncertainty calibration.

## 17. `no_reliable_pair` semantics

`no_reliable_pair` is valid only when every candidate $(H,W)$ for the increment is rejected. Rejection causes include:

- incomplete macro boundary;
- no qualifying active window or excessive zero proportion;
- observed event rate below the configured minimum;
- invalid/non-divisible W or insufficient complete windows;
- AR-order selection or GP optimization failure;
- held-out-day model validation failure;
- underdispersion without a configured model for it;
- non-positive, non-finite, or non-identifiable NB dispersion;
- unstable or unsupported tail estimate;
- unstable variance bound or excessive uncertainty; or
- explicit computational/resource limits.

A candidate that is overdispersed must not be labeled `no_reliable_pair` merely because a Poisson Fano interval rejects it. It proceeds to the quasi-Poisson/NB and finite-sample variance branch. `no_reliable_pair` is an increment outcome, while each failed candidate retains its own `rejection_codes` and location (`H`, `W`, day, or model stage).

## 18. Increment API result contract

Every increment should return:

```text
increment_index
requested_start_date
roll_step
active_window
suitability_summary
candidate_audit[]
candidate_models[]
selected_pair
  macro_window
  macro_start_date
  macro_end_date
  micro_window
  model_family
  markov_order
  functional_model
  variance_report
  daily_table
status
rejection_summary
```

Each candidate audit entry should contain:

```text
macro_window
micro_window
stage_reached
outcome
model_family
suitability metrics
coverage metrics
raw Fano metrics
GP and AR validation metrics
fitted_means[] or serialized profile reference
observed_counts[] or serialized profile reference
residuals[] or serialized profile reference
pearson_residuals[] or serialized profile reference
fold identifier and held-out mask[]
GP predictive uncertainty[]
phi, alpha, r when applicable
conditional variance and bound metrics
dispersion_direction
underdispersion_location when applicable
client_profiling_reference
rejection_codes[]
rejection details with observed and required values
```

For a successful increment, `status` remains `recommended`. For an unsuccessful increment, it is `no_reliable_pair`. The selected `model_family` prevents a downstream consumer from misreading an NB or quasi-Poisson daily representation as a homogeneous-Poisson result.

## 19. Computational design

A six-month hourly stream is approximately $4{,}320$ observations, but candidate widths and active windows usually reduce the GP training rows. A dense scikit-learn GP has cubic fitting and quadratic memory behavior, so implementations must report and enforce a configured maximum training size.

Recommended controls are:

- restrict the candidate H to the operational block required at each increment;
- use sparse/structured candidates or downsample only when the reduced representation is specified and audited;
- limit AR-order and kernel hyperparameter searches;
- cache extracted hourly counts, not fitted cross-increment model state;
- run H/W candidates independently to preserve auditability;
- expose deterministic seeds for blocked validation and bootstrapping; and
- fail explicitly with a computational rejection rather than silently changing the model grid.

## 20. Verification requirements

The implementation must test at least:

1. complete hourly zero filling;
2. active-slot 80% and active-window 10% gates;
3. active-window error reporting;
4. daily W reset and AR lag reset;
5. incomplete H and W rejection;
6. Poisson-equidispersed acceptance;
7. overdispersed NB/quasi-Poisson fallback;
8. underdispersion reporting at H or W level;
9. $\widehat\alpha\le0$, non-finite, and non-identifiable handling;
10. GP/AR validation rejection;
11. finite-sample M selection and explicit tail retention;
12. raw $S_Y^2$, conditional $\widehat V$, and variance-bound agreement checks;
13. complete-day bootstrap behavior;
14. `no_reliable_pair` only when every candidate is rejected;
15. fresh H/W/model re-estimation across consecutive increments;
16. no leakage across inactive overnight periods;
17. reproducible export of fitted means, residuals, fold masks, uncertainty, and GP/AR metadata for client profiling; and
18. JSON-serializable, ISO-8601 result metadata.

## 21. Statistical interpretation and limitations

- A Poisson branch supports local equidispersion, not independence or homogeneity of the full point process.
- A quasi-Poisson branch models variance and is not a complete probability distribution.
- An NB branch represents a Gamma-Poisson-like marginal model; it does not prove the latent mechanism.
- A pooled Fano statistic can combine functional-mean variation, serial dependence, and residual overdispersion. Those sources are separated only through an explicit AR/GP model and validation.
- The transformed-count scikit-learn GP is an approximation, not an exact count-likelihood GP.
- A finite-sample variance bound is valid for the current fitted intensity distribution and configured M; it is not an unconditional guarantee for an unbounded future population.
- Mutual information is an optional nonlinear-dependence diagnostic, not yet a replacement for likelihood and predictive model selection.
- Markov, GP, and dispersion parameters may change at every increment because the operational process is potentially non-stationary.

This document consolidates the active-window, rolling H/W, count-model, functional-representation, and variance-accounting design into one authority for the project.
