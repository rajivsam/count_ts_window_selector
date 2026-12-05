---
header-includes:
  - |
    \usepackage{algorithm}
    \usepackage{algpseudocode}
---

# Rolling selection of Poisson-compatible count windows

## Objective

Let an observed arrival-time stream be represented by an ordered sequence
\(T=(t_1,\ldots,t_N)\), with \(t_1\leq\cdots\leq t_N\). The analysis is
performed on complete, bounded subsequences at successive start dates. Each
subsequence is a consecutive interval and is not formed by thinning timestamps.

The operational objective is to recompute a compatible pair
\((H^*,W^*)\) at every rolling increment:

1. \(H\) is a candidate macro horizon measured in complete calendar days; and
2. \(W=q\Delta\) is a candidate micro-window used inside each day's approved active period.

Before pair selection, the package identifies or receives an approved recurring
time-of-day active interval. Every day is reset at the active interval's start,
so a micro-window never crosses into inactive overnight time.

At each increment, the implementation evaluates every supplied candidate
\((H,W)\) on the new data available from that increment's start. A pair is
compatible when the pooled \(W\)-window counts within the concrete \(H\)-day
block pass the suitability, coverage, and Fano-confidence criteria. The
narrowest accepted \(W\) is selected first. If multiple macro horizons support
that width, the configured shorter- or longer-horizon preference is applied.

Neither the previous increment's \(H\) nor \(W\) is carried forward as an
authoritative answer. The start advances by the configured `roll_step`, and the
complete candidate grid is searched again. “Poisson-compatible” means failure
to reject equidispersion under the configured diagnostic; it is not proof that
the full point process is homogeneous Poisson.

## Notation

| Symbol | Definition |
|:--|:--|
| \(\Delta\) | Base temporal resolution at which complete counts are constructed |
| \(q\) | Positive integer number of base-resolution intervals in a candidate window |
| \(W=q\Delta\) | Candidate within-day aggregation window |
| \(\mathcal H\) | Set of candidate day horizons |
| \(\mathcal W\) | Set of candidate within-day windows, expressed in units of \(\Delta\) |
| \(H\in\mathcal H\) | Candidate macro horizon in complete calendar days |
| \(s_R\) | Configurable rolling advance between increments, default one day |
| \(B_{H,r}=[b_r,b_r+H)\) | Concrete candidate \(H\)-day block beginning at rolling start \(r\) |
| \(C^{(H,r)}_j\) | Arrival count in base interval \(j\) of block \(B_{H,r}\) |
| \(N^{(H,r,W)}_i\) | Arrival count in the \(i\)th non-overlapping window of width \(W\) in \(B_{H,r}\) |
| \(m_{H,r,W}\) | Number of complete windows of width \(W\) in \(B_{H,r}\) |
| \(1-\alpha\) | Nominal confidence level for the Fano-dispersion diagnostic |
| \(m_{\min}\) | Minimum required number of complete windows |
| \(\bar C_{\min}\) | Minimum acceptable mean base-interval count |
| \(z_{\max}\) | Maximum acceptable proportion of zero-count base intervals |

All timestamps within an analysis are required to follow a consistent
timezone policy. Duplicate arrival timestamps are retained because two or more
events can occur at the same recorded time. Intervals are half-open: an arrival
at the left endpoint is included and an arrival at the right endpoint is
excluded.

## Data preparation

The active window is a recurring half-open time-of-day interval
\(A=[a_0,a_1)\), such as \([08:00,20:00)\). A full operational day is
represented explicitly as \([00:00,24:00)\). Before pair selection, complete
calendar days are required for the active-period profile and boundary
metadata.

For a candidate macro block beginning on date \(b\), let

\[
B_H=\{d=b,b+1,\ldots,b+H-1\}.
\]

For each date \(d\in B_H\), construct the complete active-period grid beginning
at \(a_0\). If the active period contains \(K_A\) base-resolution intervals,
the counts are

\[
C_{d,j}=\sum_{\ell=1}^{N}
\mathbf 1\!\left\{
d+a_0+j\Delta\leq t_\ell<d+a_0+(j+1)\Delta
\right\},
\qquad j=0,\ldots,K_A-1.
\]

Every active base interval is represented explicitly, including
\(C_{d,j}=0\). Events outside the approved active interval are reported in the
active-window audit and are not inserted into the active-period series.

For candidate \(W=q\Delta\), each date is partitioned independently. The daily
reset ensures that a window never crosses from date \(d\) into date \(d+1\).
Only complete windows are used. A candidate width that does not divide the
active period requires an explicit remainder policy and is rejected under the
default policy.

## Suitability screen

Before any variance-based diagnostic is calculated, the base-resolution
series is screened for density and zero inflation. For a block containing
\(K_H\) base counts, define

\[
\bar C=\frac{1}{K_H}\sum_{j=0}^{K_H-1}C_j
\]

and

\[
z_0=\frac{1}{K_H}\sum_{j=0}^{K_H-1}\mathbf 1\{C_j=0\}.
\]

The block is suitability-valid if

\[
\bar C\geq\bar C_{\min}
\qquad\text{and}\qquad
z_0\leq z_{\max}.
\]

Otherwise, no Poisson-equidispersion test is performed for that block. These
two comparisons are operational eligibility criteria, not statistical
hypothesis tests. They delimit the intended high-rate, non-hurdle use case and
are reported separately from the statistical decision.

## Statistical model and Fano-dispersion test

For a fixed suitability-valid \(H\)-day block, candidate within-day window
\(W=q\Delta\), and complete windows per day
\(k_W=\lfloor K_A/q\rfloor\), define

\[
N_{d,i}=\sum_{j=(i-1)q}^{iq-1}C_{d,j},
\qquad d=1,\ldots,H,\quad i=1,\ldots,k_W.
\]

The pooled sample contains

\[
m_{H,W}=Hk_W
\]

non-overlapping daily-reset observations. The daily aggregation boundaries
are preserved, while the resulting counts are pooled only inside this one
concrete macro block for the Fano estimate.

Under a homogeneous Poisson process with constant arrival rate \(\lambda\),
the increments in disjoint intervals of length \(W\) are independent and
identically distributed, with

\[
N_i\sim\operatorname{Poisson}(\lambda W)
\]

and hence \(\operatorname{E}(N_i)=\operatorname{Var}(N_i)=\lambda W\).
The corresponding equidispersion hypothesis is

\[
H_0:\frac{\operatorname{Var}(N_i)}
{\operatorname{E}(N_i)}=1,
\qquad
H_1:\frac{\operatorname{Var}(N_i)}
{\operatorname{E}(N_i)}\ne 1.
\]

Let

\[
\bar N=\frac{1}{m}\sum_{i=1}^{m}N_i,
\qquad
S_N^2=\frac{1}{m-1}\sum_{i=1}^{m}(N_i-\bar N)^2,
\qquad
\widehat F_W=\frac{S_N^2}{\bar N}.
\]

The sample Fano factor is the dispersion test statistic. Its population value
is one under \(H_0\); values above one indicate excess variance relative to the
mean, while values below one indicate underdispersion.

Applying the diagnostic to the complete sequence of \(W\)-wide counts within
the block asks whether aggregation across the selected days has preserved the
Poisson variance-to-mean relationship at that within-day scale. Systematic
day-to-day variation in arrival level can increase between-day variation and
move the Fano statistic outside the Poisson reference interval. An accepted
\(W\) over \(H\) therefore supports the homogeneous Poisson simplification
across the selected multi-day block at that resolution.

For independent Poisson observations, a standard approximate reference
distribution is

\[
\nu \widehat F_W\mathrel{\dot\sim}\chi^2_\nu,
\qquad \nu=m-1.
\]

Thus the two-sided \(100(1-\alpha)\%\) reference interval for the Fano factor
under \(H_0\) is

\[
\mathcal I_{1-\alpha}
=
\left[
\frac{\chi^2_{\alpha/2,\nu}}{\nu},
\frac{\chi^2_{1-\alpha/2,\nu}}{\nu}
\right].
\]

Candidate \((H,r,W)\) is accepted when
\[
m\geq m_{\min},\qquad \bar N>0,
\qquad\text{and}\qquad
\widehat F_W\in\mathcal I_{1-\alpha}.
\]

Equivalently, the procedure fails to reject \(H_0\) at nominal level
\(\alpha\). A candidate is rejected for insufficient coverage when
\(m<m_{\min}\), or rejected for dispersion when
\(\widehat F_W\notin\mathcal I_{1-\alpha}\). The implementation requires
\(\bar N>0\) and raises an error rather than returning an accepted or rejected
diagnostic if the aggregated candidate mean is zero.

Writing \(X_\nu=\nu\widehat F_W\) and denoting the \(\chi^2_\nu\) cumulative
distribution function by \(G_\nu\), the equivalent two-sided approximate
\(p\)-value is

\[
p_W
=
2\min\left\{G_\nu(X_\nu),\,1-G_\nu(X_\nu)\right\},
\]

truncated at one. The acceptance rule is then \(p_W\geq\alpha\), subject to the
same suitability and coverage requirements. The reference interval is used in
the implementation and exposes the observed distance to both rejection
boundaries; the interval and \(p\)-value formulations are equivalent for the
central, equal-tail two-sided test.

![Algorithm for rolling Poisson-compatible pair selection](within_horizon_fano_algorithm.svg)

The chi-square approximation requires sufficiently many counts and independent,
identically distributed Poisson increments. It tests the equidispersion
implied by the homogeneous Poisson model. Failure to detect a violation
supports treating homogeneous Poisson counts as reasonable at the selected
resolution; it does not prove that every point-process property holds. No
multiplicity adjustment is applied across candidate windows or sliding blocks,
so the outputs form an explicit, reproducible model-compatibility selection
procedure rather than a familywise confirmatory test.

## Per-increment pair search

At rolling start \(b_r\), form one concrete candidate block for every supplied
\(H\in\mathcal H\). For each \((H,W)\) pair:

1. apply the suitability screen to the block's complete active-period base grid;
2. aggregate each day independently into complete \(W\)-windows;
3. pool the complete daily \(W\)-window counts only inside that \(H\)-day block;
4. require \(m_{H,W}\geq m_{\min}\);
5. calculate \(\bar N\), \(S_N^2\), \(\widehat F_W\), and the
   \(100(1-\alpha)\%\) reference interval; and
6. accept the pair when \(\widehat F_W\) lies inside the interval.

The package retains every accepted and rejected pair and its reason. A pair is
rejected if the block is unsuitable, the candidate lacks coverage, or its Fano
factor falls outside the configured interval.

## Pair recommendation rule

Let \(\mathcal P_r\) be the accepted candidate pairs at increment \(r\). If
\(\mathcal P_r\) is empty, the increment returns `no_reliable_pair` and no
recommended daily table.

Otherwise, select the narrowest accepted micro-window:

\[
W_r^*=\min\{W:(H,W)\in\mathcal P_r\}.
\]

Then select among the macro horizons that support \(W_r^*\). The default is the
shortest such horizon:

\[
H_r^*=\min\{H:(H,W_r^*)\in\mathcal P_r\}.
\]

A longer-horizon preference may be configured explicitly. Thus, closeness of a
Fano point estimate to 1 or interval width is reported diagnostically but is not
allowed to override the operational rule that prefers the narrowest accepted
micro-window.

## Rolling increments

After increment \(r\), advance the start date by

\[
b_{r+1}=b_r+s_R.
\]

The default is \(s_R=1\) calendar day. The advance is configurable and must be
a positive whole number of days. At the new start, the complete
\(\mathcal H\times\mathcal W\) search is repeated. Neither \(H_r^*\) nor
\(W_r^*\) is reused as authority for the next increment; each may change.

Adjacent increments overlap when \(s_R<H\). Their results are therefore not
independent replicates. The design treats overlap as an operational rolling
view, not as additional sample replication for inference.

The selected pair produces one daily representation containing exactly the
complete dates in its concrete macro block. The daily reset is retained in
both the pooled test and the exported table.

## Reporting

For every increment, report:

- the approved active interval and outside-activity audit;
- candidate \(\mathcal H\), candidate \(\mathcal W\), \(s_R\), \(\Delta\),
  and the full candidate-pair audit;
- suitability, coverage, \(m_{H,W}\), \(\bar N\), \(S_N^2\),
  \(\widehat F_W\), confidence bounds, and acceptance for every pair;
- selected \(H_r^*\), selected \(W_r^*\), and concrete macro bounds;
- daily table row count and period labels; and
- `no_reliable_pair` when no candidate passes.

The default operational settings remain \(\bar C_{\min}=5\),
\(z_{\max}=0.10\), \(m_{\min}=30\), and \(1-\alpha=0.90\). Candidate H and
W lists, roll step, boundary policy, and width/horizon preferences must be
reported for every study.

A selected pair states that the pooled counts are compatible with Poisson
equidispersion for that increment under the configured interval. It does not
prove that the complete point process is homogeneous Poisson or that the same
pair will remain valid after the next roll.

## Algorithmic workflow

![Rolling H/W pair selection](window_selection_algorithm_process.svg)
