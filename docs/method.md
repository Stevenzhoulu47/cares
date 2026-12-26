# Method

This note describes what `cares.CARES` computes. Symbols match the parameter names in `CARESConfig`.

## Data split

The training series $x_1,\dots,x_T \in \mathbb{R}^D$ is split chronologically into a fitting part
(`fit_frac`, 60%), a calibration part (`cal_frac`, 20%) and a validation part (the remaining 20%). An
optional boolean mask removes known incidents from every stage.

## Forecaster

KPIs are standardised with the statistics of the fitting part, giving $\tilde x_t$. With $U_k$ the $k$ leading
eigenvectors of their covariance and $f_t = U_k^\top \tilde x_t$, FARX predicts every KPI from its own $L$ lags and
$L_f$ lags of the factors:

$$\hat x_{t,j} = \sum_{l=1}^{L} a_{j,l}\,\tilde x_{t-l,j} + \sum_{l=1}^{L_f} b_{j,l}^\top f_{t-l} + c_j .$$

The coefficients of all KPIs are obtained jointly in closed form by ridge regression with penalty `ridge` (the
intercept is not penalised). The standardised one-step residual is $r_{t,j} = \tilde x_{t,j} - \hat x_{t,j}$.

## Residual normalisation

With $\sigma_{0,j}$ the robust scale (1.4826 × MAD) of the fitting residuals, a winsorised EWMA tracks volatility:

$$\hat\sigma_{t+1,j} = (1-\eta)\,\hat\sigma_{t,j} + \eta\,\min(|r_{t,j}|, 2\hat\sigma_{t,j}), \qquad
s_{t,j} = |r_{t,j}| / \max(\hat\sigma_{t,j}, \sigma_{0,j}/2),$$

with $\eta$ = `ewma`. Winsorising bounds the influence of a fault on its own normaliser.

## Local evidence

Each KPI keeps a buffer $\mathcal C_j$ of calibration scores. The randomised conformal p-value

$$p_{t,j} = \frac{|\{i: s_i > s_{t,j}\}| + U\,(|\{i: s_i = s_{t,j}\}| + 1)}{|\mathcal C_j| + 1}, \qquad U\sim\mathcal U(0,1),$$

is exactly uniform when calibration and test scores are exchangeable. KPIs whose calibration scores take fewer
than `min_support` distinct values (metrics frozen during training) are excluded from the active set $\mathcal A$.
Local evidence is bounded below by $1/(|\mathcal C_j|+1)$, so it measures how many KPIs deviate rather than by how much.

## Global evidence

The residual energy $g_t = \big(\frac{1}{|\mathcal A|}\sum_{j\in\mathcal A} (r_{t,j}/\hat\sigma_{t,j})^2\big)^{1/2}$ (or a
Mahalanobis variant) has its own calibration buffer. Above the $1-$`evt_tail` quantile $u$, the conformal p-value is
replaced by a generalised Pareto tail fitted by the method of moments to the $m$ exceedances $y = g-u$:

$$p^g_t = \frac{m+1}{n+1}\Big(1 + \hat\xi\,\frac{g_t-u}{\hat\varsigma}\Big)^{-1/\hat\xi},\qquad
\hat\xi = \tfrac12\big(1 - \bar y^2/S_y^2\big),\quad \hat\varsigma = \bar y\,(1-\hat\xi),$$

with $\hat\xi$ clipped to $[0, 0.5]$. Deviations beyond the calibration range keep decreasing p-values.

## Fusion and risk

$$T_t = \frac{1-\beta}{|\mathcal A|}\sum_{j\in\mathcal A}\tan\big[(\tfrac12 - \tilde p_{t,j})\pi\big] + \beta\tan\big[(\tfrac12 - p^g_t)\pi\big],
\qquad p_t = \tfrac12 - \arctan(T_t)/\pi,$$

with $\beta$ = `global_weight` and $\tilde p = \min(p, $ `p_trunc` $)$. The tail of $T_t$ is approximately standard Cauchy
for arbitrary dependence among the inputs (Liu and Xie, 2020), so $p_t$ remains accurate in the small-p region where
alarms are raised. The risk is $R_t = -\log_{10} p_t$ and the alarm threshold is the $1-\alpha$ quantile of $R_t$ on
the validation part.

## Recalibration

Scoring proceeds in blocks of `block` steps. Inside a block, p-values use the current buffers. At the end of the block,
the scores of steps whose risk is below the threshold and that are at least `quarantine` steps away from any alarm in the
block are appended to the buffers, which keep the most recent `max(buffer, n_calibration)` scores. Faults and their onset
and recovery phases therefore never enter the reference distribution.

## Attribution

The per-KPI evidence $\rho_{t,j} = -\log_{10} p_{t,j}$ is comparable across KPIs. `RiskResult.explain` ranks KPIs by mean
evidence over an alarm window; `RiskResult.localise` scores every group of KPIs (for example a router) by its strongest
member.

## Optional temporal aggregation

`temporal='scan'` combines normalised multi-scale Stouffer statistics of the fused p-values with a second Cauchy
combination. `temporal='cusum'` maps fused p-values to e-values with the mixture calibrator
$e(p) = (1-p+p\ln p)/(p(\ln p)^2)$ and accumulates their logarithms in a CUSUM capped at `cusum_cap`.

## References

* Y. Liu and J. Xie. Cauchy combination test: a powerful test with analytic p-value calculation under arbitrary dependency
  structures. *Journal of the American Statistical Association* 115(529), 2020.
* V. Vovk, A. Gammerman and G. Shafer. *Algorithmic Learning in a Random World*. Springer, 2005.
* J. Pickands. Statistical inference using extreme order statistics. *The Annals of Statistics* 3(1), 1975.
* V. Vovk and R. Wang. E-values: calibration, combination and applications. *The Annals of Statistics* 49(3), 2021.
* A. Siffer, P.-A. Fouque, A. Termier and C. Largouët. Anomaly detection in streams with extreme value theory. *KDD*, 2017.
