# The shrinkage penalty

The shrinkage layer in `blend_full_network.R` corrects the cached full-network
forecasts by a LASSO that pulls each longer-lead forecast toward its day-16
anchor. This note writes down the penalty we settled on.

## Setup

A **cell** is $i = (\text{month } m,\ \text{forecast day } d,\ \text{airport } a,\ \text{target } t)$,
with $d \in \{16,\dots,20\}$ and $t \in \{\text{tmax},\text{tmean},\text{tmin}\}$.
For each cell the base pipeline gives a leave-one-year-out forecast
$\hat X_{i,y}$ and the observed value $Y_{i,y}$ for each year $y$.

Everything is measured as a departure from the **day-16 anchor**
$\hat X_{i,16}$ — the horizon-1 forecast of the same airport+target+month, the
sharpest, lowest-variance forecast in the month:

$$
r_{iy} = Y_{iy} - \hat X_{i,16},
\qquad
z_{iy,k} = x_{iy,k} - \hat X_{i,16}.
$$

The predictors $x_{iy,k}$ are all **within-month** and leakage-safe:

| feature | meaning |
|---|---|
| own | the cell's own forecast $\hat X_i$ (coefficient $\gamma$: self-shrinkage) |
| `oh1`…`oh4` | **o**ther **h**orizon — same airport+target+month, the other four forecast days |
| `ot1`,`ot2` | **o**ther **t**arget — same airport+month+day, the other two temperature targets |

Coefficients are **shared across all cells of a group** $g$ (grouping by target,
or by target$\times$day) and fit jointly, which is what reduces estimation
variance: one correction estimated from thousands of (cell, year) rows rather
than per cell from ~9 years.

## Objective

For group $g$, over its training rows $(i,y)$ with forecast day $d(i) \in \{17,\dots,20\}$
(day 16 is pass-through and excluded), with coefficient vector
$\beta_g = (\gamma,\ \beta^{\mathrm{oh}_1},\dots,\beta^{\mathrm{oh}_4},\ \beta^{\mathrm{ot}_1},\beta^{\mathrm{ot}_2})^\top \in \mathbb{R}^{7}$:

$$
\hat\beta_g
= \arg\min_{\beta}\
\frac{1}{2N_g}\sum_{(i,y)\in g}
\Bigl(r_{iy} - \sum_{k} z_{iy,k}\,\beta_k\Bigr)^2
\;+\;
\lambda \,\bigl\lVert W_g\,\beta \bigr\rVert_1 .
$$

There is **no intercept**: the anchor $\hat X_{i,16}$ plays that role, added back
at prediction time.

## The penalty matrix

$W_g$ is the diagonal matrix of per-coefficient penalty weights. With the
within-month feature set every feature is leakage-safe, so

$$
W_g = \operatorname{diag}(w_1,\dots,w_7) = I_7,
\qquad w_k = 1 \ \text{for all } k,
$$

and the penalty term is simply $\lambda \sum_k |\beta_k|$. The own coefficient
$\gamma$ is penalized like any other: that penalization **is** the self-shrinkage
toward the anchor.

### Per-day shrinkage strength

Each forecast day $d$ gets its own shrinkage strength via a multiplier
$m_{g,d} \ge 1$, so day-$d$ rows feel the penalty matrix $m_{g,d}\,W_g$, i.e. an
effective penalty

$$
\lambda_{\text{eff}}(d) = \lambda\, m_{g,d},
\qquad d \in \{17,18,19,20\}.
$$

A large $m_{g,d}$ drives that day's slopes (including $\gamma$) toward $0$,
pulling the forecast to the day-16 anchor — more shrinkage, more variance
reduction. The $m_{g,d}$ and $\lambda$ are chosen by nested leave-one-year-out
cross-validation (coordinate descent on the per-day multipliers, with $\lambda$
co-selected); they scale the penalty but are not part of its form, which is why
they multiply $W_g$ rather than sit inside it.

## Resulting estimator

$$
\hat Y_i =
\begin{cases}
\hat X_{i,16}, & d(i) = 16 \quad(\text{pass-through}),\\[6pt]
\hat X_{i,16}
+ \hat\gamma_{d(i)}\bigl(\hat X_i - \hat X_{i,16}\bigr)
+ \displaystyle\sum_{k \ne \text{own}} \hat\beta^{\,k}_{d(i)}\bigl(x_{i,k} - \hat X_{i,16}\bigr),
& d(i) \in \{17,\dots,20\}.
\end{cases}
$$

As $\lambda\, m_{g,d} \to \infty$ every slope $\to 0$ and the forecast collapses
to the anchor $\hat X_{i,16}$; at $\lambda\,m_{g,d} \to 0$ it returns the
unshrunk least-squares blend. The cross-validated point in between is the
bias–variance trade-off the shrinkage buys.
