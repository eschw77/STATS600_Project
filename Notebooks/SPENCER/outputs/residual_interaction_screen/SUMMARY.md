# Residual-interaction correlation screen

Screen of the held-out (leave-one-year-out) residuals of the `full` LASSO model (model=full, target=tmean, from `Notebooks/EVAN/LassoFullNetworkModel.ipynb`) against two families of cross-airport interaction features built from fold-matched temperature/pressure departures.

## Method

- Residual = `actual` - forecast at the pooled LOYO grid position `i_loyo` (column `p{i_loyo:02d}`) from `lambda_choice.csv`, for each (h, test_year). Model=full, target=tmean, all 15 target airports, h=1..5.
- Departures reproduce the R convention in `Notebooks/EVAN/lasso_departure_helpers.R`: a 2-harmonic (annual, k=1,2 sin/cos) OLS seasonal normal fitted per airport/variable on days whose year != the held-out year; departure = raw - normal. Each residual row's features use the climatology fitted with that row's own `test_year` held out (fold-matched).
- `lag i` for origin date o = departure on day o-i. Lags i,j in {0,1,2}.
- family1 feature = dep_tmean[a, o-i] * dep_tmean[b, o-j]; family2 feature = dep_tmean[a, o-i] * dep_slp_mean[b, o-j], for every ordered pair (a,b) of the 15 target airports. a==b rows are kept and flagged with `same_airport=True`.
- Correlation = Pearson and Spearman of the pooled residual series against each interaction feature, over pairwise non-missing rows.

## Residual counts

- Residual rows (full/tmean, 15 airports x 12 months x 10 years x 5 horizons): 8980
- Non-missing residuals: 8980

## Sanity checks

- residual sanity: DEN h=1 test_year=2013 origin=2013-01-15 i_loyo=11 actual=36.0 p11=12.787 recomputed=23.213000 stored=23.213000 match=True
- departure sanity (DEN 2013 fold, 15 Mar 2013): tmean_l0=22.12(exp +22.12:True) tmean_l2=4.62(exp +4.62:True) slp_l0=-0.08(exp -0.08:True) slp_l2=0.29(exp +0.29:True) | all_match=True

## Multiple-testing caveat

- Features tested per family: 2025 (= 15^2 ordered airport pairs x 3^2 lag pairs). Each is screened pooled and per-horizon, so thousands of correlations are computed.
- Bonferroni threshold at alpha=0.05: a per-test p-value must be below 2.469e-05 to be family-wise significant. Because this is a large multiple-comparison screen, a single large correlation should not be over-interpreted; treat the ranked tables as hypothesis-generating. Benjamini-Hochberg (BH) FDR control is a less conservative alternative if the reader wants to flag a set of candidates rather than individual family-wise hits.

## Family 1 (tmean x tmean): top 50 pooled by |Pearson|

| rank | a | i | b | j | same_airport | pearson | spearman | n |
|---|---|---|---|---|---|---|---|---|
| 1 | BOS | 2 | DLH | 1 | False | +0.0950 | +0.0407 | 8980 |
| 2 | DLH | 1 | BOS | 2 | False | +0.0950 | +0.0407 | 8980 |
| 3 | IAD | 2 | DLH | 1 | False | +0.0881 | +0.0165 | 8980 |
| 4 | DLH | 1 | IAD | 2 | False | +0.0881 | +0.0165 | 8980 |
| 5 | DTW | 0 | SEA | 2 | False | -0.0844 | -0.0515 | 8980 |
| 6 | SEA | 2 | DTW | 0 | False | -0.0844 | -0.0515 | 8980 |
| 7 | IAD | 2 | TVC | 1 | False | +0.0829 | +0.0150 | 8980 |
| 8 | TVC | 1 | IAD | 2 | False | +0.0829 | +0.0150 | 8980 |
| 9 | LAN | 0 | SEA | 2 | False | -0.0799 | -0.0529 | 8980 |
| 10 | SEA | 2 | LAN | 0 | False | -0.0799 | -0.0529 | 8980 |
| 11 | DLH | 2 | BOS | 2 | False | +0.0798 | +0.0051 | 8980 |
| 12 | BOS | 2 | DLH | 2 | False | +0.0798 | +0.0051 | 8980 |
| 13 | SEA | 2 | DFW | 1 | False | -0.0794 | -0.0597 | 8980 |
| 14 | DFW | 1 | SEA | 2 | False | -0.0794 | -0.0597 | 8980 |
| 15 | LAN | 0 | IAD | 2 | False | +0.0790 | +0.0033 | 8980 |
| 16 | IAD | 2 | LAN | 0 | False | +0.0790 | +0.0033 | 8980 |
| 17 | DLH | 0 | BOS | 2 | False | +0.0788 | +0.0380 | 8980 |
| 18 | BOS | 2 | DLH | 0 | False | +0.0788 | +0.0380 | 8980 |
| 19 | DLH | 2 | IAD | 2 | False | +0.0788 | +0.0059 | 8980 |
| 20 | IAD | 2 | DLH | 2 | False | +0.0788 | +0.0059 | 8980 |
| 21 | LAN | 1 | IAD | 2 | False | +0.0752 | +0.0248 | 8980 |
| 22 | IAD | 2 | LAN | 1 | False | +0.0752 | +0.0248 | 8980 |
| 23 | EYW | 2 | DFW | 0 | False | +0.0750 | +0.0349 | 8980 |
| 24 | DFW | 0 | EYW | 2 | False | +0.0750 | +0.0349 | 8980 |
| 25 | IAD | 2 | DFW | 0 | False | +0.0748 | +0.0321 | 8980 |
| 26 | DFW | 0 | IAD | 2 | False | +0.0748 | +0.0321 | 8980 |
| 27 | SLC | 0 | LAN | 0 | False | +0.0742 | +0.0223 | 8980 |
| 28 | LAN | 0 | SLC | 0 | False | +0.0742 | +0.0223 | 8980 |
| 29 | DTW | 0 | IAD | 2 | False | +0.0736 | -0.0054 | 8980 |
| 30 | IAD | 2 | DTW | 0 | False | +0.0736 | -0.0054 | 8980 |
| 31 | DTW | 0 | SLC | 0 | False | +0.0717 | +0.0264 | 8980 |
| 32 | SLC | 0 | DTW | 0 | False | +0.0717 | +0.0264 | 8980 |
| 33 | LAX | 2 | DFW | 0 | False | -0.0714 | -0.0298 | 8980 |
| 34 | DFW | 0 | LAX | 2 | False | -0.0714 | -0.0298 | 8980 |
| 35 | DLH | 1 | SLC | 0 | False | +0.0713 | +0.0318 | 8980 |
| 36 | SLC | 0 | DLH | 1 | False | +0.0713 | +0.0318 | 8980 |
| 37 | DTW | 2 | TVC | 1 | False | +0.0710 | +0.0321 | 8980 |
| 38 | TVC | 1 | DTW | 2 | False | +0.0710 | +0.0321 | 8980 |
| 39 | TVC | 1 | BOS | 2 | False | +0.0704 | +0.0125 | 8980 |
| 40 | BOS | 2 | TVC | 1 | False | +0.0704 | +0.0125 | 8980 |
| 41 | BOS | 2 | LAN | 0 | False | +0.0704 | -0.0153 | 8980 |
| 42 | LAN | 0 | BOS | 2 | False | +0.0704 | -0.0153 | 8980 |
| 43 | DTW | 1 | IAD | 2 | False | +0.0696 | +0.0266 | 8980 |
| 44 | IAD | 2 | DTW | 1 | False | +0.0696 | +0.0266 | 8980 |
| 45 | TVC | 0 | SLC | 1 | False | +0.0696 | +0.0526 | 8905 |
| 46 | SLC | 1 | TVC | 0 | False | +0.0696 | +0.0526 | 8905 |
| 47 | SEA | 0 | SLC | 2 | False | -0.0696 | -0.0564 | 8980 |
| 48 | SLC | 2 | SEA | 0 | False | -0.0696 | -0.0564 | 8980 |
| 49 | LAN | 1 | SLC | 0 | False | +0.0684 | +0.0290 | 8980 |
| 50 | SLC | 0 | LAN | 1 | False | +0.0684 | +0.0290 | 8980 |

## Family 2 (tmean x slp_mean): top 50 pooled by |Pearson|

| rank | a | i | b | j | same_airport | pearson | spearman | n |
|---|---|---|---|---|---|---|---|---|
| 1 | DTW | 0 | SEA | 2 | False | -0.0926 | -0.0323 | 8980 |
| 2 | EYW | 1 | SEA | 2 | False | +0.0920 | +0.0583 | 8980 |
| 3 | LAN | 0 | SEA | 2 | False | -0.0916 | -0.0447 | 8980 |
| 4 | LAN | 0 | SEA | 0 | False | -0.0866 | -0.0637 | 8980 |
| 5 | LAN | 0 | SEA | 1 | False | -0.0835 | -0.0663 | 8980 |
| 6 | DFW | 0 | SEA | 2 | False | -0.0828 | -0.0808 | 8980 |
| 7 | ABQ | 2 | SEA | 1 | False | -0.0820 | -0.0645 | 8980 |
| 8 | EYW | 2 | DEN | 0 | False | -0.0819 | -0.0507 | 8980 |
| 9 | DTW | 0 | SLC | 2 | False | -0.0815 | -0.0256 | 8980 |
| 10 | EYW | 0 | ATL | 1 | False | +0.0813 | +0.0525 | 8980 |
| 11 | DTW | 0 | SEA | 0 | False | -0.0793 | -0.0588 | 8980 |
| 12 | DTW | 0 | SEA | 1 | False | -0.0790 | -0.0577 | 8980 |
| 13 | EYW | 1 | EYW | 1 | True | +0.0788 | +0.0087 | 8980 |
| 14 | LAN | 0 | SFO | 2 | False | -0.0785 | -0.0663 | 8980 |
| 15 | LAN | 1 | SEA | 2 | False | -0.0781 | -0.0356 | 8980 |
| 16 | ATL | 2 | EYW | 1 | False | +0.0776 | +0.0300 | 8980 |
| 17 | DFW | 1 | SEA | 2 | False | -0.0776 | -0.0695 | 8980 |
| 18 | ABQ | 2 | TVC | 2 | False | -0.0772 | -0.0492 | 8980 |
| 19 | DFW | 1 | SLC | 2 | False | -0.0743 | -0.0660 | 8980 |
| 20 | ABQ | 2 | LAN | 2 | False | -0.0742 | -0.0513 | 8980 |
| 21 | SLC | 2 | ATL | 0 | False | +0.0738 | +0.0483 | 8980 |
| 22 | ATL | 0 | SFO | 2 | False | -0.0738 | -0.0477 | 8980 |
| 23 | IAD | 2 | SFO | 2 | False | -0.0732 | -0.0207 | 8980 |
| 24 | TVC | 1 | TVC | 2 | True | -0.0727 | -0.0512 | 8980 |
| 25 | LAN | 0 | SLC | 2 | False | -0.0726 | -0.0256 | 8980 |
| 26 | SLC | 2 | SLC | 1 | True | -0.0722 | -0.0461 | 8980 |
| 27 | DTW | 2 | SFO | 2 | False | -0.0722 | -0.0451 | 8980 |
| 28 | ABQ | 2 | IAD | 1 | False | -0.0722 | -0.0561 | 8980 |
| 29 | ABQ | 2 | DTW | 1 | False | -0.0717 | -0.0556 | 8980 |
| 30 | DFW | 1 | SEA | 1 | False | -0.0714 | -0.0775 | 8980 |
| 31 | DLH | 0 | DFW | 2 | False | +0.0713 | +0.0603 | 8980 |
| 32 | EYW | 2 | SEA | 2 | False | +0.0713 | +0.0342 | 8980 |
| 33 | ABQ | 2 | LAN | 1 | False | -0.0713 | -0.0579 | 8980 |
| 34 | BOS | 2 | SFO | 2 | False | -0.0710 | -0.0336 | 8980 |
| 35 | DTW | 0 | SFO | 2 | False | -0.0707 | -0.0625 | 8980 |
| 36 | TVC | 1 | DTW | 2 | False | -0.0705 | -0.0479 | 8980 |
| 37 | TVC | 0 | SEA | 2 | False | -0.0705 | -0.0259 | 8905 |
| 38 | ABQ | 2 | TVC | 1 | False | -0.0700 | -0.0574 | 8980 |
| 39 | EYW | 2 | DFW | 0 | False | -0.0691 | -0.0551 | 8980 |
| 40 | EYW | 2 | ABQ | 0 | False | -0.0690 | -0.0418 | 8980 |
| 41 | ABQ | 2 | BOS | 1 | False | -0.0687 | -0.0536 | 8980 |
| 42 | EYW | 0 | DTW | 1 | False | +0.0683 | +0.0562 | 8980 |
| 43 | TVC | 1 | LAN | 2 | False | -0.0682 | -0.0468 | 8980 |
| 44 | ABQ | 2 | SEA | 2 | False | -0.0681 | -0.0394 | 8980 |
| 45 | EYW | 0 | EYW | 1 | True | +0.0679 | +0.0143 | 8980 |
| 46 | EYW | 2 | DEN | 1 | False | -0.0676 | -0.0494 | 8980 |
| 47 | DLH | 1 | SEA | 2 | False | -0.0676 | -0.0250 | 8980 |
| 48 | ABQ | 2 | SLC | 0 | False | -0.0673 | -0.0598 | 8980 |
| 49 | EYW | 1 | DEN | 0 | False | -0.0672 | -0.0299 | 8980 |
| 50 | DFW | 2 | ABQ | 0 | False | -0.0672 | -0.0532 | 8980 |

