"""FRE-GY 7841, Team 3. Run: python momentum_test.py
Requires numpy, pandas, openpyxl and statsmodels. All returns are decimals.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_breusch_godfrey
from statsmodels.stats.stattools import durbin_watson

DATA = Path(__file__).resolve().parent / "data"


def read_prices():
    # Each contract occupies a date/price pair. The two workbook tabs duplicate
    # the same observations. Read the static values only.
    raw = pd.read_excel(DATA / "futData.xlsx", sheet_name="values", header=None)
    prices = {}
    for col in range(1, raw.shape[1], 2):
        name = raw.iloc[6, col + 1]
        dates = pd.DatetimeIndex(raw.iloc[9:, col])
        months = dates.to_period("M")
        assert months.equals(pd.period_range(months[0], months[-1], freq="M"))
        prices[name] = pd.Series(raw.iloc[9:, col + 1].to_numpy(float), index=months)
    p = pd.DataFrame(prices)
    assert p.shape == (264, 25) and np.isfinite(p).all().all() and (p > 0).all().all()
    return p


def estimates(model):
    return dict(n=int(model.nobs), alpha=model.params[0], t_alpha=model.tvalues[0],
                beta=model.params[1], t_beta=model.tvalues[1], p_beta=model.pvalues[1],
                F=model.fvalue, R2=model.rsquared)


def individual(y, x):
    X = sm.add_constant(x)
    fit = sm.OLS(y, X).fit()
    row = estimates(fit)
    row["DW"] = durbin_watson(fit.resid)
    # Check first-order autocorrelation in each time series. Keep the original
    # OLS estimates and report the AR(1) refit separately where BG rejects.
    row["BG1_p"] = acorr_breusch_godfrey(fit, nlags=1)[1]
    if row["BG1_p"] < 0.05:
        gls = sm.GLSAR(y, X, rho=1)
        refit = gls.iterative_fit(maxiter=20)
        row.update(ar1_rho=gls.rho[0], ar1_beta=refit.params[1],
                   ar1_t_beta=refit.tvalues[1], ar1_DW=durbin_watson(refit.wresid))
    # Screen within each contract so volatile series are not flagged by scale alone.
    flagged = np.abs(fit.get_influence().resid_studentized_internal) > 3
    row["outliers"] = flagged.sum()
    return row, flagged


def pooled(label, y, x, keep):
    # Row-major order puts all 25 returns for one calendar month together.
    groups = np.broadcast_to(np.arange(len(y))[:, None], y.shape)[keep]
    fit = sm.OLS(y[keep], sm.add_constant(x[keep])).fit()
    robust = fit.get_robustcov_results(cov_type="cluster", groups=groups, use_t=True)
    lo, hi = robust.conf_int()[1]
    return dict(model=label, months=len(np.unique(groups)), **estimates(fit),
                se_beta=fit.bse[1], cluster_se_beta=robust.bse[1],
                cluster_t_alpha=robust.tvalues[0], cluster_t_beta=robust.tvalues[1],
                cluster_p_beta=robust.pvalues[1], cluster_F=robust.fvalue,
                cluster_beta_low=lo, cluster_beta_high=hi)


def structural_break(y, sign):
    """Test one fixed midpoint split of the baseline pooled sign regression.

    Return at t+1 = a + b*S_t + c*D + d*S_t*D + error.
    D switches on in the second half of the realized return months. Choose
    the midpoint by calendar position only, without searching for a low p-value.
    """
    months = y.index + 1
    cut = len(months) // 2
    groups = np.repeat(np.arange(len(months)), y.shape[1])
    post = (groups >= cut).astype(float)
    s = sign.loc[y.index, y.columns].to_numpy().ravel()
    X = np.column_stack([np.ones_like(s), s, post, s * post])
    fit = sm.OLS(y.to_numpy().ravel(), X).fit().get_robustcov_results(
        cov_type="cluster", groups=groups, use_t=True)

    # Both slopes and their difference use the covariance of the same fit.
    # The joint Wald F-test lets the intercept and slope change together.
    joint = fit.f_test(np.eye(4)[2:])
    record = dict(model="sign", early_start=str(months[0]), early_end=str(months[cut-1]),
                  late_start=str(months[cut]), late_end=str(months[-1]),
                  early_months=cut, late_months=len(months)-cut,
                  early_n=int((post == 0).sum()), late_n=int(post.sum()),
                  n_clusters=len(months), intercept_change=fit.params[2],
                  joint_F=float(joint.fvalue), joint_df_num=int(joint.df_num),
                  joint_df_denom=int(joint.df_denom), joint_p=float(joint.pvalue))
    for label, weights in [("early", [0, 1, 0, 0]), ("late", [0, 1, 0, 1]),
                           ("change", [0, 0, 0, 1])]:
        test = fit.t_test(weights)
        lo, hi = test.conf_int(alpha=0.05)[0]
        record.update({label + "_beta": np.asarray(test.effect).item(),
                       label + "_se": np.asarray(test.sd).item(),
                       label + "_t": np.asarray(test.tvalue).item(),
                       label + "_p": np.asarray(test.pvalue).item(),
                       label + "_low": lo, label + "_high": hi})
    return record


def main():
    p = read_prices()
    # The row index is signal month t. Returns on these spliced futures
    # already reflect funding costs, so no further risk-free adjustment is needed.
    y = (p.shift(-1) / p - 1).iloc[12:-1]
    # Full TSMOM in Moskowitz, Ooi and Pedersen, Table 6, first regression.
    # Use the size of the past 12-month return in decimal units, with no skip.
    full = (p / p.shift(12) - 1).loc[y.index]
    sign = np.sign(full)  # sign(0) = 0
    skip = (p.shift(1) / p.shift(12) - 1).loc[y.index]
    print(f"Return months: {y.index[0]+1} to {y.index[-1]+1}, {len(y)} per asset")

    results = []
    for label, signal in [("sign", sign), ("skip_magnitude", skip),
                          ("full_magnitude", full)]:
        flags = np.zeros(y.shape, dtype=bool)
        for j, asset in enumerate(p.columns):
            row, flags[:, j] = individual(y[asset].to_numpy(), signal[asset].to_numpy())
            results.append(dict(model=label, asset=asset, **row))
        if label == "sign":
            sign_outliers = flags

    all_rows = np.ones(y.shape, dtype=bool)
    panel = [
        pooled("sign", y.to_numpy(), sign.to_numpy(), all_rows),
        pooled("skip_magnitude", y.to_numpy(), skip.to_numpy(), all_rows),
        pooled("sign_no_outliers", y.to_numpy(), sign.to_numpy(), ~sign_outliers),
        pooled("full_magnitude", y.to_numpy(), full.to_numpy(), all_rows),
    ]
    assets = pd.DataFrame(results)
    combined = pd.DataFrame(panel)
    split = structural_break(y, sign)
    assets.to_csv(DATA / "asset_results.csv", index=False, float_format="%.12g")
    combined.to_csv(DATA / "pooled_results.csv", index=False, float_format="%.12g")
    pd.DataFrame([split]).to_csv(DATA / "structural_break.csv", index=False,
                                 float_format="%.12g")
    print(assets.loc[assets.model == "sign", ["asset", "beta", "t_beta", "R2", "DW"]]
          .round(5).to_string(index=False))
    print(combined[["model", "n", "beta", "cluster_t_beta", "cluster_p_beta", "R2"]]
          .round(6).to_string(index=False))
    print(f"Break at {split['late_start']} (return month): "
          f"early slope {split['early_beta']*10000:.2f} bp, "
          f"late slope {split['late_beta']*10000:.2f} bp, "
          f"change {split['change_beta']*10000:.2f} bp (p={split['change_p']:.4f}).")
    print(f"Joint intercept and slope test: F({split['joint_df_num']}, "
          f"{split['joint_df_denom']})={split['joint_F']:.3f}, p={split['joint_p']:.4f}")
    # A 10 percentage point rise is 0.10 in decimal return units.
    b = combined.set_index("model").loc["full_magnitude", "beta"]
    print(f"Full 12-month return: +10 percentage points predicts "
          f"{b * 0.10 * 10000:+.2f} bp in next month's return.")


if __name__ == "__main__":
    main()

