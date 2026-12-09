"""A plain-English summary of the results, written by rules (no AI service or API key)."""
from __future__ import annotations

import pandas as pd


def _pct(a: float, b: float) -> str:
    return f"{abs(1 - a / b) * 100:.0f}%"


def summarize(holdout: pd.DataFrame, board: pd.DataFrame | None, benchmark: str | None,
              members: list[str], ensemble: str, coverage: dict, residual_tests: dict,
              horizon: int, is_stock: bool) -> list[str]:
    """Bullet points that explain the comparison the way an analyst would."""
    out = []
    best = holdout.iloc[0]
    out.append(f"**{best['Model']}** had the lowest error on the {horizon}-period holdout "
               f"(RMSE {best['RMSE']:,.2f}, average miss {best['MAPE (%)']:.1f}%).")

    if benchmark and benchmark in set(holdout["Model"]):
        bench = holdout.loc[holdout["Model"] == benchmark, "RMSE"].iloc[0]
        beat = holdout[(holdout["RMSE"] < bench) & (holdout["Model"] != benchmark)]["Model"].tolist()
        if best["Model"] == benchmark:
            out.append(f"No model beat the **{benchmark}** benchmark. "
                       + ("For stock prices that's the classic random-walk result: past prices carry "
                          "little information about future moves." if is_stock else
                          "The extra complexity isn't paying off on this series; try other settings or more data."))
        else:
            out.append(f"{len(beat)} of {len(holdout) - 1} models beat the {benchmark} benchmark; "
                       f"the best is {_pct(best['RMSE'], bench)} more accurate.")

    if board is not None and len(board):
        bt_best = board.iloc[0]["Model"]
        if bt_best == best["Model"]:
            out.append(f"The back-test agrees: **{bt_best}** also ranked first across the earlier windows, "
                       "so its win is unlikely to be luck.")
        else:
            out.append(f"The back-test ranked **{bt_best}** first, but the holdout favours **{best['Model']}**. "
                       "Rankings that change between periods mean the top models are close; "
                       "don't read too much into a single test.")
        spread = board.set_index("Model")["RMSE spread (sd)"].dropna()
        if len(spread):
            steady = (spread / board.set_index("Model")["RMSE"]).idxmin()
            out.append(f"The most consistent model across windows was **{steady}** (smallest spread in RMSE).")

    if members and ensemble in set(holdout["Model"]):
        ens = holdout.loc[holdout["Model"] == ensemble, "RMSE"].iloc[0]
        best_member = holdout[holdout["Model"].isin(members)]["RMSE"].min()
        if ens <= best_member:
            out.append(f"Averaging the top three ({', '.join(members)}) beat each of them on its own: "
                       "their errors partly cancel out.")
        else:
            out.append(f"The ensemble of {', '.join(members)} did not beat its best member here, "
                       "but it is usually the safer bet when the ranking keeps changing.")

    cov = coverage.get(best["Model"])
    if cov is not None:
        c80, c95 = cov
        if c95 < 80 or c80 < 60:
            verdict = "**too narrow**: the model is more confident than it should be"
        elif c80 > 95:
            verdict = "**a little wide** (cautious), which is the safer mistake"
        else:
            verdict = "**about right**"
        out.append(f"For {best['Model']}, {c80:.0f}% of actual values fell inside the 80% band and {c95:.0f}% "
                   f"inside the 95% band, so its bands look {verdict}. With only {horizon} test points, "
                   "treat this as a rough check.")

    lb = residual_tests.get(best["Model"])
    if lb:
        out.append("Its residuals look like random noise (Ljung-Box), so little pattern is left to model."
                   if lb["white_noise"] else
                   "Its residuals still show a pattern (Ljung-Box), so a better model may exist: see the Diagnostics tab.")
    return out
