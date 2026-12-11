import numpy as np
import pandas as pd
from .data import boolean, nonnegative


def economic_concentration(d, scenarios):
    flags = sorted(c for c in d if c.startswith("cat_flag_"))
    b = d[flags].apply(boolean).dropna()
    rows = []
    for scenario in scenarios.scenario:
        cols = ["cat_flag_"+s for s in scenario.split(" + ")]
        exposed = b[cols].eq(1).any(axis=1)
        for name, col in [("employees","list_employee_count"),("estimated_revenue","list_annual_revenue_usd")]:
            weights = nonnegative(d[col]).reindex(b.index)
            valid = weights.notna()
            w = weights[valid]
            m = exposed[valid]
            total = w.sum()
            e = w[m]
            amount = e.sum()
            firm_share = m.mean()
            weighted_share = amount/total if total>0 else np.nan
            top = e.max() if len(e) else 0
            remaining_total = total-top
            remaining_share = (amount-top)/remaining_total if remaining_total>0 else np.nan
            remaining_n = len(w)-1 if len(e) else len(w)
            remaining_count = int(m.sum())-1 if len(e) else int(m.sum())
            remaining_firm_share = remaining_count/remaining_n if remaining_n>0 else np.nan
            hhi = ((e/amount)**2).sum() if amount>0 else np.nan
            rows.append({"scenario":scenario,"weight_basis":name,"eligible_firms":len(w),"weight_coverage":valid.mean(),"detected_firms":int(m.sum()),"firm_share":firm_share,"weighted_share":weighted_share,"concentration_multiplier":weighted_share/firm_share if firm_share>0 else np.nan,"largest_exposed_firm_weight_share":top/amount if amount>0 else np.nan,"within_exposed_weight_hhi":hhi,"effective_exposed_firms":1/hhi if hhi>0 else np.nan,"weighted_share_excluding_largest_exposed":remaining_share if len(e) else np.nan,"multiplier_excluding_largest_exposed":remaining_share/remaining_firm_share if len(e) and remaining_firm_share>0 else np.nan})
    return pd.DataFrame(rows)
