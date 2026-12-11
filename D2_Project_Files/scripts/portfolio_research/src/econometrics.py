import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from .data import measurement_masks, nonnegative


def run_models(d, f, audit):
    base = f[["log_estimated_employees", "log_domain_age", "digital_presence"]]
    scan, privacy = measurement_masks(d)
    models = [("privacy_not_complete", 1-audit.privacy_complete, "binomial", None), ("waf_not_detected", f.waf_not_detected, "binomial", None), ("dmarc_absent_flag", f.dmarc_absent_flag, "binomial", None), ("medium_findings", nonnegative(d.misconfiguration_medium).where(scan), "poisson", np.log(nonnegative(d.total_endpoints_scanned).where(scan)))]
    rows, diagnostics = [], []
    for label, y, family, offset in models:
        for spec, cols in [("primary",list(base.columns)), ("without_digital_presence",list(base.columns[:2]))]:
            data = base[cols].assign(outcome=y)
            if offset is not None:
                data = data.assign(offset=offset)
            data = data.replace([np.inf,-np.inf],np.nan).dropna()
            event = int(data.outcome.gt(0).sum())
            meta = {"model":label,"specification":spec,"family":family,"n":len(data),"positive_outcomes":event}
            if len(data)<50 or event<15 or (family=="binomial" and len(data)-event<15):
                diagnostics.append({**meta,"status":"insufficient_data"})
                continue
            X = sm.add_constant(data[cols],has_constant="add")
            if np.linalg.matrix_rank(X)<X.shape[1]:
                diagnostics.append({**meta,"status":"rank_deficient"})
                continue
            fam = sm.families.Binomial() if family=="binomial" else sm.families.Poisson()
            try:
                model = sm.GLM(data.outcome,X,family=fam,offset=data.offset if offset is not None else None).fit(cov_type="HC3")
                if not model.converged or not np.isfinite(model.bse).all():
                    diagnostics.append({**meta,"status":"nonconverged_or_invalid_se"})
                    continue
                ci = model.conf_int()
                diagnostics.append({**meta,"status":"ok","pearson_dispersion":model.pearson_chi2/model.df_resid,"aic":model.aic,"condition_number":np.linalg.cond(X)})
                for term in model.params.index:
                    rows.append({**meta,"term":term,"coefficient":model.params[term],"robust_se":model.bse[term],"p_value":model.pvalues[term],"ci_low":ci.loc[term,0],"ci_high":ci.loc[term,1],"odds_or_rate_ratio":np.exp(model.params[term]),"ratio_ci_low":np.exp(ci.loc[term,0]),"ratio_ci_high":np.exp(ci.loc[term,1])})
            except (ValueError, np.linalg.LinAlgError, FloatingPointError) as e:
                diagnostics.append({**meta,"status":type(e).__name__})
    data = base.assign(outcome=nonnegative(d.misconfiguration_medium).where(scan), offset=np.log(nonnegative(d.total_endpoints_scanned).where(scan))).replace([np.inf,-np.inf],np.nan).dropna()
    if len(data)>=50 and data.outcome.gt(0).sum()>=15:
        X = sm.add_constant(data[list(base.columns)],has_constant="add")
        meta = {"model":"medium_findings","specification":"negative_binomial_sensitivity","family":"negative_binomial","n":len(data),"positive_outcomes":int(data.outcome.gt(0).sum())}
        try:
            poisson = sm.GLM(data.outcome,X,family=sm.families.Poisson(),offset=data.offset).fit()
            mu = poisson.fittedvalues
            alpha = max(float(((data.outcome-mu)**2-data.outcome).sum()/(mu**2).sum()),1e-8)
            model = sm.GLM(data.outcome,X,family=sm.families.NegativeBinomial(alpha=alpha),offset=data.offset).fit(cov_type="HC3")
            if not model.converged or not np.isfinite(model.bse).all():
                diagnostics.append({**meta,"status":"nonconverged_or_invalid_se"})
            else:
                ci = model.conf_int()
                diagnostics.append({**meta,"status":"ok","pearson_dispersion":model.pearson_chi2/model.df_resid,"aic":model.aic,"condition_number":np.linalg.cond(X),"nb_alpha_moment_estimate":alpha})
                for term in model.params.index:
                    rows.append({**meta,"term":term,"coefficient":model.params[term],"robust_se":model.bse[term],"p_value":model.pvalues[term],"ci_low":ci.loc[term,0],"ci_high":ci.loc[term,1],"odds_or_rate_ratio":np.exp(model.params[term]),"ratio_ci_low":np.exp(ci.loc[term,0]),"ratio_ci_high":np.exp(ci.loc[term,1])})
        except (ValueError, np.linalg.LinAlgError, FloatingPointError) as e:
            diagnostics.append({**meta,"status":type(e).__name__})
    result = pd.DataFrame(rows)
    if not result.empty:
        result["p_fdr_primary_slopes"] = np.nan
        mask = result.specification.eq("primary") & result.term.ne("const") & result.p_value.notna()
        if mask.any():
            result.loc[mask,"p_fdr_primary_slopes"] = multipletests(result.loc[mask,"p_value"],method="fdr_bh")[1]
    return result,pd.DataFrame(diagnostics)
