import json
from pathlib import Path
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from src.data import boolean, measurement_masks, valid_endpoint_count, engineer, DIRECT
from src.risk import accumulation, cross_lens
from src.anomaly import score

CFG = json.loads((Path(__file__).resolve().parents[1]/"config.json").read_text())


def test_boolean_preserves_unknown():
    a = boolean(pd.Series(["t","f",None]))
    assert a.iloc[0] == 1 and a.iloc[1] == 0 and pd.isna(a.iloc[2])


def test_invalid_scan_and_count():
    d = pd.DataFrame({"threat_scanned_at":["2026-08-27",None,"2026-08-27"],"total_endpoints_scanned":[3,3,3],"endpoint_count":[3,3,3],"privacy_status":["complete","failed","complete"],"privacy_pages_scanned":[2,0,1],"smb_exposed_count":[0,1,4]})
    scan, privacy = measurement_masks(d)
    assert scan.tolist() == [True,False,True]
    assert privacy.tolist() == [True,False,True]
    valid = valid_endpoint_count(d,"smb_exposed_count",scan)
    assert valid.iloc[0] == 0 and valid.iloc[1:].isna().all()


def test_joint_exposure_no_double_count():
    d = pd.DataFrame({"cat_flag_a":["t","t","f","f"],"cat_flag_b":["t","f","t","f"],"list_employee_count":[10,20,30,40],"list_annual_revenue_usd":[100,200,300,400],"lens_cve":[10,30,60,90],"lens_cat":[80,70,30,20],"lens_severity":[80,20,60,90]},index=list("abcd"))
    f,_,s,_,_,_ = accumulation(d,CFG)
    joint = s[s.scenario_size.eq(2)].iloc[0]
    assert joint.detected_firms == 3 and joint.firm_share == .75
    assert np.isclose(joint.employee_share,.6)
    assert f.loc["a","shared_firm_count"] == 2
    assert pd.isna(f.loc["d","technology_overlap_score"])


def test_missing_lens_is_not_zero():
    rng = np.random.default_rng(7)
    d = pd.DataFrame(rng.uniform(0,100,(50,3)),columns=["lens_cve","lens_cat","lens_severity"])
    d.loc[0,"lens_cve"] = np.nan
    f,*_ = cross_lens(d,{**CFG,"permutations":19})
    assert f.loc[0].isna().all()


def test_anomaly_deterministic():
    rng = np.random.default_rng(9)
    x = pd.DataFrame(rng.normal(size=(100,len(DIRECT))),columns=DIRECT)
    x[DIRECT[-2:]] = (x[DIRECT[-2:]]>1).astype(float)
    cfg = {**CFG,"isolation_trees":30}
    a = score(x,cfg,42)
    b = score(x,cfg,42)
    assert_frame_equal(a,b)
    assert a.anomaly_score.between(0,100).all()
    assert a.anomaly_flag.sum()>=10


def test_economic_concentration_largest_removed():
    from src.economic_concentration import economic_concentration
    d = pd.DataFrame({"cat_flag_a":["t","t","f"],"list_employee_count":[60,20,20],"list_annual_revenue_usd":[60,20,20]})
    r = economic_concentration(d,pd.DataFrame({"scenario":["a"]})).iloc[0]
    assert np.isclose(r.concentration_multiplier,1.2)
    assert np.isclose(r.weighted_share_excluding_largest_exposed,.5)
    assert np.isclose(r.multiplier_excluding_largest_exposed,1)
    assert np.isclose(r.within_exposed_weight_hhi,.625)


def test_shared_peer_employee_share_excludes_self():
    from src.feature_selection import shared_employee_exposure
    d = pd.DataFrame({"cat_flag_a":["t","t","f"],"list_employee_count":[60,20,20]})
    s = shared_employee_exposure(d)
    assert np.allclose(s,[.5,.75,0])


def test_ablation_uses_fixed_cohort_and_neighbors():
    from src.explainability import explain_and_ablate
    rng = np.random.default_rng(1)
    x = pd.DataFrame(rng.normal(size=(60,len(DIRECT))),columns=DIRECT)
    x[DIRECT[-2:]] = (x[DIRECT[-2:]]>1).astype(float)
    cfg = {**CFG,"isolation_trees":10}
    original = score(x,cfg,cfg["seed"])
    detail,summary,ablation = explain_and_ablate(x,original,cfg)
    assert ablation.n.eq(len(x)).all()
    assert ablation.iloc[1:].lof_neighbors.nunique()==1
    assert detail.groupby("organization_id").size().eq(len(DIRECT)).all()
    assert len(detail)==original.anomaly_flag.sum()*len(DIRECT)
    assert summary.top_positive_driver_count.sum()<=original.anomaly_flag.sum()


def test_feature_screening_duplicate_excluded():
    from src.feature_selection import screen_features
    rng = np.random.default_rng(8)
    d = pd.DataFrame(rng.uniform(0,100,(60,3)),columns=["lens_cve","lens_severity","lens_cat"])
    a = rng.uniform(0,1,60)
    enriched = pd.DataFrame({"shared_firm_count":a,"shared_peer_share":a,"shared_peer_employee_share":a,"scan_coverage":1})
    table,selected = screen_features(d,enriched,CFG)
    assert table.set_index("feature").loc["shared_peer_share","decision"]=="exclude"
    assert list(selected)==["shared_peer_employee_share"]
