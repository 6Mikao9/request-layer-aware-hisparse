"""Synthetic CPU fixtures. Times below are milliseconds on one process clock."""
import copy
import pytest
from benchmarks.pd_closed_loop_summary import summarize,sweep


def row(id,lane,prev,a,ad,times,end):
    return dict(id=id,lane=lane,predecessor=prev,phase="measure",arrival=a,admission=ad,
                first_fresh=times[0],fresh_count=len(times),fresh_times=times,finish=end,status="length")


@pytest.fixture
def run():
    return dict(mode="closed_loop_virtual_pd",speculative=False,comparison_id="fixed-corpus-v1/TP2",
                run_id="arm-A-C2-0",arm="A",clock_domain="synthetic-monotonic",time_unit="ms",
                offered_c=2,decode_gpus=2,window=[5,25],
                sources={k:"synthetic fixture "+k for k in
                         ("arrival","admission","first_fresh","finish","fresh_tokens")},
                requests=[row("a",0,None,0,1,[2,5,8],8),row("b",1,None,1,2,[4,7],9),
                          row("c",0,"a",8,9,[10,12,14],15),row("d",1,"b",9,12,[15,22,25],26),
                          row("e",0,"c",15,16,[18,20,24],27)])


def test_post_wave_and_window(run):
    r=summarize(run,6,4)
    assert r["post_first_c"]["arrival_to_first_fresh"]=={"n":3,"mean_ms":11/3,"p99_ms":6}
    assert r["post_first_c"]["arrival_to_admission"]["p99_ms"]==3
    assert r["post_first_c"]["admission_to_first_fresh"]["p99_ms"]==3
    assert r["post_first_c"]["request_tpot"]["mean_ms"]==pytest.approx((2+5+3)/3)
    assert r["fresh_tokens_in_window"]==11
    assert r["output_tokens_per_second_per_d_gpu"]==275
    assert r["passes_dual_slo"]


def test_count_only_crossing_boundary_and_exact_span(run):
    req=run["requests"][-1]
    req["last_fresh"]=req.pop("fresh_times")[-1]
    assert summarize(run,10,10)["fresh_tokens_in_window"]==11
    req=run["requests"][0]
    req["last_fresh"]=req.pop("fresh_times")[-1]
    with pytest.raises(ValueError,match="crossing"):
        summarize(run,10,10)


def test_no_single_wave_and_no_synthetic_replenishment(run):
    x=copy.deepcopy(run)
    x["requests"]=x["requests"][:2]
    with pytest.raises(ValueError,match="single wave"):
        summarize(x,10,10)
    run["requests"][2]["predecessor"]=None
    with pytest.raises(ValueError,match="replenishment"):
        summarize(run,10,10)


def test_failure_denominators_and_measured_sweep(run):
    failed=copy.deepcopy(run)
    failed["run_id"]="repeat"
    failed["requests"][2]["status"]="error"
    out=sweep([run,failed],6,4)
    assert out["arms"]["A"]["max_observed_passing_c"] is None
    assert out["runs"][1]["failed_fresh_tokens_in_window"]==3
    assert not out["runs"][1]["passes_dual_slo"]
    assert sweep([run],6,4)["arms"]["A"]==dict(tested_c=[2],passing_c=[2],max_observed_passing_c=2,
                                                highest_tested_passes=True)


def test_clock_provenance_and_warmup(run):
    run["requests"][0]["phase"]="warmup"
    with pytest.raises(ValueError,match="warmup"):
        summarize(run,6,4)
    run["sources"]["admission"]=""
    with pytest.raises(ValueError,match="source"):
        summarize(run,6,4)

def test_draining_lane_cannot_certify_slo(run):
    run["window"][1]=27
    proof=summarize(run,100,100)
    assert not proof["all_offered_lanes_span_window"] and not proof["passes_dual_slo"]


def test_lower_observed_c_passes_higher_fails(run):
    low=copy.deepcopy(run)
    low.update(run_id="A-C1",offered_c=1)
    low["requests"]=[r for r in low["requests"] if r["lane"]==0]
    result=sweep([low,run],4,5)
    assert result["arms"]["A"]==dict(tested_c=[1,2],passing_c=[1],max_observed_passing_c=1,
                                     highest_tested_passes=False)
