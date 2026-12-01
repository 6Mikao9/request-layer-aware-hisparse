import json

import pytest

from benchmarks.minimax_arrival_latency import aggregate
from benchmarks.minimax_arrival_steady import NS, SCHEMA


def test_measured_cohort_denominators_and_strict_tpot():
    def request(schedule, *, sent=None, received=None, done=None, failed=None, events=()):
        raw = dict(scheduled_ns=schedule * NS, sent_ns=None if sent is None else sent * NS,
                   received_ns=None if received is None else received * NS,
                   completed_ns=None if done is None else done * NS,
                   successful=done is not None, events=[[t * NS, n] for t, n in events],
                   transport_rid="confidential-rid", source_rid="confidential-source")
        if failed is not None:
            raw["failed_ns"] = failed * NS
        return raw

    exact = [(13, 31), (14, 32), (20, 287), (22, 288)]
    rows = [
        request(9, sent=10, received=11, done=27, events=[*exact, (26, 512)]),
        request(11, sent=12, received=13, done=35, events=[*exact, (34, 512)]),
        request(12, sent=12, received=13, done=36, events=[(13, 34), *exact[2:], (35, 512)]),
        request(14, sent=15, received=16, done=36,
                events=[(16, 31), (17, 32), (29, 287), (30, 288), (35, 512)]),
        request(15, sent=16, received=17, failed=24, events=[(18, 1)]),
        request(16, sent=17, received=18, events=[(20, 31), (21, 32)]),
        request(17),
    ]
    trace = dict(schema=SCHEMA, arm="D", target_rps=1, decode_only=True,
                 boundary_tokens_excluded=True, decode_tokens_per_request=512,
                 offer=dict(start_ns=0, end_ns=30*NS), measured=dict(start_ns=10*NS, end_ns=30*NS),
                 effective_drain_deadline_ns=40*NS, requests=rows, samples=[])
    report = aggregate(trace)
    assert "confidential" not in json.dumps(report)
    assert report["outcomes"] == dict(completed=3, failed=1, unsent=1, right_censored=1)
    assert report["censor_followup"]["p50"] == 24000
    metrics = report["cohort_metrics"]
    assert metrics["schedule_to_dispatch"]["population"] == 6
    assert metrics["schedule_to_dispatch"]["observed"] == 5
    assert metrics["scheduler_receive_to_first_decode_delivery"]["observed"] == 5
    assert metrics["schedule_to_sse_completion"]["observed"] == 3
    assert metrics["schedule_to_sse_completion"]["p50"] == 24000
    tpot = metrics["client_decode_tpot_D32_D288"]
    assert tpot["observed"] == 1 and tpot["p50"] == pytest.approx(8000/256)
    assert tpot["unavailable_reasons"] == dict(endpoint_missing=3, endpoint_coalesced=1,
                                               endpoint_outside_window=1)
    assert report["completed_subset_metrics"]["client_decode_tpot_D32_D288"]["population"] == 3

    trace["effective_drain_deadline_ns"] = 34 * NS
    with pytest.raises(ValueError, match="beyond"):
        aggregate(trace)
