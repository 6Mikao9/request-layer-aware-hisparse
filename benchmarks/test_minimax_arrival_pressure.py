import pytest

from benchmarks.minimax_arrival_pressure import NS, summarize_pressure


def measured(*, transitions=(), end_transition=False, queues=False, resident=False):
    streams = {}
    mixed = [0] * 24 + [1] * 36
    t0 = [1] * 60
    for rank in range(8):
        def row(event, tick, **fields):
            return dict(event=event, rank=rank, time_ns=tick * NS // 2, **fields)

        events = [row("layer_state", 0, layers=t0 if resident else mixed)]
        for tick, mask in transitions:
            events.append(row("layer_state", tick, layers=mask))
        if end_transition and rank == 7:
            events.append(row("layer_state", 13, layers=t0))
        for tick in range(1, 15):
            events.append(row("decode_histogram", tick, rows=[[7, 8, True, False, 3]]))
            if rank == 0:
                count = 0 if resident else 24
                for transition, mask in transitions:
                    if transition <= tick:
                        count = mask.count(0)
                events.append(row("sample", tick, active=10, server_queued=tick if queues else 0,
                                  level=count, offloaded_layers=count))
        streams[rank] = sorted(events, key=lambda event: event["time_ns"])
    return streams


def summarize(events, *, stable=True, reasons=()):
    return summarize_pressure(events, start_ns=2 * NS, stop_ns=6 * NS + NS // 4,
                              throughput_point=dict(stable=stable, reasons=reasons))


def test_measured_mixed_pressure_and_actual_batch_not_scheduler_active():
    row = summarize(measured())
    assert row["selection_pressure_eligible"]
    assert row["mixed_fraction"] == row["active_mixed_fraction"] == 1
    assert row["offload_seconds_by_layer_count"] == {24: 4.25}
    assert row["scheduler_active_range"] == [10, 10]
    assert row["actual_batch_by_rank"][7]["actual_batch_steps"] == {7: 24}


def test_warmup_pressure_with_measured_t0_is_not_eligible():
    row = summarize(measured(transitions=[(2, [1] * 60)]))
    assert row["stable_layer_state"]
    assert row["offload_seconds_by_layer_count"] == {0: 4.25}
    assert not row["selection_pressure_eligible"]


@pytest.mark.parametrize(("options", "reason"), [
    (dict(transitions=[(11, [1] * 60)]), "measured_layer_transition"),
    (dict(end_transition=True), "end_boundary_layer_transition_uncertain"),
])
def test_transition_disqualifies_even_when_most_time_is_mixed(options, reason):
    row = summarize(measured(**options))
    assert row["mixed_fraction"] > 0.8
    assert not row["stable_layer_state"]
    assert reason in row["reasons"]
    assert not row["selection_pressure_eligible"]


def test_overload_and_missing_rank_evidence_are_not_eligible():
    fixture = measured(queues=True)
    row = summarize(fixture, stable=False, reasons=["overload_queue_growth"])
    assert row["queue_growth_overload"]
    assert not row["selection_pressure_eligible"]
    fixture[7] = []
    row = summarize(fixture)
    assert "missing_rank_layer_state" in row["reasons"]
    assert not row["selection_pressure_eligible"]
