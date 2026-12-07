"""Audit placement inside a clean timing window from existing CPU Graph receipts."""

from benchmarks.minimax_steady_window import DECODE_OUTPUT, validate_window


def summarize(ranks, warm, steps, batch):
    validate_window(warm, steps)
    first, last = warm + 1, warm + steps
    decoded, reports = [], []
    for rank, row in enumerate(ranks):
        trace = row["transition_trace"]
        if (row["rank"] != rank or row["actual_batch"] != batch or row["decode_steps"] != DECODE_OUTPUT
                or row["full_graph_ordinals"] != list(range(1, DECODE_OUTPUT + 1))
                or trace["complete_through"] != DECODE_OUTPUT):
            raise ValueError("incomplete rank/batch/Graph residency coverage")
        states = [trace["first_decode"], *trace["committed"]]
        ordinals = [s["ordinal"] for s in states]
        if (ordinals != sorted(set(ordinals)) or ordinals[0] != 1
                or any(type(n) is not int or not 1 <= n <= DECODE_OUTPUT for n in ordinals)):
            raise ValueError("invalid committed residency order")
        for state in states:
            layers = state["offloaded_layers"]
            if (state["total_units"] != 60 or len(set(layers)) != len(layers)
                    or any(type(n) is not int or not 0 <= n < 60 for n in layers)
                    or state["offloaded_units"] != len(layers)
                    or type(state["level"]) is not int or state["level"] < 0
                    or type(state["fill_pending"]) is not bool):
                raise ValueError("invalid residency state")
        fills = row["fill_changes"]
        fill_ordinals = [s["ordinal"] for s in fills]
        if (fill_ordinals != sorted(set(fill_ordinals))
                or any(type(n) is not int or not 2 <= n <= DECODE_OUTPUT for n in fill_ordinals)
                or any(type(s["fill_pending"]) is not bool for s in fills)):
            raise ValueError("invalid fill transition order")
        commits, changes = {s["ordinal"]: s for s in states}, {s["ordinal"]: s["fill_pending"] for s in fills}
        state, filling = states[0], states[0]["fill_pending"]
        window, pending = [], []
        for ordinal in range(1, DECODE_OUTPUT + 1):
            state = commits.get(ordinal, state)
            if ordinal in changes:
                if changes[ordinal] == filling:
                    raise ValueError("redundant fill transition")
                filling = changes[ordinal]
            if ordinal in commits and state["fill_pending"] != filling:
                raise ValueError("committed state and fill trace disagree")
            if first <= ordinal <= last:
                window.append((state["level"], tuple(sorted(state["offloaded_layers"]))))
                if filling:
                    pending.append(ordinal)
        decoded.append(window)
        distinct = sorted(set(window))
        reports.append(dict(rank=rank, states=[dict(level=level, offloaded_layers=list(layers))
                                               for level, layers in distinct],
                            committed_change_ordinals=[n for n in ordinals[1:] if first <= n <= last],
                            fill_pending_ordinals=pending,
                            lookahead_boundary_changed=(last + 1 in ordinals[1:] or last + 1 in fill_ordinals),
                            placement_constant=len(distinct) == 1))
    if not ranks:
        raise ValueError("missing residency ranks")
    agreed = all(window == decoded[0] for window in decoded)
    stable = agreed and all(r["placement_constant"] and not r["fill_pending_ordinals"]
                           and not r["committed_change_ordinals"] for r in reports)
    return dict(ordinals=[first, last], actual_batch=batch, ranks=reports,
                rank_placement_agreement=agreed, unchanged_placement_no_fill=stable,
                lookahead_boundary_management_possible=any(r["lookahead_boundary_changed"] for r in reports),
                all_resident=all(not layers for window in decoded for _, layers in window),
                scope="Placement evidence only; timing stationarity and management exclusion need separate checks.")
