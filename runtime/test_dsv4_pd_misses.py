import json
from types import SimpleNamespace as NS

import torch
from runtime.dsv4_pd_misses import _install


def test_diagnostic_keeps_raw_denominator_and_masks_graph_padding(
    tmp_path, monkeypatch
):
    class Coordinator:
        def __init__(self):
            self.is_dsv4_hisparse = True
            self.enable_prefetch = self.skip_io = False
            self.req_device_buffer_tokens = torch.zeros(1, 2, 4)
            self.num_real_reqs = torch.tensor([1])
            self.spec_swap = NS(miss_plan_capacity=3)

        def swap_in_selected_pages(self, reqs, lens, selected, layer):
            masked = selected.clone()
            masked[0, 1] = -1
            return hc.load_cache_to_device_buffer_dsv4_mla(
                top_k_tokens=masked, num_real_reqs=self.num_real_reqs
            )

    def native(**kwargs):
        assert kwargs["miss_src"].shape == (2, 3)
        kwargs["miss_count"][:] = torch.tensor([1, 98])
        return 1

    class Scheduler:
        forward_ct = 3

        def run_batch(self, batch):
            coord.swap_in_selected_pages(
                torch.tensor([0, 1]),
                torch.tensor([6, 6]),
                torch.tensor([[0, 2, 7], [3, 4, 5]]),
                0,
            )
            return NS(can_run_cuda_graph=True)

    hc = NS(
        HiSparseCoordinator=Coordinator, load_cache_to_device_buffer_dsv4_mla=native
    )
    _install(tmp_path, hc, Scheduler, lambda: NS(tp_rank=3))
    coord = Coordinator()
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    Scheduler().run_batch(NS(forward_mode=NS(is_decode=lambda: True), reqs=[1]))
    record = json.loads(next(tmp_path.glob("*.jsonl")).read_text())
    assert record["c4_pool_selected_misses"] == [[2, 1]]
    assert record["rank"] == 3 and record["batch"] == 1
