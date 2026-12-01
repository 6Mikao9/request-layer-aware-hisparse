"""Release each r29 external-KV request after its own TP8 readback for closed-loop D.

Use the ordinary r29 import worker setup, including its worker registration and
VLLM_HMA_SSD_WAVE containing the complete frozen pool of independent captures.
Configure kv_connector=MiniMaxSSDWaveConnector and
kv_connector_module_path=benchmarks.vllm_hma_closed_loop_connector. The capture
pool may exceed max_num_seqs. Request bodies contain prompt IDs plus the P
boundary token. One capture belongs to exactly one request for the run.
"""

from benchmarks.vllm_hma_wave_connector import (
    KVConnectorTransferResults,
    MiniMaxSSDWaveConnector as WaveConnector,
)
from benchmarks.vllm_hma_producer import ids_hash


# The frozen r29 scheduler host-import capability guard checks this configured name.
# Its custom connector module path selects the independent-release implementation.
class MiniMaxSSDWaveConnector(WaveConnector):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.capture_owners = {}
        self.announced = set()

    def get_num_new_matched_tokens(self, request, num_computed_tokens):
        key = ids_hash(request.prompt_token_ids[:-1])
        owner = self.capture_owners.get(key)
        if owner is not None and owner != request.request_id:
            raise ValueError("closed-loop run reused a prefill capture")
        result = super().get_num_new_matched_tokens(request, num_computed_tokens)
        self.capture_owners[key] = request.request_id
        return result

    def get_transfer_results(self, finished_req_ids):
        result = KVConnectorTransferResults()
        # The inherited worker marks ready only after both native transfer passes
        # complete and every rank reports success. A write/readback failure poisons
        # outstanding imports in that worker. Previously announced requests may
        # already have finished and their blocks may have been returned.
        if self.failed:
            result.failed_recving.update(self.failed - self.announced)
            self.announced.update(result.failed_recving)
            self.failed.clear()
        else:
            result.finished_recving.update(self.ready - self.announced)
            self.announced.update(result.finished_recving)
            self.ready.clear()
        return result
