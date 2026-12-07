from types import SimpleNamespace as NS
import unittest
import torch
from .virtual_pd_dsv4_state import capture_request_state, restore_request_state


class StateTest(unittest.TestCase):
    def test_raw_and_online_c128_relocate_native_items(self):
        for online,width in [(False,128),(True,1)]:
            t=torch.arange(4*width,dtype=torch.int32).reshape(-1,1)
            state=NS(request_scoped=True,ratio=128,online=online,ring_size=width,kv_score_buffer=NS(kv_score=t))
            pool=NS(compress_state_pools=[None,state],request_state_transfer_indices=lambda slot,n:[slot],
                    get_request_state_buf_infos=lambda:([t.data_ptr()],[t.nbytes],[width*t.element_size()]))
            data=capture_request_state(pool,0,129)
            restore_request_state(pool,3,129,data)
            torch.testing.assert_close(t[:width],t[-width:])
            with self.assertRaises(ValueError):
                restore_request_state(pool,4,129,data)
