"""CPU check using decorator and method definitions extracted from the pinned checkout."""
import ast
import functools
import os
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

from runtime import elastic_device as elastic


def definitions(path, module, keep):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    tree.body = [node for node in tree.body if keep(node)]
    import __future__
    exec(compile(tree, str(path), "exec", flags=__future__.annotations.compiler_flag), module.__dict__)


@unittest.skipUnless(os.getenv("SGLANG_PACKAGE"), "requires pinned source tree")
class NativeSchedulerInstall(unittest.TestCase):
    def test_install_and_reject_foreign_wrappers(self):
        root = Path(os.environ["SGLANG_PACKAGE"])
        m = types.ModuleType("pinned_metrics_fixture")
        m.wraps = functools.wraps
        stage = "get_next_batch_to_run"
        m.SCHEDULER_STAGE_GET_NEXT_BATCH = stage
        m._SCHEDULER_STAGE_CATEGORY_SET = {stage}
        m.cast = lambda _, value: value
        m._F = object
        definitions(root/"srt/utils/nvtx_utils.py", m, lambda n: getattr(n,"name",None)=="profile_method")
        m.scheduler_nvtx_method = functools.partial(m.profile_method, nvtx_enabled=False)
        definitions(root/"srt/observability/scheduler_stage_metrics.py", m,
                    lambda n: getattr(n,"name",None)=="scheduler_stage_method")
        for path, classname, name in [
            ("srt/managers/scheduler.py", "Scheduler", stage),
            ("srt/disaggregation/decode.py", "SchedulerDisaggregationDecodeMixin", "get_next_disagg_decode_batch_to_run"),
        ]:
            def keep(node):
                if getattr(node,"name",None) != classname:
                    return False
                node.bases = []
                node.body = [f for f in node.body if getattr(f,"name",None)==name]
                return True
            owner_module = types.ModuleType(classname)
            owner_module.__file__ = str(root/path)
            owner_module.scheduler_stage_method = m.scheduler_stage_method
            owner_module.SCHEDULER_STAGE_GET_NEXT_BATCH = stage
            with patch.dict(sys.modules,{classname:owner_module}):
                definitions(root/path, owner_module, keep)
                owner = getattr(owner_module, classname)
                current = getattr(owner, name)
                allowed = elastic._native_scheduler_wrapper(owner, name, m)
                self.assertIs(allowed, current)
                state = dict(patched=[])
                self.assertIs(elastic._patch(state, owner, name, lambda *a:None, native_wrapper=allowed), current)
                self.assertIsNone(elastic._native_scheduler_wrapper(owner, name, m))
                with self.assertRaisesRegex(RuntimeError, "Another hook"):
                    elastic._patch(state, owner, name, lambda *a:None)
