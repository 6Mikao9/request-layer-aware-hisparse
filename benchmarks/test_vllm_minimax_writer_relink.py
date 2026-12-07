import hashlib
import shlex

import pytest

from benchmarks import vllm_minimax_writer_relink as relink


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    source, build, output = tmp_path / "source", tmp_path / "source/build", tmp_path / "fresh"
    writer = source / "csrc/libtorch_stable" / relink.WRITER
    writer.parent.mkdir(parents=True)
    original = b"frozen writer"
    patch = b"changed writer"
    writer.write_bytes(original)
    monkeypatch.setattr(relink, "SOURCE_SHA256", hashlib.sha256(original).hexdigest())
    monkeypatch.setattr(relink, "patch_source", lambda raw: patch if raw == original else pytest.fail("bad source"))
    monkeypatch.setattr(relink, "PATCH_SHA256", hashlib.sha256(patch).hexdigest())
    obj = "CMakeFiles/_C_stable_libtorch.dir/" + relink.WRITER + ".o"
    (build / obj).parent.mkdir(parents=True)
    (build / obj).write_bytes(b"writer object")
    (build / "other.o").write_bytes(b"other object")
    (source / "vllm").mkdir()
    for dest in (build / relink.EXTENSION, source / "vllm" / relink.EXTENSION):
        dest.write_bytes(b"old extension")
    monkeypatch.setattr(relink, "OLD_SO_SHA256", hashlib.sha256(b"old extension").hexdigest())
    compile_command = (f"/usr/local/cuda/bin/nvcc -I {shlex.quote(str(source / 'csrc'))} "
                       "-gencode arch=compute_80,code=sm_80 "
                       f"-MD -MT {obj} -MF {obj}.d -x cu -c {shlex.quote(str(writer))} -o {obj}")
    link_command = (f": && /usr/bin/c++ -shared -Wl,--dependency-file=CMakeFiles/link.d "
                    f"-o {relink.EXTENSION} {obj} other.o "
                    '-Wl,--no-as-needed,"/usr/local/lib/torch/libtorch_cpu.so" -Wl,--as-needed && :')
    return compile_command + "\n" + link_command, source, build, output


def test_rewrites_only_the_single_writer_and_link_outputs(inputs):
    _, source, build, output = inputs
    patch, plan = relink.prepare(*inputs)
    assert patch == b"changed writer" and not output.exists()
    compile_args, link_args = plan["compile_argv"], plan["link_argv"]
    assert compile_args[compile_args.index("-c")+1] == str(output / "csrc/libtorch_stable" / relink.WRITER)
    assert compile_args.count("-I") == 1
    assert compile_args[compile_args.index("-I")+1] == str(source / "csrc")
    assert compile_args[compile_args.index("-MF")+1] == str(output / (relink.WRITER + ".o.d"))
    assert compile_args[compile_args.index("-MT")+1] == str(output / (relink.WRITER + ".o"))
    assert str(output / (relink.WRITER + ".o")) in link_args and "other.o" in link_args
    assert str(output / relink.EXTENSION) in link_args
    assert "-Wl,--dependency-file=" + str(output / "link.d") in link_args
    assert (build / relink.EXTENSION).read_bytes() == b"old extension"


def test_staging_keeps_distinct_local_headers(inputs):
    _, source, _, output = inputs
    csrc = source / "csrc"
    (csrc / "torch_utils.h").write_bytes(b"legacy")
    (csrc / "libtorch_stable/torch_utils.h").write_bytes(b"stable")
    output.mkdir()
    patch, _ = relink.prepare(*inputs[:3], output / "staged")
    hashes = relink.copy_csrc(csrc, output / "csrc", patch)
    assert (output / "csrc/torch_utils.h").read_bytes() == b"legacy"
    assert (output / "csrc/libtorch_stable/torch_utils.h").read_bytes() == b"stable"
    assert hashes["libtorch_stable/" + relink.WRITER] == relink.PATCH_SHA256
    assert (csrc / "libtorch_stable" / relink.WRITER).read_bytes() == b"frozen writer"


@pytest.mark.parametrize("edit,error", [
    (lambda txt: txt + "\n" + txt.splitlines()[0], "exactly one"),
    (lambda txt: txt.replace("code=sm_80", "code=sm_75"), "SM80"),
    (lambda txt: txt.replace("other.o", "@other.o"), "response"),
    (lambda txt: txt.replace("other.o", "other.o -Wl,--as-needed,-Map,old.map"), "forwarded"),
    (lambda txt: txt.replace("&& :", "&& touch unexpected"), "shell"),
])
def test_rejects_unsupported_ninja_shapes(inputs, edit, error):
    commands, source, build, output = inputs
    with pytest.raises(ValueError, match=error):
        relink.prepare(edit(commands), source, build, output)


def test_rejects_old_binary_drift_and_source_tree_output(inputs):
    commands, source, build, _ = inputs
    with pytest.raises(ValueError, match="new directory"):
        relink.prepare(commands, source, build, source / "replacement")
    (source / "vllm" / relink.EXTENSION).write_bytes(b"already replaced")
    with pytest.raises(ValueError, match="Marlin extension"):
        relink.prepare(*inputs)
