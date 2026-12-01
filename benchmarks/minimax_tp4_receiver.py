"""Derive the four-rank MiniMax file receiver from the pinned overlap overlay."""

from hashlib import sha256
from pathlib import Path


VARIANT = "b8-overlap-tp4"
STOCK = {
    False: {
        "file_handoff.py": "14f72e2919b575ec24e944883a044782b735a26dc58bc16087811355f6275749",
        "import_wave.py": "620f532d83a967296e347f12b81959c7112a30043f1758d6d1ac0495f799af32",
    },
    True: {
        "file_handoff.py": "be745e535a4d477643b1a2e810f35dffbaa0eb9ce5149342469ffa82abd6f3a5",
        "import_wave.py": "09dfdefa48366d9cd5fd494ba2120e5665f804bcdcaf67d6a0545ec602012612",
    },
}
PATCHED = {
    False: {"file_handoff.py": "b87d73aaaed6e089fcd3e2d6b149c744771338df7d52a80200f6d438b925f3f2", "import_wave.py": "782fda3dcc9acc01723958957cab738f33eee40f54ea246b674c9f5e2c9b8347"},
    True: {"file_handoff.py": "7c838c3556b4ae861b31b015b7df7f0e2da500f6c84e4f6cb1a8517b277cf056", "import_wave.py": "d9d64a76d78eff7cb49a84f46c2f3b81ed5013ffee2bca5b89a78ea8076c7467"},
}


def _replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"unexpected TP4 receiver anchor {old!r}")
    return source.replace(old, new)


def _patch_handoff(source, resident):
    source = _replace(source, b"and 0<=rank<8", b"and 0<=rank<4")
    source = _replace(source, b'src=f"rank-{rank//2}"', b'src=f"rank-{rank}"')
    source = _replace(source, b'mapping["worker_rank"]==rank//2', b'mapping["worker_rank"]==rank')
    if not resident:
        source = _replace(source, b'get_world_size(queue.gloo_group)==8,"requires TP8 group"',
                          b'get_world_size(queue.gloo_group)==4,"requires TP4 group"')
        source = _replace(source, b"votes=[None]*8", b"votes=[None]*4")
    return source


def _patch_wave(source):
    return _replace(
        source, b"        votes=[None]*8",
        b'        need(dist.get_world_size(s.disagg_decode_transfer_queue.gloo_group)==4,"requires TP4 wave group")\n'
        b"        votes=[None]*4",
    )


def apply_overlay(overlay, resident=False):
    """Patch a private overlay after its pinned overlap and optional resident setup."""
    overlay = Path(overlay)
    directory = overlay / "sglang/srt/disaggregation"
    if any(path.is_symlink() or not path.is_dir()
           for path in (overlay, overlay / "sglang", overlay / "sglang/srt", directory)):
        raise ValueError("expected a private MiniMax receiver overlay")
    edits = {}
    for name, transform in (("file_handoff.py", lambda source: _patch_handoff(source, resident)),
                            ("import_wave.py", _patch_wave)):
        file = directory / name
        if file.is_symlink() or not file.is_file():
            raise ValueError(f"expected a private MiniMax receiver file {name}")
        source = file.read_bytes()
        if sha256(source).hexdigest() != STOCK[resident][name]:
            raise ValueError(f"unrecognized MiniMax receiver source {name}")
        patched = transform(source)
        if sha256(patched).hexdigest() != PATCHED[resident][name]:
            raise ValueError(f"unexpected MiniMax TP4 receiver digest {name}")
        compile(patched, str(file), "exec")
        edits[file] = patched
    for file, patched in edits.items():
        file.write_bytes(patched)
    return dict(variant=VARIANT if not resident else "resident-tp4",
                source_sha256=STOCK[resident].copy(), patched_sha256=PATCHED[resident].copy())
