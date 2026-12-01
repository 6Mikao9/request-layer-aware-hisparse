"""Plan a private, single-object replacement in the pinned MiniMax extension."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess

from benchmarks.vllm_minimax_index_stride_fix import SOURCE_SHA256, patch_source


WRITER = "fused_minimax_m3_qknorm_rope_kv_insert_kernel.cu"
EXTENSION = "_C_stable_libtorch.abi3.so"
OLD_SO_SHA256 = "45e7c09451712a7a2dc3c732184c6cdc6588c0ee73dc776b52c181dad16429be"
PATCH_SHA256 = "cd2b9d9985ac17a062b24ade10b2542b5f156dd783dfeefe39e8806ce22b806d"


def _words(line):
    lexer = shlex.shlex(line, posix=True, punctuation_chars=";&|<>")
    lexer.whitespace_split = True
    lexer.commenters = ""
    words = list(lexer)
    if words[:2] == [":", "&&"] and words[-2:] == ["&&", ":"]:
        words = words[2:-2]
    if any(w in ("&&", ";", "|", "||", "&", ">", "<", ">>", "2>") or
           any(c in w for c in ("\n", "\r", "`", "$(")) or w.startswith("@") for w in words):
        raise ValueError("unexpected Ninja shell syntax or response file")
    return words


def _option(argv, flag, *, required=True):
    matches = [i for i, arg in enumerate(argv) if arg == flag]
    if not matches and not required:
        return None
    if len(matches) != 1 or matches[0] + 1 == len(argv) or argv[matches[0]+1].startswith("-"):
        raise ValueError(f"expected exactly one {flag} operand")
    return matches[0] + 1


def _sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _within(path, root):
    if not path.is_relative_to(root):
        raise ValueError("Ninja input/output escapes its pinned tree")
    return path


def copy_csrc(source, destination, patched):
    """Preserve local quoted includes and verify the complete copied tree."""
    if source.is_symlink():
        raise ValueError("csrc root must be a real directory")
    destination.mkdir()
    hashes = {}
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        target = destination / relative
        if path.is_symlink():
            raise ValueError(f"csrc contains a symlink: {relative}")
        if path.is_dir():
            target.mkdir()
        elif path.is_file():
            if relative == Path("libtorch_stable") / WRITER:
                if _sha(path) != SOURCE_SHA256:
                    raise ValueError("writer source changed after planning")
                target.write_bytes(patched)
            else:
                shutil.copyfile(path, target)
                if _sha(path) != _sha(target):
                    raise ValueError(f"copied csrc file differs: {relative}")
            hashes[relative.as_posix()] = _sha(target)
        else:
            raise ValueError(f"unsupported csrc entry: {relative}")
    if hashes.get("libtorch_stable/" + WRITER) != PATCH_SHA256:
        raise ValueError("patched copy is missing or changed")
    return hashes


def prepare(commands, source_root, build_root, output):
    source_root, build_root, output = (Path(path).resolve() for path in (source_root, build_root, output))
    _within(build_root, source_root)
    if output.exists() or output.is_relative_to(source_root) or source_root.is_relative_to(output):
        raise ValueError("output must be a new directory independent of the pinned tree")
    source = source_root / "csrc/libtorch_stable" / WRITER
    source = _within(source.resolve(strict=True), source_root)
    patched = patch_source(source.read_bytes())
    if hashlib.sha256(patched).hexdigest() != PATCH_SHA256:
        raise ValueError("patched writer SHA256 differs")

    def original(arg):
        return (build_root / arg).resolve()

    compile_candidates, link_candidates = [], []
    for line in commands.splitlines():
        # Avoid interpreting unrelated targets from the Ninja target closure.
        if WRITER not in line and EXTENSION not in line:
            continue
        words = _words(line)
        if words and words[0] == "/usr/local/cuda/bin/nvcc" and "-c" in words:
            if original(words[_option(words, "-c")]) == source:
                compile_candidates.append(words)
        if words and words[0] == "/usr/bin/c++" and "-shared" in words:
            if original(words[_option(words, "-o")]).name == EXTENSION:
                link_candidates.append(words)
    if len(compile_candidates) != 1 or len(link_candidates) != 1:
        raise ValueError("expected exactly one pinned writer compile and stable extension link")
    compile_argv, link_argv = compile_candidates[0], link_candidates[0]
    forbidden = ("--options-file", "--output-file", "--dependency-output", "--dependency-target-name",
                 "--keep", "--save-temps", "--keep-dir", "-ccbin", "--compiler-bindir",
                 "-fplugin", "-fuse-ld", "-specs", "-Xlinker")
    for argv in (compile_argv, link_argv):
        if any(arg == flag or arg.startswith(flag + "=") for arg in argv for flag in forbidden):
            raise ValueError("unsupported compiler or linker side-effect option")
        if any(arg.startswith(("-o", "-MF", "-MT", "-MQ")) and arg not in ("-o", "-MF", "-MT")
               for arg in argv[1:]):
            raise ValueError("unsupported joined compiler output option")
    if not any("arch=compute_80,code=sm_80" in arg for arg in compile_argv):
        raise ValueError("pinned writer command does not contain SM80 code generation")

    obj_index = _option(compile_argv, "-o")
    old_obj = _within(original(compile_argv[obj_index]), build_root)
    if old_obj.name != WRITER + ".o" or not old_obj.is_file():
        raise ValueError("existing writer object does not match the Ninja edge")
    matching = [i for i, arg in enumerate(link_argv) if arg.endswith(".o") and original(arg) == old_obj]
    if len(matching) != 1:
        raise ValueError("stable link does not consume exactly one old writer object")
    for arg in link_argv:
        if arg.endswith(".o") and not _within(original(arg), build_root).is_file():
            raise ValueError("missing unchanged Ninja link object")
    link_output = _option(link_argv, "-o")
    old_so = _within(original(link_argv[link_output]), build_root)
    if _sha(old_so) != OLD_SO_SHA256:
        raise ValueError("old Ninja target binary SHA256 differs")
    if _sha(source_root / "vllm" / EXTENSION) != OLD_SO_SHA256:
        raise ValueError("old installed/Marlin extension SHA256 differs")

    new_source = output / "csrc/libtorch_stable" / WRITER
    new_obj, new_so = (output / name for name in (old_obj.name, EXTENSION))
    compile_argv[_option(compile_argv, "-c")] = str(new_source)
    compile_argv[obj_index] = str(new_obj)
    for flag, replacement in (("-MF", new_obj.with_suffix(".o.d")), ("-MT", new_obj)):
        index = _option(compile_argv, flag, required=False)
        if index is not None:
            _within(original(compile_argv[index]), build_root)
            compile_argv[index] = str(replacement)
    link_argv[matching[0]], link_argv[link_output] = str(new_obj), str(new_so)
    link_dependencies = 0
    for idx, word in enumerate(link_argv):
        if not word.startswith("-Wl,"):
            continue
        parts = word.split(",")[1:]
        if len(parts) == 1 and parts[0].startswith("--dependency-file="):
            _within(original(parts[0].removeprefix("--dependency-file=")), build_root)
            link_argv[idx] = "-Wl,--dependency-file=" + str(output / "link.d")
            link_dependencies += 1
        elif (parts in (["--as-needed"], ["--no-as-needed"], ["--start-group"], ["--end-group"])
              or (len(parts) == 2 and parts[0] in ("-rpath", "-rpath-link", "-soname"))
              or (len(parts) == 2 and parts[0] == "--no-as-needed" and
                  parts[1].startswith("/usr/local/") and parts[1].endswith(".so"))):
            continue
        else:
            raise ValueError("unexpected forwarded linker options")
    if link_dependencies > 1:
        raise ValueError("repeated Ninja link dependency output")
    return patched, dict(schema="minimax-writer-relink-v1", cwd=str(build_root),
                         source_sha256=SOURCE_SHA256, patched_source_sha256=PATCH_SHA256,
                         old_so_sha256=OLD_SO_SHA256, old_object=str(old_obj), old_so=str(old_so),
                         ninja_commands_sha256=hashlib.sha256(commands.encode()).hexdigest(),
                         source_csrc=str(source_root / "csrc"),
                         output=str(output), new_source=str(new_source), new_extension=str(new_so),
                         compile_argv=compile_argv, link_argv=link_argv)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--commands", type=Path, required=True, help="saved ninja -t commands _C_stable_libtorch output")
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--build-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    patched, plan = prepare(args.commands.read_text(), args.source_root, args.build_root, args.output)
    if args.execute:
        if not hasattr(os, "statvfs") or not all(os.statvfs(path).f_flag & os.ST_RDONLY
                                                for path in (args.source_root, args.build_root)):
            raise ValueError("execution requires read-only source and build filesystem mounts")
        output = Path(plan["output"])
        output.mkdir(exist_ok=False)
        scratch = output / "tmp"
        scratch.mkdir()
        plan["copied_csrc_sha256"] = copy_csrc(Path(plan["source_csrc"]), output / "csrc", patched)
        (output / "plan.json").write_text(json.dumps(plan, indent=2))
        env = os.environ | {"TMPDIR": str(scratch)}
        for key in ("compile_argv", "link_argv"):
            subprocess.run(plan[key], cwd=plan["cwd"], env=env, check=True, shell=False)
        plan["new_extension_sha256"] = _sha(Path(plan["new_extension"]))
        (output / "built.json").write_text(json.dumps(plan, indent=2))
    print(json.dumps(plan, indent=2))


if __name__ == "__main__":
    main()
