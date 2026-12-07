import json
from pathlib import Path
import tempfile
import unittest

from benchmarks.prepare_dsa_requests import prepare


class Tokenizer:
    def encode(self, text, *, add_special_tokens):
        assert add_special_tokens is False
        return list(text.encode())

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=True, add_generation_prompt=True, return_dict=False)
        return [42, *messages[0]["content"].encode()]


class PackTests(unittest.TestCase):
    def test_private_splits_and_exact_bodies(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rows = [dict(source_id=str(i), split="holdout" if i >= 2 else "train",
                         **({"messages": [{"role":"user", "content":str(i)}]} if i % 2 else
                            {"rendered_prompt":str(i)})) for i in range(4)]
            source, out = root/"data.jsonl", root/"pack"
            source.write_text("\n".join(map(json.dumps, rows)))
            def run(path):
                prepare(Tokenizer(), source, path, [3], 2, 1, "checkpoint", 4)
            run(out)
            manifest = json.loads((out/"manifest.json").read_text())["requests"]
            self.assertEqual(len({r["rid"] for r in manifest}), 4)
            for r in manifest:
                body = json.loads((out/r["file"]).read_text())
                self.assertEqual(r["rid"], body["rid"])
                ids = list(r["source_id"].encode())
                self.assertEqual(body["input_ids"], ([42] if int(r["source_id"]) % 2 else []) + ids)
            for leak in (dict(rows[0], split="holdout"), dict(rows[0], split="holdout", source_id="new")):
                source.write_text("\n".join(map(json.dumps, rows+[leak])))
                with self.assertRaises(ValueError):
                    run(root/"bad")
                self.assertFalse((root/"bad").exists())
