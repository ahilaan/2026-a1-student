"""Cranfield cleanup: (1) ir_datasets' `text` already begins with `title`,
so the export's "title. text" doubles it -- rebuild corpus from `text`
only; (2) remap relevance -1 ("of no interest") -> 0, the standard
trec_eval convention. Queries/qrels ids untouched."""
import hashlib
import json
from pathlib import Path

import ir_datasets

D = Path("data/generalization/cranfield")
ds = ir_datasets.load("cranfield")

with (D / "corpus.jsonl").open("w", encoding="utf-8", newline="\n") as f:
    for doc in ds.docs_iter():
        text = " ".join(doc.text.split())
        f.write(json.dumps({"doc_id": str(doc.doc_id), "text": text},
                           ensure_ascii=True, separators=(",", ":")) + "\n")

nneg = 0
with (D / "qrels.txt").open("w", encoding="utf-8", newline="\n") as f:
    for qr in ds.qrels_iter():
        rel = int(qr.relevance)
        if rel < 0:
            rel = 0
            nneg += 1
        f.write(f"{qr.query_id} 0 {qr.doc_id} {rel}\n")

meta = json.loads((D / "meta.json").read_text())
for name in ("corpus.jsonl", "qrels.txt"):
    p = D / name
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    meta["files"][name] = {"bytes": p.stat().st_size, "sha256": h}
meta["document_text_policy"] = "cranfield: `text` field verbatim (already title+abstract; ir_datasets)"
meta["cranfield_neg_rel_remapped_to_0"] = nneg
(D / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
print(f"rebuilt corpus ({ds.docs_count()} docs), remapped {nneg} negative qrels -> 0")
