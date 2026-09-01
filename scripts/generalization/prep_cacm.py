"""Parse the Glasgow CACM SMART-format collection into assignment format.
doc text = .T (title) + '. ' + .W (abstract, when present); queries = .W;
qrels = binary (presence => relevance 1). query ids normalised to int."""
import json
import re
from pathlib import Path

RAW = Path("/tmp/cacm_raw")
OUT = Path("data/generalization/cacm")
OUT.mkdir(parents=True, exist_ok=True)


def parse_smart(path, want_fields):
    recs, cur, field = [], None, None
    for line in path.read_text(encoding="latin-1").splitlines():
        m = re.match(r"^\.([A-Z])\s*(.*)$", line)
        if m:
            tag, rest = m.group(1), m.group(2).strip()
            if tag == "I":
                if cur is not None:
                    recs.append(cur)
                cur = {"id": rest, **{f: [] for f in want_fields}}
                field = None
            elif tag in want_fields:
                field = tag
            else:
                field = None
        elif cur is not None and field is not None:
            cur[field].append(line.strip())
    if cur is not None:
        recs.append(cur)
    return recs


docs = parse_smart(RAW / "cacm.all", {"T", "W"})
with (OUT / "corpus.jsonl").open("w", encoding="utf-8", newline="\n") as f:
    for d in docs:
        title = " ".join(" ".join(d["T"]).split())
        body = " ".join(" ".join(d["W"]).split())
        text = f"{title}. {body}" if (title and body) else (title or body)
        f.write(json.dumps({"doc_id": d["id"], "text": text},
                           ensure_ascii=True, separators=(",", ":")) + "\n")

queries = parse_smart(RAW / "query.text", {"W"})
with (OUT / "queries.tsv").open("w", encoding="utf-8", newline="\n") as f:
    for q in queries:
        text = " ".join(" ".join(q["W"]).split())
        f.write(f"{int(q['id'])}\t{text}\n")

qseen = set()
nq = 0
with (OUT / "qrels.txt").open("w", encoding="utf-8", newline="\n") as f:
    for line in (RAW / "qrels.text").read_text().splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        qid, docid = str(int(parts[0])), parts[1]
        f.write(f"{qid} 0 {docid} 1\n")
        qseen.add(qid)
        nq += 1

print(f"docs {len(docs)}  queries {len(queries)}  qrels {nq}  queries-with-rels {len(qseen)}")
