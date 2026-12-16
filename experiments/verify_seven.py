"""Validate the published seven-model results using only the standard library."""
import ast
import csv
import math
from pathlib import Path

import seven_tables as tables


def prompt_nodes(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    nodes = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "FEWSHOT":
            nodes["FEWSHOT"] = ast.dump(node)
        if isinstance(node, ast.FunctionDef) and node.name in {
            "normalize_num", "extract_pred", "extract_gold", "build_prompt"
        }:
            nodes[node.name] = ast.dump(node)
    return nodes


def verify():
    original = prompt_nodes(tables.ROOT / "run_ouro_gsm8k.py")
    assert len(original) == 5 and original == prompt_nodes(Path(__file__).with_name("gsm_prompt.py"))
    with (tables.OUT / "audit.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    audit = {(r["model"], r["metric"], r["config"]): r for r in rows}
    assert len(rows) == len(audit) == 140
    for model in tables.MODELS:
        for metric, indices in tables.CONFIG.items():
            assert not tables.missing(model, metric), (model, metric)
            for idx in indices:
                key = model, metric, tables.NAMES[idx]
                record = audit[key]
                row, source = tables.get(model, metric, idx)
                assert row["config"] == key[-1] and source == record["source"], key
                if metric == "ppl":
                    values = row["nll"]
                    ppl = math.exp(sum(values) / len(values))
                    assert math.isclose(ppl, row["ppl"], rel_tol=1e-6), key
                    score = f"{row['ppl']:.2f}"
                else:
                    values = row["hits" if metric == "gsm" else "lambada_hits"]
                    assert all(v in (0, 1) for v in values), key
                    score = f"{100 * sum(values) / len(values):.1f}"
                assert len(values) == int(record["n"]) and score == record["value"], key
    print("Verified 140 scores and the original GSM8K prompt and parser.")


if __name__ == "__main__":
    verify()
