"""Checks behind the answer on the SFT data (2026-12-05): what the public metadata of each candidate says.
No account or token is used, so nothing inside the gated datasets is read. Only the standard library.

  1. nvidia/Nemotron-Post-Training-Dataset-v2: gate, license, splits and their sizes.
  2. The license of every model that generated or translated the candidates.
  3. How many Spanish and English rows OpenAssistant and the Aya Dataset have.
  4. Multi-SFT (arXiv 2610.22086v1, Table 2): its Spanish pairs, and whether its datasets are reachable.
  5. With a checkout of the repo: how many times the trunk goes over OpenAssistant.

Usage: python sft_verificacion.py [path to the ludwig-lm checkout]"""
import json
import sys
import urllib.parse
import urllib.request
from pathlib import Path

HUB = "https://huggingface.co"
GENERATORS = [  # (model, what it generated)
    ("deepseek-ai/DeepSeek-R1-0528", "Nemotron v2: math, code, stem and the multilingual splits"),
    ("Qwen/Qwen3-235B-A22B-Instruct-2507", "Nemotron v2: chat"),
    ("Qwen/Qwen3-30B-A3B-Instruct-2507", "Nemotron v2: chat"),
    ("Qwen/Qwen2.5-14B-Instruct", "Nemotron v2: translation to es, fr, it, ja"),
    ("Qwen/Qwen2.5-32B-Instruct-AWQ", "Nemotron v2: translation to de"),
    ("mistralai/Mistral-Small-3.1-24B-Instruct-2503", "Multi-SFT: translation, multi-dialogues"),
    ("Qwen/Qwen3-VL-235B-A22B-Instruct", "Multi-SFT: regeneration"),
    ("Qwen/Qwen3.5-122B-A10B", "Multi-SFT: Multi-PersonaIF"),
    ("Qwen/Qwen2.5-72B-Instruct", "SmolTalk: Smol-Constraints, Smol-Rewrite, Smol-Summarize (SmolLM2 paper)"),
    ("meta-llama/Llama-3.1-405B-Instruct", "SmolTalk: Smol-Magpie-Ultra (SmolLM2 paper)"),
]
MULTI_SFT_ES = {  # Spanish pairs by dataset, from Table 2 of arXiv 2610.22086v1
    "Multi-AdvBench": 104, "Multi-AyaRedteaming": 330, "multi-dialogues": 11999, "multi-dolly-15k": 2251,
    "Multi-FLAN": 13441, "multi-mentorES": 2552, "Multi-PersonaIF": 15000, "Multi-RAG-Multilingual": 5631,
    "multi-safety": 250, "Multi-SciRIFF": 10508, "multi-smol_rewrite": 7989, "multi-smol_summarize": 14402,
    "Multi-TableGPT": 1969}
FROM_QWEN_72B = ("multi-smol_rewrite", "multi-smol_summarize")    # translated from texts Qwen2.5-72B generated
COUNTS = [
    ("OpenAssistant/oasst1", "train", "\"parent_id\" IS NULL AND \"lang\"='en'", "oasst1 trees, en"),
    ("OpenAssistant/oasst1", "train", "\"parent_id\" IS NULL AND \"lang\"='es'", "oasst1 trees, es"),
    ("OpenAssistant/oasst2", "train", "\"parent_id\" IS NULL AND \"lang\"='en'", "oasst2 trees, en"),
    ("OpenAssistant/oasst2", "train", "\"parent_id\" IS NULL AND \"lang\"='es'", "oasst2 trees, es"),
    ("OpenAssistant/oasst2", "train", "\"lang\"='en' AND \"role\"='assistant'", "oasst2 assistant messages, en"),
    ("OpenAssistant/oasst2", "train", "\"lang\"='es' AND \"role\"='assistant'", "oasst2 assistant messages, es"),
    ("OpenAssistant/oasst2", "train", "\"lang\"='es' AND \"role\"='assistant' AND \"synthetic\"=true",
     "oasst2 assistant messages, es, written by a model"),
    ("CohereLabs/aya_dataset", "train", "\"language_code\"='spa'", "aya pairs, es"),
    ("CohereLabs/aya_dataset", "train", "\"language_code\"='spa' AND \"annotation_type\"='original-annotations'",
     "aya pairs, es, written from scratch"),
]


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            return r.read().decode("utf-8", "replace")
    except Exception as e:                       # a gated or private page answers 401
        return json.dumps({"error": str(e)})


def count(dataset, split, where):
    q = urllib.parse.urlencode({"dataset": dataset, "config": "default", "split": split, "where": where,
                                "offset": 0, "length": 1})
    return json.loads(get("https://datasets-server.huggingface.co/filter?" + q)).get("num_rows_total")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    d = json.loads(get(f"{HUB}/api/datasets/nvidia/Nemotron-Post-Training-Dataset-v2"))
    card = d.get("cardData") or {}
    print("1. nvidia/Nemotron-Post-Training-Dataset-v2")
    print(f"   gated: {d.get('gated')}, fields asked: {card.get('extra_gated_fields')}, license: {card.get('license')}")
    for s in (card.get("dataset_info") or {}).get("splits", []):
        print(f"   {s['name']:16} {s['num_examples']:>9,} examples  {s['num_bytes'] / 1e9:6.2f} GB  "
              f"{s['num_bytes'] / s['num_examples'] / 1e3:5.1f} KB per example")

    print("\n2. License of each generator")
    for model, what in GENERATORS:
        c = json.loads(get(f"{HUB}/api/models/{model}")).get("cardData") or {}
        print(f"   {model:46} {str(c.get('license')):11} {str(c.get('license_name') or ''):6} {what}")
    for line in get(f"{HUB}/Qwen/Qwen2.5-72B-Instruct/raw/main/LICENSE").splitlines():
        if "Built with Qwen" in line:
            print("   Qwen2.5-72B-Instruct, LICENSE:", line.strip())

    print("\n3. Rows by language (public dataset viewer)")
    got = {}
    for dataset, split, where, label in COUNTS:
        got[label] = count(dataset, split, where)
        print(f"   {label:52} {got[label]}")

    print("\n4. Multi-SFT, Spanish pairs (Table 2 of arXiv 2610.22086v1)")
    total = sum(MULTI_SFT_ES.values())
    derived = sum(MULTI_SFT_ES[k] for k in FROM_QWEN_72B)
    print(f"   all 13 datasets: {total:,}; translated from Qwen2.5-72B texts {FROM_QWEN_72B}: {derived:,}; "
          f"the rest: {total - derived:,}")
    listed = json.loads(get(f"{HUB}/api/datasets?author=VillanovaAI&limit=100&full=true"))
    for x in listed if isinstance(listed, list) else []:
        name = x["id"].split("/")[-1].lower().replace("_", "-")
        if any(k in name for k in ("flan", "dialog", "persona", "rag", "sciriff", "smol", "tablegpt", "mentor",
                                   "dolly", "advbench", "redteam", "safety")):
            print(f"   {x['id']:50} gated: {x.get('gated')}  "
                  f"{[t[8:] for t in x.get('tags') or [] if t.startswith('license:')]}")
    page = get(f"{HUB}/api/collections/VillanovaAI/multi-sft-6ad0e9ea53f7d008611b8204")
    print("   the collection the paper links, without an account:", page[:90].replace("\n", " "))

    if len(sys.argv) > 1:
        r = json.loads((Path(sys.argv[1]) / "results/t1/build_367d680a/report_00020.json").read_text(encoding="utf-8"))
        shards, tokens, docs = r["total_shards"], r["tokens_by_source"]["oasst"], r["stats"]["oasst"]["docs"]
        trees = got["oasst1 trees, en"] + got["oasst1 trees, es"]
        print(f"\n5. OpenAssistant in the trunk (results/t1/build_367d680a/report_00020.json): {docs:,} documents and "
              f"{tokens:,} tokens in the first {shards} shards, {tokens / docs:.0f} tokens per document")
        print(f"   oasst1 has {trees:,} trees in en and es, one document per tree: {docs / trees:.2f} passes in "
              f"{shards} shards, {docs / trees * 168 / shards:.1f} in the 168 of the v1 trunk")
        o = r["stats"]["openmathreasoning"]
        fit = o["docs"] + o["decon"]
        print(f"   openmathreasoning: {fit:,} solutions fit in 2K of {fit + o['too_long']:,} read "
              f"({fit / (fit + o['too_long']):.1%}); decontamination drops {o['decon']:,} of them "
              f"({o['decon'] / fit:.1%}), {o.get('decon:math', 0):,} for MATH")


if __name__ == "__main__":
    main()
