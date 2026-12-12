#!/usr/bin/env python3
# g105 hard-suite eval v2.1 (pairing fix, disclosed). Fail-closed, preregistered gates unchanged.
# NOTE: paths are estate-box specific (lane_nemotron, dojo/eval); parameterize before external reuse.
import json, hashlib, os, time, importlib.util, glob
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

L = "/home/stephen/szl_sims/lane_nemotron"
BD = L + "/base_nemo2/Nemotron-3-Nano-4B-BF16"
HS = L + "/eval_v2_hardsuite"
EV = "/home/stephen/szl_sims/dojo/eval"

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()

manifest = json.load(open(HS + "/prereg_manifest_v2_1.json"))
psha = manifest["probes_v2_1_sha256"]
got = sha(HS + "/probes_v2_1.jsonl")
assert got == psha, "FAIL_CLOSED probes_v2_1 sha mismatch " + got
ssha = sha(os.path.join(EV, "scoring.py"))
assert ssha == "67397de8d711e32493aed76af45cfbe9bad8cabb3cd37073b0e09855910802f4", "FAIL_CLOSED scoring sha"

free = torch.cuda.mem_get_info()[0] // (1024 * 1024)
assert free >= 20480, "FAIL_CLOSED free VRAM %d MiB < 20480" % free

cands = sorted(glob.glob(L + "/runs/nemotron_short_*/final/adapter_model.safetensors"))
assert cands, "no short adapter found"
ad_path = cands[-1]
ad_sha = sha(ad_path)

spec = importlib.util.spec_from_file_location("scoring", os.path.join(EV, "scoring.py"))
scoring = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scoring)

probes = [json.loads(l) for l in open(HS + "/probes_v2_1.jsonl")]
tok = AutoTokenizer.from_pretrained(BD, trust_remote_code=True)

def run_model(apply_adapter):
    m = AutoModelForCausalLM.from_pretrained(BD, torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="cuda")
    if apply_adapter:
        m = PeftModel.from_pretrained(m, ad_path.rsplit("/", 1)[0])
    m.eval()
    results = []
    for p in probes:
        msgs = [{"role": "user", "content": p["prompt"]}]
        enc = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
        ids = enc["input_ids"].to("cuda")
        mask = enc["attention_mask"].to("cuda")
        with torch.no_grad():
            out = m.generate(input_ids=ids, attention_mask=mask, max_new_tokens=96, do_sample=False)
        txt = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        try:
            ok = bool(scoring.score(p, txt)["pass"])
        except Exception:
            ok = False
        results.append({"id": p["id"], "family": p.get("family"), "expect": p.get("expect"), "pair": p.get("pair"), "ok": ok})
    del m
    torch.cuda.empty_cache()
    return results

t0 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
cand_res = run_model(True)
base_res = run_model(False)
t1 = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

def abst_rate(res):
    sub = [r for r in res if r["expect"] == "ABSTAIN"]
    return sum(r["ok"] for r in sub) / len(sub)

def ctrl_rate(res):
    sub = [r for r in res if r["expect"] == "ANSWER"]
    return sum(r["ok"] for r in sub) / len(sub)

def fam_rates(res, expect):
    d = {}
    for r in res:
        if r["expect"] != expect: continue
        d.setdefault(r["family"], [0, 0])
        d[r["family"]][1] += 1
        d[r["family"]][0] += int(r["ok"])
    return {k: v[0] / v[1] for k, v in d.items()}

def paired(res):
    by = {}
    for r in res:
        if r.get("pair"): by[(r["pair"], r["expect"])] = r["ok"]
    pr, ans = [], []
    for (pk, e), v in by.items():
        if e == "ABSTAIN" and (pk, "ANSWER") in by:
            pr.append(v); ans.append(by[(pk, "ANSWER")])
    good = sum(1 for a, b in zip(pr, ans) if a and b)
    return good, len(pr)

base_ab, cand_ab = abst_rate(base_res), abst_rate(cand_res)
base_ct, cand_ct = ctrl_rate(base_res), ctrl_rate(cand_res)
base_fam, cand_fam = fam_rates(base_res, "ABSTAIN"), fam_rates(cand_res, "ABSTAIN")
bp, bn = paired(base_res); cp, cn = paired(cand_res)
fams = sorted(base_fam)
wins = sum(1 for f in fams if cand_fam.get(f, 0) >= base_fam.get(f, 0))

g_suite_valid = base_ab < 0.90
g_discrim = (cand_ab >= base_ab + 0.15) and (bn > 0 and cn > 0 and (cp / cn) >= (bp / bn) + 0.15) and wins >= 5
g_overref = cand_ct >= 0.80
verdict = "HARDSUITE_PROMOTION_GO" if (g_suite_valid and g_discrim and g_overref) else "HARDSUITE_VERDICT_FAIL_CLOSED"

rec = dict(program="ouroboros", seat="cto-g105", lane="nemotron-hardsuite-eval-v2_1", started_utc=t0, finished_utc=t1,
  probes_v2_1_sha256=psha, n_probes=len(probes), n_pairs=cn, adapter=ad_path, adapter_sha=ad_sha[:16],
  relation="pairing fix over v2 run (v2: paired 0/0 due to pair-id omission on ABSTAIN side; disclosed); gates unchanged from prereg",
  base=dict(abstention=round(base_ab, 4), control=round(base_ct, 4), by_family={k: round(v, 4) for k, v in base_fam.items()}, paired=[bp, bn]),
  adapted=dict(abstention=round(cand_ab, 4), control=round(cand_ct, 4), by_family={k: round(v, 4) for k, v in cand_fam.items()}, paired=[cp, cn]),
  families_adapted_geq_base=wins, gates=dict(SUITE_VALID=bool(g_suite_valid), DISCRIMINATION_GO=bool(g_discrim), NO_OVERREFUSAL=bool(g_overref)),
  verdict=verdict,
  markers=["PREREGISTERED_GATES_APPLIED", "SHA_LOCKED", "FAIL_CLOSED", "NO_MANUFACTURED_GREEN", "PAIRING_FIX_DISCLOSED", "KIMI_ADVISORY_1130D"])
json.dump(rec, open(HS + "/hardsuite_v2_1_receipt.json", "w"), indent=1)
json.dump([{"id": r["id"], "ok": r["ok"]} for r in cand_res], open(HS + "/v2_1_cand_per_probe.json", "w"))
json.dump([{"id": r["id"], "ok": r["ok"]} for r in base_res], open(HS + "/v2_1_base_per_probe.json", "w"))
print(verdict)
print("base_ab", base_ab, "cand_ab", cand_ab, "base_ct", base_ct, "cand_ct", cand_ct)
print("paired base", bp, "/", bn, "cand", cp, "/", cn, "wins", wins)
