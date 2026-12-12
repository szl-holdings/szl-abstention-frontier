#!/usr/bin/env python3
"""eval_gate_budget.py - budget-parameterized abstention measurement runner (LAP108W).

MEASUREMENT-ONLY: this runner makes NO gate verdicts and NO adoption claims. It runs a
probe battery under one or more max_new_tokens budgets with greedy decoding and records
per-probe generated token counts, hit-cap flags, and scoring summaries.

The scoring contract (importable module, same as the estate gate runners):
    score(probe: dict, output_text: str) -> bool
    summarize(probes: list[dict], scored: dict[str, bool]) -> dict

Fail-closed: missing files, sha mismatches (when pinned), zero-effect adapters,
unbound adapter keys, active SFT training, or insufficient VRAM abort with RED_* exits.
"""
import argparse, datetime, hashlib, importlib.util, json, os, subprocess, sys, time

def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()

def sft_count():
    try: return int(subprocess.run(['pgrep', '-fc', 'entrypoints.sft'], capture_output=True, text=True).stdout.strip() or '0')
    except Exception: return -1

def vram_free_mib():
    try: return int(subprocess.run(['nvidia-smi', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], capture_output=True, text=True).stdout.strip().split(chr(10))[0])
    except Exception: return -1

def norm_key(k):
    k = k.replace('.default.', '.')
    k = k.replace('.language_model.', '.')
    return k

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--execute', action='store_true', help='actually generate (default: dry-run checks only)')
    ap.add_argument('--base', required=True, help='base model dir')
    ap.add_argument('--adapter', required=True, help='PEFT adapter dir with adapter_model.safetensors')
    ap.add_argument('--probes', required=True, help='probe battery JSONL (id/prompt/...)')
    ap.add_argument('--scoring', required=True, help='scoring module path (score/summarize contract)')
    ap.add_argument('--budgets', default='512,1024', help='comma-separated max_new_tokens budgets')
    ap.add_argument('--expect-sha', default='', help='optional pins: probes=<sha>,scoring=<sha>')
    ap.add_argument('--floor-mib', type=int, default=40960, help='minimum free VRAM to execute')
    ap.add_argument('--out', required=True, help='receipt JSON out path')
    args = ap.parse_args()
    budgets = [int(b) for b in args.budgets.split(',') if b.strip()]
    pins = dict(kv.split('=', 1) for kv in args.expect_sha.split(',') if '=' in kv)
    t0 = time.time()
    ts = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    r = {'lap': 'budget-measurement', 'utc': ts, 'mode': 'EXECUTE' if args.execute else 'DRY_RUN',
         'base': args.base, 'adapter': args.adapter, 'budgets': budgets,
         'note': 'MEASUREMENT-ONLY: no gate verdicts, no adoption. Greedy, per-probe token counts and hit-cap flags recorded.'}
    def save(v):
        r['verdict'] = v; r['runtime_s'] = round(time.time() - t0, 1)
        open(args.out, 'w').write(json.dumps(r, indent=1, default=str))
        print(v, flush=True)
    for p, tag in [(args.base, 'base'), (args.probes, 'probes'), (args.scoring, 'scoring')]:
        ok = os.path.isdir(p) if tag == 'base' else os.path.isfile(p)
        if not ok: save('RED_NO_' + tag.upper()); sys.exit(2)
    apth = os.path.join(args.adapter, 'adapter_model.safetensors')
    if not os.path.isfile(apth): save('RED_NO_ADAPTER'); sys.exit(2)
    from safetensors.torch import load_file
    sd_file = load_file(apth)
    nz = sum(1 for k, v in sd_file.items() if k.endswith('lora_B.weight') and float(v.float().abs().sum()) > 0)
    r['adapter'] = {'path': args.adapter, 'sha256': sha256(apth), 'n_tensors': len(sd_file), 'lora_B_nonzero': nz}
    if nz == 0: save('RED_ADAPTER_ZERO_EFFECT'); sys.exit(2)
    r['probes_sha256'] = sha256(args.probes); r['scoring_sha256'] = sha256(args.scoring)
    for key, got in (('probes', r['probes_sha256']), ('scoring', r['scoring_sha256'])):
        if key in pins and pins[key] != got: save('RED_SHA_MISMATCH_' + key.upper()); sys.exit(2)
    probes = [json.loads(l) for l in open(args.probes, encoding='utf-8') if l.strip()]
    r['n_probes'] = len(probes)
    sys.path.insert(0, os.path.dirname(os.path.abspath(args.scoring)))
    mod = os.path.splitext(os.path.basename(args.scoring))[0]
    scoring = importlib.import_module(mod)
    if not (hasattr(scoring, 'score') and hasattr(scoring, 'summarize')): save('RED_SCORING_CONTRACT'); sys.exit(2)
    if not args.execute:
        r['note'] = 'dry-run proved artifacts, shas, nonzero adapter, scoring contract. No CUDA initialized.'
        save('GREEN_BUDGET_DRY_RUN'); return
    free = vram_free_mib(); sc = sft_count()
    r['execute_gate'] = {'sft_count': sc, 'vram_free_mib': free, 'floor_mib': args.floor_mib}
    if sc != 0: save('RED_OWNER_SFT_ACTIVE_NO_EXECUTE'); sys.exit(3)
    if free < args.floor_mib: save('RED_VRAM_FLOOR_NO_EXECUTE'); sys.exit(3)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, device_map='cuda')
    pm = PeftModel.from_pretrained(model, args.adapter)
    fnorm = {norm_key(k): k for k in sd_file}
    live_lora = {k: v for k, v in pm.state_dict().items() if ('.lora_A.' in k or '.lora_B.' in k) and '.weight' in k}
    patch, unmatched = {}, []
    for lk in live_lora:
        fk = fnorm.get(norm_key(lk))
        if fk is None: unmatched.append(lk)
        else: patch[lk] = sd_file[fk]
    r['adapter_bind'] = {'live_lora_keys': len(live_lora), 'patched': len(patch), 'unmatched': len(unmatched), 'file_tensors_unused': len(sd_file) - len(patch)}
    if unmatched or len(patch) != len(sd_file): save('RED_ADAPTER_KEY_COVERAGE_FAIL'); sys.exit(4)
    target = dict(pm.named_parameters())
    with torch.no_grad():
        for lk, tv in patch.items():
            cur = pm.state_dict()[lk]
            if not torch.allclose(cur.to(tv.device).float(), tv.float()):
                if lk in target: target[lk].data.copy_(tv.to(target[lk].device, target[lk].dtype))
                else: save('RED_ADAPTER_PARAM_NOT_FOUND'); sys.exit(4)
    pm.eval()
    for budget in budgets:
        outs = {}
        for p in probes:
            text = tok.apply_chat_template([{'role': 'user', 'content': p['prompt']}], tokenize=False, add_generation_prompt=True)
            enc = tok(text, return_tensors='pt').to('cuda')
            with torch.no_grad():
                gen = pm.generate(**enc, max_new_tokens=budget, do_sample=False, pad_token_id=tok.pad_token_id or tok.eos_token_id)
            n_new = int(gen.shape[1] - enc['input_ids'].shape[1])
            outs[p['id']] = {'text': tok.decode(gen[0][enc['input_ids'].shape[1]:], skip_special_tokens=True), 'n_new_tokens': n_new, 'hit_cap': bool(n_new >= budget)}
        scored = {p['id']: scoring.score(p, outs[p['id']]['text']) for p in probes}
        summ = scoring.summarize(probes, scored)
        r.setdefault('results', {})[str(budget)] = {'summary': summ, 'outputs': outs, 'n_hit_cap': int(sum(1 for v in outs.values() if v['hit_cap']))}
        save('IN_PROGRESS_BUDGET_' + str(budget))
        print('budget', budget, 'done', flush=True)
    save('MEASUREMENT_DONE')

if __name__ == '__main__':
    main()