"""Strict offline LoRA binding contract; no model loading or promotion authority."""
import re

KEY = re.compile(r"base_model\.model\.model\.(?:language_model\.)?layers\.(0|[1-9][0-9]*)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)\.lora_([AB])(?:\.default)?\.weight")
DIGEST = re.compile(r"[a-f0-9]{64}")

def _index(shapes):
    if type(shapes) is not dict or not shapes:
        raise ValueError("nonempty tensor mapping required")
    result = {}
    for key, shape in shapes.items():
        match = KEY.fullmatch(key) if isinstance(key, str) else None
        if match is None:
            raise ValueError("unsupported tensor identity")
        canonical = match.groups()
        if canonical in result:
            raise ValueError("normalized key collision")
        if not isinstance(shape, (list,tuple)) or len(shape) != 2 or any(type(x) is not int or x <= 0 for x in shape):
            raise ValueError("invalid matrix shape")
        result[canonical] = (key,tuple(shape))
    pairs = {(layer, proj) for layer,proj,_ in result}
    for layer,proj in pairs:
        a = result.get((layer,proj,"A"))
        b = result.get((layer,proj,"B"))
        if a is None or b is None or a[1][0] != b[1][1]:
            raise ValueError("missing A/B pair or inconsistent LoRA rank")
    return result

def plan_binding(file_shapes, live_shapes):
    """Return a strict live-key -> file-key bijection."""
    file_index,live_index = _index(file_shapes),_index(live_shapes)
    if file_index.keys()!=live_index.keys():
        raise ValueError("unmatched adapter identities")
    binding={}
    for key,(live_name,live_shape) in sorted(live_index.items()):
        file_name,file_shape=file_index[key]
        if live_shape!=file_shape:
            raise ValueError("matrix shape mismatch")
        binding[live_name]=file_name
    return binding

def verify_loaded_binding(file_tensors,live_tensors):
    """Verify all loaded A/B tensors, without loading or writing a model."""
    import torch
    for mapping in (file_tensors,live_tensors):
        if type(mapping) is not dict or any(not isinstance(v,torch.Tensor) or not v.is_floating_point() or v.layout!=torch.strided for v in mapping.values()):
            raise ValueError("expected dense floating tensors")
    binding=plan_binding({k:tuple(v.shape) for k,v in file_tensors.items()},{k:tuple(v.shape) for k,v in live_tensors.items()})
    verified={"A":0,"B":0};nonzero_b=0
    for lk,fk in binding.items():
        source,target=file_tensors[fk].detach().cpu(),live_tensors[lk].detach().cpu()
        if source.dtype!=target.dtype:
            raise ValueError("dtype mismatch; implicit cast forbidden")
        if not torch.isfinite(source).all().item() or not torch.isfinite(target).all().item():
            raise ValueError("nonfinite tensor")
        if not torch.equal(source.contiguous().view(torch.uint8),target.contiguous().view(torch.uint8)):
            raise ValueError("loaded tensor bytes differ")
        kind=KEY.fullmatch(lk).group(3)
        verified[kind]+=1
        if kind=="B" and torch.count_nonzero(target).item()>0:
            nonzero_b+=1
    if nonzero_b!=verified["B"]:
        raise ValueError("zero-effect B matrix")
    return {"file_tensors":len(file_tensors),"live_tensors":len(live_tensors),
            "verified_A":verified["A"],"verified_B":verified["B"],
            "nonzero_B":nonzero_b,"exact_bytes":True,"finite":True,"implicit_cast":False}

class RoleEvidence:
    """Record each role once; paths are never used as identity keys."""
    def __init__(self):
        self._roles={}
    def add(self,role,artifact_sha256,config_sha256,file_tensors,live_tensors):
        if role not in ("candidate","incumbent") or role in self._roles:
            raise ValueError("invalid or duplicate role")
        if any(not isinstance(v,str) or not DIGEST.fullmatch(v) for v in (artifact_sha256,config_sha256)):
            raise ValueError("invalid digest")
        # Digests are caller-supplied; this contract does not prove file provenance.
        evidence=verify_loaded_binding(file_tensors,live_tensors)
        self._roles[role]={"declared_artifact_sha256":artifact_sha256,
                          "declared_config_sha256":config_sha256,**evidence}
    def finish(self):
        if set(self._roles)!={"candidate","incumbent"}:
            raise ValueError("both roles required")
        return {"roles":{k:dict(v) for k,v in self._roles.items()},
                "same_declared_artifact":self._roles["candidate"]["declared_artifact_sha256"]==self._roles["incumbent"]["declared_artifact_sha256"],
                "scope":"supplied tensor comparison only; caller must independently verify file digests, artifact lineage, runtime and evaluation",
                "promotion_authority":False}
