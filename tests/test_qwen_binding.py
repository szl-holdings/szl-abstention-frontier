import unittest
import torch
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from qwen_binding import plan_binding,verify_loaded_binding,RoleEvidence
def key(matrix,live=False,layer="3",proj="q_proj"):
    return "base_model.model.model."+("language_model." if live else "")+"layers."+layer+".self_attn."+proj+".lora_"+matrix+(".default" if live else "")+".weight"
def tensors(live=False):
    return {key("A",live):torch.arange(8,dtype=torch.float32).reshape(2,4),key("B",live):torch.ones(6,2)}
def shapes(d):return {k:tuple(v.shape) for k,v in d.items()}
class TestBinding(unittest.TestCase):
    def setUp(self):self.f=tensors();self.l=tensors(True)
    def test_valid(self):self.assertEqual(len(plan_binding(shapes(self.f),shapes(self.l))),2)
    def test_empty(self):
        with self.assertRaises(ValueError):plan_binding({}, {})
    def test_shape(self):
        self.l[key("A",True)]=torch.ones(2,5)
        with self.assertRaises(ValueError):plan_binding(shapes(self.f),shapes(self.l))
    def test_collision_file(self):
        self.f[key("A",True)]=self.f[key("A")]
        with self.assertRaises(ValueError):plan_binding(shapes(self.f),shapes(self.l))
    def test_collision_live(self):
        self.l[key("A")]=self.f[key("A")]
        with self.assertRaises(ValueError):plan_binding(shapes(self.f),shapes(self.l))
    def test_missing_pair(self):
        del self.f[key("B")];del self.l[key("B",True)]
        with self.assertRaises(ValueError):plan_binding(shapes(self.f),shapes(self.l))
    def test_rank_pair(self):
        self.f[key("B")]=torch.ones(6,3);self.l[key("B",True)]=torch.ones(6,3)
        with self.assertRaises(ValueError):plan_binding(shapes(self.f),shapes(self.l))
    def test_zero_dimension(self):
        a=shapes(self.f);a[key("A")]=(0,4)
        with self.assertRaises(ValueError):plan_binding(a,a)
    def test_bool_dimension(self):
        a=shapes(self.f);a[key("A")]=(True,4)
        with self.assertRaises(ValueError):plan_binding(a,a)
    def test_unmatched(self):
        self.l={key("A",True,layer="4"):torch.ones(2,4),key("B",True,layer="4"):torch.ones(6,2)}
        with self.assertRaises(ValueError):plan_binding(shapes(self.f),shapes(self.l))
    def test_unsupported(self):
        self.f["arbitrary.weight"]=torch.ones(2,2)
        with self.assertRaises(ValueError):plan_binding(shapes(self.f),shapes(self.l))
    def test_leading_zero(self):
        self.f[key("A",layer="03")]=self.f[key("A")]
        with self.assertRaises(ValueError):plan_binding(shapes(self.f),shapes(self.l))
    def test_exact(self):
        r=verify_loaded_binding(self.f,self.l)
        self.assertEqual((r["verified_A"],r["verified_B"],r["nonzero_B"]),(1,1,1))
    def test_A_corruption(self):
        self.l[key("A",True)][0,0]=99
        with self.assertRaises(ValueError):verify_loaded_binding(self.f,self.l)
    def test_B_corruption(self):
        self.l[key("B",True)][0,0]=99
        with self.assertRaises(ValueError):verify_loaded_binding(self.f,self.l)
    def test_dtype(self):
        self.l[key("B",True)]=self.l[key("B",True)].half()
        with self.assertRaises(ValueError):verify_loaded_binding(self.f,self.l)
    def test_nan(self):
        self.f[key("A")][0,0]=float("nan");self.l[key("A",True)][0,0]=float("nan")
        with self.assertRaises(ValueError):verify_loaded_binding(self.f,self.l)
    def test_infinity(self):
        self.f[key("A")][0,0]=float("inf");self.l[key("A",True)][0,0]=float("inf")
        with self.assertRaises(ValueError):verify_loaded_binding(self.f,self.l)
    def test_zero_B(self):
        self.f[key("B")].zero_();self.l[key("B",True)].zero_()
        with self.assertRaises(ValueError):verify_loaded_binding(self.f,self.l)
    def test_both_roles(self):
        r=RoleEvidence();r.add("candidate","a"*64,"b"*64,self.f,self.l);r.add("incumbent","c"*64,"d"*64,self.f,self.l)
        e=r.finish();self.assertEqual(set(e["roles"]),{"candidate","incumbent"});self.assertFalse(e["promotion_authority"])
    def test_duplicate_role(self):
        r=RoleEvidence();r.add("candidate","a"*64,"b"*64,self.f,self.l)
        with self.assertRaises(ValueError):r.add("candidate","c"*64,"b"*64,self.f,self.l)
    def test_missing_role(self):
        r=RoleEvidence();r.add("candidate","a"*64,"b"*64,self.f,self.l)
        with self.assertRaises(ValueError):r.finish()
    def test_bad_digest(self):
        with self.assertRaises(ValueError):RoleEvidence().add("candidate","main","b"*64,self.f,self.l)
    def test_identical_artifact_visible(self):
        r=RoleEvidence();r.add("candidate","a"*64,"b"*64,self.f,self.l);r.add("incumbent","a"*64,"b"*64,self.f,self.l)
        self.assertTrue(r.finish()["same_declared_artifact"])
if __name__=="__main__":unittest.main()
