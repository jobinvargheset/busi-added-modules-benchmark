"""Smoke test of confirm_colab.ipynb on made-up data (CPU). argv: work folder made by ../rerun_grouped/test_notebook.py"""
import json,os,pathlib,sys,io,contextlib,base64,zlib
T=pathlib.Path(sys.argv[1]).resolve()
os.environ.update(P4_COLAB_TEST="1",P4_SMOKE="1",P4_TEST_DRIVE=str(T/"drive"),P4_TEST_INPUT=str(T/"input"),P4_SPLIT=str(T/"split.csv"))
ns={"__name__":"__main__"}; buf=io.StringIO()
with contextlib.redirect_stdout(buf):
    for c in json.load(open(pathlib.Path(__file__).with_name("confirm_colab.ipynb"),encoding="utf8"))["cells"]:
        if c["cell_type"]=="code": exec(compile(c["source"],c["id"],"exec"),ns)
out=buf.getvalue(); parts={}; (T/"printed.txt").write_text(out,encoding="utf8")
for l in out.splitlines():
    if l.startswith("@@"): r,i,s=l[2:].split(" ",2); parts.setdefault(r,[]).append(s)
R={r:json.loads(zlib.decompress(base64.b85decode("".join(p)))) for r,p in parts.items()}
print([l for l in out.splitlines() if "FAR" in l]); print({k:(type(v).__name__) for k,v in R["PUUNet_s0"].items()}); print(len(R),R["PUUNet_s0"]["hist"][0],len(R["PUUNet_s0"]["pu"]),R["PUUNet_s0"]["pu"][:2])
assert len(R)==5 and all(len(r["busbra"]["ids"])==8 for r in R.values()); print("TEST PASSED")
