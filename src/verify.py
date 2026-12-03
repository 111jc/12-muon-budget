"""Audit the evidence chain and numerical parity of the published manuscripts."""
import argparse
import csv
import re

import numpy as np
import pymupdf

from data import ROOT, read, sha, dump
from experiment import check_lock
from results import C, LOG, OUT, first, interval, metrics

def main(data_only=False):
    lock=check_lock()
    checks={}
    reg=read(ROOT/"configs/layer_registration.json")
    for name,h in reg["sha256"].items():
        assert sha((ROOT/name).read_bytes())==h,name
    checks["registered_before_heldout"]=reg["utc"]<lock["frozen_utc"]<min(read(p)["completed_utc"] for p in (LOG/"heldout").glob("*.json"))
    assert checks["registered_before_heldout"]
    arms={}
    for d in C["domains"]:
        for seed in C["test_seeds"]:
            grouped={a:read(LOG/"heldout"/f"{d}-{seed}-{a}.json") for a in C["arms"]}
            assert len({(r["train_sha256"],r["val_sha256"]) for r in grouped.values()})==1
            for a,r in grouped.items():
                assert r["split"]=="test" and len(r["rows"])==C["steps"] and r["lr"]==lock["dev_lr"][d][a]
                assert all(x["step_s"]>=x["optimizer_s"]>=x["probe_s"]+x["guard_s"] for x in r["rows"])
                assert all(x["elapsed_s"]<y["elapsed_s"] for x,y in zip(r["rows"],r["rows"][1:]))
                m=metrics(r,lock)
                assert m["hit_step"] is not None and m["cold_s"]>=m["warm_s"] and m["spikes"]==0
                arms[d,seed,a]=m
            dy,st=grouped["adaptive"],grouped["static"]
            assert dy["omitted"]==st["omitted"]
            for k in ("ns_gemms","ns_flops"):
                assert sum(x[k] for x in dy["rows"])==sum(x[k] for x in st["rows"])
            for a,b in [("fixed5","clip5"),("adaptive","adaptiveclip")]:
                assert [x["eval_nll"] for x in grouped[a]["rows"]]==[x["eval_nll"] for x in grouped[b]["rows"]]
            baseline=grouped["fixed5"]["rows"]
            for group in read(ROOT/"configs/layer_interventions.json")["groups"]:
                r=read(LOG/"interventions"/f"{d}-{seed}-{group}.json")
                expected={f"{b}.{role}" for b in range(4) for role in ("q","k","v","o","up","down")
                          if group==role or group==f"B{b}"}
                assert all(set(x["short"])==expected for x in r["rows"])
    checks["paired_heldout_runs"]=len(arms)
    checks["isolated_and_repeated_controls"]=len(list((LOG/"interventions").glob("*.json")))
    checks["all_shape_budgets_match"]=True
    with (OUT/"runs.csv").open(encoding="utf-8") as f:
        data=list(csv.DictReader(f))
    assert len(data)==len(arms)
    for row in data:
        ref=arms[row["domain"],int(row["seed"]),row["arm"]]
        for k in ("final_nll","full_wall_s","cold_s","warm_s","probe_ms","guard_ms","gflop","probe_gflop"):
            assert np.isclose(float(row[k]),ref[k],atol=1e-10),k
    summary=read(OUT/"summary.json")
    for a in summary["isolated"]:
        vals=np.array(list(map(float,a["per_seed"].split())))
        assert np.isclose(interval(vals,1-.05/20)[2],a["upper_fwer95"],atol=1e-8)
    for d in C["domains"]:
        r=read(LOG/"shadow"/f"{d}-211-shadow.json")
        orig=read(LOG/"heldout"/f"{d}-211-adaptive.json")
        assert [x["short"] for x in r["rows"]]==[x["short"] for x in orig["rows"]]
        assert [x["eval_nll"] for x in r["rows"]]==[x["eval_nll"] for x in orig["rows"]]
    checks["shadow_trajectories_reproduced"]=2
    joint=read(OUT/"joint_summary.json")
    follow=read(ROOT/"configs/joint_followup.json")
    assert follow["script_sha256"]==sha((ROOT/"src/joint_followup.py").read_bytes())
    assert max(read(p)["completed_utc"] for p in (LOG/"interventions").glob("*.json"))<follow["registered_utc"]
    assert follow["registered_utc"]<min(read(p)["completed_utc"] for p in (LOG/"joint").glob("*.json"))
    for summaryrow in joint["results"]:
        d,ref=summaryrow["domain"],summaryrow["ref"]
        differences=[]; percentages=[]
        for seed in follow["seeds"]:
            a=read(LOG/"joint"/f"{d}-{seed}-joint.json")
            b=read(LOG/"joint"/f"{d}-{seed}-{ref}.json")
            assert a["val_sha256"]==b["val_sha256"] and a["train_sha256"]==b["train_sha256"]
            assert a["val_sha256"]!=read(LOG/"heldout"/f"{d}-211-fixed5.json")["val_sha256"]
            assert all(set(x["short"])=={f"{i}.{r}" for i in range(4) for r in ("q","k")} for x in a["rows"])
            differences.append(a["rows"][-1]["eval_nll"]-b["rows"][-1]["eval_nll"])
            ca,cb=first(a,lock["target_nll"][d]),first(b,lock["target_nll"][d])
            if ca and cb: percentages.append(100*(ca["elapsed_s"]/cb["elapsed_s"]-1))
        assert np.allclose(interval(differences),[summaryrow[k] for k in ("nll_delta","nll_lo","nll_hi")])
        if len(percentages)>=2:
            assert np.allclose(interval(percentages),[summaryrow[k] for k in ("pct","pct_lo","pct_hi")])
    checks["joint_followup_runs"]=len(list((LOG/"joint").glob("*.json")))
    strict=read(OUT/"devfiles_summary.json")
    strictlock=read(ROOT/"configs/devfiles_frozen.json")
    strictreg=read(ROOT/"configs/devfiles_registration.json")
    assert strictreg["sha256"]==sha((ROOT/"src/devfiles.py").read_bytes())
    assert strictlock["registration_sha256"]==sha((ROOT/"configs/devfiles_registration.json").read_bytes())
    from devfiles import FreshCorpus
    from data import Corpus
    reconstructed=[]
    for d in C["domains"]:
        pilot=read(LOG/"devfiles"/f"cal-{d}.json")
        batches=Corpus(d,"dev").batches(13059,16,4,64)
        assert sha(batches.tobytes())==pilot["train_sha256"]
        reconstructed.extend(row["sketch"] for row in pilot["shadow"] if row["sketch"] is not None)
        panel=FreshCorpus(d,"test").batches(23023,4,4,64)
        deltas=[]; warm=[]; cold=[]
        cur=next(s for s in strict["stats"] if s["domain"]==d)
        for seed in strictreg["seeds"]:
            a,b=[read(LOG/"devfiles"/f"test-{d}-{seed}-{arm}.json") for arm in ("adaptive","cubic5")]
            assert sha(panel.tobytes())==a["val_sha256"]==b["val_sha256"]
            assert strictlock["frozen_utc"]<min(a["completed_utc"],b["completed_utc"])
            deltas.append(a["rows"][-1]["eval_nll"]-b["rows"][-1]["eval_nll"])
            ca,cb=first(a,lock["target_nll"][d]),first(b,lock["target_nll"][d])
            if ca and cb:
                warm.append(100*(ca["elapsed_s"]/cb["elapsed_s"]-1))
                cold.append(ca["elapsed_s"]-cb["elapsed_s"]+strictlock["calibration_s"]
                            +strictlock["tune_s"][d]["adaptive"]-strictlock["tune_s"][d]["cubic5"])
        assert np.allclose(interval(deltas),cur["nll_delta"])
        if len(warm)>=2:
            assert np.allclose(interval(warm),cur["warm_pct"]) and np.allclose(interval(cold),cur["cold_delta_s"])
    assert np.isclose(min(.55,np.quantile(reconstructed,.4)),strictlock["threshold"])
    checks["devfile_only_calibration_samples"]=len(reconstructed)
    if data_only:
        dump(OUT/"verification.json",checks)
        print(checks)
        return
    for lang in ("en","zh"):
        source=(ROOT/"paper"/(lang+".tex")).read_text(encoding="utf-8")
        assert source.startswith(r"\documentclass[conference]{IEEEtran}")
        assert r"\bibliographystyle{IEEEtran}" in source and r"\bibliography{references}" in source
        aux=(LOG/(lang+".aux")).read_text(encoding="utf-8")
        labels=dict(re.findall(r"\\newlabel\{([^}]+)\}\{\{([^}]+)\}",aux))
        citations=re.findall(r"\\bibcite\{([^}]+)\}\{([^}]+)\}",aux)
        macroset=set(re.findall(r"\\(?:Doc|Code|Jordan|PE|Cal|Net|Fixed|Threshold|NConfirmed)[A-Za-z]*",source))
        if lang=="en":
            ref_labels,ref_bib,ref_macros=labels,citations,macroset
        else:
            assert labels==ref_labels and citations==ref_bib and macroset==ref_macros
        bibliography=(ROOT/"paper/references.bib").read_text(encoding="utf-8")
        assert len(labels)==10 and {key for key, _ in citations}==set(re.findall(r"@\w+\{([^,]+),",bibliography))
        pdf=ROOT/"paper"/(lang+".pdf")
        with pymupdf.open(pdf) as doc:
            assert len(doc)>=2
            text=" ".join(p.get_text() for p in doc)
            assert "??" not in text and ("Conclusion" in text or "CONCLUSION" in text or "结论" in "".join(text.split()))
            assert "0.5123" in text and "Cubic-5" in text
            assert "0.125" in text and "OpenAI" in text and "Jiacong Liang" in " ".join(text.split())
        build=read(LOG/"paper_build.json")[lang]
        assert build["sha256"]==sha(pdf.read_bytes()) and not build["layout_warnings"],build
        checks[lang+"_pages"]=build["pages"]
    checks["paired_labels"]=ref_labels
    checks["shared_bibliography_entries"]=len(ref_bib)
    checks["failures_logged"]=len(list((LOG/"failures").glob("*.json")))
    dump(OUT/"verification.json",checks)
    print(checks)

if __name__=="__main__":
    args=argparse.ArgumentParser()
    args.add_argument("--data-only", action="store_true")
    main(args.parse_args().data_only)
