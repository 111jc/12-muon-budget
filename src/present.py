"""Typeset tables and figures from the machine-readable result tables."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

from data import ROOT, read
from results import LABELS, OUT, ROLES

PAPER=ROOT/"paper"
GEN=PAPER/"generated"
BS=chr(92)


def load(name):
    with (OUT/(name+".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def num(x,dec=2):
    return f"{float(x):.{dec}f}" if x not in (None,"") else "--"


def signed(x,dec=2):
    if x in (None,""):
        return "--"
    value=float(x)
    if abs(value)<.5*10**-dec:
        value=0.
    return f"{value:+.{dec}f}"


def cell_ci(pt,lo,hi,dec):
    if pt in (None,""):
        return "--"
    return "$"+signed(pt,dec)+r"\;["+num(lo,dec)+","+num(hi,dec)+"]$"


def rows(name,data):
    body="\n".join(" & ".join(r)+r" \\" for r in data)
    (GEN/(name+".tex")).write_text(r"\newcommand{\Data"+name.title()+"}{%\n"+body+"%\n}\n",encoding="utf-8")


def draw(layers,polar):
    for lang in ("en","zh"):
        zh=lang=="zh"
        if zh:
            families={f.name for f in font_manager.fontManager.ttflist}
            cn=next((x for x in ("Microsoft YaHei","SimHei","Noto Sans CJK SC","Source Han Sans SC") if x in families),None)
            if cn is None:
                raise RuntimeError("A Simplified Chinese sans font is required for the figures")
        plt.rcParams.update({"font.family":cn if zh else "DejaVu Sans","font.size":8,"axes.unicode_minus":False,
                             "pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
        fig,axes=plt.subplots(1,4,figsize=(7.05,1.72),layout="constrained",sharey=True)
        cmap=LinearSegmentedColormap.from_list("teal",["#fbf9ed","#b4d5c7","#4a9b94","#154c63"])
        for ax,(d,part) in zip(axes,[(d,p) for d in ("docs","code") for p in (1,17)]):
            data=np.array([[float(next(x["short_pct"] for x in layers if x["domain"]==d and int(x["block"])==b
                and x["role"]==r and int(x["start"])==part and int(x["end"])==part+15)) for r in ROLES] for b in range(4)])
            ax.imshow(data,vmin=0,vmax=75,cmap=cmap,aspect="auto")
            for b,r in np.ndindex(data.shape):
                ax.text(r,b,f"{data[b,r]:.0f}",ha="center",va="center",fontsize=6.8,color="white" if data[b,r]>48 else "#152f37")
            title=({"docs":"文档","code":"代码"} if zh else {"docs":"Docs","code":"Code"})[d]
            ax.set_title(f"{title}   {part}–{part+15}",fontsize=8.7)
            ax.set_xticks(range(6),["Q","K","V","O","↑","↓"],fontsize=7)
            ax.set_yticks(range(4),["0","1","2","3"])
            ax.tick_params(length=0,pad=2)
            for side in ax.spines.values(): side.set_visible(False)
        axes[0].set_ylabel("块" if zh else "Block",fontsize=8)
        fig.savefig(GEN/f"allocation-{lang}.pdf",bbox_inches="tight",pad_inches=.015)
        plt.close(fig)
        fig,ax=plt.subplots(figsize=(3.37,1.72),layout="constrained")
        for fam,color,m in (("Jordan","#144d62","o"),("PE","#a44726","s")):
            group=[x for x in polar if x["family"]==fam]
            ax.semilogy([int(x["j"]) for x in group],[float(x["median_error"]) for x in group],
                        marker=m,lw=1.25,ms=3.2,label=fam,color=color)
        ax.set_xlabel("矩阵迭代轮数" if zh else "Matrix iterations")
        ax.set_ylabel("相对极因子误差" if zh else "Relative polar error")
        ax.set_xticks([1,2,4,5,6,8,10])
        ax.grid(axis="y",alpha=.25)
        ax.legend(frameon=False,loc="lower left",fontsize=7,ncol=2)
        fig.savefig(GEN/f"polar-{lang}.pdf",bbox_inches="tight",pad_inches=.015)
        plt.close(fig)


def main():
    GEN.mkdir(exist_ok=True)
    summary=read(OUT/"summary.json")
    lock=read(ROOT/"configs/frozen.json")
    arms={(v["domain"],v["arm"]):v for v in summary["arms"]}
    comp={(v["domain"],v["reference"],v["metric"]):v for v in summary["comparisons"]}
    macros={}
    armrows=[]
    for arm in ("adam","fixed5","fixed4","clip5","a1","amo","pe5","cubic5","static","adaptive","adaptiveclip"):
        row=[LABELS[arm] + (r"$^\dagger$" if arm=="static" else "")]
        for d in ("docs","code"):
            v=arms[d,arm]
            row.extend([num(v["final_nll"],4),num(v["opt_ms"],1),num(v["step_ms"],1),num(v["warm_s"]),num(v["cold_s"])])
        armrows.append(row)
    rows("arms",armrows)
    contrasts=[]
    for d,short in (("docs","Doc"),("code","Code")):
        r=lock["primary_reference"][d]
        dyn=arms[d,"adaptive"]; fixed=arms[d,"fixed5"]
        sample=[a for a in summary["diagnostics"] if a["domain"]==d][0]
        macros.update({
            short+"Target":num(lock["target_nll"][d],4),short+"Reference":LABELS[r],
            short+"Nll":num(dyn["final_nll"],4),short+"NllDiff":signed(comp[d,r,"final_nll"]["delta"],4),
            short+"WarmPct":signed(comp[d,r,"warm_s"]["pct"],1),short+"ColdPct":signed(comp[d,r,"cold_s"]["pct"],1),
            short+"Warm":num(dyn["warm_s"]),short+"Cold":num(dyn["cold_s"]),
            short+"Omit":num(100*dyn["omitted"]/(32*24),1),short+"Gemm":num(100*(1-dyn["gflop"]/fixed["gflop"]),1),
            short+"Probe":num(dyn["probe_ms"],2),short+"Guard":num(dyn["guard_ms"],2),
            short+"Nsg":num(dyn["gflop"],1),short+"Pg":num(dyn["probe_gflop"],3),
            short+"Peak":num(max(v["peak_max"] for (dd,_),v in arms.items() if dd==d),1),
            short+"Accepted":str(sample["accepted"]),short+"FalseCurrent":str(sample["false_current"]),
            short+"Cut":str(sample["shortened"]),short+"FalseNext":str(sample["false_next"]),
            short+"Spear":num(sample["spearman"],2),short+"WorstErr":num(sample["p95_abs"],3),
            short+"RankLo":str(sample["rank_min"]),short+"RankHi":str(sample["rank_max"]),
            short+"Tune":num(dyn["tuning_s"]),short+"RefTune":num(arms[d,r]["tuning_s"]),
            short+"PEDiff":signed(comp[d,"pe5","final_nll"]["delta"],4),
        })
        for ref in dict.fromkeys([r,"fixed5","static","pe5"]):
            n,w,k=[comp[d,ref,m] for m in ("final_nll","warm_s","cold_s")]
            contrasts.append([r"\bi{Docs}{文档}" if d=="docs" else r"\bi{Code}{代码}",LABELS[ref],
                    cell_ci(n["delta"],n["lo95"],n["hi95"],4), cell_ci(w["delta"],w["lo95"],w["hi95"],2),
                    cell_ci(w["pct"],w["pct_lo95"],w["pct_hi95"],1), cell_ci(k["delta"],k["lo95"],k["hi95"],2)])
    rows("contrasts",contrasts)
    iso=[]
    for group in read(ROOT/"configs/layer_interventions.json")["groups"]:
        s=[a for a in summary["isolated"] if a["group"]==group]
        label=group.upper() if group in ROLES[:4] else group
        iso.append([label]+[x for a in s for x in [signed(a["delta_nll"],4),signed(a["upper_fwer95"],4)]])
    rows("isolated",iso)
    replay=[]
    for k,label in [("gross_saved",r"\bi{Gross saving}{毛收益}"),("controller",r"\bi{Decision cost}{判断开销}"),("net_saved",r"\bi{Net saving}{净节省}")]:
        q=[v for v in summary["replay"] if v["quantity"]==k]
        replay.append([label]+[cell_ci(v["ms_per_matrix_update"],v["lo95"],v["hi95"],3) for v in q])
    rows("replay",replay)
    polar=summary["polar"]
    for fam in ("Jordan","PE"):
        for j,word in [(4,"Four"),(5,"Five"),(10,"Ten")]:
            v=next(r for r in polar if r["family"]==fam and r["j"]==j)["median_error"]
            macros[fam+word]=num(v,4)
    certified=summary["confirmed_both_domains"]
    joint=read(OUT/"joint_summary.json")
    strict=read(OUT/"devfiles_summary.json")
    macros["StrictThreshold"]=num(strict["frozen"]["threshold"],4)
    macros["Discovery"]=num(joint["screen_s"],1)
    for short,domain in (("Doc","docs"),("Code","code")):
        sensitivity=next(x for x in strict["stats"] if x["domain"]==domain)
        macros[short+"StrictCold"]=num(sensitivity["cold_delta_s"][0])
        macros[short+"StrictWarm"]=signed(sensitivity["warm_pct"][0],1)
        row=next(x for x in joint["results"] if x["domain"]==domain and x["ref"]=="fixed5")
        for name,key,digits in (("JointD","nll_delta",4),("JointU","nll_hi",4),("JointTime","pct",1),
                                ("JointTimeL","pct_lo",1),("JointTimeU","pct_hi",1),("JointCold","from_scratch_joint_s",1)):
            macros[short+name]=num(row[key],digits)
    names=[g.upper() if g in ROLES[:4] else g for g in certified]
    macros.update(ConfirmedEN=", ".join(names) if names else "none",
                  ConfirmedZH="、".join(names) if names else "无",NConfirmed=str(len(names)),
                  FixedGF=num(arms["docs","fixed5"]["gflop"],1),Threshold=num(lock["threshold"],4),
                  CalSeconds=num(lock["calibration_s"]),StudyMinutes=num(sum(v["wall_s"] for v in summary["resources"].values() if isinstance(v,dict))/60,1))
    for i in (1,4):
        rec=next(v for v in summary["replay"] if v["interval"]==i and v["quantity"]=="net_saved")
        macros["Net"+("One" if i==1 else "Four")]=signed(rec["ms_per_matrix_update"],3)
    (GEN/"values.tex").write_text("".join(BS+"newcommand{"+BS+k+"}{"+v+"}\n" for k,v in macros.items()),encoding="utf-8")
    draw(load("layers"),polar)


if __name__=="__main__":
    main()
