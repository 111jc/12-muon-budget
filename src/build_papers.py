"""Compile using IEEEtran, then rasterize every final page for review."""
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw

from data import ROOT, dump, sha

PAPER=ROOT/"paper"
LOG=ROOT/"logs"
TMP=ROOT/"tmp/pdfs"


def capture(args,cwd,env):
    p=subprocess.run(args,cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    return p.returncode,p.stdout.decode("utf-8",errors="replace")


def build():
    env=dict(os.environ,SOURCE_DATE_EPOCH="1796169600")
    record={}
    for lang in ("en","zh"):
        out=TMP/lang
        out.mkdir(parents=True,exist_ok=True)
        stem=lang+".tex"
        start=time.perf_counter()
        if shutil.which("tectonic"):
            args=["tectonic","--keep-logs","--keep-intermediates","-o",str(out),stem]
            status,log=capture([args[0],"-C",*args[1:]],PAPER,env)
            if status:
                status,online=capture(args,PAPER,env)
                log+="\n=== online bundle fallback ===\n"+online
        else:
            if not shutil.which("xelatex") or not shutil.which("bibtex"):
                raise RuntimeError("Install Tectonic or XeLaTeX plus BibTeX")
            for item in PAPER.iterdir():
                if item.is_file() and item.suffix in (".tex",".bib",".cls",".bst"):
                    shutil.copy2(item,out/item.name)
            shutil.copytree(PAPER/"generated",out/"generated",dirs_exist_ok=True)
            log=""
            for args in (["xelatex","-halt-on-error",stem],["bibtex",lang],["xelatex","-halt-on-error",stem],["xelatex","-halt-on-error",stem]):
                status,chunk=capture(args,out,env)
                log+=chunk
                if status: break
        (LOG/("build-"+lang+".txt")).write_text(log,encoding="utf-8")
        if status:
            raise RuntimeError(log[-2500:])
        timing=time.perf_counter()-start
        for suffix in (".log",".aux",".blg",".bbl"):
            src=out/(lang+suffix)
            if src.exists(): shutil.copy2(src,LOG/(lang+suffix))
        shutil.copy2(out/(lang+".pdf"),PAPER/(lang+".pdf"))
        render=out/"render"
        render.mkdir(exist_ok=True)
        file=PAPER/(lang+".pdf")
        if shutil.which("pdftoppm"):
            status,msg=capture(["pdftoppm","-r","112","-png",str(file),str(render/"page")],PAPER,env)
            if status: raise RuntimeError(msg)
        else:
            with pymupdf.open(file) as doc:
                for i,page in enumerate(doc,1):
                    page.get_pixmap(dpi=112).save(render/f"page-{i}.png")
        with pymupdf.open(file) as doc:
            pages=len(doc)
            texts=[p.get_text() for p in doc]
            (out/"extracted.txt").write_text("\n\n".join(texts),encoding="utf-8")
            extents=[]
            for page in doc:
                blocks=[b[:4] for b in page.get_text("blocks") if b[6]==0]
                extents.append([round(min(b[0] for b in blocks),1),round(min(b[1] for b in blocks),1),
                                round(max(b[2] for b in blocks),1),round(max(b[3] for b in blocks),1)])
        single=[]
        for i in range(1,pages+1):
            path=next(p for p in render.glob("page-*.png") if int(p.stem.split("-")[-1])==i)
            with Image.open(path) as page:
                img=page.convert("RGB")
            img.thumbnail((450,590))
            single.append(img)
        sheet=Image.new("RGB",(len(single)*460,625),"#e6e8e7")
        pen=ImageDraw.Draw(sheet)
        for i,img in enumerate(single):
            sheet.paste(img,(i*460+5,6))
            pen.text((i*460+12,595),f"{lang.upper()}  {i+1}/{pages}",fill="#182528")
        sheet.save(out/"overview.png")
        warnings=re.findall(r"^(?:Overfull .+|Missing character:.+|LaTeX Warning: (?:Citation|Reference).+)",(out/(lang+".log")).read_text(encoding="utf-8",errors="replace"),re.M)
        record[lang]=dict(pages=pages,sha256=sha(file.read_bytes()),compile_s=timing,text_extents_pt=extents,layout_warnings=warnings)
    dump(LOG/"paper_build.json",record)
    print(json.dumps(record,ensure_ascii=False,indent=2))


if __name__=="__main__":
    build()
