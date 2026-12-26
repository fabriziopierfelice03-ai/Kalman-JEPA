"""
scripts/validate_paper.py — Validates LaTeX syntax, citations, figure paths, and cross-references.
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEX_PATH = os.path.join(ROOT, "paper", "kalman_lejepa_paper.tex")
BIB_PATH = os.path.join(ROOT, "paper", "references.bib")
PAPER_DIR = os.path.join(ROOT, "paper")


def main() -> int:
    with open(TEX_PATH, "r", encoding="utf-8") as f:
        tex = f.read()
    with open(BIB_PATH, "r", encoding="utf-8") as f:
        bib = f.read()

    errors = []

    # 1. Check balanced environments (\begin{X} == \end{X})
    begins = re.findall(r"\\begin\{([^}]+)\}", tex)
    ends = re.findall(r"\\end\{([^}]+)\}", tex)
    if len(begins) != len(ends):
        errors.append(f"Unbalanced environments: {len(begins)} begins vs {len(ends)} ends")

    # 2. Check all \cite{...} exist in references.bib
    bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
    cite_blocks = re.findall(r"\\cite[a-z]*\{([^}]+)\}", tex)
    cited_keys = set()
    for blk in cite_blocks:
        for k in blk.split(","):
            k = k.strip()
            if k:
                cited_keys.add(k)
    missing_cites = sorted(cited_keys - bib_keys)
    if missing_cites:
        errors.append(f"Missing BibTeX keys: {missing_cites}")

    # 3. Check all \ref{...} / \eqref{...} have a matching \label{...}
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = set(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", tex))
    missing_refs = sorted(refs - labels)
    if missing_refs:
        errors.append(f"Undefined \\ref labels: {missing_refs}")

    # 4. Check all \includegraphics paths exist on disk
    imgs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
    missing_imgs = []
    for img in imgs:
        p = os.path.join(PAPER_DIR, img)
        if not os.path.exists(p):
            missing_imgs.append(img)
    if missing_imgs:
        errors.append(f"Missing figure files: {missing_imgs}")

    # 5. Check no unescaped TODO / FIXME / TBD
    todos = re.findall(r"\b(?:TODO|FIXME|TBD|XXX)\b", tex)
    if todos:
        errors.append(f"Found placeholder markers in LaTeX: {todos}")

    print(f"[LaTeX Audit] Labels={len(labels)} | Refs={len(refs)} | BibKeys={len(bib_keys)} | Cited={len(cited_keys)} | Figures={len(imgs)}")
    if errors:
        for e in errors:
            print(f"  [ERROR] {e}")
        return 1
    print("[LaTeX Audit] PASSED 100% — 0 errors, all citations, refs, and figures verified!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
