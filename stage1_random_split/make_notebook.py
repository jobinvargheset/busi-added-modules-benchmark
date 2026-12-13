"""Build the notebooks from matpuseg_rerun.py (# %% cells).
  matpuseg_rerun.ipynb        Kaggle version (unchanged behaviour)
  matpuseg_rerun_colab.ipynb  Colab version: Drive output, data download, resume after disconnect
Usage: python make_notebook.py"""
import json, os, re
here = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(here, "matpuseg_rerun.py"), encoding="utf8").read()

def cells_from(text):
    out = []
    for block in re.split(r"^# %%", text, flags=re.M)[1:]:
        head, _, body = block.partition("\n")
        if head.strip() == "[markdown]":
            md = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in body.strip().splitlines())
            out.append({"cell_type": "markdown", "metadata": {}, "source": md})
        else:
            out.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": body.strip("\n")})
    return out

def write(name, cells, meta_extra=None):
    for i, c in enumerate(cells): c["id"] = f"c{i}"
    meta = {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"}}
    meta.update(meta_extra or {})
    json.dump({"nbformat": 4, "nbformat_minor": 5, "cells": cells, "metadata": meta},
              open(os.path.join(here, name), "w", encoding="utf8"), indent=1)
    print(name, len(cells), "cells")

write("matpuseg_rerun.ipynb", cells_from(src))

colab = cells_from(src)
colab[0] = {"cell_type": "markdown", "metadata": {}, "source":
            "# Paper 4 rerun on Google Colab: MATPUSeg vs baselines on BUSI, zero-shot on BUS-BRA\n"
            "Same code and design as the Kaggle notebook (see DESIGN.md). Results go to Google Drive, and a checkpoint is "
            "saved every 5 epochs, so after a disconnect you just **Run all** again and it continues.\n\n"
            "1. Runtime > Change runtime type > **T4 GPU**.  2. Runtime > **Run all**, and allow Google Drive access.\n\n"
            "The `PART = \"A\"` line further down is overridden by `PART` in the setup cell."}
setup = open(os.path.join(here, "colab_setup_cell.py"), encoding="utf8").read().strip("\n")
colab.insert(1, {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": setup})
write("matpuseg_rerun_colab.ipynb", colab,
      {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}})
