"""
Minimal notebook builder: executes code cells in a shared namespace,
captures stdout + matplotlib figures as real outputs, and writes a
valid nbformat-4 .ipynb file -- without needing jupyter/nbconvert installed.
"""
import io, sys, json, base64, contextlib, traceback
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def md(text):
    return {"type": "markdown", "text": text}


def code(src):
    return {"type": "code", "text": src}


def _fig_to_png_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=110)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("ascii")


def build_notebook(cells, out_path, kernel_name="python3"):
    namespace = {}
    nb_cells = []
    exec_count = 0

    for cell in cells:
        if cell["type"] == "markdown":
            nb_cells.append({
                "cell_type": "markdown",
                "metadata": {},
                "source": cell["text"].splitlines(keepends=True),
            })
            continue

        exec_count += 1
        src = cell["text"]
        outputs = []
        buf = io.StringIO()
        plt.close("all")
        before_figs = set()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile(src, "<cell>", "exec"), namespace)
        except Exception:
            tb = traceback.format_exc()
            outputs.append({
                "output_type": "error",
                "ename": "Error",
                "evalue": "See traceback",
                "traceback": tb.splitlines(),
            })
            print(f"!!! ERROR in cell {exec_count} !!!\n{tb}", file=sys.stderr)

        text_out = buf.getvalue()
        if text_out:
            outputs.insert(0 if not outputs else len(outputs), {
                "output_type": "stream",
                "name": "stdout",
                "text": text_out.splitlines(keepends=True),
            })

        fignums = plt.get_fignums()
        for n in fignums:
            fig = plt.figure(n)
            b64 = _fig_to_png_b64(fig)
            outputs.append({
                "output_type": "display_data",
                "data": {"image/png": b64, "text/plain": ["<Figure>"]},
                "metadata": {},
            })
        plt.close("all")

        nb_cells.append({
            "cell_type": "code",
            "execution_count": exec_count,
            "metadata": {},
            "source": src.splitlines(keepends=True),
            "outputs": outputs,
        })

    nb = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": kernel_name,
            },
            "language_info": {"name": "python", "version": "3.10"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print(f"Wrote {out_path} with {len(nb_cells)} cells ({exec_count} executed).")
