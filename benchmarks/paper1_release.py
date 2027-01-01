"""Build the presentation from measured rows only. Run at the repository root."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = Path("build")
W2 = Path("runs/worker2/experiments")
SHA = "24f1ca07c06bc6c1128b6054cb7e4fc3761323f351cf16dcf389d262deb2b0b8"
measurements = json.loads(Path("runs/measurements.json").read_bytes())
outputs = []
colors = ["#245475", "#c25539", "#227f71", "#967524", "#7954a1"]
plt.rcParams.update({"pdf.fonttype":42, "font.size":11, "axes.spines.top":False,
                     "axes.spines.right":False, "axes.grid":True, "grid.alpha":.18,
                     "axes.axisbelow":True, "font.family":"DejaVu Sans"})


def read(path):
    return Path(path).read_bytes()


def load(path):
    name = Path(path).as_posix()
    if name in measurements:
        return measurements[name]
    return json.loads(read(path))


def table(name, rows, raw=None):
    csv_path = OUT/(name+".csv")
    if raw is None:
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    else:
        csv_path.write_bytes(raw)
    dest = OUT/(name+".json")
    dest.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8", newline="\r\n")
    outputs.extend([csv_path,dest])


def export(fig, name, note):
    fig.text(.04,.025,note,fontsize=9,color="#344962")
    fig.tight_layout(rect=(0,.08,1,.95))
    for ext in ["pdf","png"]:
        path = OUT/(name+"."+ext)
        fig.savefig(path, dpi=300, metadata={"Creator":"Cellular Dynamics Lab"})
        outputs.append(path)
    plt.close(fig)
