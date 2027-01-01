"""Compile the W2-025 direct write kernel with a local C compiler."""
import hashlib
import os
from pathlib import Path
import subprocess

SOURCE = r"""
void write_direct(float *state, const long long *slots, const double *keys,
                  const double *phases, const double *values, const double *gates,
                  const unsigned char *high, int n, double threshold, unsigned char *selected) {
    for (int i = 0; i < n; ++i) {
        const double *p = phases + 64*i, *k = keys + 6*i, *v = values + 32*i;
        float *cell[2] = {state + 256*slots[i], state + 256*(1024+slots[n+i])};
        double energy[2] = {0,0};
        unsigned char mask = 0;
        for (int a = 0; a < 2; ++a) {
            float *f = cell[a]+192;
            double sum = 0, projection = 0;
            for (int j = 0; j < 32; ++j) {
                double x = f[j], y = f[32+j];
                double u = x*p[j]+y*p[32+j];
                sum += x*x+y*y;
                projection += u*u;
            }
            if (projection > threshold*threshold*sum) mask |= 1<<a;
            if (high[i]) {
                energy[a] = sum;
                for (int j = 0; j < 192; ++j) {
                    double x = cell[a][j];
                    energy[a] += x*x;
                }
            }
        }
        if (!mask && high[i]) mask = energy[1] < energy[0] ? 2 : 1;
        selected[i] = mask;
        for (int a = 0; a < 2; ++a) {
            if (!(mask & (1<<a))) continue;
            float *f = cell[a];
            for (int j = 0; j < 32; ++j) {
                double pred = 0;
                for (int r = 0; r < 6; ++r) pred += f[r*32+j]*k[r];
                double delta = (v[j]-pred)*gates[i];
                for (int r = 0; r < 6; ++r) f[r*32+j] += k[r]*delta;
            }
            double dot = 0, signature[64];
            for (int j = 0; j < 64; ++j) {
                signature[j] = p[j]*v[j%32];
                dot += f[192+j]*signature[j];
            }
            double weight = (1-dot)*gates[i];
            for (int j = 0; j < 64; ++j) f[192+j] += weight*signature[j];
        }
    }
}
"""

if __name__ == "__main__":
    build = Path("build")
    build.mkdir(exist_ok=True)
    if os.name == "nt":
        path = build / "W2-kernel-025.dll"
        (build / "kernel.c").write_text(SOURCE, encoding="utf-8")
        subprocess.run(["cl", "/nologo", "/O2", "/fp:strict", "/LD", "kernel.c",
                        "/link", "/EXPORT:write_direct", "/OUT:" + path.name],
                       cwd=build, check=True)
    else:
        path = build / "W2-kernel-025.so"
        subprocess.run(["gcc", "-O3", "-ffp-contract=off", "-fPIC", "-shared", "-x", "c",
                        "-o", str(path), "-"], input=SOURCE.encode(), check=True)
    print(hashlib.sha256(path.read_bytes()).hexdigest())
