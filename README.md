# Deterministic Phase Memory

[Zenodo preprint v3.0](https://doi.org/10.5281/zenodo.25888411) · [PDF](paper/paper1_v3_zenodo.pdf) · [LaTeX source archive](paper/paper1_v3_arxiv.zip)

[Try the live demo](https://cellwave.78-17-190-244.sslip.io/) · Revoke a fictional fact and its dependent records, or compare CellWave-Pro with delay channels on and off.

Maksim Sitnikov · Research release v3

[Zenodo preprint v2.0](https://doi.org/10.5281/zenodo.25886598) · [PDF](paper/paper1_v2_zenodo.pdf) · [LaTeX source archive](paper/paper1_v2_arxiv.zip)

Version 2 adds references and corrects the phase matching equation to reflect the CPU kernel. The measurements are unchanged.

[Preprint v1.0](https://doi.org/10.5281/zenodo.25877603) · [PDF](paper/paper1_v1_zenodo.pdf) · [LaTeX source](paper/paper1_v1_zenodo.tex)

What happens to a delivery note when you revoke the address it came from? That is one way to picture the problem. I ran 300 synthetic histories with a secret and an unrelated record in each. With the source links intact, no derived record revealed the secret after revocation. All 300 unrelated records were still readable. I then removed one required link and repeated the test. This time every history leaked. The v3 paper reports this experiment (W2-026) separately from the four tables you can rebuild here.

To check the results on your own machine, start with the CPU tests below. They cover versioned records, the provenance graph and the native phase write kernel. The scripts rebuild the four tables and figures from saved measurements. You can run them offline without model weights or a training corpus.

## Architecture

**VersionCube** stores a value, a version and a source in each of 32 slots per batch item. A newer version replaces the previous triple. An identical replay is accepted, while a conflicting write at the same version is rejected. A negative value or source hides the slot from direct and phase reads.

**Provenance** tracks edges from sources to derived claims. Revocation traverses descendants with a visited set, so cycles terminate. Name resolution identifies a node even after revocation. Use [active_id](memory/lookup.py) to check status before returning data. The graph and cube are separate components.

**Phase C kernel** writes to two candidate banks. A phase projection decides whether a cell matches. A high priority write with no match selects the lower energy cell. The kernel updates the prediction residual and a phase signature.

The native function expects contiguous buffers. For n writes, use float32 state of shape (2, 1024, 256) and int64 slots of shape (2, n), with all indices in [0, 1023]. Bank 2 starts at slots[n] in the flattened array. Keys, phases, values and gates use float64 with shapes (n, 6), (n, 64), (n, 32) and (n,). The priority flags and output masks use uint8 with shape (n,). Validate the inputs before calling C.

The 200,000 key registry in Table 1 was a separate deployment. Its exact lookup bypassed language model inference. The 32-slot cube and standalone graph do not implement that deployment.

## Recorded measurements

| Workload | Result |
| --- | --- |
| P254 deferred write | Median acknowledgment 0.027049 ms across 200 writes |
| P256 exact lookup at 200,000 keys | 1,000 of 1,000, median 0.04555 ms, p95 0.08520 ms |
| P256 source revocation | 0 leaks in 64 checks, 64 of 64 neighbors retained |
| W2-025 at 16,384 tokens | 1.450130 s versus 54.283842 s for the dictionary, 37.43× faster |
| W2-025 chain retrieval | 339 of 384 correct, 332 after gating, 0 false answers in 1,536 negative checks |

The write time excludes deferred indexing. The speedup compares total CPU write and read time for the same workload. Earlier P254 tests recorded 4 leaks in 32 checks. The P255 model-assisted path returned 986 of 1,000 correct answers. These measurements do not establish universal deletion or zero hallucination.

## Rebuild on CPU

Use Python 3.13 in a fresh virtual environment. Run from the repository root.

```sh
python -m pip install -r requirements.txt
python -B -m benchmarks.paper1_tables
```

The command checks all 21 archive hashes, writes to build/ and verifies all 12 table files byte for byte. It compares decoded PNG pixels because metadata can differ. The four regenerated PDF files may depend on the rendering environment. The original files stay in [runs/paper1_release](runs/paper1_release).

| Table | Data | Figure |
| --- | --- | --- |
| 1. Registry scale and revocation | [CSV](runs/paper1_release/table1_memory_200k.csv) | [PDF](runs/paper1_release/paper1_memory_200k.pdf) |
| 2. CPU phase retrieval | [CSV](runs/paper1_release/table2_phase_cpu_w2025.csv) | [PDF](runs/paper1_release/paper1_phase_cpu.pdf) |
| 3. Language model comparisons through 300M targets | [CSV](runs/paper1_release/table3_isoflops_300m.csv) | [PDF](runs/paper1_release/paper1_isoflops.pdf) |
| 4. Negative ablations and refusals | [CSV](runs/paper1_release/table4_negative_ablations.csv) | [PDF](runs/paper1_release/paper1_ablations.pdf) |

## Run component checks

Use GCC on Linux or a Visual Studio x64 developer prompt on Windows. The compiler writes only to build/.

```sh
python -B -m benchmarks.w2_kernel_025
python -B -m unittest benchmarks.test_memory
```

The optional VersionCube check uses the CPU distribution of PyTorch.

```sh
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -B -m unittest benchmarks.test_cube
```

These synthetic tests exercise state changes, revocation and native writes. They do not rerun the historical latency trials or the full W2-025 workload.

## Data provenance

The [original manifest](runs/paper1_release/MANIFEST_SHA256.json) records 48 upstream inputs and 21 outputs. Its input hashes identify the original files, including private inputs that are omitted here. The release builder uses [measurement records](runs/measurements.json) keyed by the original source labels. They retain numeric samples, flags and checkpoint summaries. The W2-025 CSV is unchanged. Table 4 uses the archived P281 breakdown without replaying the question panel. The release does not include raw conversations, model weights or the original inference stack.

To check the exported files independently, run `python -B -m benchmarks.audit`. See [citation metadata](CITATION.cff) and the [MIT license](LICENSE).
