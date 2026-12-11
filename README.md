# LF-3DGS Synthetic Plenoptic Ray Tracer (`lf-3dgs-datagen`)

Monte Carlo ray tracer of an unfocused plenoptic (light-field) camera generating 3D particle fields, $22\times22$ sub-aperture image (SAI) stacks and ground-truth coordinates for the manuscript:

> **Explicit optical addressing exposes shortcut failure modes and trade-offs in light-field particle reconstruction**
> Puti Yan, Yukun Li, Tianchi Li, Shaoxiong Cai, Guopei Liu, Guiqi Li, Jiangbo Peng and Zhen Cao

- **Reconstruction, baselines & analysis repository**: [lin278804-ops/lf-3dgs-project](https://github.com/lin278804-ops/lf-3dgs-project)
- **Compiled source data, provenance manifest & 44 trained checkpoints**: Zenodo [`10.5281/zenodo.24521695`](https://doi.org/10.5281/zenodo.24521695)
- **Licence**: Apache-2.0 ([LICENSE](LICENSE))

---

## Ray-Tracing Pipeline

```text
Seeding concentration (ppm), tracer diameter, physical volume
        │
        ▼
generate_particle_point_clouds     3D particle centres + Gaussian point clouds (σ = radius / 3)
        │
        ▼
LightFieldCamera.generate_light_field_image
        Ray tracing through circular main-lens aperture onto square-packed MLA (virtual baffling)
        │
        ▼
generate_sai_array                 (view_s, view_t, mla_row, mla_col) = (22, 22, 186, 232)
        │
        ▼
.npz archive: sai_stack, particle_centers, particle_grid_gt, rng_seed
```

## Baseline Camera Prescription

| Parameter | Value |
|---|---|
| Microlens array (MLA) | $186 \times 232$ square-packed, pitch $P = 0.099$\,mm |
| Sensor & angular grid | $4{,}096 \times 5{,}120$, pixel pitch $p = 0.0045$\,mm ($22 \times 22$ SAIs) |
| Main lens | Focal length $F = 100$\,mm, aperture $D = 25$\,mm, object distance $L = 200$\,mm |
| Baseline microlens focal length | $f = 0.80$\,mm (17-configuration sweep spans $f = 0.70$–$1.20$\,mm and $F/L$ shifts) |
| Measurement volume | $x \in [-10, +10]$\,mm, $y \in [-8, +8]$\,mm, $z \in [-5, +5]$\,mm |
| Native voxel grid | $64 \times 128 \times 128$ ($0.156 \times 0.125 \times 0.156$\,mm) |
| Ray budget per tracer | 50 Gaussian points $\times$ 1,000 rays/point |

All simulated cohorts in the manuscript (`lightfield_dataset9`, `sealed2_std`, $2\times$/$3\times$ density, 30/70\,µm diameter, 17 optical configurations, rigid shifts and non-rigid 3D shear + Lamb–Oseen vortex fields) are deterministically reproducible from their recorded random seeds using `paper/experiments/gen.py` in `lf-3dgs-project`.

## Environment & Smoke Check

Verified with Python 3.10+, NumPy `2.2.6`, SciPy `1.15.3`, Matplotlib, OpenCV and tqdm.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/smoke_check.py   # prints SMOKE_OK in a few seconds on CPU
```

## Funding

Supported by the National Natural Science Foundation of China (NSFC), grant `62675069`.
