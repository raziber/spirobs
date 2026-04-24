# SpiRobs

Build, simulate, and control logarithmic spiral-shaped soft robots.

This repo contains CAD references, firmware, and simulation code for **SpiRobs** — a class of cable-driven soft robots that curl into a logarithmic spiral, inspired by octopus arms and elephant trunks. A single design scales from millimeter grippers to meter-long manipulators, printed on a desktop FDM machine in TPU and driven by just 2 or 3 cables.

Based on the design principle introduced in *Wang, Freris & Wei, "SpiRobs: Logarithmic spiral-shaped robots for versatile grasping across scales," Device, 2025* ([paper](https://doi.org/10.1016/j.device.2024.100646)).

---

## What's in here

```
.
├── cad/                  # Links to Onshape documents (CAD is hosted externally)
├── firmware/             # Motor controller code
├── simulation/           # MuJoCo models and grasping scripts
├── docs/                 # Build guides and assembly notes
└── media/                # Photos and demo clips
```

---

## Getting started

### CAD source

CAD models are hosted on **Onshape** (public, view-only). See [`cad/README.md`](cad/README.md) for per-prototype links. Export STLs from Onshape to print.

### Print a robot

Use **TPU 95A** on a desktop FDM printer (the reference build uses a Bambu Lab X1C). Units scale at a fixed ratio, so you only need one unit designed — the rest are scaled copies. Longer robots print in segments joined by dovetail connectors.

### Assemble

Thread **UHMWPE cable** through the pre-designed holes, anchor to the tip unit with a fisherman's knot, and mount the base to your motor terminal. Full steps in [`docs/assembly.md`](docs/assembly.md).

### Drive it

| Prototype | Motors | Controller |
|-----------|--------|------------|
| 2-cable (planar, 25 cm) | 2× DJI GM6020 | Robomaster Dev Board A |
| 3-cable (3D, 1 m) | 3× DJI M2006 | Robomaster Dev Board C |
| Multi-arm gripper | 2× DJI M2006 | Robomaster Dev Board C |

For grasping, pass the target's approximate polar position *(ρ, α)* — the piece-wise linear actuation in `firmware/grasp.c` handles pack → reach → wrap → grasp, with contact detection via motor current.

---

## Tunable parameters

| Parameter | Effect |
|-----------|--------|
| **Taper angle (φ)** | Smaller → larger workspace; larger → higher load, smaller min. graspable object |
| **Elastic layer thickness** | 5% of unit width (2-cable) / 10% (3-cable) is the default sweet spot |
| **Discretization step (Δθ)** | 30° default; sets the number of units |
| **Length & tip diameter** | Scaled freely — one unit design, recursive scaling handles the rest |

Geometric derivation: see the paper's *Experimental Procedures*.

---

## Citation

```bibtex
@article{wang2025spirobs,
  title     = {SpiRobs: Logarithmic spiral-shaped robots for versatile grasping across scales},
  author    = {Wang, Zhanchi and Freris, Nikolaos M. and Wei, Xi},
  journal   = {Device},
  volume    = {3},
  pages     = {100646},
  year      = {2025},
  doi       = {10.1016/j.device.2024.100646}
}
```

---

## License

MIT (see [LICENSE](LICENSE)).

The underlying design is covered by Chinese patent **CN114770585B** (Z. Wang, N. M. Freris). Commercial use may require licensing from the inventors.
