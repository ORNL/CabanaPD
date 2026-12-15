---
title: 'CabanaPD: A Performance-Portable C++ Library for Peridynamics'
tags:
  - C++
  - Kokkos
  - Cabana
  - peridynamics
  - mechanics
authors:
  - name: Samuel Temple Reeve^[corresponding author]
    orcid: 0000-0002-4250-9476
    affiliation: 1
  - name: Pablo Seleson
    affiliation: 1
  - name: Jakob Bludau
    affiliation: 1
  - name: Austin Isner
    affiliation: 1
  - name: Kinan Bezem
    affiliation: 2
  - name: Irán Shepherd
    affiliation: 3
  - name: Jacob Hauck
    affiliation: 4
affiliations:
  - name: Oak Ridge National Laboratory, Oak Ridge, TN, USA
    index: 1
  - name: University of Tennessee, Knoxville, TN, USA
    index: 2
  - name: Unaffiliated
    index: 3
  - name: Missouri University of Science and Technology, Rolla, MO, USA
    index: 4
date: 30 November 2026
bibliography: paper.bib
---

# Summary

Prediction of mechanical behavior and ultimate failure is crucial across science
and engineering, aiding experimental discovery and increasingly supporting data
driven and machine learning methods. `CabanaPD` is a performance portable
peridynamics (PD) application, designed to predict material mechanics and
failure. The PD method is a nonlocal reformulation of continuum mechanics, often
implemented using a mesh-free particle-based approach. Through an
integro-differential form PD is particularly well suited to simulating cracking
and discontinuities. `CabanaPD` is built on the Kokkos [@kokkos] and Cabana
[@cabana] libraries, where the former provides portable threaded parallelism
across hardware architectures, including multi-core CPUs and GPUs, and the
latter provides particle simulation data structures, algorithms, and distributed
parallelism. In addition to the core PD module, `CabanaPD` also includes
discrete element method (DEM) support for standalone granular media simulations
and for hybrid DEM-PD simulations of mechanics with contact between bodies.
`CabanaPD` provides a library for PD and DEM mechanics models and many examples
demonstrating the use of the library across problems of interest.


# Statement of need

All computational methods require continual effort for high performance
computing (HPC) implementations that are effectively parallel, portable across
hardware, and programmable by end users [@ppp]. This is particularly necessary
in relatively new methods such as peridynamics, introduced in 2000 by Silling
[@silling]. Within the peridynamic formulation, for a bounded body
$\mathcal{B}\subset \mathbb{R}^3$, the equation of motion for a material point
 ${\bf x} \in \mathcal{B}$ at time $t\geqslant 0$ is:

$$
\rho
\frac{\partial^2 {\bf u}}{\partial t^2}({\bf x},t)
= \int_{\mathcal{H}_{\bf x}} {\bf f}({\bf x}^\prime, {\bf x},t) dV_{\bf x^\prime} + {\bf b}({\bf x},t),
$$

where $\mathbf{x}$ denotes the position in the reference configuration, $\rho$ is the mass density, ${\bf u}$ is the displacement field, ${\bf f}$ is the bond force function, ${\bf b}$ is a prescribed body force density, and $\mathcal{H}_{\bf x}$ is the nonlocal neighborhood of ${\bf x}$ defined by
$$
\mathcal{H}_{\bf x}:=\lbrace {\bf x}^\prime \in \mathcal{B}: \lVert{\bf x}^\prime -{\bf x}\rVert\leqslant \delta \rbrace,
$$
where $\|\cdot\|$ denotes the Euclidean norm, $\delta>0$ is the maximum distance over which nonlocal interactions occur (called the horizon), and ${\bf x}^\prime\in\mathcal{H}_{\bf{x}}$ denotes a neighboring material point.

The calculation of interactions within this neighborhood is computationally the
most expensive part of the method and scales approximately cubicly with
$\delta$. Peridynamics is thus considered a computationally expensive method
with neighbor interactions per particle easily into the thousands for well
converged calculations. Fortunately, this also is an opportunity for
parallelization, as the forces on every particle can be computed in parallel in
a memory-bound parallel for loop. Therefore, peridynamics can strongly benefit
from the computational power of both GPUs and distributed computing. While there
are many high-quality peridynamics solvers available in the literature, none can
currently fully leverage leadership supercomputing capabilities or have clear
paths to running on future hardware without substantial development effort. In
addition, many currently available packages exist as additions to larger
computational frameworks, complicating the build, usage, or extension of the
peridynamic capabilities themselves.

# State of the field

Many high quality, scalable, open source codes exist for the peridynamic method;
however, most are not GPU-capable [@pdlammps; @peridigm; @peridem; @moose].
Others focus instead on high-performance for a single programming model
including `CUDA` for NVIDIA GPUs [@wang2022; @zhong2023] and `HPX` on CPU
[@nlmech]. Still other PD packages are available that focus on ease of
programming and use through languages like Python and MATLAB
[@peripy; @perifast; @pdmatlab2d]. While many of these existing packages cover
multiple of these categories, such as `PeriPy` implementing a portable solver
with Python on top of OpenCL, `CabanaPD` is unique in focusing on providing both
a scalable and performance portable peridynamics solution. Some of the
aforementioned codes are built upon underlying computational frameworks similar
to our approach with `Cabana`; however, `Cabana` is a far simpler dependency
than those such as `Trilinos` [@peridigm] and purposefully generalized rather
than an extension from other methods such as the molecular dynamics code
`LAMMPS` [@pdlammps] or finite element framework `MOOSE` [@moose].

Many more open source DEM packages are available than exist for PD [@blaze], but
the number of performance portable options are still limited. `ExaDEM` has
direct support for OpenMP and CUDA together with MPI, but not additional
hardware backend options [@exadem]. While not the primary focus of `CabanaPD`,
it additionally serves as a standalone performance portable DEM solver.

We specifically note one final difference from the existing `PeriDEM` package
[@peridem], which focuses on fracture in granular media using DEM+PD, while
`CabanaPD` is primarily a PD code which also includes hybrid DEM+PD
capabilities.


# Software Design

The design of `CabanaPD` centers around the fundamental components of a
peridynamics simulation discretized using particles: The forces constituting the
interaction between particles need to be defined and the displacement of the
particles needs to be integrated in time. The `Particles` class stores all
per-particle fields with flexibility across different types of simulations, the
`Forces` are calculated using those fields and the user-specified `ForceModel`
(or other models which define the same interfaces), and either `VelocityVerlet`
explicit time stepping or adaptive dynamic relaxation (ADR) quasi-static updates
[@wang2018] are used to evolve the particle displacements in time. In addition,
constructing and iterating over neighbor lists is handled through the `Neighbor`
class, `Comm` communicaties particle fields for distributed memory simulations,
and many options exist for per-particle, region-based, or global output.

`CabanaPD` currently includes both bond-based[@silling] and
state-based[@silling2007] PD force models (PMB and LPS, respectively), as well
as repulsive contact and DEM forces in the form of Johnson–Kendall–Roberts
(JKR). For the PD models, variants with elastic behavior or
elastic-perfectly-plastic mechanics are available, as well as an optional
critical bond stretch failure criterion. The design of `CabanaPD` intends to
make it easy to add models for mechanics and failure, as needed. Multi-material
systems can be modeled using combinations of these force models with either
averaged or explicit cross-terms. Additional utilities include application of
particle-based boundary conditions and creation of pre-cracked regions.
Multi-physics is currently enabled within `CabanaPD` for thermo-mechanics with
an optional `HeatTransfer` module. Further coupled physics terms are possible
and planned as future work.

Leveraging the `Cabana` library is fundamental across the neighbor list
operations and distributed communication, separating concerns to allow
`CabanaPD` to focus primarily on the peridynamic-specific operations. The
`Cabana` library was created through the U.S. Department of Energy Exascale
Computing Project (ECP) to support a wide array of particle applications
[@copa]. In addition to use for mesh-free PD and DEM, it has been used to
implement hybrid particle-mesh methods including multi-particle collision
dynamics [@mpcd], the method of local corrections (MLC) [@mlc], and the Pandya
and Shkoller z-model method [@beatnik]. For `CabanaPD` the background grid is
used for particle initialization and distributed communication.

This `Cabana`-based design also simplifies future extensions such as potential
use of `ArborX`, a `Kokkos`-based library for performance portable geometric
search, to accelerate neighbor search and/or iteration through the existing
`Cabana` interface [@arborx]. `CabanaPD` also requires `MPI` and the
`nlohmann::json` library for input parsing; `HDF5` is optional for particle
visualization.

# Examples and performance

Figure 1 exemplifies `CabanaPD`'s capabilities across mechanics, fracture,
contact, granular media, and thermomechanics. All problems shown are available
in the repository. The elastic wave problem shows the final state of a
prescribed initial Gaussian displacement [@elastic-wave]. The Kalthoff-Winkler
problem shows the strain energy density highlighting the characteristic crack
angle from impact on a prenotched steel plate [@kalthoff-winkler].

![CabanaPD example problems: elastic wave, Kalthoff-Winkler, powder heap, fragmenting cylinder, thermal shock, and fiber composite.\label{fig1}](Fig1.png){width=100%}

 - Missing descriptions: Fig 1
    - Fragmentation [@fragmentation]
    - Thermomechanics [@thermomechanics]
    - Heap
    - Composite

As a representative problem, the Kalthoff Winkler problem was run across both
the CPU and GPU on the OLCF Frontier machine. Both pair and state-based models
are compared, with an approximate factor of two expense between the two on both
hardware options.

![CabanaPD performance on Frontier for the a) PMB pair model and b) LPS state-based model.\label{fig2}](Fig2.png){width=100%}

Scaling up to 1000 nodes was also performed for both strong and weak tests on
Frontier GPUs. Parallel efficiency of XXX was achieved across for this benchmark
problem.

![CabanaPD a) weak and b) strong scaling on Frontier.\label{fig3}](Fig3.png){width=100%}

# Research Impact Statement

`CabanaPD` has been used in research spanning mechanics of structural materials
[@juneja2026] and biological structures [@cole2026]. The former focuses on
cracking and damage in tungsten for fusion plasma facing components, while the
latter considers rupture of blood vessels within a multiscale framework.
Additional work has used `CabanaPD` as the peridynamics engine for fast
surrogate model construction [@juneja2026automated; @kassab2026]. In addition,
`CabanaPD` was previously highlighted as a scalable `Cabana`-based particle
method implementation [@reeve2024]. Continuing work includes using `CabanaPD` to
understand the mechanics and failure of fiber-reinforced composites, materials
for fission and fusion energy, and more.

# AI usage disclosure

AI tools were not used in writing this manuscript.

AI tools were used only in prototyping code and initial drafts of documentation.
All `CabanaPD` code has been reviewed by human developers.


# Acknowledgments

This work was originally funded through Oak Ridge National Laboratory Directed
Research and Development (LDRD). Additional funding through the Exascale
Computing Project (17-SC-20-SC), a collaborative effort of the U.S. Department
of Energy’s (DOE) Office of Science and the NNSA; joint funding from the U.S.
DOE Office of Critical Minerals and Energy Innovation's (CMEI) Advanced
Materials and Manufacturing Technologies Office (AMMTO) and U.S. DOE Office of
Science Advanced Scientific Computing Research (ASCR) Program; and U.S. DOE
Fusion Energy Sciences (FES).

This manuscript has been authored by UT-Battelle, LLC under Contract No.
DE-AC05-00OR22725 with the U. S. Department of Energy (DOE). The publisher, by
accepting the article for publication, acknowledges that the United States
Government retains a non-exclusive, paid-up, irrevocable, world-wide license to
publish or reproduce the published form of this manuscript, or allow others to
do so, for United States Government purposes. The DOE will provide public access
to these results of federally sponsored research in accordance with the DOE
Public Access Plan.

This research used resources of the Oak Ridge Leadership Computing Facility at
the Oak Ridge National Laboratory, which is supported by the Advanced Scientific
Computing Research programs in the Office of Science of the U.S. Department of
Energy under Contract No. DE-AC05-00OR22725.

# References
