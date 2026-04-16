# MPI_ZJets — Multiple Parton Interactions in Z+jets at 13 TeV
**Author:** Matheus da Costa Geraldes (matheus.costa535@gmail.com)

---

## Physics Overview

In high-energy proton-proton collisions at the LHC, the large partonic densities
make it common for **more than one pair of partons to interact within the same
collision**. This phenomenon is known as **Multiple Parton Interactions (MPI)**.

The simplest MPI process is **Double Parton Scattering (DPS)**: two independent
hard interactions occur in the same pp collision — one producing a Z boson
(reconstructed via Z→μμ) and another producing QCD jets.

This project measures MPI contributions in **Z+jets events** at √s = 13 TeV
using CMS Run 2 data (2017H Low-PU), and extracts the **effective cross section
σ_eff**, which encodes the transverse spatial distribution of partons inside the
proton:
σ_DPS = (σ_A × σ_B) / σ_eff

## This analysis follows strategies from:
- Phys. Rev. D 93 (2016)
- Phys. Rev. Lett. 132 (2024)

---
## Dependencies

| Tool               | Version       | Purpose                           |
| ------------------ | ------------- | --------------------------------- |
| Pythia8            | 8.309         | MC event generator                |
| HepMC2             | 2.06.10       | Event record format               |
| FastJet            | 3.5.1.2       | Jet clustering & area subtraction |
| Python             | 3.11.9        | Analysis scripts                  |
| pyhepmc            | 2.16.1        | Read HepMC files in Python        |
| numpy / matplotlib | latest        | Histogramming and plotting        |

--
## Data

MC events and CMS data are stored on EOS CMS. See data/README.md for full paths and dataset descriptions. No data files are versioned in this repository.

--

