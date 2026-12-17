# LLZO Garnet Solid-State Electrolyte Sintering & Performance Spec (LLZO-TA-998)

## Material Composition and Phase Purity
The **LLZO-TA-998** powder and sintered ceramic membrane specification covers Tantalum-doped Lithium Lanthanum Zirconium Oxide ($\text{Li}_{6.4}\text{La}_3\text{Zr}_{1.4}\text{Ta}_{0.6}\text{O}_{12}$) solid-state electrolytes for lithium-metal batteries. Tantalum substitution on the Zr site stabilizes the fast-ion-conducting **cubic garnet phase ($Ia\bar{3}d$)** at room temperature without requiring high-temperature Al crucible contamination.

| Property | Target Spec | Acceptable Tolerance | Characterization Method |
| :--- | :--- | :--- | :--- |
| Cubic Phase Purity | >= 98.5 wt% | Tetragonal impurity <= 1.5 wt% | Powder XRD (Cu K-alpha) |
| Bulk Ionic Conductivity (25 °C) | 0.85 mS/cm | >= 0.70 mS/cm | EIS Nyquist Fit (1 MHz – 1 Hz) |
| Relative Sintered Density | 97.5% theoretical | >= 96.0% (5.10 g/cm³ base) | Archimedes / Cross-section SEM |
| Critical Current Density (CCD) | 1.4 mA/cm² | >= 1.1 mA/cm² (at 25 °C, 5 MPa) | Li/LLZO/Li Symmetric Cell Step Test |
| Electronic Conductivity | < 10⁻⁹ S/cm | <= 5 × 10⁻⁹ S/cm | DC Polarization (1.0 V, 12 h) |

## Two-Step Sintering Protocol and Lithium Loss Mitigation
To prevent $\text{Li}_2\text{O}$ volatilization during densification, green pellets pressed at 250 MPa (CIP) are embedded in sacrificial **mother powder** containing **10 wt% excess LiOH·H₂O** inside a closed MgO crucible.
1. **Binder Burnout:** Ramp at 2 °C/min to **600 °C** and hold for 2 hours in dry air.
2. **Peak Densification Hold:** Ramp at 5 °C/min to **1180 °C** and hold for **4 hours**, followed by furnace cooling at <= 3 °C/min.

Sintering above **1220 °C** or holding longer than 6 hours induces abnormal grain growth (> 15 µm), creating grain-boundary voids that drop Critical Current Density below 0.6 mA/cm² and accelerate lithium dendrite penetration along intergranular pores.

## Moisture Sensitivity and Surface Carbonate Removal
Exposure to ambient humid air causes $\text{Li}^+/\text{H}^+$ proton exchange and forms an insulating $\text{Li}_2\text{CO}_3$ passivation crust on LLZO-TA-998 surfaces, raising interfacial area-specific resistance (ASR) from **18 Ω·cm²** to over **800 Ω·cm²**. All post-sintered pellets must be stored in an Argon glovebox ($H_2O < 0.5\text{ ppm}$, $O_2 < 0.5\text{ ppm}$). Before lithium foil lamination, dry-polish surfaces with 1200-grit SiC paper inside the glovebox and heat-treat at **400 °C for 30 minutes** under Argon or deposit a **15 nm ZnO / Au** lithiophilic interlayer.
