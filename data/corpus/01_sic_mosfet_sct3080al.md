# 1200V Silicon Carbide (SiC) Power MOSFET Datasheet — SCT3080AL & SCT3040KL

## Overview and Part Comparison
The **SCT3080AL** and **SCT3040KL** are 3rd-generation trench-gate 1200V Silicon Carbide (SiC) power MOSFETs engineered for high-efficiency EV traction inverters, onboard chargers (OBCs), and solar string inverters. Both devices are housed in a TO-247-3L or TO-247-4L Kelvin-source package rated up to a maximum junction temperature of **175 °C**.

| Parameter | Symbol | SCT3080AL | SCT3040KL | Unit |
| :--- | :--- | :--- | :--- | :--- |
| Drain-Source Voltage | V_DSS | 1200 | 1200 | V |
| Continuous Drain Current (Tc=25°C) | I_D | 31 | 55 | A |
| Continuous Drain Current (Tc=100°C) | I_D | 22 | 39 | A |
| Typ. On-Resistance (V_GS=18V, Tj=25°C) | R_DS(on) | 80 | 40 | mΩ |
| Typ. On-Resistance (V_GS=18V, Tj=150°C) | R_DS(on) | 124 | 64 | mΩ |
| Gate-Source Voltage (Recommended) | V_GS(op) | +18 / -4 | +18 / 0 | V |
| Maximum Junction Temperature | T_j,max | 175 | 175 | °C |
| Junction-to-Case Thermal Resistance | R_th(j-c) | 0.70 | 0.44 | °C/W |
| Single Pulse Avalanche Energy | E_AS | 390 | 720 | mJ |

## Gate Drive Requirements and Miller Clamp Guidelines
Unlike silicon IGBTs, SiC MOSFETs exhibit lower transconductance and require a higher positive gate bias to reach full channel inversion. For **SCT3080AL**, the recommended turn-on voltage is **+18 V** with a negative turn-off bias between **-3 V and -5 V** (nominal **-4 V**). Operating SCT3080AL at +15 V increases R_DS(on) by approximately **22%** and elevates conduction losses.

Under high dV/dt switching events (> 40 V/ns), parasitic Miller capacitance (C_gd) can inject current into the gate loop and induce parasitic false turn-on on the complementary low-side switch. Designers must place an **active Miller clamp** (threshold <= 2.0 V) within **8 mm** of the gate pin and limit external gate turn-off resistance (R_G,off) to **<= 4.7 Ω**.

## Switching Loss and Thermal Derating
At V_DD = 800 V and I_D = 15 A (Tj = 150 °C, R_G = 4.7 Ω), SCT3080AL delivers a turn-on switching energy (E_on) of **245 µJ** and turn-off energy (E_off) of **95 µJ**. Because SCT3040KL features a 4-pin Kelvin source terminal (pin 3 dedicated to gate-driver return), switching turn-on energy drops by **34%** compared to standard 3-pin TO-247 packages by eliminating common-source inductance (L_s).

For continuous operation above Tc = 100 °C, derate maximum permissible power dissipation linearly at **1.43 W/°C** for SCT3080AL and **2.27 W/°C** for SCT3040KL. Exceeding transient peak gate-source voltage (+22 V / -6 V) degrades the gate oxide dielectric reliability and voids AEC-Q101 qualification.
