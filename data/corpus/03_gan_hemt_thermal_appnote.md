# 650V GaN HEMT Thermal Design & Parasitic Inductance Application Note (GS66508T & GS66516B)

## Package Thermal Architecture
Gallium Nitride High-Electron-Mobility Transistors (**GS66508T** top-cooled 30 A and **GS66516B** bottom-cooled 60 A) achieve switching frequencies exceeding 500 kHz with zero reverse-recovery charge (Q_rr = 0 nC). Because lateral GaN devices lack an avalanche breakdown mechanism, voltage overshoot during turn-off must remain strictly below **650 V continuous / 750 V transient (<= 1 µs)**.

| Device | Cooling Orientation | R_DS(on) @ 25°C | Max Current (Tc=25°C) | Gate Threshold V_GS(th) | R_th(j-c) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| GS66508T | Top-side cooled (GaNPX) | 50 mΩ | 30 A | 1.7 V | 0.50 °C/W |
| GS66516B | Bottom-side cooled (GaNPX) | 25 mΩ | 60 A | 1.7 V | 0.30 °C/W |

## Power Loop Inductance and PCB Layout Rules
To prevent destructive drain-source ringing at 100 V/ns slew rates, total power loop inductance (L_loop) across the half-bridge and DC-link decoupling capacitors must not exceed **2.2 nH**. Place low-ESL 0603 X7R ceramic bypass capacitors (100 nF, 1000 V rated) on the top copper layer directly adjacent to Drain and Source pads, using a solid inner ground return plane on Layer 2 spaced **0.10 mm (4 mil)** beneath Layer 1 to exploit magnetic flux cancellation.

## Dead-Time Optimization and Reverse Conduction
GaN HEMTs do not have an intrinsic PN body diode; instead, reverse conduction occurs through the 2DEG channel once V_SD exceeds `|V_GS(off)| + V_GS(th)`. If negative turn-off bias is set to **-3.0 V**, reverse-conduction forward voltage drop reaches **~4.7 V**, causing severe third-quadrant dead-time losses at high switching frequencies.

For **GS66508T** operating at 300 kHz, minimize dead time to **40 ns – 65 ns** and keep negative gate bias modest (**-1.5 V** or **0 V** with ultra-low gate loop inductance < 1.5 nH). Maximum allowed junction temperature is **150 °C**; thermal shutdown telemetry on the companion gate driver should trigger at **135 °C** to preserve a 15 °C safety margin.
