# 800V EV Traction Inverter EMC & Functional Safety Qualification (INV-800-G2)

## Functional Safety Architecture (ISO 26262 ASIL-D)
The **INV-800-G2** 3-phase 250 kW traction inverter is designed to **ISO 26262 ASIL-D** functional safety integrity. Upon detecting an unrecoverable over-current, DC-bus over-voltage (> 920 V), or gate-driver desaturation (DESAT) fault, the safety supervisor must transition the power stage into its defined **Safe State** within a Fault Tolerant Time Interval (FTTI) of **<= 10 ms** (target hardware reaction **< 15 µs** for DESAT).

* **Safe State Definition:** Above motor back-EMF crossover speed (**> 3,200 RPM**), activate **Active Short Circuit (ASC)** across all three low-side switches to clamp phase voltage and prevent uncontrolled DC-bus regeneration over-voltage. Below 3,200 RPM, command **Safe Torque Off (STO)** / all-switches-open (Freewheeling).
* **High-Voltage Interlock Loop (HVIL):** Continuous 12 mA ± 1 mA PWM-modulated loop (100 Hz, 50% duty cycle) daisy-chained across DC busbars and lid microswitches. Any open-circuit or short-to-battery fault triggers contactor opening within **25 ms**.

## Conducted & Radiated EMC Compliance (CISPR 25 Class 3)
To satisfy **CISPR 25 Class 3** automotive conducted emissions from 150 kHz to 108 MHz:

| Frequency Band | Test Method | Class 3 Peak Limit | INV-800-G2 Mitigation |
| :--- | :--- | :--- | :--- |
| 0.15 – 0.53 MHz (LW/AM) | Voltage Method (LISN) | 70 dBµV | Nanocrystalline common-mode choke (2.4 mH @ 100 kHz) |
| 0.53 – 1.80 MHz (AM) | Voltage Method (LISN) | 54 dBµV | Y2-rated 22 nF HV+ / HV- to chassis capacitors |
| 5.90 – 6.20 MHz (SW) | Current Probe | 39 dBµA | Active dv/dt gate-drive shaping (max 35 V/ns) |
| 76 – 108 MHz (FM) | Radiated ALSE | 42 dBµV/m | 360° braided HV cable shield termination + gasketed die-cast housing |

## DC-Link Capacitor Ripple and Passive Discharge
The DC-link bank uses a 550 µF polypropylene film capacitor rated for **180 A_RMS** ripple current at **85 °C** hotspot temperature. Following HV contactor drop-out, dual-redundant **Active Discharge** must bleed the 800 V bus down below **60 V DC within 2.0 seconds**, backed by a passive bleeder resistor network (total 120 kΩ, 40 W pulse-rated) guaranteeing < 60 V within **90 seconds** even under complete 12 V LV power loss.
