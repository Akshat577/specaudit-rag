# 48V 100Ah LiFePO4 Battery Pack & Smart BMS Specification (LFP-48V-100AH / BMS-CTRL-X4)

## System Architecture and Electrical Ratings
The **LFP-48V-100AH** is a 16S1P Lithium Iron Phosphate (LiFePO4) industrial energy storage module managed by the **BMS-CTRL-X4** automotive-grade Battery Management System. The module complies with **IEC 62619** stationary storage safety standards and supports up to 8 parallel strings over isolated CAN 2.0B (500 kbps).

| Specification | Value | Condition / Notes |
| :--- | :--- | :--- |
| Nominal Voltage / Capacity | 51.2 V / 100 Ah | 16S LiFePO4 prismatic cells (5.12 kWh) |
| Operating Voltage Window | 43.2 V – 58.4 V | 2.70 V/cell cutoff to 3.65 V/cell peak |
| Max Continuous Charge / Discharge | 80 A / 120 A | At 25 °C ambient |
| Peak Pulse Discharge (10 s) | 220 A | Triggers short-circuit protection above 300 A |
| Cell Passive Balancing Current | 150 mA per channel | Active above 3.42 V when delta-V > 15 mV |
| Operating Temperature (Charge) | 0 °C to +55 °C | Low-temp charge lockout below 0 °C |
| Operating Temperature (Discharge) | -20 °C to +60 °C | Derated above +50 °C |

## Protection Fault Codes and Recovery Thresholds
The **BMS-CTRL-X4** controller executes deterministic hardware and firmware fault isolation across cell voltage, pack current, and NTC thermistor channels (6 NTC probes per pack).

| Fault Code | Trigger Condition | Action Delay | Recovery / Reset Behavior |
| :--- | :--- | :--- | :--- |
| FLT-101 | Cell Over-Voltage >= 3.70 V | 500 ms | Opens charge FET; auto-clears when all cells <= 3.50 V |
| FLT-102 | Cell Under-Voltage <= 2.55 V | 1000 ms | Opens discharge FET; requires charge current >= 2 A or CAN reset |
| FLT-104 | Charge Over-Current > 95 A | 200 ms | Opens charge FET; 60 s cooldown timer before re-close |
| FLT-105 | Short-Circuit Discharge > 300 A | 250 µs | Hardware latch open; requires manual power cycle or CAN clear (0x7E0) |
| FLT-107 | Charge Under-Temperature < 0 °C | 1500 ms | Blocks charge; enables optional 120 W silicone heater pad until T >= +5 °C |
| FLT-108 | Cell Voltage Imbalance > 250 mV | 5000 ms | Derates max charge current to 20 A and flags maintenance alert |

## CAN Telemetry Frame Map
Telemetry frames broadcast every 100 ms on CAN IDs `0x351` (Charge/Discharge Limits), `0x355` (SOC/SOH State), and `0x356` (Pack Voltage, Current, Max Cell Temp). State-of-Charge (SOC) uses Coulomb counting fused with an Extended Kalman Filter (EKF) recalibrated at the flat OCV plateau knees (< 15% and > 92% SOC), achieving <= **2.5% SOC estimation error** over 500 cycles.
