# Thermal Interface Materials (TIM) Selection & Reliability Guide (TIM-BN-450 & PCM-780)

## Material Properties Comparison
Selecting the right Thermal Interface Material (TIM) between SiC/GaN power modules and liquid-cooled cold plates requires balancing bulk thermal conductivity, bond-line thickness (BLT), electrical isolation, and resistance to thermal grease pump-out under power cycling.

| Material ID | Chemistry | Bulk Conductivity | Min BLT | Thermal Impedance @ 40 psi | Breakdown Voltage | Max Operating Temp |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| TIM-BN-450 | Boron Nitride-filled Silicone Pad | 4.5 W/(m·K) | 0.25 mm | 0.14 °C·in²/W | 6.0 kV/mm | 200 °C |
| PCM-780 | Non-Silicone Phase Change Compound | 7.8 W/(m·K) | 0.04 mm | 0.035 °C·in²/W | None (Conductive filler) | 150 °C |
| GEL-320 | Dispensable Alumina Silicone Gel | 3.2 W/(m·K) | 0.15 mm | 0.19 °C·in²/W | 4.5 kV/mm | 180 °C |

## Mounting Pressure and Phase-Change Burn-In
**PCM-780** exhibits a solid-to-paste phase transition temperature of **52 °C**. During initial assembly, clamp the heatsink to **35–45 psi** mounting torque and execute a **burn-in thermal soak at 65 °C for 15 minutes**; this allows PCM-780 to wet surface micro-asperities and thin down to a **0.04 mm bond-line thickness**, reducing thermal impedance by **42%** compared to pre-burn-in contact.

Because **PCM-780** uses ceramic-coated metallic fillers without a reinforced fiberglass carrier, it provides **no guaranteed dielectric isolation**. For non-isolated discrete MOSFET tabs (such as TO-247 drains tied directly to 800 V DC+), engineers must use **TIM-BN-450** (minimum 0.25 mm thickness for >= 1.5 kV working isolation) or an AlN ceramic insulator.

## Outgassing and Thermal Shock Reliability
For aerospace and sealed inverter enclosures, **ASTM E595** outgassing limits require Total Mass Loss (**TML <= 1.0%**) and Collected Volatile Condensable Material (**CVCM <= 0.10%**). **TIM-BN-450** is certified to TML = 0.28% and CVCM = 0.03%. Under 1,500 thermal shock cycles (-40 °C to +125 °C, 30 min dwell), **GEL-320** and **TIM-BN-450** showed < 6% thermal resistance drift, whereas conventional silicone oil greases degraded by 38% due to capillary pump-out.
