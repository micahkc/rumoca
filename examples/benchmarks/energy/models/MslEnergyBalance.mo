within;
package MslEnergyBalance
  "MSL Electrical.Analog examples with an Energy annotation (SPEC_0056).
  None of them is lossless, so each states its source power as supply and its
  resistive power as dissipation; a source delivers -v*i (OnePort current
  flows p to n through it)."

  model CauerLowPassAnalog
    extends Modelica.Electrical.Analog.Examples.CauerLowPassAnalog;
    annotation(__rumoca(Energy(
      stored = 0.5 * (C1.C * C1.v ^ 2 + C2.C * C2.v ^ 2 + C3.C * C3.v ^ 2 + C4.C * C4.v ^ 2
        + C5.C * C5.v ^ 2 + L1.L * L1.i ^ 2 + L2.L * L2.i ^ 2),
      supply = -V.v * V.i,
      dissipation = R1.v * R1.i + R2.v * R2.i)));
  end CauerLowPassAnalog;

  model SeriesResonance "Both resonant circuits of the example"
    extends Modelica.Electrical.Analog.Examples.SeriesResonance;
    annotation(__rumoca(Energy(
      stored = 0.5 * (capacitor1.C * capacitor1.v ^ 2 + inductor1.L * inductor1.i ^ 2
        + capacitor2.C * capacitor2.v ^ 2 + inductor2.L * inductor2.i ^ 2),
      supply = -sineVoltage.v * sineVoltage.i - cosineVoltage.v * cosineVoltage.i,
      dissipation = resistor1.v * resistor1.i + resistor2.v * resistor2.i)));
  end SeriesResonance;

  model ChuaCircuit "Chaotic, so the balance is checked along a trajectory no reference follows"
    extends Modelica.Electrical.Analog.Examples.ChuaCircuit;
    annotation(__rumoca(Energy(
      stored = 0.5 * (C1.C * C1.v ^ 2 + C2.C * C2.v ^ 2 + L.L * L.i ^ 2),
      dissipation = Ro.v * Ro.i + G.v * G.i + Nr.v * Nr.i)));
  end ChuaCircuit;
end MslEnergyBalance;
