within;
model RotationalChain
  "Five MSL rotational inertias joined by springs, the first spring anchored to ground"
  import Modelica.Mechanics.Rotational.Components;
  parameter Real J = 1.0 "Each inertia";
  parameter Real c = 1.0 "Each spring stiffness";
  Components.Fixed ground;
  Components.Spring s1(c = c);
  Components.Spring s2(c = c);
  Components.Spring s3(c = c);
  Components.Spring s4(c = c);
  Components.Spring s5(c = c);
  Components.Inertia j1(J = J, phi(start = 0.0, fixed = true), w(start = 0.0, fixed = true));
  Components.Inertia j2(J = J, phi(start = 0.0, fixed = true), w(start = 0.0, fixed = true));
  Components.Inertia j3(J = J, phi(start = 0.0, fixed = true), w(start = 0.0, fixed = true));
  Components.Inertia j4(J = J, phi(start = 0.0, fixed = true), w(start = 0.0, fixed = true));
  Components.Inertia j5(J = J, phi(start = 1.0, fixed = true), w(start = 0.0, fixed = true));
  Real H "Stored energy";
equation
  connect(ground.flange, s1.flange_a);
  connect(s1.flange_b, j1.flange_a);
  connect(j1.flange_b, s2.flange_a);
  connect(s2.flange_b, j2.flange_a);
  connect(j2.flange_b, s3.flange_a);
  connect(s3.flange_b, j3.flange_a);
  connect(j3.flange_b, s4.flange_a);
  connect(s4.flange_b, j4.flange_a);
  connect(j4.flange_b, s5.flange_a);
  connect(s5.flange_b, j5.flange_a);
  H = 0.5 * J * (j1.w ^ 2 + j2.w ^ 2 + j3.w ^ 2 + j4.w ^ 2 + j5.w ^ 2)
    + 0.5 * c * (s1.phi_rel ^ 2 + s2.phi_rel ^ 2 + s3.phi_rel ^ 2 + s4.phi_rel ^ 2 + s5.phi_rel ^ 2);
  annotation(experiment(StopTime = 100.0));
end RotationalChain;

model RotationalChainBalanced "RotationalChain with an Energy annotation (SPEC_0056)"
  extends RotationalChain;
  annotation(__rumoca(Energy(stored = H)));
end RotationalChainBalanced;
