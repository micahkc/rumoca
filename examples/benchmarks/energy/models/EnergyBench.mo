within;
package EnergyBench
  "Small conservative and lightly damped models with a computable stored energy"

  model Pendulum "Simple pendulum, released from rest at theta0"
    parameter Real g = 9.81 "Gravity";
    parameter Real L = 1.0 "Length";
    parameter Real m = 1.0 "Mass";
    parameter Real theta0 = 1.0 "Release angle";
    Real theta(start = theta0, fixed = true) "Angle from the downward vertical";
    Real w(start = 0.0, fixed = true) "Angular velocity";
    Real H "Stored energy";
  equation
    der(theta) = w;
    m * L ^ 2 * der(w) = -m * g * L * sin(theta);
    H = 0.5 * m * L ^ 2 * w ^ 2 + m * g * L * (1 - cos(theta));
    annotation(experiment(StopTime = 21.39));
  end Pendulum;

  model DampedPendulum "Pendulum with light viscous damping at the pivot"
    parameter Real g = 9.81 "Gravity";
    parameter Real L = 1.0 "Length";
    parameter Real m = 1.0 "Mass";
    parameter Real b = 0.01 "Pivot damping";
    parameter Real theta0 = 1.0 "Release angle";
    Real theta(start = theta0, fixed = true);
    Real w(start = 0.0, fixed = true);
    Real H "Stored energy";
  equation
    der(theta) = w;
    m * L ^ 2 * der(w) = -m * g * L * sin(theta) - b * w;
    H = 0.5 * m * L ^ 2 * w ^ 2 + m * g * L * (1 - cos(theta));
    annotation(experiment(StopTime = 21.39));
  end DampedPendulum;

  model StopPendulum "Pendulum with an elastic hard stop that reverses velocity"
    parameter Real g = 9.81 "Gravity";
    parameter Real L = 1.0 "Length";
    parameter Real m = 1.0 "Mass";
    parameter Real theta0 = 1.0 "Release angle";
    parameter Real theta_stop = -0.5 "Stop angle";
    Real theta(start = theta0, fixed = true);
    Real w(start = 0.0, fixed = true);
    Real H "Stored energy";
  equation
    der(theta) = w;
    m * L ^ 2 * der(w) = -m * g * L * sin(theta);
    H = 0.5 * m * L ^ 2 * w ^ 2 + m * g * L * (1 - cos(theta));
    when theta < theta_stop then
      reinit(w, -pre(w));
    end when;
    annotation(experiment(StopTime = 21.39));
  end StopPendulum;

  model LCLadder "Lossless LC ladder: series inductors, shunt capacitors, shorted input, open output"
    parameter Integer N = 10 "Sections";
    parameter Real L = 1.0 "Section inductance";
    parameter Real C = 1.0 "Section capacitance";
    parameter Real R = 0.0 "Series resistance per inductor";
    Real i[N](each start = 0.0, each fixed = true) "Inductor currents";
    Real v[N](start = {if k == 1 then 1.0 else 0.0 for k in 1:N}, each fixed = true)
      "Capacitor voltages";
    Real H "Stored energy";
  equation
    // Written solved for der(): `L * der(i[k]) = ...` inside a for-equation
    // currently runs about 30x slower per right-hand side than this form,
    // which would dominate the solver comparison.
    der(i[1]) = (-v[1] - R * i[1]) / L;
    for k in 2:N loop
      der(i[k]) = (v[k - 1] - v[k] - R * i[k]) / L;
    end for;
    for k in 1:N - 1 loop
      der(v[k]) = (i[k] - i[k + 1]) / C;
    end for;
    der(v[N]) = i[N] / C;
    H = 0.5 * L * sum(i[k] ^ 2 for k in 1:N) + 0.5 * C * sum(v[k] ^ 2 for k in 1:N);
    annotation(experiment(StopTime = 420.0));
  end LCLadder;

  model DampedLCLadder "LC ladder with light series resistance"
    extends LCLadder(R = 0.002);
  end DampedLCLadder;

  model Kepler "Two-body orbit in Cartesian states, mu = 1, a = 1, starting at periapsis"
    parameter Real mu = 1.0 "Gravitational parameter";
    parameter Real e = 0.6 "Eccentricity";
    parameter Real a = 1.0 "Semi-major axis";
    Real x(start = a * (1 - e), fixed = true);
    Real y(start = 0.0, fixed = true);
    Real vx(start = 0.0, fixed = true);
    Real vy(start = sqrt(mu * (1 + e) / (a * (1 - e))), fixed = true);
    Real r "Radius";
    Real H "Specific orbital energy";
    Real Lz "Specific angular momentum";
  equation
    r = sqrt(x ^ 2 + y ^ 2);
    der(x) = vx;
    der(y) = vy;
    der(vx) = -mu * x / r ^ 3;
    der(vy) = -mu * y / r ^ 3;
    H = 0.5 * (vx ^ 2 + vy ^ 2) - mu / r;
    Lz = x * vy - y * vx;
    annotation(experiment(StopTime = 62.83185307179586));
  end Kepler;
end EnergyBench;
