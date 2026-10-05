model Mix
  parameter Real k[3] = {1.0, 2.0, 3.0};
  parameter Real a = 0.5;
  Real x[3](each start = 0.2, each fixed = true);
  Real z(start = -1.0, fixed = true);
equation
  for i in 1:3 loop
    der(x[i]) = -k[i]*x[i] + a*z^2;
  end for;
  der(z) = if noEvent(z < 0) then atan2(x[1], x[2]) else min(x[3], 1e-3) - sqrt(abs(z));
end Mix;
