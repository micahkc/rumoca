model Pend
  parameter Real g = 9.81;
  parameter Real L = 1.0;
  parameter Real c = 0.1;
  input Real tau;
  Real theta(start = 0.5, fixed = true);
  Real omega(start = 0, fixed = true);
  Real E "energy";
equation
  der(theta) = omega;
  der(omega) = -g/L*sin(theta) - c*omega + tau;
  E = 0.5*L^2*omega^2 + g*L*(1 - cos(theta));
end Pend;
