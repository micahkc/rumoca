model PendOde
  parameter Real g = 9.81;
  parameter Real L = 1.0;
  parameter Real c = 0.1;
  input Real tau;
  Real theta(start = 0.5, fixed = true);
  Real omega(start = 0, fixed = true);
equation
  der(theta) = omega;
  der(omega) = -g/L*sin(theta) - c*omega + tau;
end PendOde;
