model MSDError
  parameter Real m = 1.0; parameter Real c = 0.2; parameter Real k = 1.0;
  parameter Real kp = 10.0; parameter Real kd = 2.0;
  input Real d annotation(__Dynacert(disturbance(bound = 1.0)));
  Real e(start = 0, fixed = true) annotation(__Dynacert(certify));
  Real ev(start = 0, fixed = true) annotation(__Dynacert(certify));
equation
  der(e) = ev;
  der(ev) = (d - c*ev - k*e - kp*e - kd*ev) / m;
  annotation(__Dynacert(method = "lti"));
end MSDError;
