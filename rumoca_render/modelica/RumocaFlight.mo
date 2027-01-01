package RumocaFlight "An aircraft carrying sensors through moving air: what a flight adds to a vehicle's own model"
  // Poses are a position in the world (east, north, up, metres) and a scalar-first quaternion that
  // turns the sensor's or body's axes into the world's. A body's axes are forward, left, up; a
  // camera's are those of the sensor kernels: x looks, y is left in the image, z is up in it.

  function compose "The rotation b applied first, then a"
    input Real a[4]; input Real b[4]; output Real q[4];
  algorithm
    q := {a[1]*b[1]-a[2]*b[2]-a[3]*b[3]-a[4]*b[4],
          a[1]*b[2]+a[2]*b[1]+a[3]*b[4]-a[4]*b[3],
          a[1]*b[3]-a[2]*b[4]+a[3]*b[1]+a[4]*b[2],
          a[1]*b[4]+a[2]*b[3]-a[3]*b[2]+a[4]*b[1]};
  end compose;

  function turned "A vector of the frame a quaternion turns, in the frame it turns it into"
    input Real q[4]; input Real v[3]; output Real w[3];
  protected Real t[3];
  algorithm
    t := 2*cross(q[2:4],v);
    w := v+q[1]*t+cross(q[2:4],t);
  end turned;

  function uniform "A repeatable draw between 0 and 1 for a seed and a count"
    input Integer seed; input Integer count; output Real u;
  protected Integer h;
  algorithm
    h := RumocaSensors.stir(seed+7919*count+104729,12345);
    h := RumocaSensors.stir(h+1,6789);
    h := RumocaSensors.advance(h+1);
    u := h/2147483647.0;
  end uniform;

  model Gusts "Wind with turbulence: a steady wind and gusts whose spectra are the low-altitude Dryden forms of MIL-F-8785C"
    // A gust component is a sum of sinusoids whose amplitudes sample its spectrum and whose phases
    // are fixed by a seed: a smooth signal with the right spectrum that needs no events and is the
    // same on every run. The field is taken as frozen and carried past at the stated airspeed.
    parameter Real steady[3](each unit="m/s")={0,0,0} "Mean wind, toward east, north, up";
    parameter Real windAt6m(unit="m/s")=1.5 "Wind speed 6 m (20 ft) above the ground, which sets the gust strength";
    parameter Real height(unit="m")=50 "Height above the ground";
    parameter Real airspeed(unit="m/s")=4.5 "Speed at which the aircraft meets the gust field";
    parameter Integer seed=1;
    parameter Integer n=32 "Sinusoids per component";
    parameter Real slowest(unit="rad/s")=0.01;
    parameter Real fastest(unit="rad/s")=40;
    output Real wind[3](each unit="m/s") "Wind where the aircraft is: east, north, up";
    output Real gust[3](each unit="m/s") "The gusts alone: along the mean wind, across it, up";
    final parameter Real feet=height/0.3048;
    final parameter Real shape=0.177+0.000823*feet;
    final parameter Real lengthUp(unit="m")=height "Scale length of the vertical gusts";
    final parameter Real lengthAlong(unit="m")=height/shape^1.2 "Scale length of the horizontal gusts";
    final parameter Real deviationUp(unit="m/s")=0.1*windAt6m;
    final parameter Real deviationAlong(unit="m/s")=deviationUp/shape^0.4;
  protected
    constant Real pi=3.14159265358979;
    final parameter Real ratio=(fastest/slowest)^(1/n);
    final parameter Real omega[n]={slowest*ratio^(k-0.5) for k in 1:n} "Band centers, rad/s";
    final parameter Real band[n]={slowest*(ratio^k-ratio^(k-1)) for k in 1:n} "Band widths";
    final parameter Real along[n]={sqrt(2*band[k]*deviationAlong^2*(2*lengthAlong/(pi*airspeed))/(1+(lengthAlong*omega[k]/airspeed)^2)) for k in 1:n};
    final parameter Real across[n]={sqrt(2*band[k]*deviationAlong^2*(lengthAlong/(pi*airspeed))*(1+3*(lengthAlong*omega[k]/airspeed)^2)/(1+(lengthAlong*omega[k]/airspeed)^2)^2) for k in 1:n};
    final parameter Real upward[n]={sqrt(2*band[k]*deviationUp^2*(lengthUp/(pi*airspeed))*(1+3*(lengthUp*omega[k]/airspeed)^2)/(1+(lengthUp*omega[k]/airspeed)^2)^2) for k in 1:n};
    final parameter Real phase[3,n]={{2*pi*uniform(seed+axis,k) for k in 1:n} for axis in 1:3};
    final parameter Real level=sqrt(steady[1]^2+steady[2]^2);
    final parameter Real heading[2]=if level > 1e-6 then {steady[1]/level,steady[2]/level} else {1,0} "Unit, the way the mean wind blows";
  equation
    gust={along*cos(omega*time+phase[1,:]),across*cos(omega*time+phase[2,:]),upward*cos(omega*time+phase[3,:])};
    wind=steady+{gust[1]*heading[1]-gust[2]*heading[2],gust[1]*heading[2]+gust[2]*heading[1],gust[3]};
  end Gusts;

  model InertialUnit "Rate gyros and accelerometers as a strapdown unit reports them: white noise and a bias that wanders"
    parameter Real rate(unit="Hz")=200 "Samples per second; the noise is drawn once per sample";
    parameter Real gyroNoise=1.7e-4 "rad/s per root Hz";
    parameter Real gyroWalk=1.9e-5 "rad/s2 per root Hz";
    parameter Real accelNoise=2.0e-3 "m/s2 per root Hz";
    parameter Real accelWalk=3.0e-3 "m/s3 per root Hz";
    parameter Real gyroBiasStart[3]={0,0,0};
    parameter Real accelBiasStart[3]={0,0,0};
    parameter Integer seed=1;
    input Real angularVelocity[3] "Of the body, in its own axes, rad/s";
    input Real specificForce[3] "Force per mass other than weight, in body axes, m/s2";
    output Real gyro[3] "Reported angular velocity";
    output Real accel[3] "Reported specific force";
    output Real gyroBias[3](start=gyroBiasStart,each fixed=true);
    output Real accelBias[3](start=accelBiasStart,each fixed=true);
  protected
    Real tick "Which sample this is";
  equation
    tick=noEvent(floor(time*rate+1e-6));
    for axis in 1:3 loop
      // A bias that steps by a draw each sample: its rate is that draw, held for the sample.
      der(gyroBias[axis])=gyroWalk*sqrt(rate)*RumocaSensors.standardNormal(seed,axis,tick,11);
      der(accelBias[axis])=accelWalk*sqrt(rate)*RumocaSensors.standardNormal(seed,axis,tick,12);
      gyro[axis]=angularVelocity[axis]+gyroBias[axis]+gyroNoise*sqrt(rate)*RumocaSensors.standardNormal(seed,axis,tick,13);
      accel[axis]=specificForce[axis]+accelBias[axis]+accelNoise*sqrt(rate)*RumocaSensors.standardNormal(seed,axis,tick,14);
    end for;
  end InertialUnit;

  model Mount "A sensor fixed to a body: its pose in the world from the body's"
    parameter Real offset[3](each unit="m")={0,0,0} "The sensor's origin in body axes";
    parameter Real orientation[4]={1,0,0,0} "Turns the sensor's axes into the body's";
    input Real bodyPosition[3];
    input Real bodyOrientation[4];
    output Real pose[7];
  equation
    pose=cat(1,bodyPosition+turned(bodyOrientation,offset),compose(bodyOrientation,orientation));
  end Mount;

  function lookingDown "A camera mount's orientation: the camera looks this far below the body's forward axis, its image upright"
    input Real angle(unit="rad"); output Real q[4];
  algorithm
    q := {cos(angle/2),0,sin(angle/2),0};
  end lookingDown;

  partial model Flight "What a flight publishes for sensor rendering and for an estimator's reference"
    parameter Integer nCameras=1;
    output Real bodyPose[7] "The body's pose in the world";
    output Real bodyVelocity[3] "Of the body's origin, in the world, m/s";
    output Real bodyRate[3] "Angular velocity in body axes, rad/s";
    output Real bodyForce[3] "Specific force in body axes, m/s2";
    output Real cameraPose[nCameras,7] "Each camera's pose in the world";
    output Real gyro[3] "As the inertial unit reports it";
    output Real accel[3];
    output Real gyroBias[3];
    output Real accelBias[3];
    output Real wind[3] "Where the aircraft is, m/s";
    output Real airspeed(unit="m/s");
    output Real aboveGround(unit="m") "Height above the stated ground level";
  end Flight;

  model CubOverApron "The Sport Cub flying its autopilot around the hangars of Purdue University Airport, in light wind, with a camera and an inertial unit"
    import Components=RumPakStd.Entities.Cubs2.OuterLoopComponents;
    parameter Real altitude(unit="m")=45 "Of the route, above the airport datum";
    parameter Real ground(unit="m")=-2.2 "Height of the apron above the datum";
    parameter Real cameraDown(unit="rad")=1.0471975511965976 "How far below the nose the camera looks";
    parameter Real windAt6m(unit="m/s")=1.5;
    parameter Real windToward[2]={0.94,0.34} "Unit: the way the mean wind blows";
    parameter Components.RouteParameters circuit=Components.RouteParameters(
      cruiseSpeed=4.5,
      waypoints=[
        300.0,100.0,altitude;
        600.0,60.0,altitude;
        780.0,180.0,altitude;
        700.0,330.0,altitude;
        450.0,360.0,altitude;
        280.0,260.0,altitude;
        300.0,100.0,altitude]);
    extends RumPakStd.Entities.Cubs2.ClosedLoopVehicle(
      route=circuit,
      initialPosition_m={300.0,100.0,altitude},
      initialVelocityBody_m_s={4.5,0.0,0.0},
      initialQuaternion={0.9978,0.0,0.0,-0.0663},
      engaged=true,
      armed=true,
      stickOverrideActive=false,
      stickOverride=zeros(4),
      plant(windENU=air.wind,floorElevation=ground));
    extends Flight(final nCameras=1);
    Gusts air(steady={windAt6m*windToward[1],windAt6m*windToward[2],0},windAt6m=windAt6m,height=altitude-ground,airspeed=4.5);
    InertialUnit unit(angularVelocity=plant.gyro,specificForce=plant.a_b);
    Mount camera(offset={0.03,0,-0.02},orientation=lookingDown(cameraDown),bodyPosition=plant.position,bodyOrientation=plant.quat);
  equation
    bodyPose=cat(1,plant.position,plant.quat);
    bodyVelocity=plant.velocity;
    bodyRate=plant.gyro;
    bodyForce=plant.a_b;
    cameraPose[1,:]=camera.pose;
    gyro=unit.gyro;
    accel=unit.accel;
    gyroBias=unit.gyroBias;
    accelBias=unit.accelBias;
    wind=air.wind;
    airspeed=plant.airspeed;
    aboveGround=plant.position[3]-ground;
  end CubOverApron;
end RumocaFlight;
