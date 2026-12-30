package RumocaScenes "Worlds published through Rumoca.Simulation.Systems.Render, for any host of that contract"
  import ECS = Rumoca.Simulation.Core;
  import Quat = Rumoca.LieGroups.SO3.Quat;

  model G1 "The Unitree G1 training model as a rendered entity with thirty link rows"
    extends ECS.Entity(rendered(maxLinks=30));
    import Data = RumPakStd.Entities.UnitreeG1.Data;
    parameter Real origin[3](each unit="m")={0,0,0} "Where the model's world origin sits in the display frame";
    input Real state[36] "World position, body-to-world quaternion, 29 hinge angles";
  protected
    Real position[30,3];
    Real rotation[30,3,3];
    Real angles[29]=state[8:36];
  equation
    (position,rotation) = Rumoca.MultiBodyLie.Math.revoluteTreePose(
      Data.parent,Data.offset,Data.mount,Data.axis,angles,state[1:3],Quat.to_DCM(Quat.normalize(state[4:7])));
    rendered.pose.r = origin+state[1:3];
    rendered.pose.q = state[4:7];
    rendered.nLinks = 30;
    for i in 1:30 loop
      rendered.linkPose[i,:] = cat(1,origin+position[i,:],Quat.from_DCM(rotation[i,:,:]));
    end for;
  end G1;

  model Flyby "A body on a level circle, nose along its track"
    parameter Integer maxLinks(min=0)=0 "Link capacity of the Render system it joins";
    extends ECS.Entity(rendered(maxLinks=maxLinks));
    parameter Real center[3](each unit="m")={0,0,30};
    parameter Real radius(unit="m")=120;
    parameter Real speed(unit="m/s")=80;
    parameter Real phase(unit="rad")=0;
    parameter Real bank(unit="rad")=0.5;
  protected
    Real angle=phase+speed/radius*time;
    Real heading=angle+Modelica.Constants.pi/2;
  equation
    rendered.pose.r = center+radius*{cos(angle),sin(angle),0};
    // Yaw to the track, then bank into the turn about the body's forward axis.
    rendered.pose.q = Quat.product({cos(heading/2),0,0,sin(heading/2)},{cos(bank/2),-sin(bank/2),0,0});
    rendered.nLinks = 0;
    rendered.linkPose = zeros(maxLinks,7);
  end Flyby;

  model G1Exercise "The G1 plant doing squats and arm swings while an aircraft circles"
    import Data = RumPakStd.Entities.UnitreeG1.Data;
    // Defaults stand the robot on the flat field of the Farm world.
    parameter Real origin[3]={-140,150,-1.3};
    parameter Real flightCenter[3]={-140,150,10};
    RumPakStd.Entities.UnitreeG1.Plant plant(target=target);
    G1 robot(id=1,meshId=1,origin=origin,state=plant.position);
    Flyby aircraft(id=2,meshId=2,maxLinks=30,center=flightCenter);
    Rumoca.Simulation.Systems.Render render(nEntities=2,maxLinks=30);
  protected
    Real target[29];
    Real squat=0.5-0.5*cos(2.0*time) "0 standing, 1 knees bent";
    Real swing=sin(3.0*time);
  equation
    for j in 1:29 loop
      target[j] = Data.home[7+j]+squat*(Data.kneesBent[7+j]-Data.home[7+j])
        +(if j == 16 or j == 23 then 0.7*swing else 0);
    end for;
    connect(robot.rendered,render.entities[1]);
    connect(aircraft.rendered,render.entities[2]);
  end G1Exercise;
  model G1March "The G1 walking a level circle with a scripted gait: kinematics only, no contact"
    import Data = RumPakStd.Entities.UnitreeG1.Data;
    constant Real pi=Modelica.Constants.pi;
    parameter Real center[3](each unit="m")={-140,150,-1.3} "Ground point the robot circles; the default is on the Farm world's flat field";
    parameter Real radius(unit="m")=2;
    parameter Real lap(unit="s")=10 "Time for one circle; the aircraft takes the same";
    parameter Real cadence=12 "Gait cycles per lap";
    parameter Real flightCenter[3](each unit="m")={-140,150,10};
    parameter Real flightRadius(unit="m")=120;
    G1 robot(id=1,meshId=1,origin=center,state=state);
    Flyby aircraft(id=2,meshId=2,maxLinks=30,center=flightCenter,radius=flightRadius,speed=2*pi*flightRadius/lap,bank=0.35);
    Rumoca.Simulation.Systems.Render render(nEntities=2,maxLinks=30);
  protected
    Real state[36];
    Real around=2*pi*time/lap;
    Real heading=around+pi/2;
    Real gait=cadence*around;
    Real swing=sin(gait);
  equation
    state[1:3] = {radius*cos(around),radius*sin(around),0.775+0.012*cos(2*gait)};
    state[4:7] = {cos(heading/2),0,0,sin(heading/2)};
    for j in 1:29 loop
      state[7+j] = Data.home[7+j]
        +(if j == 1 then -0.45*swing elseif j == 7 then 0.45*swing
          elseif j == 4 then 0.55*max(0,sin(gait+0.9)) elseif j == 10 then 0.55*max(0,sin(gait+0.9+pi))
          elseif j == 5 then 0.2*swing elseif j == 11 then -0.2*swing
          elseif j == 16 then 0.45*swing elseif j == 23 then -0.45*swing
          elseif j == 13 then 0.12*swing else 0);
    end for;
    connect(robot.rendered,render.entities[1]);
    connect(aircraft.rendered,render.entities[2]);
    annotation(experiment(StopTime=10,Interval=0.005));
  end G1March;
  model Survey "A camera carried around a point of interest: the pose a sensor kernel needs, as a function of time"
    parameter Real center[3]={31,43,8} "What the camera looks toward, m; the harbor's lighthouse by default";
    parameter Real radius=24 "Mean distance from the center, m";
    parameter Real height=6 "Mean height above the center, m";
    parameter Real period=40 "Time for a full turn, s";
    parameter Real start=0.9 "Azimuth at time zero, rad";
    output Real pose[7] "Position, then a scalar-first quaternion; body x looks, y is left, z is up";
    output Real velocity[3] "m/s, world";
  protected
    constant Real pi=3.14159265358979;
    Real azimuth; Real r; Real yaw; Real pitch; Real position[3];
  equation
    azimuth=start+2*pi*time/period;
    // Distance and height drift slowly, so the path is not a circle and the view is never the same twice.
    r=radius*(1+0.12*sin(2*pi*time/11));
    position=center+{r*cos(azimuth),r*sin(azimuth),height+1.2*sin(2*pi*time/7)};
    yaw=azimuth+pi+0.10*sin(2*pi*time/5);
    pitch=atan2(position[3]-center[3],r)+0.04*sin(2*pi*time/3.5);
    // Yaw about up, then pitch about the left axis: positive pitch looks down.
    pose=cat(1,position,{cos(yaw/2)*cos(pitch/2),-sin(yaw/2)*sin(pitch/2),cos(yaw/2)*sin(pitch/2),sin(yaw/2)*cos(pitch/2)});
    velocity=der(position);
  end Survey;
end RumocaScenes;
