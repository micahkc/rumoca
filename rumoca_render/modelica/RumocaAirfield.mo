package RumocaAirfield "A flight to watch: the aircraft as a rendered body with moving parts, flown by its autopilot or by hand"
  // What a display host needs from a flight is the Render system's outputs and nothing else. The
  // physics, the autopilot and the air are those of RumocaFlight; this package adds the airframe's
  // moving parts and a pilot's inputs. Body axes are forward, left, up.
  import ECS = Rumoca.Simulation.Core;

  function placed "The world pose of a part hinged to a body"
    input Real position[3] "Of the body"; input Real orientation[4] "Of the body";
    input Real hinge[3] "The part's origin in body axes"; input Real turn[4] "Turns the part's axes into the body's";
    output Real pose[7];
  algorithm
    pose := cat(1,position+RumocaFlight.turned(orientation,hinge),RumocaFlight.compose(orientation,turn));
  end placed;

  function about "The rotation by an angle about one of the axes"
    input Integer axis; input Real angle; output Real q[4];
  algorithm
    q := {cos(angle/2),if axis == 1 then sin(angle/2) else 0,if axis == 2 then sin(angle/2) else 0,if axis == 3 then sin(angle/2) else 0};
  end about;

  model Airframe "The Sport Cub as a rendered entity. Link rows: propeller, left aileron, right aileron, elevator, rudder"
    // The hinge positions are those of the mesh world/cub_mesh.py writes; change both together.
    extends ECS.Entity(rendered(maxLinks=5));
    parameter Real propeller[3](each unit="m")={0.127,0,-0.001} "Hub, body axes";
    parameter Real aileron[3](each unit="m")={-0.040,0.205,0.0473} "Middle of the left aileron's hinge line; the right mirrors it";
    parameter Real dihedral(unit="rad")=0.0524;
    parameter Real elevator[3](each unit="m")={-0.262,0,0.008};
    parameter Real rudder[3](each unit="m")={-0.262,0,0.011};
    parameter Real idle(unit="Hz")=18 "Propeller turns per second with the throttle closed";
    parameter Real full(unit="Hz")=105 "The same with it open";
    input Real position[3] "Of the body in the world";
    input Real orientation[4];
    input Real deflection[3](each unit="rad") "Aileron, elevator, rudder, as the plant applies them";
    input Real throttle "0 to 1";
  protected
    constant Real pi=3.14159265358979;
    Real turns(start=0,fixed=true) "Of the propeller since the start";
  equation
    der(turns)=idle+(full-idle)*throttle;
    rendered.pose.r=position;
    rendered.pose.q=orientation;
    rendered.nLinks=5;
    rendered.linkPose[1,:]=placed(position,orientation,propeller,about(1,2*pi*turns));
    // A positive aileron deflection rolls right: the left trailing edge goes down, the right one up.
    rendered.linkPose[2,:]=placed(position,orientation,aileron,RumocaFlight.compose(about(1,dihedral),about(2,-deflection[1])));
    rendered.linkPose[3,:]=placed(position,orientation,{aileron[1],-aileron[2],aileron[3]},
      RumocaFlight.compose(about(1,-dihedral),about(2,deflection[1])));
    // A positive elevator deflection pitches up: trailing edge up. A positive rudder yaws right.
    rendered.linkPose[4,:]=placed(position,orientation,elevator,about(2,deflection[2]));
    rendered.linkPose[5,:]=placed(position,orientation,rudder,about(3,deflection[3]));
  end Airframe;

  model CubOverApron "RumocaFlight.CubOverApron as a world to watch: the airframe is drawn, and the sticks can be taken"
    // The camera rides under the nose here, ahead of the undercarriage, so that its view is clear of the wheels.
    extends RumocaFlight.CubOverApron(stickOverrideActive=manual > 0.5,stickOverride=stick,camera(offset={0.105,0,-0.038}));
    input Real manual=0 "Above one half, the pilot's sticks replace the autopilot's";
    input Real stick[4]={0,0,0,0.45} "Roll, pitch, yaw from -1 to 1 and throttle from 0 to 1, to the onboard stabilizer";
    Airframe airframe(id=1,meshId=1,position=plant.position,orientation=plant.quat,
      deflection={plant.ail_rad,plant.elev_rad,plant.rud_rad},throttle=plant.thr_out);
    Rumoca.Simulation.Systems.Render render(nEntities=1,maxLinks=5);
    output Real groundSpeed(unit="m/s");
    output Real heading(unit="rad") "Of the nose, east toward north";
    output Real bank(unit="rad");
    output Real climb(unit="m/s");
    output Real waypoint "The route point being flown to";
  equation
    connect(airframe.rendered,render.entities[1]);
    groundSpeed=sqrt(plant.velocity[1]^2+plant.velocity[2]^2);
    heading=euler_rad[3];
    bank=euler_rad[1];
    climb=plant.velocity[3];
    waypoint=currentWaypoint;
  end CubOverApron;
end RumocaAirfield;
