package RumocaOutdoor "Daylight for a world seen from the air: the sky, the air between, the sun's shadows, and a camera that flies along"
  // Kernels for a frame graph (src/frame.rs). Frames are east, north, up in metres; quaternions are
  // scalar first; radiance is scene-linear, in units where the sun's irradiance above the air is
  // the scene's `outside` value. Heights are above the world's datum unless a comment says otherwise.
  import RumocaRender.normalized;
  import RumocaRender.rotate;
  import RumocaRender.halton;

  constant Real pi=3.14159265358979;
  constant Real earth(unit="m")=6.36e6 "Radius";
  constant Real airTop(unit="m")=50000 "Above this the air scatters nothing that matters";
  constant Real scaleRayleigh(unit="m")=8000 "Scale height of the air's molecules";
  constant Real scaleMie(unit="m")=1200 "Scale height of haze";
  constant Real rayleigh[3]={5.802e-6,13.558e-6,33.1e-6} "Scattering by molecules at sea level, 1/m, for red, green, blue";
  constant Real sunRadius(unit="rad")=0.004654 "Angular radius of the sun's disc";

  function smooth "0 below 0, 1 above 1, and a smooth step between"
    input Real x; output Real y;
  protected Real t;
  algorithm
    t := min(1,max(0,x));
    y := t*t*(3-2*t);
  end smooth;

  function fade "What is left after an optical depth, per color"
    input Real depth[3]; output Real left[3];
  algorithm
    left := {exp(-depth[1]),exp(-depth[2]),exp(-depth[3])};
  end fade;

  // ---------------------------------------------------------------------------
  // The camera.

  function lookProjection "Packed: world to clip space row by row, then right and up scaled to the image half-extent, then forward"
    // Depth is near over distance: 1 at the near plane and 0 infinitely far, which keeps a float
    // depth buffer exact from a hand's width to the horizon. The host tests for the greater depth.
    input Real eye[3]; input Real forward[3]; input Real up[3] "Need not be unit or square to forward";
    input Real fovY "Vertical field of view, rad"; input Real width; input Real height; input Real near;
    input Real jitter[2] "Offset of the pixel grid in pixels";
    output Real packed[25];
  protected
    Real f[3]; Real s[3]; Real u[3]; Real g; Real t; Real view[4,4]; Real proj[4,4]; Real m[4,4];
  algorithm
    f := normalized(forward);
    s := normalized(cross(f,up));
    u := cross(s,f);
    view := {{s[1],s[2],s[3],-s*eye},{u[1],u[2],u[3],-u*eye},{-f[1],-f[2],-f[3],f*eye},{0,0,0,1}};
    g := 1/tan(fovY/2);
    proj := {{g*height/width,0,-2*jitter[1]/width,0},{0,g,2*jitter[2]/height,0},{0,0,0,near},{0,0,-1,0}};
    m := proj*view;
    t := tan(fovY/2);
    packed := cat(1,m[1,:],m[2,:],m[3,:],m[4,:],t*width/height*s,t*u,f);
  end lookProjection;

  function flightCamera "Packed: eye[3], viewProj[16] jittered, clean[16], basis[9], jitter[2], kept[8], fovY"
    input Real body[7] "The aircraft's pose";
    input Real onboard[7] "The pose of the camera it carries: x looks, z is up in the image";
    input Real view "0 from behind it, 1 around it, 2 from a place it flies past, 3 through its own camera, 4 over its nose";
    input Real orbit[3] "Azimuth, elevation, distance: from its tail in view 0, from east in view 1";
    input Real fovY; input Real onboardFov;
    input Real width; input Real height; input Real near;
    input Real index "Frame index"; input Real jitterScale; input Real rendered[2];
    input Real kept[8] "Last frame's eye, the aircraft's place then, the view, and 1 once a frame has been drawn";
    input Real ease "Share of the way the eye moves each frame toward where it belongs";
    output Real packed[55];
  protected
    Real p[3]; Real q[4]; Real ahead[3]; Real above[3]; Real level; Real back[2]; Real around[2];
    Real eye[3]; Real toward[3]; Real up[3]; Real fov; Real want[3]; Real offset[3]; Real was[3]; Real fresh; Real apart[3];
    Real nearest; Real count; Real jitter[2]; Real m[25]; Real c[25];
  algorithm
    p := body[1:3];
    q := body[4:7];
    ahead := rotate(q,{1,0,0});
    above := rotate(q,{0,0,1});
    level := sqrt(max(ahead[1]^2+ahead[2]^2,1e-12));
    back := {-ahead[1]/level,-ahead[2]/level};
    fresh := if kept[8] < 0.5 or abs(kept[7]-view) > 0.5 then 1 else 0;
    up := {0,0,1};
    fov := fovY;
    nearest := near;
    was := kept[1:3]-kept[4:6];
    eye := p;
    toward := ahead;
    if view < 0.5 then
      // Behind the tail, swung by the orbit; the eye eases to its place so that turns show.
      around := {back[1]*cos(orbit[1])-back[2]*sin(orbit[1]),back[1]*sin(orbit[1])+back[2]*cos(orbit[1])};
      want := orbit[3]*{cos(orbit[2])*around[1],cos(orbit[2])*around[2],sin(orbit[2])};
      offset := if fresh > 0.5 then want else was+ease*(want-was);
      eye := p+offset;
      toward := p+orbit[3]*{-0.10*back[1],-0.10*back[2],0.07}-eye;
    end if;
    if view >= 0.5 and view < 1.5 then
      want := orbit[3]*{cos(orbit[2])*cos(orbit[1]),cos(orbit[2])*sin(orbit[1]),sin(orbit[2])};
      eye := p+want;
      toward := p-eye;
    end if;
    if view >= 1.5 and view < 2.5 then
      // A place ahead of the aircraft and beside its track; when it has flown on, the next place.
      apart := kept[1:3]-p;
      eye := if fresh > 0.5 or apart*apart > 13.0^2 then p+{-9*back[1]+1.5*back[2],-9*back[2]-1.5*back[1],0.45} else kept[1:3];
      toward := p-eye;
      fov := 0.55*fovY;
    end if;
    if view >= 2.5 and view < 3.5 then
      eye := onboard[1:3];
      toward := rotate(onboard[4:7],{1,0,0});
      up := rotate(onboard[4:7],{0,0,1});
      fov := onboardFov;
    end if;
    if view >= 3.5 then
      eye := p+rotate(q,{-0.035,0,0.092});
      toward := rotate(q,{1,0,-0.16});
      up := above;
      fov := 1.05;
      nearest := 0.02;
    end if;
    count := index-16*floor(index/16)+1;
    jitter := jitterScale*{halton(count,2)-0.5,halton(count,3)-0.5};
    m := lookProjection(eye,toward,up,fov,width,height,nearest,{jitter[1]*width/rendered[1],jitter[2]*height/rendered[2]});
    c := lookProjection(eye,toward,up,fov,width,height,nearest,{0,0});
    packed := cat(1,eye,m[1:16],c[1:16],m[17:25],jitter,eye,p,{view,1},{fov});
  end flightCamera;

  model FlightCamera "Evaluated once per frame: the eye that watches an aircraft, and its projection"
    input Real body[7]={0,0,0,1,0,0,0};
    input Real onboard[7]={0,0,0,1,0,0,0};
    input Real view=0;
    input Real orbit[3]={0,0.3,2};
    input Real fovY=0.75;
    input Real onboardFov=1.047;
    input Real width=1280;
    input Real height=720;
    input Real near=0.1;
    input Real index=0;
    input Real jitterScale=1;
    input Real rendered[2]={1280,720};
    input Real kept[8]=zeros(8);
    input Real ease=0.08;
    output Real eye[3];
    output Real viewProj[4,4] "With this frame's sub-pixel jitter";
    output Real clean[4,4] "Without jitter, for reprojection";
    output Real basis[9] "Right and up scaled to the image half-extent, then forward";
    output Real jitter[2] "Rendered pixels";
    output Real keep[8] "For the next frame's `kept`";
    output Real fov;
  protected
    Real packed[55];
  equation
    packed=flightCamera(body,onboard,view,orbit,fovY,onboardFov,width,height,near,index,jitterScale,rendered,kept,ease);
    eye=packed[1:3];
    for i in 1:4 loop
      for j in 1:4 loop
        viewProj[i,j]=packed[3+4*(i-1)+j];
        clean[i,j]=packed[19+4*(i-1)+j];
      end for;
    end for;
    basis=packed[36:44];
    jitter=packed[45:46];
    keep=packed[47:54];
    fov=packed[55];
  end FlightCamera;

  // ---------------------------------------------------------------------------
  // The sun's view of the aircraft, for its shadow.

  function sunView "Packed: the view from the sun of a box around a point, row by row; then the box's right and up axes and its center"
    // Parallel rays: clip x and y are metres across the box over its half-width, and depth runs
    // from 0 at the far side to 1 at the side nearer the sun, as the camera's does.
    input Real center[3]; input Real sun[3] "Toward the sun"; input Real extent "Half-width of the box, m"; input Real reach "Half-depth, m";
    output Real packed[25];
  protected Real d[3]; Real s[3]; Real u[3];
  algorithm
    d := normalized(sun);
    s := normalized(cross({0,0,1},d));
    u := cross(d,s);
    packed := cat(1,{s[1]/extent,s[2]/extent,s[3]/extent,-(s*center)/extent},
      {u[1]/extent,u[2]/extent,u[3]/extent,-(u*center)/extent},
      {0.5*d[1]/reach,0.5*d[2]/reach,0.5*d[3]/reach,0.5-0.5*(d*center)/reach},{0,0,0,1},s,u,center);
  end sunView;

  model SunView "Evaluated once per frame"
    input Real body[7]={0,0,0,1,0,0,0} "The pose of what casts the shadow";
    input Real sun[3]={0,-0.8,0.6};
    input Real extent=1;
    input Real reach=2;
    output Real viewProj[4,4];
    output Real right[3];
    output Real up[3];
    output Real center[3];
  protected
    Real packed[25];
  equation
    packed=sunView(body[1:3],sun,extent,reach);
    for i in 1:4 loop
      for j in 1:4 loop
        viewProj[i,j]=packed[4*(i-1)+j];
      end for;
    end for;
    right=packed[17:19];
    up=packed[20:22];
    center=packed[23:25];
  end SunView;

  model ShadowDepth "Fragment kernel of the sun's view: how far toward the sun this point of a caster is from the box's center"
    input Real world[3]={0,0,0};
    input Real center[3]={0,0,0};
    input Real sun[3]={0,-0.8,0.6};
    output Real along;
  protected
    function measure
      input Real world[3]; input Real center[3]; input Real sun[3]; output Real along;
    algorithm
      along := (world-center)*normalized(sun);
    end measure;
  equation
    along=measure(world,center,sun);
  end ShadowDepth;

  model ShadowCover "Pixel kernel at a quarter of the shadow map's size: the share of sixteen texels that hold a caster, and their summed height toward the sun"
    input Real taps[16]=fill(-1e6,16);
    output Real cover[2];
  protected
    function gather
      input Real taps[16]; output Real cover[2];
    protected Real share; Real total;
    algorithm
      share := 0;
      total := 0;
      for k in 1:16 loop
        if taps[k] > -1e5 then
          share := share+1/16;
          total := total+taps[k]/16;
        end if;
      end for;
      cover := {share,total};
    end gather;
  equation
    cover=gather(taps);
  end ShadowCover;

  model ShadowCoarser "Pixel kernel at a quarter of a cover's size: the mean of sixteen of its texels"
    input Real taps[32]=zeros(32);
    output Real cover[2];
  protected
    function gather
      input Real taps[32]; output Real cover[2];
    protected Real share; Real total;
    algorithm
      share := 0;
      total := 0;
      for k in 1:16 loop
        share := share+taps[2*k-1]/16;
        total := total+taps[2*k]/16;
      end for;
      cover := {share,total};
    end gather;
  equation
    cover=gather(taps);
  end ShadowCoarser;

  function sunShare "The share of the sun's disc a point sees past the casters of the shadow map"
    // Close behind a caster the shadow is as sharp as the map: sixteen texels, weighted as a tent.
    // Farther behind, the sun's half degree of width spreads it: the shadow there is the casters'
    // outline blurred over the disc's width at that distance, read from the covers, each of which
    // is the map averaged over four times the width of the one before.
    input Real light[3] "Where the point falls in the map, as a uv, and how far toward the sun it is from the box's center";
    input Real taps[16] "The map's texels around that uv, row by row";
    input Real cover[8] "Four covers at that uv, finest first: share, summed height";
    input Real mapSize "Texels across the map"; input Real extent "Half-width of the box, m";
    input Real facing "Cosine between the surface normal and the sun";
    output Real share;
  protected
    Real fx; Real fy; Real wx[4]; Real wy[4]; Real bias; Real hard; Real l1; Real l2; Real l3; Real l4; Real caster; Real gap; Real spread; Real at; Real hidden; Real inside;
  algorithm
    inside := if light[1] > 0 and light[1] < 1 and light[2] > 0 and light[2] < 1 then 1 else 0;
    fx := light[1]*mapSize-0.5-floor(light[1]*mapSize-0.5);
    fy := light[2]*mapSize-0.5-floor(light[2]*mapSize-0.5);
    wx := {1-fx,1,1,fx};
    wy := {1-fy,1,1,fy};
    // A surface edge-on to the sun crosses a texel's width in depth many times over.
    bias := 0.004+0.004*min(6,sqrt(max(0,1-facing*facing))/max(0.05,abs(facing)));
    hard := 0;
    for j in 1:4 loop
      for i in 1:4 loop
        if taps[4*(j-1)+i] > light[3]+bias then
          hard := hard+wx[i]*wy[j]/9;
        end if;
      end for;
    end for;
    l1 := if cover[1] > 1e-5 and cover[2]/max(cover[1],1e-5) > light[3]+bias then cover[1] else 0;
    l2 := if cover[3] > 1e-5 and cover[4]/max(cover[3],1e-5) > light[3]+bias then cover[3] else 0;
    l3 := if cover[5] > 1e-5 and cover[6]/max(cover[5],1e-5) > light[3]+bias then cover[5] else 0;
    l4 := if cover[7] > 1e-5 and cover[8]/max(cover[7],1e-5) > light[3]+bias then cover[7] else 0;
    // How wide the sun's disc spreads the casters' outline here, in map texels.
    caster := cover[8]/max(cover[7],1e-5);
    gap := if cover[7] > 1e-5 then max(0,caster-light[3]) else 0;
    spread := 2*gap*sunRadius/(2*extent/mapSize);
    at := if spread > 1 then log(spread)/log(4.0) else 0;
    // Between two covers, a mix of them; past the coarsest, its shadow thinned over the wider disc.
    hidden := hard+min(1,at)*(l1-hard)+min(1,max(0,at-1))*(l2-l1)+min(1,max(0,at-2))*(l3-l2)+min(1,max(0,at-3))*(l4-l3);
    hidden := if at > 4 then l4*(256/spread)^2 else hidden;
    share := 1-inside*min(1,max(0,hidden));
  end sunShare;

  // ---------------------------------------------------------------------------
  // The sun's views of the scene: a near one that follows the eye's subject, and a far one that
  // holds the whole of a patch. What stands in the scene is drawn into both, and every point
  // then asks them whether something stands between it and the sun.

  function sunBox "Packed: the sun's view of a box, row by row; then the box's center, its right and up axes, and its half-width and half-height"
    // The center is moved to a whole number of texels across and up, so that a view that follows
    // something does not make its shadows' edges crawl.
    input Real center[3]; input Real sun[3] "Toward the sun"; input Real half[2] "m"; input Real reach "Half-depth, m"; input Real texels "Across the map";
    output Real packed[27];
  protected Real d[3]; Real s[3]; Real u[3]; Real c[3]; Real tx; Real ty;
  algorithm
    d := normalized(sun);
    s := normalized(cross({0,0,1},d));
    u := cross(d,s);
    tx := 2*half[1]/texels;
    ty := 2*half[2]/texels;
    c := (floor((center*s)/tx)*tx)*s+(floor((center*u)/ty)*ty)*u+(center*d)*d;
    packed := cat(1,{s[1]/half[1],s[2]/half[1],s[3]/half[1],-(s*c)/half[1]},
      {u[1]/half[2],u[2]/half[2],u[3]/half[2],-(u*c)/half[2]},
      {0.5*d[1]/reach,0.5*d[2]/reach,0.5*d[3]/reach,0.5-0.5*(d*c)/reach},{0,0,0,1},c,s,u,half);
  end sunBox;

  model SunNear "Evaluated once per frame: the sun's view of the ground around a point"
    input Real about[7]={0,0,0,1,0,0,0} "A pose; its position is the point";
    input Real drop=0 "How far the ground is below the point, m";
    input Real sun[3]={0,-0.8,0.6};
    input Real reachOut[3]={160,20,600} "Radius of ground held, height of what stands on it, half-depth; m";
    input Real texels=4096;
    output Real viewProj[4,4];
    output Real box[11] "Center, right, up, half-width and half-height";
  protected
    function around
      input Real about[3]; input Real drop; input Real sun[3]; input Real reachOut[3]; input Real texels; output Real packed[27];
    protected Real d[3];
    algorithm
      d := normalized(sun);
      // A circle of level ground is an ellipse to the sun, as flat as the sun is low.
      packed := sunBox({about[1],about[2],about[3]-drop+0.5*reachOut[2]},sun,{reachOut[1],reachOut[1]*max(0.2,d[3])+reachOut[2]},reachOut[3],texels);
    end around;
    Real packed[27];
  equation
    packed=around(about[1:3],drop,sun,reachOut,texels);
    for i in 1:4 loop
      for j in 1:4 loop
        viewProj[i,j]=packed[4*(i-1)+j];
      end for;
    end for;
    box=packed[17:27];
  end SunNear;

  model SunFar "Evaluated once per frame: the sun's view of a whole patch of ground and what stands on it"
    input Real bounds[4]={-100,-100,100,100} "West, south, east, north; m";
    input Real levels[3]={-10,40,2500} "Lowest and highest things, and the half-depth; m";
    input Real sun[3]={0,-0.8,0.6};
    input Real texels=4096;
    output Real viewProj[4,4];
    output Real box[11];
  protected
    function whole
      input Real bounds[4]; input Real levels[3]; input Real sun[3]; input Real texels; output Real packed[27];
    protected Real d[3]; Real s[3]; Real u[3]; Real x; Real y; Real z; Real a; Real b; Real sLow; Real sHigh; Real uLow; Real uHigh;
    algorithm
      d := normalized(sun);
      s := normalized(cross({0,0,1},d));
      u := cross(d,s);
      sLow := 1e9;
      sHigh := -1e9;
      uLow := 1e9;
      uHigh := -1e9;
      for i in 1:2 loop
        for j in 1:2 loop
          for k in 1:2 loop
            x := if i == 1 then bounds[1] else bounds[3];
            y := if j == 1 then bounds[2] else bounds[4];
            z := if k == 1 then levels[1] else levels[2];
            a := {x,y,z}*s;
            b := {x,y,z}*u;
            sLow := min(sLow,a);
            sHigh := max(sHigh,a);
            uLow := min(uLow,b);
            uHigh := max(uHigh,b);
          end for;
        end for;
      end for;
      packed := sunBox(0.5*(sLow+sHigh)*s+0.5*(uLow+uHigh)*u,sun,{0.5*(sHigh-sLow),0.5*(uHigh-uLow)},levels[3],texels);
    end whole;
    Real packed[27];
  equation
    packed=whole(bounds,levels,sun,texels);
    for i in 1:4 loop
      for j in 1:4 loop
        viewProj[i,j]=packed[4*(i-1)+j];
      end for;
    end for;
    box=packed[17:27];
  end SunFar;

  function casterShare "The share of sunlight that reaches a point past the casters of one of the sun's views: sixteen texels, weighted as a tent"
    input Real uv[2]; input Real along "How far toward the sun the point is, m"; input Real taps[16]; input Real mapSize;
    output Real share;
  protected Real fx; Real fy; Real wx[4]; Real wy[4]; Real hidden;
  algorithm
    fx := uv[1]*mapSize-0.5-floor(uv[1]*mapSize-0.5);
    fy := uv[2]*mapSize-0.5-floor(uv[2]*mapSize-0.5);
    wx := {1-fx,1,1,fx};
    wy := {1-fy,1,1,fy};
    hidden := 0;
    for j in 1:4 loop
      for i in 1:4 loop
        if taps[4*(j-1)+i] > along then
          hidden := hidden+wx[i]*wy[j]/9;
        end if;
      end for;
    end for;
    share := 1-min(1,hidden);
  end casterShare;

  function sceneShare "The share of sunlight that reaches a point past what stands in the scene"
    // The near view where the point is in it, the far one elsewhere, and a mix at the near one's rim.
    input Real place[4] "The point's uv in the near view and in the far one, found a little off the surface";
    input Real along "How far toward the sun the point is, m"; input Real facing "Cosine between the surface normal and the sun";
    input Real tapsNear[16]; input Real tapsFar[16]; input Real texelNear "m"; input Real texelFar; input Real mapNear; input Real mapFar;
    output Real share;
  protected Real rim; Real wNear; Real wFar; Real sNear; Real sFar;
  algorithm
    rim := min(min(place[1],1-place[1]),min(place[2],1-place[2]));
    wNear := smooth(rim/0.06);
    rim := min(min(place[3],1-place[3]),min(place[4],1-place[4]));
    wFar := smooth(rim/0.01);
    sNear := casterShare(place[1:2],along+2*texelNear*abs(facing)+0.02,tapsNear,mapNear);
    sFar := casterShare(place[3:4],along+2*texelFar*abs(facing)+0.05,tapsFar,mapFar);
    share := 1-wNear*(1-sNear)-(1-wNear)*wFar*(1-sFar);
  end sceneShare;

  // ---------------------------------------------------------------------------
  // The sky and the air.

  function airMass "Air on a path to space over air straight up, for the cosine of the path's angle from straight up (Kasten and Young, 1989)"
    input Real c; output Real m;
  protected Real k;
  algorithm
    k := min(1,max(0,c));
    m := 1/(k+0.50572*(96.07995-acos(k)*57.29577951)^(-1.6364));
  end airMass;

  function skyReach "Packed: how far a ray runs before it leaves the air or meets the ground, and 1 if it meets the ground"
    // With t the distance along a ray whose angle from straight up has cosine c, its height above
    // the ground is height + c t + (1 - c^2) t^2 / (2 earth), to first order in t / earth.
    input Real height "Of the ray's start above the ground, m"; input Real c; input Real top "Height at which it leaves, m";
    output Real packed[2];
  protected Real bend; Real open;
  algorithm
    bend := (1-c*c)/earth;
    open := c*c-2*bend*height;
    if c < 0 and open >= 0 then
      packed := {2*height/(-c+sqrt(open)),1};
    else
      packed := {2*max(0,top-height)/(c+sqrt(c*c+2*bend*max(0,top-height))),0};
    end if;
  end skyReach;

  function scattered "Packed: sunlight scattered toward the eye along a path, per unit of the sun's irradiance above the air; then the share of light from the path's far end that arrives"
    // Single scattering by molecules (Rayleigh) and haze (Mie, Cornette and Shanks' phase function),
    // integrated in ten steps that lengthen with distance. The sun's light reaches each step through
    // the air above it. Light scattered more than once is stood in for by a part of the scattering
    // that sends light equally every way, which brings the sky's share of daylight to what is measured.
    input Real height "Of the eye above the ground, m"; input Real ray[3] "Unit";
    input Real sun[3] "Unit, toward the sun"; input Real reach "Length of the path, m";
    input Real haze "Scattering by haze at the ground, 1/m";
    output Real packed[6];
  protected
    constant Integer steps=10;
    constant Real g=0.76;
    constant Real again=0.6 "Light scattered more than once, as a share of an even phase function";
    Real mu; Real phaseR; Real phaseM; Real mass; Real depthR; Real depthM; Real total[3];
    Real t0; Real t1; Real tm; Real dt; Real h; Real dR; Real dM; Real through[3]; Real down[3]; Real out;
  algorithm
    mu := ray*sun;
    phaseR := 3/(16*pi)*(1+mu*mu)+again/(4*pi);
    phaseM := 3/(8*pi)*((1-g*g)*(1+mu*mu))/((2+g*g)*(1+g*g-2*g*mu)^1.5)+again/(4*pi);
    mass := airMass(sun[3]);
    out := haze/0.9;
    depthR := 0;
    depthM := 0;
    total := {0,0,0};
    t0 := 0;
    for i in 1:steps loop
      t1 := reach*(i/steps)^2;
      tm := 0.5*(t0+t1);
      dt := t1-t0;
      h := max(0,height+tm*ray[3]+tm*tm*(1-ray[3]^2)/(2*earth));
      dR := exp(-h/scaleRayleigh);
      dM := exp(-h/scaleMie);
      through := fade(rayleigh*(depthR+0.5*dR*dt)+fill(out*(depthM+0.5*dM*dt),3));
      down := fade(mass*(rayleigh*(scaleRayleigh*dR)+fill(out*scaleMie*dM,3)));
      total := total+dt*(through.*down.*(rayleigh*(dR*phaseR)+fill(haze*dM*phaseM,3)));
      depthR := depthR+dR*dt;
      depthM := depthM+dM*dt;
      t0 := t1;
    end for;
    packed := cat(1,total,fade(rayleigh*depthR+fill(out*depthM,3)));
  end scattered;

  function daylight "Packed: the unit direction of the sun, sunlight at a height, the sky's irradiance on level ground, the radiance of level ground, and the color of white"
    input Real sunDirection[3]; input Real outside[3] "The sun's irradiance above the air";
    input Real height "Above the ground, m"; input Real haze; input Real groundColor[3] "What level ground reflects";
    output Real packed[15];
  protected
    Real s[3]; Real e1[3]; Real e2[3]; Real mass; Real sunlight[3]; Real sky[3]; Real mu; Real rho; Real phi; Real toward[3]; Real far[2]; Real a[6];
    Real level[3]; Real most;
  algorithm
    s := normalized(sunDirection);
    mass := airMass(s[3]);
    sunlight := outside.*fade(mass*(rayleigh*(scaleRayleigh*exp(-height/scaleRayleigh))+fill(haze/0.9*scaleMie*exp(-height/scaleMie),3)));
    e1 := normalized({s[1],s[2],0});
    e2 := {-e1[2],e1[1],0};
    sky := {0,0,0};
    for i in 1:4 loop
      mu := (i-0.5)/4;
      rho := sqrt(1-mu*mu);
      for j in 1:8 loop
        phi := (j-0.5)*pi/4;
        toward := rho*cos(phi)*e1+rho*sin(phi)*e2+{0,0,mu};
        far := skyReach(height,mu,airTop);
        a := scattered(height,toward,s,far[1],haze);
        sky := sky+(mu*pi/16)*(outside.*a[1:3]);
      end for;
    end for;
    level := sunlight*max(0,s[3])+sky;
    most := max(level[1],max(level[2],level[3]));
    packed := cat(1,s,sunlight,sky,(groundColor.*level)/pi,level/most);
  end daylight;

  model Daylight "Evaluated once per frame: what the sun and sky give at the eye's height"
    input Real sunDirection[3]={0,-0.8,0.6};
    input Real outside[3]={5.5,5.5,5.5};
    input Real eye[3]={0,0,50};
    input Real datum=180 "Height of the world's datum above the ground the air model starts at, m";
    input Real haze=2e-5;
    input Real groundColor[3]={0.2,0.2,0.18};
    output Real sun[3] "Unit, toward the sun";
    output Real sunlight[3] "The sun's irradiance on a surface facing it";
    output Real sky[3] "The sky's irradiance on level ground";
    output Real ground[3] "The radiance of level ground far away";
    output Real white[3] "The color of a white card lying on the ground, brightest channel 1";
  protected
    Real packed[15];
  equation
    packed=daylight(sunDirection,outside,max(1,eye[3]+datum),haze,groundColor);
    sun=packed[1:3];
    sunlight=packed[4:6];
    sky=packed[7:9];
    ground=packed[10:12];
    white=packed[13:15];
  end Daylight;

  // ---------------------------------------------------------------------------
  // Clouds: one layer, seen from below and as shadows on the ground.

  model Exposure "Evaluated once per frame: how much light the picture takes, following how much there is"
    // A camera, like an eye, takes more as the day dims, though not so much more that dusk looks
    // like noon: the light on level ground now is set against the light a mid-afternoon sun gives,
    // and the exposure makes up `follow` of the difference, in stops.
    input Real sun[3]={0,-0.8,0.6} "Unit, toward the sun";
    input Real sunlight[3]={5,5,5};
    input Real sky[3]={1,1,1} "The sky's irradiance on level ground";
    input Real outside[3]={5.5,5.5,5.5};
    input Real eye[3]={0,0,50};
    input Real datum=180;
    input Real haze=2e-5;
    input Real exposure=1 "With the sun 35 degrees up";
    input Real follow=0.6;
    input Real white[3]={1,1,1} "The color of a white card now";
    input Real warmth=0.5 "How much of a low sun's color is left in the picture";
    output Real gain;
    output Real balance[3] "What is shown as white";
  protected
    Real packed[4];
    function gainFor
      input Real sun[3]; input Real sunlight[3]; input Real sky[3]; input Real outside[3]; input Real height; input Real haze;
      input Real exposure; input Real follow; input Real white[3]; input Real warmth; output Real packed[4];
    protected Real usual[15]; Real lightNow; Real lightUsual; Real gain;
    algorithm
      usual := daylight({0,-0.8192,0.5736},outside,height,haze,{0.2,0.2,0.2});
      lightUsual := {0.2126,0.7152,0.0722}*(usual[4:6]*0.5736+usual[7:9]);
      lightNow := {0.2126,0.7152,0.0722}*(sunlight*max(0,sun[3])+sky);
      gain := exposure*min(16,max(0.5,(lightUsual/max(lightNow,1e-6))^follow));
      // White is the afternoon's white, moved part of the way to the light's color now.
      packed := {gain,usual[13]*(white[1]/usual[13])^(1-warmth),usual[14]*(white[2]/usual[14])^(1-warmth),usual[15]*(white[3]/usual[15])^(1-warmth)};
    end gainFor;
  equation
    packed=gainFor(sun,sunlight,sky,outside,max(1,eye[3]+datum),haze,exposure,follow,white,warmth);
    gain=packed[1];
    balance=packed[2:4];
  end Exposure;

  function scatter2 "A repeatable value in [0,1) for a point of a grid"
    input Real x; input Real y; output Real v;
  protected Real s;
  algorithm
    s := sin(x*127.1+y*311.7)*43758.5453;
    v := s-floor(s);
  end scatter2;

  function valueNoise "Smooth noise in [0,1) with features one unit across"
    input Real x; input Real y; output Real v;
  protected Real ix; Real iy; Real fx; Real fy; Real ux; Real uy; Real a; Real b;
  algorithm
    ix := floor(x);
    iy := floor(y);
    fx := x-ix;
    fy := y-iy;
    ux := fx*fx*(3-2*fx);
    uy := fy*fy*(3-2*fy);
    a := scatter2(ix,iy)+ux*(scatter2(ix+1,iy)-scatter2(ix,iy));
    b := scatter2(ix,iy+1)+ux*(scatter2(ix+1,iy+1)-scatter2(ix,iy+1));
    v := a+uy*(b-a);
  end valueNoise;

  function billows "Noise summed over five scales, each half the size and weight of the one before; about 0.5 on average"
    input Real x; input Real y; output Real v;
  protected Real px; Real py; Real qx; Real weight;
  algorithm
    px := x;
    py := y;
    weight := 0.5;
    v := 0;
    for k in 1:5 loop
      v := v+weight*valueNoise(px,py);
      // Each scale is turned as well as shrunk, so the grid does not show.
      qx := 1.6*px+1.2*py+7.3;
      py := -1.2*px+1.6*py+3.1;
      px := qx;
      weight := 0.5*weight;
    end for;
    v := v/0.96875;
  end billows;

  function cloudOver "How much of the light the cloud layer stops over a point of the map: 0 is clear sky"
    input Real x; input Real y;
    input Real clouds[6] "Share of sky covered, height m, size m, drift east and north m/s, time s";
    output Real stopped;
  algorithm
    stopped := if clouds[1] > 0.001 then
      smooth((billows((x-clouds[4]*clouds[6])/clouds[3],(y-clouds[5]*clouds[6])/clouds[3])-(0.80-0.42*clouds[1]))/0.20) else 0;
  end cloudOver;

  function cloudShade "The share of sunlight that reaches a point under the cloud layer"
    input Real position[3]; input Real sun[3]; input Real clouds[6]; output Real share;
  protected Real t;
  algorithm
    t := max(0,clouds[2]-position[3])/max(sun[3],0.05);
    share := 1-0.78*cloudOver(position[1]+sun[1]*t,position[2]+sun[2]*t,clouds);
  end cloudShade;

  function cloudSeen "Packed: the layer's radiance where a ray from the eye meets it, and how much of what is behind it hides"
    input Real eye[3]; input Real ray[3]; input Real sun[3]; input Real sunlight[3]; input Real sky[3];
    input Real clouds[6]; input Real haze;
    output Real packed[4];
  protected Real up; Real t; Real x; Real y; Real here; Real sunward; Real lit; Real mu; Real veil;
  algorithm
    up := max(0.5,clouds[2]-eye[3]);
    if ray[3] > 0.004 and clouds[1] > 0.001 then
      t := 2*up/(ray[3]+sqrt(ray[3]*ray[3]+2*(1-ray[3]*ray[3])*up/earth));
      x := eye[1]+ray[1]*t;
      y := eye[2]+ray[2]*t;
      here := cloudOver(x,y,clouds);
      // Thicker cloud between this part and the sun leaves it greyer: the base of a heap, seen from below.
      sunward := cloudOver(x+0.22*clouds[3]*sun[1],y+0.22*clouds[3]*sun[2],clouds);
      mu := ray*sun;
      lit := (0.34+0.62*exp(-1.6*sunward)*(1-0.45*here))+0.9*(1-here)*max(0,mu)^12;
      // Far clouds fade into the air in front of them.
      veil := exp(-t*(haze+1.2e-5));
      packed := cat(1,(lit*sunlight+0.85*sky)/pi,{here*veil});
    else
      packed := {0,0,0,0};
    end if;
  end cloudSeen;

  // ---------------------------------------------------------------------------
  // Surfaces.

  function sceneVertex "Packed: clip[4], world[3], worldNormal[3], displacement[3], then for foliage the share of sunlight that reaches the point through its crown, the share of the sky's light, and a number that tells its card from the others"
    input Real position[3] "Mesh frame"; input Real normal[3] "For foliage: outward from its lobe, as long as the point is far out in the lobe";
    input Real place[3] "For foliage: where in the crown, each axis from 0 to 1";
    input Real pose[7]; input Real previousPose[7]; input Real scale[3]; input Real alpha "Of the material: below 1 for what stands rooted, below 0.9 for foliage";
    input Real viewProj[4,4]; input Real sun[3]; input Real clock; input Real wind[2] "Sway of a crown 10 m up, and flutter of a leaf, m";
    output Real packed[16];
  protected
    Real local[3]; Real world[3]; Real n[3]; Real out; Real from[3]; Real deep; Real mu; Real path; Real crownPath; Real seed; Real s;
    Real sway; Real through; Real skyShare;
  algorithm
    local := {scale[1]*position[1],scale[2]*position[2],scale[3]*position[3]};
    out := sqrt(normal*normal);
    n := rotate(pose[4:7],normalized({normal[1]/scale[1],normal[2]/scale[2],normal[3]/scale[3]}));
    from := {2*place[1]-1,2*place[2]-1,2*place[3]-1};
    deep := min(1,sqrt(from*from));
    s := sin(from*{12.9898,78.233,37.719})*43758.5453;
    seed := s-floor(s);
    // A rooted thing bends with the wind, more the higher up; a leaf also flutters.
    sway := if alpha < 0.99 then wind[1]*(local[3]/10)^2*(sin(0.83*clock+0.031*(pose[1]+pose[2]))+0.4*sin(2.1*clock+0.07*pose[1])) else 0;
    local := local+sway*{0.86,0.5,0}+(if alpha < 0.9 then wind[2]*sin(5.7*clock+40*seed+0.4*pose[1]) else 0)*normal;
    world := pose[1:3]+rotate(pose[4:7],local);
    // How much foliage lies between the point and the sun: along the way out of its lobe, a ball
    // the point sits in at `out` of its radius, and out of the crown, likewise.
    mu := n*sun;
    path := -out*mu+sqrt(max(0,1-out*out*(1-mu*mu)));
    mu := (rotate(pose[4:7],from)*sun)/max(deep,1e-3);
    crownPath := -deep*mu+sqrt(max(0,1-deep*deep*(1-mu*mu)));
    through := exp(-0.9*path-1.5*crownPath);
    skyShare := (0.30+0.70*deep*deep)*(0.55+0.45*out)*(0.75+0.25*from[3]);
    packed := cat(1,viewProj*{world[1],world[2],world[3],1},world,if alpha < 0.9 then n else n*out,
      world-previousPose[1:3]-rotate(previousPose[4:7],local),
      if alpha < 0.9 then {through,skyShare,seed} else {1,1,0});
  end sceneVertex;

  model SceneVertex "Vertex kernel for a scene of bodies, ground and planted things"
    input Real position[3]={0,0,0};
    input Real normal[3]={0,0,1};
    input Real place[3]={1,1,1} "The vertex color";
    input Real pose[7]={0,0,0,1,0,0,0};
    input Real previousPose[7]={0,0,0,1,0,0,0};
    input Real scale[3]={1,1,1};
    input Real baseColor[4]={1,1,1,1};
    input Real viewProj[4,4]=identity(4);
    input Real sun[3]={0,-0.8,0.6};
    input Real clock=0 "s";
    input Real wind[2]={0,0};
    output Real clip[4];
    output Real world[3];
    output Real worldNormal[3];
    output Real displacement[3] "How far this point of the body moved since last frame, m";
    output Real shade[3];
  protected
    Real packed[16];
  equation
    packed=sceneVertex(position,normal,place,pose,previousPose,scale,baseColor[4],viewProj,normalized(sun),clock,wind);
    clip=packed[1:4];
    world=packed[5:7];
    worldNormal=packed[8:10];
    displacement=packed[11:13];
    shade=packed[14:16];
  end SceneVertex;

  function leafAt "Packed: how far inside the leaf of one cell of a card a point is (negative outside it), and two numbers that are the leaf's own"
    input Real p[2] "In cells; a card is eight across"; input Real cx; input Real cy; input Real seed;
    output Real packed[3];
  protected Real h1; Real h2; Real h3; Real h4; Real h5; Real dx; Real dy; Real ux; Real uy; Real long; Real along; Real across; Real a; Real b; Real rim; Real inside;
  algorithm
    // One repeatable number for the cell, and four more spun out of it: this runs for every
    // pixel of every surface, nine times, so it is one sine and one square root.
    h1 := scatter2(cx+17.3*seed,cy+3.1*seed);
    h2 := h1*91.3458-floor(h1*91.3458);
    h3 := h1*47.1239-floor(h1*47.1239);
    h4 := h1*13.7737-floor(h1*13.7737);
    h5 := h1*71.9113-floor(h1*71.9113);
    dx := p[1]-(cx+0.5+0.7*(h1-0.5));
    dy := p[2]-(cy+0.5+0.7*(h2-0.5));
    // The way the leaf points.
    ux := h3-0.5;
    uy := h3*7.131-floor(h3*7.131)-0.5;
    long := sqrt(ux*ux+uy*uy+1e-6);
    along := (dx*ux+dy*uy)/long;
    across := (dy*ux-dx*uy)/long;
    a := 0.62+0.22*h4;
    b := 0.30+0.09*h4;
    inside := b*(1-(along/a)^2)-abs(across);
    // Leaves thin out toward the card's rim, so that no card shows its square outline.
    rim := ((cx+0.5-4)^2+(cy+0.5-4)^2)/16;
    packed := {if h5 < 1.22-1.12*rim then inside else -1,h4,h5};
  end leafAt;

  function leaves "Packed: 1 where a point of a card is on a leaf, and the two numbers of that leaf"
    input Real uv[2]; input Real seed;
    output Real packed[3];
  protected Real p[2]; Real cx; Real cy; Real best[3]; Real other[3];
  algorithm
    p := 8*uv;
    cx := floor(p[1]);
    cy := floor(p[2]);
    best := leafAt(p,cx,cy,seed);
    other := leafAt(p,cx-1,cy,seed);
    if other[1] > best[1] then best := other; end if;
    other := leafAt(p,cx+1,cy,seed);
    if other[1] > best[1] then best := other; end if;
    other := leafAt(p,cx,cy-1,seed);
    if other[1] > best[1] then best := other; end if;
    other := leafAt(p,cx,cy+1,seed);
    if other[1] > best[1] then best := other; end if;
    other := leafAt(p,cx-1,cy-1,seed);
    if other[1] > best[1] then best := other; end if;
    other := leafAt(p,cx+1,cy-1,seed);
    if other[1] > best[1] then best := other; end if;
    other := leafAt(p,cx-1,cy+1,seed);
    if other[1] > best[1] then best := other; end if;
    other := leafAt(p,cx+1,cy+1,seed);
    if other[1] > best[1] then best := other; end if;
    packed := {if best[1] > 0 then 1 else 0,best[2],best[3]};
  end leaves;

  model CasterVertex "Vertex kernel of the sun's views of the scene: where a point of a caster is, swayed as the scene's own vertex kernel sways it"
    input Real position[3]={0,0,0};
    input Real normal[3]={0,0,1};
    input Real place[3]={1,1,1};
    input Real pose[7]={0,0,0,1,0,0,0};
    input Real scale[3]={1,1,1};
    input Real baseColor[4]={1,1,1,1};
    input Real viewProj[4,4]=identity(4);
    input Real clock=0;
    input Real wind[2]={0,0};
    output Real clip[4];
    output Real world[3];
    output Real shade[3];
  protected
    function placed
      input Real position[3]; input Real normal[3]; input Real place[3]; input Real pose[7]; input Real scale[3]; input Real alpha;
      input Real viewProj[4,4]; input Real clock; input Real wind[2]; output Real packed[8];
    protected Real local[3]; Real world[3]; Real from[3]; Real s; Real seed; Real sway;
    algorithm
      local := {scale[1]*position[1],scale[2]*position[2],scale[3]*position[3]};
      from := {2*place[1]-1,2*place[2]-1,2*place[3]-1};
      s := sin(from*{12.9898,78.233,37.719})*43758.5453;
      seed := s-floor(s);
      sway := if alpha < 0.99 then wind[1]*(local[3]/10)^2*(sin(0.83*clock+0.031*(pose[1]+pose[2]))+0.4*sin(2.1*clock+0.07*pose[1])) else 0;
      local := local+sway*{0.86,0.5,0}+(if alpha < 0.9 then wind[2]*sin(5.7*clock+40*seed+0.4*pose[1]) else 0)*normal;
      world := pose[1:3]+rotate(pose[4:7],local);
      packed := cat(1,viewProj*{world[1],world[2],world[3],1},world,{seed});
    end placed;
    Real packed[8];
  equation
    packed=placed(position,normal,place,pose,scale,baseColor[4],viewProj,clock,wind);
    clip=packed[1:4];
    world=packed[5:7];
    shade={1,1,packed[8]};
  end CasterVertex;

  model CasterDepth "Fragment kernel of the sun's views of the scene: how far toward the sun a point of a caster is, and 0 where a card of foliage has no leaf"
    input Real world[3]={0,0,0};
    input Real sun[3]={0,-0.8,0.6};
    input Real baseColor[4]={1,1,1,1};
    input Real uv[2]={0,0};
    input Real shade[3]={1,1,0};
    output Real along;
    output Real keep;
  protected
    function measure
      input Real world[3]; input Real sun[3]; input Real alpha; input Real uv[2]; input Real seed; output Real packed[2];
    protected Real cx; Real cy; Real rim; Real h;
    algorithm
      // A card stops the share of light its leaves would, cell by cell: the sun's views are too
      // coarse to show a leaf's outline, and this is drawn for every card the sun sees.
      cx := floor(8*uv[1]);
      cy := floor(8*uv[2]);
      rim := ((cx+0.5-4)^2+(cy+0.5-4)^2)/16;
      h := scatter2(cx+17.3*seed,cy+3.1*seed);
      packed := {world*normalized(sun),if alpha < 0.9 and h > 0.62*(1.22-1.12*rim) then 0 else 1};
    end measure;
    Real packed[2];
  equation
    packed=measure(world,sun,baseColor[4],uv,shade[3]);
    along=packed[1];
    keep=packed[2];
  end CasterDepth;

  model Surface "Fragment kernel: what a surface is, for later shading, and where it falls in the sun's view"
    input Real world[3]={0,0,0};
    input Real worldNormal[3]={0,0,1};
    input Real baseColor[4]={0.8,0.8,0.8,1} "Alpha below 0.9: a card of foliage, drawn only where its leaves are";
    input Real baseTexture[3]={1,1,1} "Linear texel, or one";
    input Real vertexColor[3]={1,1,1} "Linear, or one";
    input Real uv[2]={0,0};
    input Real shade[3]={1,1,0} "For foliage: the shares of sunlight and of sky light that reach the point, and its card's number";
    input Real metallic=0;
    input Real roughness=0.6;
    input Real unlit=0 "1 where the color is a photograph of the surface in daylight";
    input Real displacement[3]={0,0,0} "Motion of the surface point since last frame, m";
    input Real center[3]={0,0,0} "Of the sun's view";
    input Real right[3]={1,0,0};
    input Real up[3]={0,1,0};
    input Real sun[3]={0,-0.8,0.6};
    input Real extent=1;
    input Real near[11]={0,0,0,1,0,0,0,1,0,1,1} "The sun's near view of the scene: center, right, up, half-width, half-height";
    input Real far[11]={0,0,0,1,0,0,0,1,0,1,1};
    input Real mapNear=4096 "Texels across";
    input Real mapFar=4096;
    output Real albedo[3];
    output Real surface[4] "Metallic; roughness, or for foliage the share of sky light that reaches it; 1 for a photographed surface; and for foliage 1 plus the share of sunlight that reaches it";
    output Real normal[3];
    output Real position[3];
    output Real moved[3] "The displacement, passed through";
    output Real light[3] "A uv in the sun's view, and the distance toward the sun from its center";
    output Real keep "0 where a card of foliage has no leaf";
    output Real sunPlace[4] "A uv in the sun's near view of the scene and one in the far view, of a point two texels off the surface toward the sun";
  protected
    function sunUv
      input Real world[3]; input Real toSun[3] "The unit normal, on the sun's side"; input Real box[11]; input Real mapSize; output Real uv[2];
    protected Real from[3];
    algorithm
      from := world+(4*box[10]/mapSize)*toSun-box[1:3];
      uv := {0.5+0.5*(from*box[4:6])/box[10],0.5-0.5*(from*box[7:9])/box[11]};
    end sunUv;
    function gather
      input Real world[3]; input Real n[3]; input Real c[4]; input Real t[3]; input Real v[3]; input Real uv[2]; input Real shade[3]; input Real metallic; input Real roughness;
      input Real unlit; input Real displacement[3]; input Real center[3]; input Real right[3]; input Real up[3]; input Real sun[3]; input Real extent;
      input Real near[11]; input Real far[11]; input Real mapNear; input Real mapFar;
      output Real packed[24];
    protected Real from[3]; Real leaf[3]; Real tone[3]; Real face[3]; Real turn; Real toSun[3];
    algorithm
      from := world-center;
      toSun := if n*sun < 0 then -normalized(n) else normalized(n);
      leaf := leaves(uv,shade[3]);
      // One leaf is lighter or yellower than the next, and faces its own way.
      turn := scatter2(41*leaf[2],17*leaf[3]);
      tone := (0.70+0.60*leaf[2])*{c[1]*(1+0.5*(leaf[3]-0.5)),c[2],c[3]*(1-0.4*(leaf[3]-0.5))};
      face := normalized(normalized(n)+0.55*{2*leaf[2]-1,2*leaf[3]-1,2*turn-1});
      packed := cat(1,if c[4] < 0.9 then tone else (if unlit > 0.5 then c[1:3].*t else c[1:3].*t.*v),
        if c[4] < 0.9 then {0,shade[2],0,1+min(1,max(0,shade[1]))} else {metallic,roughness,if unlit > 0.5 then 1 else 0,0},
        if c[4] < 0.9 then face else normalized(n),world,displacement,
        {0.5+0.5*(from*right)/extent,0.5-0.5*(from*up)/extent,from*normalized(sun)},{if c[4] < 0.9 then leaf[1] else 1},
        sunUv(world,toSun,near,mapNear),sunUv(world,toSun,far,mapFar));
    end gather;
    Real packed[24];
  equation
    packed=gather(world,worldNormal,baseColor,baseTexture,vertexColor,uv,shade,metallic,roughness,unlit,displacement,center,right,up,sun,extent,near,far,mapNear,mapFar);
    sunPlace=packed[21:24];
    albedo=packed[1:3];
    surface=packed[4:7];
    normal=packed[8:10];
    position=packed[11:13];
    moved=packed[14:16];
    light=packed[17:19];
    keep=packed[20];
  end Surface;

  model SunAt "Once a frame: the way to the sun, from where it stands in the sky"
    input Real angles[2]={267,35} "Round from east toward north, and above the horizon, degrees";
    output Real direction[3];
  equation
    direction={cos(0.017453292519943295*angles[2])*cos(0.017453292519943295*angles[1]),cos(0.017453292519943295*angles[2])*sin(0.017453292519943295*angles[1]),sin(0.017453292519943295*angles[2])};
  end SunAt;

  model Occlusion "Pixel kernel: how much of the sky over a point is open, past the things that stand close around it"
    // Sixteen other points of the picture, on a spiral that reaches a hundred pixels out. One that
    // stands above this point's surface, within reach of it, hides some of its sky: more the
    // higher it stands and the nearer it is.
    input Real position[3]={0,0,0};
    input Real covered=0;
    input Real normal[3]={0,0,1};
    input Real eye[3]={0,0,5};
    input Real taps[64]=zeros(64) "Sixteen points, each with its coverage";
    input Real radii[16]=ones(16) "How far each is from this pixel, in pixels";
    input Real basis[9]={1,0,0,0,1,0,0,0,-1};
    input Real height=720;
    input Real reach=1.6 "m";
    output Real open;
  protected
    function sky
      input Real position[3]; input Real covered; input Real normal[3]; input Real eye[3]; input Real taps[64]; input Real radii[16];
      input Real up[3] "The image's half-height a metre away, as a vector"; input Real height; input Real reach; output Real open;
    protected Real pixel "What one pixel spans a metre away, m"; Real n[3]; Real far; Real vx; Real vy; Real vz; Real d2; Real c; Real w; Real total; Real hidden;
    algorithm
      pixel := 2*sqrt(up*up)/height;
      n := if normal*(eye-position) < 0 then -normal else normal;
      far := sqrt((position-eye)*(position-eye));
      total := 1e-3;
      hidden := 0;
      for i in 1:16 loop
        vx := taps[4*i-3]-position[1];
        vy := taps[4*i-2]-position[2];
        vz := taps[4*i-1]-position[3];
        d2 := vx*vx+vy*vy+vz*vz;
        c := max(0,(n[1]*vx+n[2]*vy+n[3]*vz)/sqrt(d2+1e-8)-0.12)/0.88;
        // A ring of the spiral counts while it is within reach of the point, in metres.
        w := smooth((reach-radii[i]*pixel*far)/(0.4*reach)+1);
        total := total+w;
        hidden := hidden+w*c*max(0,1-d2/(reach*reach))*taps[4*i];
      end for;
      open := if covered > 0.5 then 1-min(0.85,1.7*hidden/total) else 1;
    end sky;
  equation
    open=sky(position,covered,normal,eye,taps,radii,basis[4:6],height,reach);
  end Occlusion;

  function sunlit "What a metallic-roughness surface returns of sunlight falling on it, per unit of the sun's irradiance, toward the eye"
    input Real n[3] "Unit, facing the eye"; input Real v[3] "Unit, toward the eye"; input Real sun[3];
    input Real baseColor[3]; input Real metallic; input Real roughness;
    output Real returned[3];
  protected
    Real h[3]; Real nl; Real nv; Real nh; Real vh; Real a; Real a2; Real d; Real k; Real vis; Real f0[3]; Real fresnel[3];
  algorithm
    h := normalized(v+sun);
    nl := max(0,n*sun);
    nv := max(1e-4,n*v);
    nh := max(0,n*h);
    vh := max(0,v*h);
    a := max(0.045,roughness)^2;
    a2 := a*a;
    d := a2/(pi*(nh*nh*(a2-1)+1)^2);
    k := (max(0.045,roughness)+1)^2/8;
    vis := 1/((nl*(1-k)+k)*(nv*(1-k)+k)*4+1e-6);
    f0 := (1-metallic)*{0.04,0.04,0.04}+metallic*baseColor;
    fresnel := f0+({1,1,1}-f0)*(1-vh)^5;
    returned := nl*((1-metallic)*baseColor/pi+d*vis*fresnel);
  end sunlit;

  function outdoorShade "Packed: radiance[3], uv motion since last frame[2], history validity, nearness then and now"
    input Real albedo[3]; input Real metallic; input Real roughness; input Real unlit; input Real foliage "For foliage, 1 plus the share of sunlight that reaches it through its crown; roughness is then the share of sky light"; input Real normal[3];
    input Real position[3]; input Real covered "1 where geometry was drawn";
    input Real moved[3] "Displacement of the surface point since last frame";
    input Real eye[3]; input Real previousEye[3]; input Real basis[9];
    input Real previous[4,4] "Last frame's unjittered view projection";
    input Real row; input Real col; input Real width; input Real height; input Real jitter[2];
    input Real sun[3] "Unit, toward the sun"; input Real outside[3]; input Real sunlight[3]; input Real sky[3]; input Real ground[3];
    input Real light[3]; input Real taps[16]; input Real cover[8]; input Real mapSize; input Real extent;
    input Real place[4]; input Real tapsNear[16]; input Real tapsFar[16]; input Real texelNear; input Real texelFar; input Real mapNear; input Real mapFar;
    input Real datum; input Real haze; input Real photoGain "What a photograph's linear value is of the surface's reflectance";
    input Real clouds[6];
    input Real body[7] "The aircraft's pose"; input Real propeller[4] "Hub in body axes, and the disc's radius";
    input Real open "The share of the sky over the point that nothing close by hides";
    output Real packed[8];
  protected
    Real hub[3]; Real axis[3]; Real reach; Real hit[3]; Real out; Real chord; Real solid; Real blade[3]; Real lit; Real toward;
    Real ray[3]; Real radiance[3]; Real clip[4]; Real uv[2]; Real delta[2]; Real valid; Real n[3]; Real v[3];
    Real before[3]; Real nearThen; Real nearNow; Real high; Real far; Real share; Real overcast;
    Real falls[3]; Real a[6]; Real leaves[2]; Real up; Real mirror[3]; Real seen[3]; Real b[6]; Real f0[3];
    Real rough; Real nv; Real across[3]; Real cloud[4]; Real limb; Real horizon; Real standing; Real grain;
  algorithm
    far := 1e9;
    // The jitter moved the image by `jitter` pixels, so this pixel saw the point at uv.
    uv := {(col-0.5-jitter[1])/width,(row-0.5-jitter[2])/height};
    ray := normalized(basis[7:9]+(2*uv[1]-1)*basis[1:3]+(1-2*uv[2])*basis[4:6]);
    high := max(1,eye[3]+datum);
    if covered > 0.5 then
      // Surfaces are two-sided: light the side that faces the eye.
      n := if normal*(eye-position) < 0 then -normal else normal;
      v := normalized(eye-position);
      far := sqrt((position-eye)*(position-eye));
      overcast := cloudShade(position,sun,clouds);
      standing := sceneShare(place,position*sun,normal*sun,tapsNear,tapsFar,texelNear,texelFar,mapNear,mapFar);
      share := overcast*sunShare(light,taps,cover,mapSize,extent,n*sun);
      // A leaf behind other leaves is still lit through them; anything else in shadow is in shadow.
      share := share*(if foliage > 0.5 then 0.10+0.90*standing else standing);
      up := 0.5+0.5*n[3];
      radiance := {0,0,0};
      if foliage > 0.5 then
        // A leaf among leaves: lit by its lobe's shape more than its own, since its neighbours
        // face every way; by what sun gets through the crown to it; and, seen against the sun,
        // by the light that comes through it.
        lit := normal*sun;
        toward := max(0,-(v*sun));
        falls := share*(0.45+0.55*(foliage-1))*(0.20+0.80*max(0,(lit+0.35)/1.35))*(sunlight.*({1,1,1}+1.2*toward*toward*{0.85,1.0,0.2}))
          +roughness*((0.5+0.5*normal[3])*sky+(0.5-0.5*normal[3])*0.7*pi*ground);
        radiance := (albedo.*falls)/pi;
      end if;
      if foliage < 0.5 and unlit > 0.5 then
        // A photograph of the ground already holds its daylight: it is shown as level ground lit as it was photographed.
        falls := share*max(0,sun[3])*sunlight+open*sky;
        // A photograph has a tenth of a metre to a texel. Nearer than that shows, the ground gets
        // the grain a surface has: finer than the photograph, and gone with distance.
        grain := (0.17*(valueNoise(27*(0.80*position[1]-0.60*position[2]),27*(0.60*position[1]+0.80*position[2]))-0.5)
          +0.13*(valueNoise(6.1*(0.47*position[1]+0.88*position[2])+11,6.1*(0.47*position[2]-0.88*position[1])+5)-0.5))/(1+(far/40)^2)
          +0.07*(valueNoise(1.3*(0.95*position[1]+0.31*position[2])+3,1.3*(0.95*position[2]-0.31*position[1])+8)-0.5)/(1+(far/160)^2);
        grain := grain*(if albedo[2] > 1.06*albedo[1] then 1.7 else 1);
        radiance := (photoGain/pi)*(1+grain)*(albedo.*falls);
      end if;
      if foliage < 0.5 and unlit < 0.5 then
        rough := max(0.045,roughness);
        nv := max(1e-4,n*v);
        f0 := (1-metallic)*{0.04,0.04,0.04}+metallic*albedo;
        // The sky in the mirror direction, or the ground where that points down.
        mirror := 2*(n*v)*n-v;
        across := normalized({mirror[1],mirror[2],max(0.03,mirror[3])});
        leaves := skyReach(high,across[3],airTop);
        b := scattered(high,across,sun,leaves[1],haze);
        horizon := smooth(0.5+mirror[3]/0.16);
        seen := horizon*(outside.*b[1:3])+(1-horizon)*ground;
        seen := (1-rough*rough)*seen+rough*rough*(up*sky/pi+(1-up)*ground);
        radiance := share*(sunlit(n,v,sun,albedo,metallic,roughness).*sunlight)
          +(open*(1-metallic)/pi)*(albedo.*((0.45+0.55*share)*up*sky+(1-up)*pi*ground))
          +open*(f0+(fill(max(1-rough,0.04),3)-f0)*(1-nv)^5).*seen*(0.5+0.5*share);
      end if;
      // The air between.
      a := scattered(high,ray,sun,far,haze);
      radiance := radiance.*a[4:6]+outside.*a[1:3];
      // Where this point of the surface was a frame ago, and how near it was to the eye then.
      before := position-moved;
      clip := previous*{before[1],before[2],before[3],1};
      nearThen := 1/sqrt(max((before-previousEye)*(before-previousEye),1e-12));
      nearNow := 1/max(far,1e-6);
    else
      leaves := skyReach(high,ray[3],airTop);
      a := scattered(high,ray,sun,leaves[1],haze);
      radiance := outside.*a[1:3];
      if leaves[2] > 0.5 then
        // Ground beyond the scenery's edge.
        radiance := radiance+ground.*a[4:6];
      else
        // The sun's disc, darker toward its limb.
        across := cross(ray,sun);
        limb := (across*across)/(sunRadius*sunRadius);
        if limb < 1 and ray*sun > 0 then
          radiance := radiance+(0.4+0.6*sqrt(1-limb))*min(2000,1/(pi*sunRadius*sunRadius))*(outside.*a[4:6]);
        end if;
        cloud := cloudSeen(eye,ray,sun,sunlight,sky,clouds,haze);
        radiance := (1-cloud[4])*radiance+cloud[4]*cloud[1:3];
      end if;
      clip := previous*{ray[1],ray[2],ray[3],0};
      // The sky is at nearness zero.
      nearThen := 0;
      nearNow := 0;
    end if;
    // The propeller, turning too fast to see: a disc as opaque at each radius as the share of the
    // circle its two blades fill there, in front of whatever is farther along the ray.
    hub := body[1:3]+rotate(body[4:7],propeller[1:3]);
    axis := rotate(body[4:7],{1,0,0});
    reach := ((hub-eye)*axis)/(if abs(ray*axis) > 1e-5 then ray*axis else 1e-5);
    hit := eye+reach*ray-hub;
    out := sqrt(hit*hit)/propeller[4];
    if reach > 0 and out < 1 and out > 0.17 and (covered < 0.5 or reach < far) then
      chord := 0.0155*(0.35+2.6*out*(1-out)^0.7)*(1-0.35*out^6);
      // A lens set for the distance blurs what is this near by its own width: the disc has no hard rim.
      toward := min(0.5,0.004/propeller[4]+0.02);
      solid := min(1,2*chord/(2*pi*out*propeller[4]))*smooth((1-out)/toward)*smooth((out-0.17)/toward);
      toward := smooth((out-0.86)/toward+0.5);
      blade := ((1-toward)*{0.035,0.028,0.022}+toward*{0.90,0.53,0.025}).*(abs(axis*sun)*cloudShade(hub,sun,clouds)*sunlight+0.5*sky+0.5*pi*ground)/pi;
      radiance := (1-solid)*radiance+solid*blade;
    end if;
    delta := {0,0};
    valid := 0;
    if clip[4] > 1e-6 then
      delta := {0.5+0.5*clip[1]/clip[4],0.5-0.5*clip[2]/clip[4]}-uv;
      valid := 1;
    end if;
    packed := cat(1,radiance,delta,{valid,nearThen,nearNow});
  end outdoorShade;

  model Shade "Pixel kernel: light a surface by the sun and the sky, or show the sky; and say how this point moved since last frame"
    input Real albedo[3]={0.8,0.8,0.8};
    input Real surface[4]={0,0.6,0,0};
    input Real normal[3]={0,0,1};
    input Real position[3]={0,0,0};
    input Real covered=0;
    input Real moved[3]={0,0,0};
    input Real eye[3]={0,0,5};
    input Real previousEye[3]={0,0,5};
    input Real basis[9]={1,0,0,0,1,0,0,0,-1};
    input Real previous[4,4]=identity(4);
    input Real row=1;
    input Real col=1;
    input Real width=1280;
    input Real height=720;
    input Real jitter[2]={0,0};
    input Real sun[3]={0,-0.8,0.6};
    input Real outside[3]={5.5,5.5,5.5};
    input Real sunlight[3]={4.8,4.3,3.3};
    input Real sky[3]={0.4,0.6,1.0};
    input Real ground[3]={0.2,0.2,0.18};
    input Real light[3]={-1,-1,0};
    input Real taps[16]=fill(-1e6,16);
    input Real cover[8]=zeros(8);
    input Real mapSize=1024;
    input Real extent=1;
    input Real place[4]={-1,-1,-1,-1} "Where the point falls in the sun's near and far views of the scene";
    input Real tapsNear[16]=fill(-1e6,16);
    input Real tapsFar[16]=fill(-1e6,16);
    input Real near[11]={0,0,0,1,0,0,0,1,0,1,1};
    input Real far[11]={0,0,0,1,0,0,0,1,0,1,1};
    input Real mapNear=4096;
    input Real mapFar=4096;
    input Real datum=180;
    input Real haze=2e-5;
    input Real photoGain=1;
    input Real clouds[6]={0,1500,900,3,1,0};
    input Real body[7]={0,0,-1e6,1,0,0,0};
    input Real propeller[4]={0.127,0,0,0.066};
    input Real open=1;
    output Real radiance[3] "Scene-linear";
    output Real motion[4] "Add the first two to a uv to find it last frame; validity; one over the point's distance from the eye then";
    output Real seen[3] "For next frame's history test: the same uv motion, and one over the distance from the eye now (0 for sky)";
  protected
    Real packed[8];
  equation
    packed=outdoorShade(albedo,surface[1],surface[2],surface[3],surface[4],normal,position,covered,moved,eye,previousEye,basis,previous,
      row,col,width,height,jitter,sun,outside,sunlight,sky,ground,light,taps,cover,mapSize,extent,
      place,tapsNear,tapsFar,2*near[10]/mapNear,2*far[10]/mapFar,mapNear,mapFar,datum,haze,photoGain,clouds,body,propeller,open);
    radiance=packed[1:3];
    motion=packed[4:7];
    seen={packed[4],packed[5],packed[8]};
  end Shade;

  model Gather "Pixel kernel at half a picture's size: sixteen of its texels, weighted as a bell"
    // Done again and again, each time on the last result, this is a blur as wide as you like
    // and round, at the cost of a third of one pass over the picture.
    input Real taps[48]=zeros(48);
    output Real mean[3];
  protected
    function gather
      input Real taps[48]; output Real mean[3];
    protected Real r; Real g; Real b; Real w; Real side[4];
    algorithm
      side := {0.125,0.375,0.375,0.125};
      r := 0;
      g := 0;
      b := 0;
      for j in 1:4 loop
        for i in 1:4 loop
          w := side[i]*side[j];
          r := r+w*taps[12*(j-1)+3*i-2];
          g := g+w*taps[12*(j-1)+3*i-1];
          b := b+w*taps[12*(j-1)+3*i];
        end for;
      end for;
      mean := {r,g,b};
    end gather;
  equation
    mean=gather(taps);
  end Gather;

  model Spread "Pixel kernel: a blurred picture mixed with the wider blur below it, on the way back up to full size"
    input Real own[3]={0,0,0};
    input Real wider[3]={0,0,0} "The blur of half this size, read between its texels";
    input Real share=0.55 "Of the wider one";
    output Real mixed[3];
  equation
    mixed=(1-share)*own+share*wider;
  end Spread;

  model Present "Pixel kernel: balance to daylight, darken the corners as a lens does, tone map and encode for the display"
    input Real radiance[3]={0,0,0};
    input Real white[3]={1,1,1} "The color shown as white";
    input Real exposure=1;
    input Real vignette=0.25 "Share of light lost at the corners";
    input Real uv[2]={0.5,0.5};
    input Real width=1280;
    input Real height=720;
    input Real glow[3]=zeros(3) "The picture blurred, narrowly and widely at once";
    input Real glare=0 "The share of light a lens spreads about where it should fall";
    output Real rgb[3];
  protected
    function shown
      input Real sharp[3]; input Real white[3]; input Real exposure; input Real vignette; input Real uv[2]; input Real width; input Real height;
      input Real glow[3]; input Real glare;
      output Real rgb[3];
    protected Real x; Real y; Real fall; Real radiance[3];
    algorithm
      // No lens puts all of a point's light on one point: a little lands around it, most of that close by.
      radiance := (1-glare)*sharp+glare*glow;
      x := (2*uv[1]-1)*width/sqrt(width*width+height*height);
      y := (2*uv[2]-1)*height/sqrt(width*width+height*height);
      // The fourth power of the cosine, scaled so the corner loses the stated share.
      fall := 1-vignette*(x*x+y*y)*(2-(x*x+y*y));
      rgb := RumocaRender.display({radiance[1]/white[1],radiance[2]/white[2],radiance[3]/white[3]},exposure*fall);
    end shown;
  equation
    rgb=shown(radiance,white,exposure,vignette,uv,width,height,glow,glare);
  end Present;
end RumocaOutdoor;
