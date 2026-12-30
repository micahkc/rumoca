package RumocaRender "Per-pixel kernels executed by the rumoca-render host"

  function framePixel "Camera ray for one pixel, then Rumoca.Rendering.Software.pixel"
    input Real width;
    input Real height;
    input Real row;
    input Real col;
    input Real linkPose[7,7];
    input Real radius[7];
    input Real planeHeight;
    output Real rgb[3];
  protected
    constant Real ray[3]={-0.96,0,-0.28};
    constant Real up[3]={-0.28,0,0.96};
    constant Real eye[3]={2.88,0,1.45};
    constant Real colors[7,3]={{0.93,0.55,0.13},{0.96,0.84,0.41},{0.08,0.69,0.77},
      {0.08,0.69,0.77},{0.22,0.42,0.90},{0.22,0.42,0.90},{0.85,0.24,0.19}};
  algorithm
    rgb:=Rumoca.Rendering.Software.pixel(
      eye+{0,(col-(width+1)/2)*1.9/width,0}+up*((height+1)/2-row)*1.55/height,
      ray,linkPose,radius,colors,planeHeight,{0,0,1,3,1,5,0});
  end framePixel;

  model FramePixel "One pixel of Rumoca.Rendering.Examples.Frame as a stateless kernel"
    input Real width(min=1)=40;
    input Real height(min=1)=30;
    input Real row=1 "One-based image row, top first";
    input Real col=1 "One-based image column";
    input Real linkPose[7,7]=zeros(7,7) "Link rows from Simulation.Systems.Render";
    input Real radius[7]=zeros(7);
    input Real planeHeight=0;
    output Real rgb[3] "Linear color";
  equation
    rgb=framePixel(width,height,row,col,linkPose,radius,planeHeight);
  end FramePixel;

  model ReferenceFrame "CPU reference that also publishes the scene the kernel needs"
    extends Rumoca.Rendering.Examples.Frame;
    output Real sceneLinkPose[7,7]=render.linkPose[1,:,:];
    output Real sceneRadius[7]=radius;
    output Real scenePlaneHeight=render.pose[2,3];
  end ReferenceFrame;


  // ---------------------------------------------------------------------------
  // Raster frame kernels. Each model is inputs, outputs and one function call:
  // the host binds the inputs per invocation and never computes a pixel value.
  // Frames are ENU, metres; quaternions are scalar first.

  function normalized input Real v[3]; output Real n[3];
  algorithm n := v/sqrt(max(v*v,1e-30)); end normalized;

  function rotate "Rotate v by the unit quaternion q"
    input Real q[4]; input Real v[3]; output Real w[3];
  protected Real t[3];
  algorithm
    t := 2*cross(q[2:4],v);
    w := v+q[1]*t+cross(q[2:4],t);
  end rotate;

  function orbitEye "Eye position on a sphere about the target"
    input Real target[3]; input Real azimuth; input Real elevation; input Real distance;
    output Real eye[3];
  algorithm
    eye := target+distance*{cos(elevation)*cos(azimuth),cos(elevation)*sin(azimuth),sin(elevation)};
  end orbitEye;

  function viewProjection "World to clip space, depth in [0,1], with a sub-pixel jitter"
    input Real eye[3]; input Real target[3]; input Real fovY "Vertical field of view, rad";
    input Real width; input Real height; input Real near; input Real far;
    input Real jitter[2] "Offset of the pixel grid in pixels";
    output Real m[4,4];
  protected
    Real f[3]; Real s[3]; Real u[3]; Real g; Real view[4,4]; Real proj[4,4];
  algorithm
    f := normalized(target-eye);
    s := normalized(cross(f,{0,0,1}));
    u := cross(s,f);
    view := {{s[1],s[2],s[3],-s*eye},{u[1],u[2],u[3],-u*eye},{-f[1],-f[2],-f[3],f*eye},{0,0,0,1}};
    g := 1/tan(fovY/2);
    proj := {{g*height/width,0,-2*jitter[1]/width,0},{0,g,2*jitter[2]/height,0},
      {0,0,far/(near-far),near*far/(near-far)},{0,0,-1,0}};
    m := proj*view;
  end viewProjection;

  function cameraFrame "Packed: eye[3], then viewProj row by row"
    input Real target[3]; input Real orbit[3] "Azimuth, elevation, distance";
    input Real fovY; input Real width; input Real height; input Real near; input Real far;
    input Real jitter[2];
    output Real packed[19];
  protected Real eye[3]; Real m[4,4];
  algorithm
    eye := orbitEye(target,orbit[1],orbit[2],orbit[3]);
    m := viewProjection(eye,target,fovY,width,height,near,far,jitter);
    packed := cat(1,eye,m[1,:],m[2,:],m[3,:],m[4,:]);
  end cameraFrame;

  model Camera "Evaluated once per frame; its outputs are read by the other kernels"
    input Real target[3]={0,0,0};
    input Real orbit[3]={0.6,0.35,6};
    input Real fovY=0.9;
    input Real width=1280;
    input Real height=720;
    input Real near=0.1;
    input Real far=2000;
    input Real jitter[2]={0,0};
    output Real eye[3];
    output Real viewProj[4,4];
  protected
    Real packed[19];
  equation
    packed=cameraFrame(target,orbit,fovY,width,height,near,far,jitter);
    eye=packed[1:3];
    for i in 1:4 loop
      for j in 1:4 loop
        viewProj[i,j]=packed[3+4*(i-1)+j];
      end for;
    end for;
  end Camera;

  function meshVertex "Packed: clip[4], world[3], worldNormal[3], displacement[3]"
    input Real position[3] "Body frame"; input Real normal[3]; input Real pose[7] "Body pose: r, q";
    input Real previousPose[7] "The body's pose one frame ago";
    input Real viewProj[4,4];
    output Real packed[13];
  protected Real world[3];
  algorithm
    world := pose[1:3]+rotate(pose[4:7],position);
    packed := cat(1,viewProj*{world[1],world[2],world[3],1},world,rotate(pose[4:7],normal),
      world-previousPose[1:3]-rotate(previousPose[4:7],position));
  end meshVertex;

  model MeshVertex
    input Real position[3]={0,0,0};
    input Real normal[3]={0,0,1};
    input Real pose[7]={0,0,0,1,0,0,0};
    input Real previousPose[7]={0,0,0,1,0,0,0};
    input Real viewProj[4,4]=identity(4);
    output Real clip[4];
    output Real world[3];
    output Real worldNormal[3];
    output Real displacement[3] "How far this point of the body moved since last frame, m";
  protected
    Real packed[13];
  equation
    packed=meshVertex(position,normal,pose,previousPose,viewProj);
    clip=packed[1:4];
    world=packed[5:7];
    worldNormal=packed[8:10];
    displacement=packed[11:13];
  end MeshVertex;

  function skyRadiance "Clear-sky gradient with a sun glow; linear RGB"
    input Real direction[3]; input Real sunDirection[3];
    output Real radiance[3];
  protected Real up; Real glow;
  algorithm
    up := max(0,direction[3]);
    glow := max(0,direction*sunDirection)^48;
    radiance := (1-up)^3*{0.72,0.80,0.90}+(1-(1-up)^3)*{0.20,0.38,0.72}+glow*{1.6,1.4,1.1};
    if direction[3] < 0 then
      radiance := {0.22,0.21,0.20}+(1+direction[3])^6*{0.50,0.59,0.70};
    end if;
  end skyRadiance;

  function surfaceRadiance "Metallic-roughness surface under a sun and a sky hemisphere"
    input Real position[3]; input Real normal[3] "Need not be unit";
    input Real baseColor[3] "Linear"; input Real metallic; input Real roughness;
    input Real eye[3]; input Real sunDirection[3] "Unit, toward the sun"; input Real sunRadiance[3];
    output Real radiance[3];
  protected
    constant Real pi=3.14159265358979;
    Real n[3]; Real v[3]; Real h[3];
    Real nl; Real nv; Real nh; Real vh;
    Real a; Real a2; Real d; Real k; Real vis; Real f0[3]; Real fresnel[3];
    Real diffuse[3]; Real specular[3]; Real ambient[3]; Real reflected[3];
  algorithm
    n := normalized(normal);
    v := normalized(eye-position);
    if n*v < 0 then
      n := -n;
    end if;
    h := normalized(v+sunDirection);
    nl := max(0,n*sunDirection);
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
    diffuse := (1-metallic)*baseColor/pi;
    specular := d*vis*fresnel;
    reflected := 2*(n*v)*n-v;
    ambient := 0.55*(0.5+0.5*n[3])*(1-metallic)*(baseColor.*skyRadiance({0,0,1},sunDirection))
      +0.6*(1-max(0.045,roughness))^2*((f0+({1,1,1}-f0)*(1-nv)^5).*skyRadiance(reflected,sunDirection));
    radiance := nl*((diffuse+specular).*sunRadiance)+ambient;
  end surfaceRadiance;

  function display "Scene-linear radiance to display-referred sRGB-encoded color"
    input Real radiance[3]; input Real exposure;
    output Real rgb[3];
  protected Real x[3];
  algorithm
    x := exposure*radiance;
    for i in 1:3 loop
      x[i] := x[i]*(2.51*x[i]+0.03)/(x[i]*(2.43*x[i]+0.59)+0.14);
      x[i] := min(1,max(0,x[i]));
      rgb[i] := if x[i] <= 0.0031308 then 12.92*x[i] else 1.055*x[i]^(1/2.4)-0.055;
    end for;
  end display;

  model ForwardSurface "Fragment kernel: lit surface, encoded for display"
    input Real world[3]={0,0,0};
    input Real worldNormal[3]={0,0,1};
    input Real baseColor[3]={0.8,0.8,0.8};
    input Real metallic=0;
    input Real roughness=0.6;
    input Real eye[3]={0,0,5};
    input Real sunDirection[3]={0.36,-0.48,0.8};
    input Real sunRadiance[3]={3,2.9,2.7};
    input Real exposure=1;
    output Real rgb[3];
  protected
    function shade
      input Real world[3]; input Real worldNormal[3]; input Real baseColor[3]; input Real metallic;
      input Real roughness; input Real eye[3]; input Real sunDirection[3]; input Real sunRadiance[3];
      input Real exposure; output Real rgb[3];
    algorithm
      rgb := display(surfaceRadiance(world,worldNormal,baseColor,metallic,roughness,eye,
        normalized(sunDirection),sunRadiance),exposure);
    end shade;
  equation
    rgb=shade(world,worldNormal,baseColor,metallic,roughness,eye,sunDirection,sunRadiance,exposure);
  end ForwardSurface;

  // ---------------------------------------------------------------------------
  // Deferred frame with temporal accumulation.

  function halton "Low-discrepancy value in [0,1) for a positive index"
    input Real index; input Real base; output Real value;
  protected Real f; Real i;
  algorithm
    f := 1; value := 0; i := index;
    for k in 1:8 loop
      f := f/base;
      value := value+f*(i-base*floor(i/base));
      i := floor(i/base);
    end for;
  end halton;

  function temporalCamera "Packed: eye[3], viewProj[16] jittered, clean[16], basis[9], jitter[2]"
    input Real target[3]; input Real orbit[3]; input Real orbitRate "Azimuth change per frame, rad";
    input Real fovY; input Real width; input Real height; input Real near; input Real far;
    input Real index "Frame index"; input Real jitterScale "0 disables the sub-pixel jitter";
    input Real rendered[2] "Rendered width and height";
    output Real packed[46];
  protected
    Real eye[3]; Real jitter[2]; Real m[4,4]; Real c[4,4]; Real f[3]; Real s[3]; Real u[3]; Real t; Real sample;
  algorithm
    eye := orbitEye(target,orbit[1]+orbitRate*index,orbit[2],orbit[3]);
    sample := index-16*floor(index/16)+1;
    jitter := jitterScale*{halton(sample,2)-0.5,halton(sample,3)-0.5};
    // Same aspect as the clean matrix; only the jitter is in rendered pixels.
    m := viewProjection(eye,target,fovY,width,height,near,far,{jitter[1]*width/rendered[1],jitter[2]*height/rendered[2]});
    c := viewProjection(eye,target,fovY,width,height,near,far,{0,0});
    f := normalized(target-eye);
    s := normalized(cross(f,{0,0,1}));
    u := cross(s,f);
    t := tan(fovY/2);
    packed := cat(1,eye,m[1,:],m[2,:],m[3,:],m[4,:],c[1,:],c[2,:],c[3,:],c[4,:],t*width/height*s,t*u,f,jitter);
  end temporalCamera;

  model TemporalCamera
    input Real target[3]={0,0,0};
    input Real orbit[3]={0.6,0.35,6};
    input Real orbitRate=0;
    input Real fovY=0.9;
    input Real width=1280;
    input Real height=720;
    input Real near=0.1;
    input Real far=2000;
    input Real index=0;
    input Real jitterScale=1;
    input Real rendered[2]={1280,720};
    output Real eye[3];
    output Real viewProj[4,4] "With this frame's sub-pixel jitter";
    output Real clean[4,4] "Without jitter, for reprojection";
    output Real basis[9] "Right and up scaled to the image half-extent, then forward";
    output Real jitter[2] "Rendered pixels";
  protected
    Real packed[46];
  equation
    packed=temporalCamera(target,orbit,orbitRate,fovY,width,height,near,far,index,jitterScale,rendered);
    eye=packed[1:3];
    for i in 1:4 loop
      for j in 1:4 loop
        viewProj[i,j]=packed[3+4*(i-1)+j];
        clean[i,j]=packed[19+4*(i-1)+j];
      end for;
    end for;
    basis=packed[36:44];
    jitter=packed[45:46];
  end TemporalCamera;

  model GBufferSurface "Fragment kernel: surface properties for later shading"
    input Real world[3]={0,0,0};
    input Real worldNormal[3]={0,0,1};
    input Real baseColor[3]={0.8,0.8,0.8};
    input Real baseTexture[3]={1,1,1} "Linear texel, or one";
    input Real vertexColor[3]={1,1,1} "Linear, or one";
    input Real metallic=0;
    input Real roughness=0.6;
    input Real displacement[3]={0,0,0} "Motion of the surface point since last frame, m";
    output Real albedo[3];
    output Real surface[2] "Metallic, roughness";
    output Real normal[3];
    output Real position[3];
    output Real moved[3] "The displacement, passed through";
  protected
    function gather
      input Real world[3]; input Real n[3]; input Real c[3]; input Real t[3]; input Real v[3]; input Real metallic; input Real roughness;
      input Real displacement[3];
      output Real packed[14];
    algorithm
      packed := cat(1,c.*t.*v,{metallic,roughness},normalized(n),world,displacement);
    end gather;
    Real packed[14];
  equation
    packed=gather(world,worldNormal,baseColor,baseTexture,vertexColor,metallic,roughness,displacement);
    albedo=packed[1:3];
    surface=packed[4:5];
    normal=packed[6:8];
    position=packed[9:11];
    moved=packed[12:14];
  end GBufferSurface;

  function deferredShade "Packed: radiance[3], uv motion since last frame[2], history validity, nearness then and now"
    input Real albedo[3]; input Real metallic; input Real roughness; input Real normal[3];
    input Real position[3]; input Real covered "1 where geometry was drawn";
    input Real moved[3] "Displacement of the surface point since last frame";
    input Real eye[3]; input Real previousEye[3]; input Real basis[9];
    input Real previous[4,4] "Last frame's unjittered view projection";
    input Real row; input Real col; input Real width; input Real height; input Real jitter[2];
    input Real sunDirection[3]; input Real sunRadiance[3];
    output Real packed[8];
  protected
    Real sun[3]; Real ray[3]; Real radiance[3]; Real clip[4]; Real uv[2]; Real delta[2]; Real valid; Real n[3];
    Real before[3]; Real nearThen; Real nearNow;
  algorithm
    sun := normalized(sunDirection);
    // The jitter moved the image by `jitter` pixels, so this pixel saw the point at uv.
    uv := {(col-0.5-jitter[1])/width,(row-0.5-jitter[2])/height};
    ray := normalized(basis[7:9]+(2*uv[1]-1)*basis[1:3]+(1-2*uv[2])*basis[4:6]);
    if covered > 0.5 then
      // Surfaces are two-sided: light the side that faces the eye.
      n := if normal*(eye-position) < 0 then -normal else normal;
      radiance := surfaceRadiance(position,n,albedo,metallic,roughness,eye,sun,sunRadiance);
      // Where this point of the surface was a frame ago, and how near it was to the eye then.
      before := position-moved;
      clip := previous*{before[1],before[2],before[3],1};
      nearThen := 1/sqrt(max((before-previousEye)*(before-previousEye),1e-12));
      nearNow := 1/sqrt(max((position-eye)*(position-eye),1e-12));
    else
      radiance := skyRadiance(ray,sun);
      clip := previous*{ray[1],ray[2],ray[3],0};
      // The sky is at nearness zero.
      nearThen := 0;
      nearNow := 0;
    end if;
    delta := {0,0};
    valid := 0;
    if clip[4] > 1e-6 then
      delta := {0.5+0.5*clip[1]/clip[4],0.5-0.5*clip[2]/clip[4]}-uv;
      valid := 1;
    end if;
    packed := cat(1,radiance,delta,{valid,nearThen,nearNow});
  end deferredShade;

  model DeferredShade "Pixel kernel: light the G-buffer or the sky, and say how this point moved since last frame"
    input Real albedo[3]={0.8,0.8,0.8};
    input Real surface[2]={0,0.6};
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
    input Real sunDirection[3]={0.36,-0.48,0.8};
    input Real sunRadiance[3]={3,2.9,2.7};
    output Real radiance[3] "Scene-linear";
    output Real motion[4] "Add the first two to a uv to find it last frame; validity; one over the point's distance from the eye then";
    output Real seen[3] "For next frame's history test: the same uv motion, and one over the distance from the eye now (0 for sky)";
  protected
    Real packed[8];
  equation
    packed=deferredShade(albedo,surface[1],surface[2],normal,position,covered,moved,eye,previousEye,basis,previous,
      row,col,width,height,jitter,sunDirection,sunRadiance);
    radiance=packed[1:3];
    motion=packed[4:7];
    seen={packed[4],packed[5],packed[8]};
  end DeferredShade;

  function sameSurface "1 if last frame showed, around the history position, the surface this pixel expects"
    input Real expected "One over the distance the point had from the eye last frame";
    input Real moved[2] "This pixel's uv motion since last frame";
    input Real seen[4,3] "What last frame showed at the four texels around the history position: uv motion, nearness";
    input Real rendered[2] "Rendered width and height: the grid the history test can resolve";
    input Real tolerance "Relative difference in distance still taken as the same surface";
    input Real motionTolerance "Difference in image motion, rendered pixels, still taken as moving together";
    output Real same;
  protected Real d[2];
  algorithm
    // History is kept if any texel there was at the expected distance, or moved the way this
    // pixel does. A nearness difference relative to the larger of the two is a difference in
    // distance relative to the nearer surface. Moving together covers the edges of a scene at
    // rest, where the jittered samples of one pixel fall on either side of a silhouette.
    same := 0;
    for k in 1:4 loop
      d := {(seen[k,1]-moved[1])*rendered[1],(seen[k,2]-moved[2])*rendered[2]};
      if abs(seen[k,3]-expected) <= tolerance*max(max(seen[k,3],expected),1e-9) or d*d <= motionTolerance*motionTolerance then
        same := 1;
      end if;
    end for;
  end sameSurface;

  model Reproject "Pixel kernel at presented size: where to read history for this pixel, and whether to trust it"
    input Real motion[4]={0,0,0,0} "uv motion, validity, nearness expected in the last frame";
    input Real seen[4,3]=zeros(4,3) "Last frame's uv motion and nearness at the four texels around the history position";
    input Real row=1;
    input Real col=1;
    input Real width=1280;
    input Real height=720;
    input Real rendered[2]={1280,720};
    input Real tolerance=0.05;
    input Real motionTolerance=1;
    output Real history[3] "uv in last frame, then validity";
  protected
    function locate
      input Real motion[4]; input Real seen[4,3]; input Real row; input Real col; input Real width; input Real height;
      input Real rendered[2]; input Real tolerance; input Real motionTolerance;
      output Real history[3];
    protected Real u; Real v;
    algorithm
      u := (col-0.5)/width+motion[1];
      v := (row-0.5)/height+motion[2];
      history := {u,v,if motion[3] > 0.5 and u >= 0 and u <= 1 and v >= 0 and v <= 1
        then sameSurface(motion[4],motion[1:2],seen,rendered,tolerance,motionTolerance) else 0};
    end locate;
  equation
    history=locate(motion,seen,row,col,width,height,rendered,tolerance,motionTolerance);
  end Reproject;

  function catmullRom "Weights of four equally spaced samples for a point f past the second"
    input Real f; output Real w[4];
  algorithm
    w := {-0.5*f+f*f-0.5*f*f*f,1-2.5*f*f+1.5*f*f*f,0.5*f+2*f*f-1.5*f*f*f,-0.5*f*f+0.5*f*f*f};
  end catmullRom;

  function resolveParts "What a temporal resolve needs to know about one presented pixel"
    input Real current[9,3] "3x3 rendered neighborhood, row by row, center fifth";
    input Real taps[16,3] "4x4 history texels around historyUv, row by row"; input Real historyUv[2]; input Real valid;
    input Real blend "Largest weight of the current frame where nothing moved";
    input Real blendMoving "The same where the image moved a pixel or more since last frame";
    input Real row; input Real col "Presented pixel";
    input Real rendered[2] "Rendered width and height"; input Real presented[2];
    input Real jitter[2] "Rendered pixels";
    input Real sigma "Reconstruction filter width in presented pixels";
    output Real parts[21] "Estimate[3], history[3], neighborhood mean[3] and deviation[3], features[8], rule weight";
  protected
    Real q[2]; Real base[2]; Real d[2]; Real w; Real total; Real best; Real estimate[3];
    Real mean[3]; Real second[3]; Real deviation[3]; Real weight; Real ratio[2]; Integer k;
    Real history[3]; Real f[2]; Real wx[4]; Real wy[4]; Real hw; Real at[2]; Real moved[2]; Real speed;
    Real mu; Real sd; Real h; Real e;
  algorithm
    ratio := {rendered[1]/presented[1],rendered[2]/presented[2]};
    q := {(col-0.5)*ratio[1],(row-0.5)*ratio[2]};
    base := {floor(q[1]+5e-5),floor(q[2]+5e-5)};
    mean := zeros(3);
    second := zeros(3);
    estimate := zeros(3);
    total := 0;
    best := 0;
    for dy in -1:1 loop
      for dx in -1:1 loop
        k := 3*(dy+1)+dx+2;
        // Where this rendered sample sits, in presented pixels from the pixel center.
        d := {(base[1]+dx+0.5-jitter[1]-q[1])/ratio[1],(base[2]+dy+0.5-jitter[2]-q[2])/ratio[2]};
        w := exp(-(d*d)/(2*sigma*sigma));
        estimate := estimate+w*current[k,:];
        total := total+w;
        best := max(best,w);
        mean := mean+current[k,:]/9;
        second := second+(current[k,:].*current[k,:])/9;
      end for;
    end for;
    estimate := estimate/max(total,1e-6);
    // History through a Catmull-Rom filter: bilinear would blur a little more every frame.
    at := {historyUv[1]*presented[1]-0.5,historyUv[2]*presented[2]-0.5};
    f := {at[1]-floor(at[1]),at[2]-floor(at[2])};
    wx := catmullRom(f[1]);
    wy := catmullRom(f[2]);
    history := zeros(3);
    hw := 0;
    for j in 1:4 loop
      for i in 1:4 loop
        history := history+wx[i]*wy[j]*taps[4*(j-1)+i,:];
        hw := hw+wx[i]*wy[j];
      end for;
    end for;
    history := history/hw;
    for c in 1:3 loop
      history[c] := max(0,history[c]);
      deviation[c] := sqrt(max(0,second[c]-mean[c]*mean[c]));
    end for;
    // A sample far from this pixel says little about it: trust history more.
    // Resampling history blurs it, so a moving pixel leans more on the current frame.
    moved := {historyUv[1]*presented[1]-(col-0.5),historyUv[2]*presented[2]-(row-0.5)};
    speed := min(1,sqrt(moved*moved));
    weight := if valid > 0.5 then (blend+(blendMoving-blend)*speed)*best else 1;
    mu := sum(mean)/3;
    sd := sum(deviation)/3;
    h := sum(history)/3;
    e := sum(estimate)/3;
    parts := cat(1,estimate,history,mean,deviation,
      {best,speed,sd/(mu+0.01),min(4,abs(h-mu)/(sd+0.01))/4,min(1,abs(e-h)/(mu+0.01)),valid,2*abs(f[1]-0.5),2*abs(f[2]-0.5)},
      {weight});
  end resolveParts;

  function temporalResolve "Reconstruct a presented pixel from jittered rendered samples and reprojected history"
    input Real current[9,3]; input Real taps[16,3]; input Real historyUv[2]; input Real valid;
    input Real blend; input Real blendMoving; input Real row; input Real col;
    input Real rendered[2]; input Real presented[2]; input Real jitter[2]; input Real sigma;
    input Real clampWidth "History is limited to mean +- clampWidth standard deviations";
    output Real resolved[3];
  protected
    Real parts[21]; Real spread; Real clamped[3];
  algorithm
    parts := resolveParts(current,taps,historyUv,valid,blend,blendMoving,row,col,rendered,presented,jitter,sigma);
    for c in 1:3 loop
      spread := clampWidth*parts[9+c];
      clamped[c] := min(parts[6+c]+spread,max(parts[6+c]-spread,parts[3+c]));
    end for;
    resolved := parts[21]*parts[1:3]+(1-parts[21])*clamped;
  end temporalResolve;

  function learnedCombine "The resolve rule, corrected per pixel by a small network"
    input Real parts[21]; input Real w[134] "8 -> 12 -> 2: first layer row by row, its bias, second layer, its bias";
    input Real clampWidth;
    output Real resolved[3];
  protected
    Real hidden[12]; Real o[2]; Real rule; Real weight; Real spread; Real u;
  algorithm
    for i in 1:12 loop
      hidden[i] := tanh(w[96+i]+sum(w[8*(i-1)+j]*parts[12+j] for j in 1:8));
    end for;
    for i in 1:2 loop
      o[i] := w[132+i]+sum(w[108+12*(i-1)+j]*hidden[j] for j in 1:12);
    end for;
    // With a zero second layer this is the rule itself.
    rule := min(0.999,max(0.001,parts[21]));
    weight := 1/(1+(1-rule)/rule*exp(-o[1]));
    for c in 1:3 loop
      // A smooth limit: the identity well inside the range, flat outside, with a gradient everywhere.
      spread := clampWidth*exp(o[2])*parts[9+c]+1e-4;
      u := (parts[3+c]-parts[6+c])/spread;
      resolved[c] := weight*parts[c]+(1-weight)*(parts[6+c]+spread*u/(1+u^8)^0.125);
    end for;
  end learnedCombine;

  function shown "The fixed curve errors are measured through"
    input Real x; output Real y;
  algorithm
    y := (max(0,x)/(1+max(0,x))+0.002)^0.45;
  end shown;

  function resolveLoss "Mean squared display error of the learned resolve over recorded pixels"
    input Real w[134]; input Real data[:,24] "Per pixel: parts[21], then the reference radiance[3]";
    input Real clampWidth;
    output Real loss;
  protected
    Real r[3];
  algorithm
    loss := 0;
    for n in 1:size(data,1) loop
      r := learnedCombine(data[n,1:21],w,clampWidth);
      loss := loss+sum((shown(r[c])-shown(data[n,21+c]))^2 for c in 1:3)/(3*size(data,1));
    end for;
  end resolveLoss;

  model LearnedResolve "Pixel kernel: the temporal resolve with a trained correction"
    input Real current[9,3]=zeros(9,3);
    input Real taps[16,3]=zeros(16,3);
    input Real historyUv[2]={0.5,0.5};
    input Real valid=0;
    input Real blend=0.1;
    input Real blendMoving=0.5;
    input Real row=1;
    input Real col=1;
    input Real rendered[2]={1280,720};
    input Real presented[2]={1280,720};
    input Real jitter[2]={0,0};
    input Real sigma=0.47;
    input Real clampWidth=1.25;
    input Real weights[134]=zeros(134);
    output Real resolved[3];
    output Real estimate[3] "The parts, published so pixels can be recorded for training";
    output Real history[3];
    output Real mean[3];
    output Real deviation[3];
    output Real featuresA[4];
    output Real featuresB[4];
    output Real rule;
  protected
    function both
      input Real current[9,3]; input Real taps[16,3]; input Real historyUv[2]; input Real valid;
      input Real blend; input Real blendMoving; input Real row; input Real col;
      input Real rendered[2]; input Real presented[2]; input Real jitter[2]; input Real sigma;
      input Real clampWidth; input Real w[134];
      output Real packed[24];
    protected Real parts[21];
    algorithm
      parts := resolveParts(current,taps,historyUv,valid,blend,blendMoving,row,col,rendered,presented,jitter,sigma);
      packed := cat(1,learnedCombine(parts,w,clampWidth),parts);
    end both;
    Real packed[24];
  equation
    packed=both(current,taps,historyUv,valid,blend,blendMoving,row,col,rendered,presented,jitter,sigma,clampWidth,weights);
    resolved=packed[1:3];
    estimate=packed[4:6];
    history=packed[7:9];
    mean=packed[10:12];
    deviation=packed[13:15];
    featuresA=packed[16:19];
    featuresB=packed[20:23];
    rule=packed[24];
  end LearnedResolve;

  model TemporalResolve
    input Real current[9,3]=zeros(9,3);
    input Real taps[16,3]=zeros(16,3);
    input Real historyUv[2]={0.5,0.5};
    input Real valid=0;
    input Real blend=0.1;
    input Real blendMoving=0.5;
    input Real row=1;
    input Real col=1;
    input Real rendered[2]={1280,720};
    input Real presented[2]={1280,720};
    input Real jitter[2]={0,0};
    input Real sigma=0.47;
    input Real clampWidth=1.25;
    output Real resolved[3];
  equation
    resolved=temporalResolve(current,taps,historyUv,valid,blend,blendMoving,row,col,rendered,presented,jitter,sigma,clampWidth);
  end TemporalResolve;

  model Display "Pixel kernel: tone map and encode for the display"
    input Real radiance[3]=zeros(3);
    input Real exposure=1;
    output Real rgb[3];
  equation
    rgb=display(radiance,exposure);
  end Display;

  // ---------------------------------------------------------------------------
  // Sensor cameras. One invocation per pixel per camera, with visibility by ray
  // casting against analytic shapes, so the same kernel runs where there is no
  // rasterizer: on CUDA next to a learner, or on the CPU as the reference.

  function sensorPixel "Packed: depth along the optical axis (0: no return), id of the surface seen, linear rgb"
    input Real row; input Real col; input Real width; input Real height;
    input Real pose[7] "Camera pose in the world: position, then a scalar-first quaternion; x looks, y is left, z is up";
    input Real fovY "Vertical field of view, rad";
    input Real spheres[:,4] "Centers and radii, m";
    input Real boxes[:,10] "Center, body-to-world quaternion, half extents";
    input Real planeHeight "Height of the ground";
    input Real range "Longest distance that returns, m";
    output Real packed[5];
  protected
    constant Real light[3]={0.36,-0.48,0.8};
    Real t; Real inBody[3]; Real ray[3]; Real origin[3]; Real nearest; Real id; Real normal[3];
    Real offset[3]; Real along; Real discriminant; Real distance;
    Real conjugate[4]; Real o[3]; Real d[3]; Real enter; Real leave; Real a; Real b; Real slab; Real axis; Real sign;
    Real hue; Real color[3]; Real lit; Real surface[3] "The point seen, in the frame its pattern is fixed to";
  algorithm
    t := tan(fovY/2);
    inBody := normalized({1,-(2*(col-0.5)/width-1)*t*width/height,(1-2*(row-0.5)/height)*t});
    ray := rotate(pose[4:7],inBody);
    origin := pose[1:3];
    nearest := range;
    id := 0;
    normal := {0,0,1};
    surface := {0,0,0};
    if ray[3] < -1e-9 then
      distance := (planeHeight-origin[3])/ray[3];
      if distance > 0 and distance < nearest then
        nearest := distance;
        id := 1;
        surface := origin+distance*ray;
      end if;
    end if;
    for k in 1:size(spheres,1) loop
      offset := origin-spheres[k,1:3];
      along := offset*ray;
      discriminant := along*along-offset*offset+spheres[k,4]*spheres[k,4];
      if discriminant >= 0 and spheres[k,4] > 0 then
        distance := -along-sqrt(discriminant);
        if distance > 1e-6 and distance < nearest then
          nearest := distance;
          id := 1+k;
          normal := (offset+distance*ray)/spheres[k,4];
          surface := offset+distance*ray;
        end if;
      end if;
    end for;
    for k in 1:size(boxes,1) loop
      // The ray in the box's own frame, then the three slabs.
      conjugate := {boxes[k,4],-boxes[k,5],-boxes[k,6],-boxes[k,7]};
      o := rotate(conjugate,origin-boxes[k,1:3]);
      d := rotate(conjugate,ray);
      enter := -1e30;
      leave := 1e30;
      axis := 1;
      sign := 1;
      for i in 1:3 loop
        slab := if abs(d[i]) < 1e-12 then 1e-12 else d[i];
        a := (-boxes[k,7+i]-o[i])/slab;
        b := (boxes[k,7+i]-o[i])/slab;
        if min(a,b) > enter then
          enter := min(a,b);
          axis := i;
          sign := if slab > 0 then -1 else 1;
        end if;
        leave := min(leave,max(a,b));
      end for;
      if enter <= leave and enter > 1e-6 and enter < nearest and boxes[k,8] > 0 then
        nearest := enter;
        id := 1+size(spheres,1)+k;
        surface := o+enter*d;
        normal := rotate(boxes[k,4:7],{if axis < 1.5 then sign else 0,if axis > 1.5 and axis < 2.5 then sign else 0,if axis > 2.5 then sign else 0});
      end if;
    end for;
    if id < 0.5 then
      packed := {0,0,0.55,0.66,0.80};
    else
      // A color per surface from its id, with a smooth pattern fixed to the surface (the world for the ground,
      // the shape's own frame otherwise), lit by one sun and a sky term. The pattern is what lets an image say
      // where the camera is along a flat surface, and where a shape is along its own face.
      hue := 2.4*id;
      color := if id < 1.5 then {0.42,0.45,0.40} else {0.55+0.35*cos(hue),0.55+0.35*cos(hue+2.1),0.55+0.35*cos(hue+4.2)};
      lit := (0.25+0.75*max(0,normal*normalized(light)))*(0.75+0.25*sin(4*surface[1])*sin(4*surface[2]+1)*cos(4*surface[3]));
      packed := cat(1,{nearest*inBody[1],id},lit*color);
    end if;
  end sensorPixel;

  model SensorPixel "Pixel kernel: a depth, segmentation and color camera over spheres, boxes and the ground"
    parameter Integer nSpheres=30;
    parameter Integer nBoxes=2;
    input Real row=1;
    input Real col=1;
    input Real width=64;
    input Real height=64;
    input Real pose[7]={0,0,1,1,0,0,0};
    input Real fovY=1.0;
    input Real spheres[nSpheres,4]=zeros(nSpheres,4);
    input Real boxes[nBoxes,10]=zeros(nBoxes,10);
    input Real planeHeight=0;
    input Real range=50;
    output Real depth "Along the optical axis, m; 0 where nothing returns";
    output Real id "0 nothing, 1 ground, then spheres, then boxes";
    output Real rgb[3] "Linear color";
  protected
    Real packed[5];
  equation
    packed=sensorPixel(row,col,width,height,pose,fovY,spheres,boxes,planeHeight,range);
    depth=packed[1];
    id=packed[2];
    rgb=packed[3:5];
  end SensorPixel;

  model SensorReference "CPU reference: every pixel of one small sensor image, and the scene it saw"
    parameter Integer nSpheres=30;
    parameter Integer nBoxes=2;
    parameter Integer width=32;
    parameter Integer height=24;
    parameter Real pose[7]={-2.6,-1.4,1.25,0.9484,0.0733,0.1716,0.2562};
    parameter Real fovY=1.0;
    parameter Real planeHeight=0;
    parameter Real range=50;
    // A column of spheres standing in for a robot's links, a crate and a tilted panel.
    parameter Real spheres[nSpheres,4]={{0.05*sin(1.3*k),0.07*cos(2.1*k),0.06+0.05*k,0.05+0.02*abs(sin(0.9*k))} for k in 1:nSpheres};
    parameter Real boxes[nBoxes,10]={{0.9,0.5,0.25,1,0,0,0,0.25,0.2,0.25},{-0.2,1.2,0.6,0.9239,0.2706,0.2706,0,0.4,0.05,0.5}};
    output Real image[height,width,5] "Depth, id, rgb";
    output Real scenePose[7]=pose;
    output Real sceneSpheres[nSpheres,4]=spheres;
    output Real sceneBoxes[nBoxes,10]=boxes;
  equation
    for r in 1:height loop
      for c in 1:width loop
        image[r,c,:]=sensorPixel(r,c,width,height,pose,fovY,spheres,boxes,planeHeight,range);
      end for;
    end for;
  end SensorReference;
  // ---------------------------------------------------------------------------
  // Differentiable use of the sensor camera: an image error as a function of the
  // camera pose and of the scene, for rumoca's reverse mode.

  function quaternionProduct input Real a[4]; input Real b[4]; output Real c[4];
  algorithm
    c := {a[1]*b[1]-a[2]*b[2]-a[3]*b[3]-a[4]*b[4],
          a[1]*b[2]+a[2]*b[1]+a[3]*b[4]-a[4]*b[3],
          a[1]*b[3]-a[2]*b[4]+a[3]*b[1]+a[4]*b[2],
          a[1]*b[4]+a[2]*b[3]-a[3]*b[2]+a[4]*b[1]};
  end quaternionProduct;

  function movedPose "A pose displaced by a world translation and a world rotation vector"
    input Real pose[7];
    input Real delta[6] "Translation, m, then rotation vector, rad";
    output Real moved[7];
  protected
    Real angle; Real q[4];
  algorithm
    angle := sqrt(delta[4:6]*delta[4:6]+1e-24);
    q := quaternionProduct(cat(1,{cos(angle/2)},sin(angle/2)/angle*delta[4:6]),pose[4:7]);
    moved := cat(1,pose[1:3]+delta[1:3],q/sqrt(q*q));
  end movedPose;

  function sensorLoss "Bounded squared depth error plus color error, where both images have a return, averaged over the recorded pixels"
    input Real cameraDelta[6] "Displacement of the camera from its assumed pose";
    input Real boxDelta[6] "Displacement of the first box from its assumed pose";
    input Real pose[7] "Assumed camera pose";
    input Real data[:,6] "Recorded pixels: row, col, depth, rgb";
    input Real width; input Real height; input Real fovY;
    input Real spheres[:,4];
    input Real boxes[:,10];
    input Real planeHeight; input Real range;
    input Real colorWeight "Weight of a unit color error against a metre of depth error";
    input Real outlier "Depth error, m, past which a pixel counts as seeing another surface and its pull fades";
    output Real loss;
  protected
    Real camera[7]; Real moved[size(boxes,1),10]; Real first[7]; Real seen[5]; Real both; Real e2;
  algorithm
    camera := movedPose(pose,cameraDelta);
    moved := boxes;
    first := movedPose(boxes[1,1:7],boxDelta);
    for j in 1:7 loop
      moved[1,j] := first[j];
    end for;
    loss := 0;
    for k in 1:size(data,1) loop
      seen := sensorPixel(data[k,1],data[k,2],width,height,camera,fovY,spheres,moved,planeHeight,range);
      both := if seen[2] > 0.5 and data[k,3] > 0 then 1 else 0;
      // e^2/(1+e^2/outlier^2): squared error for small e, at most outlier^2, so a pixel on the wrong surface cannot dominate.
      e2 := (seen[1]-data[k,3])^2;
      loss := loss+both*(e2/(1+e2/outlier^2)+colorWeight*((seen[3:5]-data[k,4:6])*(seen[3:5]-data[k,4:6])));
    end for;
    loss := loss/size(data,1);
  end sensorLoss;
end RumocaRender;
