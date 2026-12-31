package RumocaRays "Kernels that find what a ray sees in a triangle scene, for sensor cameras and references"
  // Tables are prepared by the host (cuda/triangles.py) and only read here. Rows are one-based.
  //   nodes[n,20]      bounds min, bounds max, first triangle row of a leaf (0: interior), its triangle count,
  //                    then six pairs of links: the node to visit after a hit and after a miss (0: done),
  //                    one pair per ray heading (+x, -x, +y, -y, +z, -z), nearer child first.
  //   triangles[t,9]   a corner and the two edges from it.
  //   attributes[t,19] corner normals, corner texture coordinates, material row, color.
  //   materials[m,8]   base color, first texel row minus one (negative: none), texture width, height, metallic, roughness.
  //   texels[k,3]      linear color.

  function reciprocal input Real x; output Real y;
  algorithm y := 1/(if abs(x) < 1e-12 then 1e-12 else x); end reciprocal;

  function heading "Which of the six link pairs suits a ray: 1 +x, 2 -x, 3 +y, 4 -y, 5 +z, 6 -z"
    input Real direction[3]; output Integer h;
  algorithm
    if abs(direction[1]) >= abs(direction[2]) and abs(direction[1]) >= abs(direction[3]) then
      h := if direction[1] >= 0 then 1 else 2;
    elseif abs(direction[2]) >= abs(direction[3]) then
      h := if direction[2] >= 0 then 3 else 4;
    else
      h := if direction[3] >= 0 then 5 else 6;
    end if;
  end heading;

  function meshRay "Nearest triangle along a ray. Packed: distance (reach: none), triangle row (0: none), barycentric u, v, nodes visited"
    input Real origin[3];
    input Real direction[3] "Unit";
    input Real nodes[:,20];
    input Real triangles[:,9];
    input Real root "Row of the first node of the hierarchy to walk; several hierarchies share the tables";
    input Real reach "Longest distance that counts, m";
    input Real any "1: stop at the first triangle found, as a shadow test may";
    input Real apart[4] "West, south, east, north of ground that something else draws: a triangle met above it does not count. West not below east: no such ground";
    output Real hit[5];
  protected
    constant Integer leaf=4 "Most triangles in a leaf; the host builds to it";
    Integer node; Integer steps; Integer first; Integer row; Integer after "Column of this ray's link after a hit; the next is after a miss";
    Real inverse[3]; Real lo; Real hi; Real a; Real b;
    Real p[3]; Real s[3]; Real q[3]; Real e1[3]; Real e2[3]; Real det; Real u; Real v; Real t;
    Real nearest; Real found; Real bu; Real bv;
  algorithm
    inverse := {reciprocal(direction[1]),reciprocal(direction[2]),reciprocal(direction[3])};
    after := 7+2*heading(direction);
    nearest := reach;
    found := 0;
    bu := 0;
    bv := 0;
    node := integer(root);
    steps := 0;
    while node > 0 and steps < 16384 loop
      steps := steps+1;
      lo := 0;
      hi := nearest;
      for i in 1:3 loop
        a := (nodes[node,i]-origin[i])*inverse[i];
        b := (nodes[node,3+i]-origin[i])*inverse[i];
        lo := max(lo,min(a,b));
        hi := min(hi,max(a,b));
      end for;
      if lo <= hi then
        first := integer(nodes[node,7]);
        if first > 0 then
          for k in 0:leaf-1 loop
            if k < nodes[node,8] then
              row := first+k;
              e1 := {triangles[row,4],triangles[row,5],triangles[row,6]};
              e2 := {triangles[row,7],triangles[row,8],triangles[row,9]};
              p := cross(direction,e2);
              det := e1*p;
              if abs(det) > 1e-20 then
                s := origin-{triangles[row,1],triangles[row,2],triangles[row,3]};
                u := (s*p)/det;
                q := cross(s,e1);
                v := (direction*q)/det;
                t := (e2*q)/det;
                if u >= 0 and v >= 0 and u+v <= 1 and t > 0 and t < nearest and (apart[1] >= apart[3] or
                    origin[1]+t*direction[1] < apart[1] or origin[1]+t*direction[1] > apart[3] or
                    origin[2]+t*direction[2] < apart[2] or origin[2]+t*direction[2] > apart[4]) then
                  nearest := t;
                  found := row;
                  bu := u;
                  bv := v;
                end if;
              end if;
            end if;
          end for;
          node := if any > 0.5 and found > 0.5 then 0 else integer(nodes[node,after+1]);
        else
          node := integer(nodes[node,after]);
        end if;
      else
        node := integer(nodes[node,after+1]);
      end if;
    end while;
    hit := {nearest,found,bu,bv,steps};
  end meshRay;

  function sceneRay "Nearest triangle along a ray over the world's hierarchy and each moving body's. Packed: distance, triangle row, barycentric u, v, nodes visited, body row (0: the world)"
    input Real origin[3];
    input Real direction[3] "Unit";
    input Real nodes[:,20];
    input Real triangles[:,9];
    input Real bodies[:,12] "Per moving body: its pose in the world (position, scalar-first quaternion), the first node row of its hierarchy (0: no body), and in its own frame the center and radius of a sphere that holds it";
    input Real reach;
    input Real any;
    input Real apart[4] "Ground the world's own triangles leave to something else, as meshRay takes it; moving bodies count everywhere";
    output Real hit[6];
  protected
    Real best[5]; Real found[5]; Real body; Real visited;
    Real q[4]; Real back[4]; Real toCentre[3]; Real along; Real radius;
  algorithm
    best := meshRay(origin,direction,nodes,triangles,1,reach,any,apart);
    visited := best[5];
    body := 0;
    for b in 1:size(bodies,1) loop
      if bodies[b,8] > 0.5 and (any < 0.5 or best[2] < 0.5) then
        q := {bodies[b,4],bodies[b,5],bodies[b,6],bodies[b,7]};
        toCentre := {bodies[b,1],bodies[b,2],bodies[b,3]}+RumocaRender.rotate(q,{bodies[b,9],bodies[b,10],bodies[b,11]})-origin;
        along := toCentre*direction;
        radius := bodies[b,12];
        // Skip a body whose sphere the ray misses, or that lies behind the ray or beyond the nearest hit so far.
        if toCentre*toCentre-along*along <= radius*radius and along+radius > 0 and along-radius < best[1] then
          // A body's triangles are in its own frame: take the ray there. Distances are the same in both frames.
          back := {q[1],-q[2],-q[3],-q[4]};
          found := meshRay(RumocaRender.rotate(back,origin-{bodies[b,1],bodies[b,2],bodies[b,3]}),RumocaRender.rotate(back,direction),
            nodes,triangles,bodies[b,8],best[1],any,{0,0,0,0});
          visited := visited+found[5];
          if found[2] > 0.5 then
            best := found;
            body := b;
          end if;
        end if;
      end if;
    end for;
    hit := {best[1],best[2],best[3],best[4],visited,body};
  end sceneRay;

  function sampleTexture "Bilinear, repeating"
    input Real texels[:,3];
    input Real base "First texel row minus one";
    input Real width; input Real height;
    input Real uv[2] "v runs down the image";
    output Real rgb[3];
  protected
    Real x; Real y; Real x0; Real y0; Real x1; Real y1; Real fx; Real fy;
    Integer i00; Integer i10; Integer i01; Integer i11;
  algorithm
    x := (uv[1]-floor(uv[1]))*width-0.5;
    y := (uv[2]-floor(uv[2]))*height-0.5;
    x0 := floor(x);
    y0 := floor(y);
    fx := x-x0;
    fy := y-y0;
    x1 := x0+1-width*floor((x0+1)/width);
    y1 := y0+1-height*floor((y0+1)/height);
    x0 := x0-width*floor(x0/width);
    y0 := y0-height*floor(y0/height);
    i00 := integer(base+y0*width+x0+1);
    i10 := integer(base+y0*width+x1+1);
    i01 := integer(base+y1*width+x0+1);
    i11 := integer(base+y1*width+x1+1);
    for c in 1:3 loop
      rgb[c] := (1-fy)*((1-fx)*texels[i00,c]+fx*texels[i10,c])+fy*((1-fx)*texels[i01,c]+fx*texels[i11,c]);
    end for;
  end sampleTexture;

  function cameraRay "Unit direction, in the camera's own axes (x looks, y left, z up), of the ray through a point of the image"
    input Real row; input Real col; input Real width; input Real height; input Real fovY;
    output Real inBody[3];
  protected Real t;
  algorithm
    t := tan(fovY/2);
    inBody := RumocaRender.normalized({1,-(2*(col-0.5)/width-1)*t*width/height,(1-2*(row-0.5)/height)*t});
  end cameraRay;

  function sceneSurface "What a ray that met a triangle sees there. Packed as sceneSensorPixel, with the distance along the ray first"
    input Real origin[3]; input Real ray[3] "Unit";
    input Real hit[6] "As sceneRay gives it; a triangle was met";
    input Real nodes[:,20];
    input Real triangles[:,9];
    input Real attributes[:,19];
    input Real materials[:,8];
    input Real texels[:,3];
    input Real bodies[:,12];
    input Real sunDirection[3]; input Real sunRadiance[3];
    input Real range;
    input Real apart[4] "Ground the world's triangles leave to something else: it casts no shadow here either";
    output Real packed[11];
  protected
    Real shade[6]; Integer b;
    Integer tri; Integer m; Real w; Real normal[3]; Real uv[2]; Real base[3]; Real position[3]; Real lit; Real facing[3];
  algorithm
    tri := integer(hit[2]);
    w := 1-hit[3]-hit[4];
    normal := {w*attributes[tri,1]+hit[3]*attributes[tri,4]+hit[4]*attributes[tri,7],
               w*attributes[tri,2]+hit[3]*attributes[tri,5]+hit[4]*attributes[tri,8],
               w*attributes[tri,3]+hit[3]*attributes[tri,6]+hit[4]*attributes[tri,9]};
    b := integer(hit[6]);
    if b > 0 then
      // A body's normals are in its own frame.
      normal := RumocaRender.rotate({bodies[b,4],bodies[b,5],bodies[b,6],bodies[b,7]},normal);
    end if;
    uv := {w*attributes[tri,10]+hit[3]*attributes[tri,12]+hit[4]*attributes[tri,14],
           w*attributes[tri,11]+hit[3]*attributes[tri,13]+hit[4]*attributes[tri,15]};
    m := integer(attributes[tri,16]);
    base := {materials[m,1]*attributes[tri,17],materials[m,2]*attributes[tri,18],materials[m,3]*attributes[tri,19]};
    if materials[m,4] >= 0 then
      base := base.*sampleTexture(texels,materials[m,4],materials[m,5],materials[m,6],uv);
    end if;
    position := origin+hit[1]*ray;
    // Is the sun visible from here? A second ray, started just off the surface on the viewer's side.
    facing := RumocaRender.normalized(normal);
    if facing*ray > 0 then
      facing := -facing;
    end if;
    shade := sceneRay(position+(1e-3+1e-4*hit[1])*facing,sunDirection,nodes,triangles,bodies,range,1,apart);
    lit := if shade[2] > 0.5 then 0 else 1;
    packed := cat(1,{hit[1],m},
      RumocaRender.surfaceRadiance(position,normal,base,materials[m,7],materials[m,8],origin,sunDirection,lit*sunRadiance),
      {hit[5]+shade[5],tri,shade[2],uv[1],uv[2],hit[6]});
  end sceneSurface;

  function sceneSensorPixel "Packed: depth along the optical axis (0: no return), material row seen (0: none), linear rgb, nodes visited, then what was seen: triangle row, the row of a triangle that hides the sun (0: none), texture coordinate, moving body row (0: the world)"
    input Real row; input Real col; input Real width; input Real height;
    input Real pose[7] "Camera pose in the world: position, then a scalar-first quaternion; x looks, y is left, z is up";
    input Real fovY "Vertical field of view, rad";
    input Real nodes[:,20];
    input Real triangles[:,9];
    input Real attributes[:,19];
    input Real materials[:,8];
    input Real texels[:,3];
    input Real bodies[:,12] "Moving bodies, as sceneRay takes them";
    input Real sunDirection[3] "Unit, toward the sun";
    input Real sunRadiance[3];
    input Real range "Longest distance that returns, m";
    output Real packed[11];
  protected
    Real inBody[3]; Real ray[3]; Real origin[3]; Real hit[6];
  algorithm
    inBody := cameraRay(row,col,width,height,fovY);
    ray := RumocaRender.rotate(pose[4:7],inBody);
    origin := pose[1:3];
    hit := sceneRay(origin,ray,nodes,triangles,bodies,range,0,{0,0,0,0});
    if hit[2] < 0.5 then
      packed := cat(1,{0,0},RumocaRender.skyRadiance(ray,sunDirection),{hit[5],0,0,0,0,0});
    else
      packed := sceneSurface(origin,ray,hit,nodes,triangles,attributes,materials,texels,bodies,sunDirection,sunRadiance,range,{0,0,0,0});
      packed[1] := hit[1]*inBody[1];
    end if;
  end sceneSensorPixel;

  function meshSensorPixel "The camera over a scene with no moving bodies. Packed as sceneSensorPixel, without the body row"
    input Real row; input Real col; input Real width; input Real height;
    input Real pose[7]; input Real fovY;
    input Real nodes[:,20]; input Real triangles[:,9]; input Real attributes[:,19]; input Real materials[:,8]; input Real texels[:,3];
    input Real sunDirection[3]; input Real sunRadiance[3]; input Real range;
    output Real packed[10];
  protected
    Real full[11];
  algorithm
    full := sceneSensorPixel(row,col,width,height,pose,fovY,nodes,triangles,attributes,materials,texels,zeros(1,12),sunDirection,sunRadiance,range);
    packed := full[1:10];
  end meshSensorPixel;


  function sceneSensorArea "A pixel's radiance averaged over its area on a taps-by-taps grid; depth and surface at its center"
    input Real row; input Real col; input Real width; input Real height;
    input Real pose[7]; input Real fovY;
    input Real nodes[:,20]; input Real triangles[:,9]; input Real attributes[:,19]; input Real materials[:,8]; input Real texels[:,3];
    input Real bodies[:,12];
    input Real sunDirection[3]; input Real sunRadiance[3]; input Real range;
    input Real taps "Samples along each side of the pixel: 1 (a single ray through the center) or 3";
    output Real packed[11];
  protected
    Real part[11]; Real total[3]; Real visited; Real depth; Real id; Real seen[5];
  algorithm
    // A pixel collects light over its whole area. One ray per pixel makes fine detail flicker
    // from frame to frame, which a feature tracker reads as motion.
    total := {0,0,0};
    visited := 0;
    depth := 0;
    id := 0;
    seen := {0,0,0,0,0};
    for i in 1:3 loop
      for j in 1:3 loop
        if i <= taps and j <= taps then
          part := sceneSensorPixel(row+(i-0.5)/taps-0.5,col+(j-0.5)/taps-0.5,width,height,pose,fovY,
            nodes,triangles,attributes,materials,texels,bodies,sunDirection,sunRadiance,range);
          total := total+part[3:5];
          visited := visited+part[6];
          if 2*i > taps and 2*i < taps+2 and 2*j > taps and 2*j < taps+2 then
            depth := part[1];
            id := part[2];
            seen := part[7:11];
          end if;
        end if;
      end for;
    end for;
    packed := cat(1,{depth,id},total/(taps*taps),{visited},seen);
  end sceneSensorArea;

  partial model Camera "What every sensor camera kernel takes and reports, whatever the scene is made of. A scene's tables follow as the last inputs"
    parameter Integer nBodies=1;
    input Real row=1;
    input Real col=1;
    input Real width=64;
    input Real height=64;
    input Real pose[7]={0,0,1,1,0,0,0};
    input Real fovY=1.0;
    input Real sunDirection[3]={0.36,-0.48,0.80};
    input Real sunRadiance[3]={3.2,3.0,2.7};
    input Real range=500;
    input Real frame=0 "Which exposure this is; the noise differs from frame to frame";
    input Real focalBaseline=19 "Stereo depth: focal length in pixels times baseline, pixel m";
    input Real disparityNoise=0 "Stereo depth: matching error, pixels";
    input Real disparityStep=0 "Stereo depth: smallest disparity difference reported, pixels";
    input Real nearest=0 "Shortest depth reported, m";
    input Real farthest=1e9 "Longest depth reported, m";
    input Real exposure=0.25 "Radiance that fills a pixel's well is 1/exposure";
    input Real well=1e9 "Electrons that fill a pixel; 1e9 or more means no noise";
    input Real read=0 "Read noise, electrons";
    input Real distortion[5]={0,0,0,0,0} "Lens distortion: radial k1, k2, tangential p1, p2, radial k3, in OpenCV's order";
    input Real poseEnd[7]={0,0,1,1,0,0,0} "Rolling shutter: the pose one readout after `pose`";
    input Real readout=0 "Rolling shutter: 0 reads every row at `pose`; 1 reads the last row at `poseEnd`";
    input Real bodies[nBodies,12]=zeros(nBodies,12) "Moving bodies: pose, first node row (0: none), bounding sphere center and radius in the body's frame";
    output Real depth "Along the optical axis, m; 0 where nothing returns";
    output Real id "0 nothing, else the material row";
    output Real rgb[3] "Linear radiance";
    output Real visited "Nodes visited by the rays";
    output Real body "0 the world, else the row of the moving body seen";
    output Real measured "Depth as the stereo sensor reports it, m; 0 where it reports nothing";
    output Real sensed[3] "Exposed linear image with shot and read noise, 1 at a full well";
  protected
    Real packed[11];
    Real at[2] "The row and column a pinhole camera would use for this pixel";
    Real from[7] "The camera's pose when this pixel's row is read";
  equation
    at=RumocaSensors.idealPixel(row,col,width,height,fovY,distortion);
    from=RumocaSensors.shutterPose(pose,poseEnd,readout*(row-0.5)/height);
    depth=packed[1];
    id=packed[2];
    rgb=packed[3:5];
    visited=packed[6];
    body=packed[11];
    measured=RumocaSensors.stereoDepth(packed[1],row,col,frame,focalBaseline,disparityNoise,disparityStep,nearest,farthest);
    sensed=RumocaSensors.imageNoise(exposure*packed[3:5],row,col,frame,well,read);
  end Camera;

  partial model MeshSensor "A camera over a triangle scene"
    extends Camera;
    parameter Integer nNodes=1;
    parameter Integer nTriangles=1;
    parameter Integer nMaterials=1;
    parameter Integer nTexels=1;
    input Real nodes[nNodes,20]=zeros(nNodes,20);
    input Real triangles[nTriangles,9]=zeros(nTriangles,9);
    input Real attributes[nTriangles,19]=zeros(nTriangles,19);
    input Real materials[nMaterials,8]=zeros(nMaterials,8);
    input Real texels[nTexels,3]=zeros(nTexels,3);
  end MeshSensor;

  model MeshSensorPixel "Pixel kernel: one ray through each pixel's center. The fast camera, for training batches"
    extends MeshSensor;
  equation
    packed=sceneSensorPixel(at[1],at[2],width,height,from,fovY,nodes,triangles,attributes,materials,texels,bodies,sunDirection,sunRadiance,range);
  end MeshSensorPixel;

  model MeshSensorArea "Pixel kernel: each pixel's area integrated on a 3 x 3 grid. The faithful camera, for images an algorithm will track"
    extends MeshSensor;
  equation
    packed=sceneSensorArea(at[1],at[2],width,height,from,fovY,nodes,triangles,attributes,materials,texels,bodies,sunDirection,sunRadiance,range,3);
  end MeshSensorArea;

  model MeshSensorTrace "Pixel kernel: the single-ray camera, which also says what each pixel saw. A gradient is then taken on those triangles alone"
    extends MeshSensor;
    output Real triangle "Row of the triangle seen; 0 for the sky";
    output Real occluder "Row of a triangle between the surface and the sun; 0 where the sun is visible";
    output Real coordinate[2] "Texture coordinate at the surface";
  equation
    packed=sceneSensorPixel(at[1],at[2],width,height,from,fovY,nodes,triangles,attributes,materials,texels,bodies,sunDirection,sunRadiance,range);
    triangle=packed[7];
    occluder=packed[8];
    coordinate=packed[9:10];
  end MeshSensorTrace;
end RumocaRays;
