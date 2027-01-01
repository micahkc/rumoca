package RumocaTerrain "A surveyed ground for the sensor cameras: an elevation grid and a photograph of it, inside a triangle scene"
  // Tables are prepared by the host (world/terrain.py) and only read here. Rows are one-based.
  //   heights[n,1]   elevation samples on the corners of square cells, south-west first, east fastest.
  //   summits[n,1]   a pyramid of the highest elevation: level 0 has one entry per cell, each level above
  //                  one per 2 x 2 block of the level below. Level 0 fills the first `height` rows of an
  //                  atlas `width` wide; the levels above lie in a row below it, level k starting at
  //                  column width-2*width/2^k. Both sides are multiples of 2^top.
  //   photo[n,1]     the photograph in the same kind of atlas, north row first, each level the mean of
  //                  the one below. An entry packs three bytes: red+256*green+65536*blue, display-encoded.
  //   terrain[20]    1 west, 2 south, 3 cell span, 4 cells east, 5 cells north, 6 samples per row,
  //                  7 summit atlas width, 8 its level-0 height, 9 its top level, 10 lowest, 11 highest elevation,
  //                  12 photograph west, 13 north, 14 texel span, 15 photo atlas width, 16 its level-0 height,
  //                  17 its top level, 18 radiance of a white texel, 19 and 20 unused.
  // Index arithmetic is in integers: a real of a 32-bit kernel cannot count the entries of a large table.

  function power2 "2^level for a level of at most 15"
    input Integer level; output Integer span;
  algorithm
    span := 1;
    for k in 1:15 loop
      if k <= level then
        span := 2*span;
      end if;
    end for;
  end power2;

  function atlasRow "Row of the entry at column x, row y (from zero) of a pyramid level"
    input Integer level; input Integer span "2^level"; input Integer x; input Integer y;
    input Integer width; input Integer height "Of level 0";
    output Integer row;
  algorithm
    row := if level == 0 then y*width+x+1 else (height+y)*width+width-div(2*width,span)+x+1;
  end atlasRow;

  function terrainRay "Nearest point of the ground along a ray. Packed: distance (reach: none), cell (0: none), east and north fractions within the cell, which half of the cell (1 south-west, 2 north-east), the slope there east and north, steps taken"
    input Real origin[3];
    input Real direction[3] "Unit";
    input Real heights[:,1];
    input Real summits[:,1];
    input Real terrain[20];
    input Real reach "Longest distance that counts, m";
    output Real hit[8];
  protected
    Integer nx; Integer ny; Integer cols; Integer wide; Integer tall; Integer top;
    Integer level; Integer span; Integer i; Integer j; Integer il; Integer jl; Integer steps; Integer corner;
    Real ox; Real oy; Real oz; Real dx; Real dy; Real dz; Real t; Real t0; Real t1; Real a; Real b;
    Real tx; Real ty; Real tout; Real low; Real pass; Real climb;
    Real h00; Real h10; Real h01; Real h11; Real u0; Real v0; Real den; Real at; Real u; Real v;
    Real found; Real best; Real bu; Real bv; Real half; Real slopeEast; Real slopeNorth;
    constant Real slack=1e-4 "Cells: how far past a side still counts, so no ray slips between two triangles";
  algorithm
    nx := integer(terrain[4]);
    ny := integer(terrain[5]);
    cols := integer(terrain[6]);
    wide := integer(terrain[7]);
    tall := integer(terrain[8]);
    top := integer(terrain[9]);
    // The ray in cell units east and north; heights and the parameter stay in metres.
    ox := (origin[1]-terrain[1])/terrain[3];
    oy := (origin[2]-terrain[2])/terrain[3];
    oz := origin[3];
    dx := direction[1]/terrain[3];
    dy := direction[2]/terrain[3];
    dz := direction[3];
    // The stretch of the ray inside the box that holds the ground.
    t0 := 0;
    t1 := reach;
    if abs(dx) > 1e-12 then
      a := -ox/dx;
      b := (nx-ox)/dx;
      t0 := max(t0,min(a,b));
      t1 := min(t1,max(a,b));
    elseif ox < 0 or ox > nx then
      t1 := -1;
    end if;
    if abs(dy) > 1e-12 then
      a := -oy/dy;
      b := (ny-oy)/dy;
      t0 := max(t0,min(a,b));
      t1 := min(t1,max(a,b));
    elseif oy < 0 or oy > ny then
      t1 := -1;
    end if;
    if abs(dz) > 1e-12 then
      a := (terrain[10]-1-oz)/dz;
      b := (terrain[11]+1-oz)/dz;
      t0 := max(t0,min(a,b));
      t1 := min(t1,max(a,b));
    elseif oz < terrain[10]-1 or oz > terrain[11]+1 then
      t1 := -1;
    end if;
    found := 0;
    best := reach;
    bu := 0;
    bv := 0;
    half := 0;
    slopeEast := 0;
    slopeNorth := 0;
    steps := 0;
    if t0 < t1 then
      // (i, j) is always the cell the ray is in at parameter t. Blocks of 2^level cells are skipped
      // while the ray stays above their highest point.
      i := min(nx-1,max(0,integer(floor(ox+t0*dx))));
      j := min(ny-1,max(0,integer(floor(oy+t0*dy))));
      level := top;
      span := power2(top);
      t := t0;
      while t < t1 and found < 0.5 and steps < 8192 loop
        steps := steps+1;
        il := div(i,span);
        jl := div(j,span);
        tx := if dx > 1e-12 then (min(nx,(il+1)*span)-ox)/dx elseif dx < -1e-12 then (il*span-ox)/dx else 1e30;
        ty := if dy > 1e-12 then (min(ny,(jl+1)*span)-oy)/dy elseif dy < -1e-12 then (jl*span-oy)/dy else 1e30;
        tout := min(min(tx,ty),t1);
        low := oz+dz*(if dz < 0 then tout else t);
        pass := 0;
        if low > summits[atlasRow(level,span,il,jl,wide,tall),1] then
          pass := 1;
        elseif level > 0 then
          level := level-1;
          span := div(span,2);
        else
          // The cell's two triangles, split along the diagonal from its south-east to its north-west corner.
          corner := j*cols+i+1;
          h00 := heights[corner,1];
          h10 := heights[corner+1,1];
          h01 := heights[corner+cols,1];
          h11 := heights[corner+cols+1,1];
          u0 := ox-i;
          v0 := oy-j;
          den := dz-(h10-h00)*dx-(h01-h00)*dy;
          if abs(den) > 1e-12 then
            at := (h00+u0*(h10-h00)+v0*(h01-h00)-oz)/den;
            u := u0+at*dx;
            v := v0+at*dy;
            if at > 0 and at < best and u >= -slack and v >= -slack and u+v <= 1+slack then
              best := at;
              found := j*nx+i+1;
              bu := u;
              bv := v;
              half := 1;
              slopeEast := (h10-h00)/terrain[3];
              slopeNorth := (h01-h00)/terrain[3];
            end if;
          end if;
          den := dz-(h11-h01)*dx-(h11-h10)*dy;
          if abs(den) > 1e-12 then
            at := (h01+h10-h11+u0*(h11-h01)+v0*(h11-h10)-oz)/den;
            u := u0+at*dx;
            v := v0+at*dy;
            if at > 0 and at < best and u <= 1+slack and v <= 1+slack and u+v >= 1-slack then
              best := at;
              found := j*nx+i+1;
              bu := u;
              bv := v;
              half := 2;
              slopeEast := (h11-h01)/terrain[3];
              slopeNorth := (h11-h10)/terrain[3];
            end if;
          end if;
          if found < 0.5 then
            pass := 1;
          end if;
        end if;
        if pass > 0.5 then
          // On to the next block, through whichever side the ray reaches first.
          t := tout;
          if tx <= ty then
            i := if dx > 0 then (il+1)*span else il*span-1;
            j := min(min(ny-1,jl*span+span-1),max(jl*span,integer(floor(oy+t*dy))));
            climb := if (if dx > 0 then mod(il+1,2) else mod(il,2)) == 0 then 1 else 0;
          else
            j := if dy > 0 then (jl+1)*span else jl*span-1;
            i := min(min(nx-1,il*span+span-1),max(il*span,integer(floor(ox+t*dx))));
            climb := if (if dy > 0 then mod(jl+1,2) else mod(jl,2)) == 0 then 1 else 0;
          end if;
          if i < 0 or i >= nx or j < 0 or j >= ny then
            t := t1;
          elseif climb > 0.5 and level < top then
            // The side just crossed is also a side of the block above: look from there again.
            level := level+1;
            span := 2*span;
          end if;
        end if;
      end while;
    end if;
    hit := {best,found,bu,bv,half,slopeEast,slopeNorth,steps};
  end terrainRay;

  function photoTexel "One stored entry of a level of the photograph: three values of 0 to 255"
    input Real photo[:,1];
    input Integer level; input Integer span "2^level"; input Integer x; input Integer y;
    input Integer width; input Integer height;
    output Real rgb[3];
  protected
    Real packed; Real blue; Real green;
  algorithm
    packed := photo[atlasRow(level,span,x,y,width,height),1];
    blue := floor(packed/65536);
    green := floor((packed-65536*blue)/256);
    rgb := {packed-65536*blue-256*green,green,blue};
  end photoTexel;

  function photoLevel "One level of the photograph between its four nearest entries; beyond the edge, the edge"
    input Real photo[:,1];
    input Integer level; input Integer span "2^level";
    input Real x "Texels of level 0 east of the west edge"; input Real y "Texels of level 0 south of the north edge";
    input Integer width; input Integer height;
    output Real rgb[3];
  protected
    Real xs; Real ys; Real fx; Real fy; Integer x0; Integer y0; Integer x1; Integer y1; Integer last; Integer bottom;
  algorithm
    last := div(width,span)-1;
    bottom := div(height,span)-1;
    xs := x/span-0.5;
    ys := y/span-0.5;
    fx := xs-floor(xs);
    fy := ys-floor(ys);
    x0 := min(last,max(0,integer(floor(xs))));
    y0 := min(bottom,max(0,integer(floor(ys))));
    x1 := min(last,max(0,integer(floor(xs))+1));
    y1 := min(bottom,max(0,integer(floor(ys))+1));
    rgb := (1-fy)*((1-fx)*photoTexel(photo,level,span,x0,y0,width,height)+fx*photoTexel(photo,level,span,x1,y0,width,height))
      +fy*((1-fx)*photoTexel(photo,level,span,x0,y1,width,height)+fx*photoTexel(photo,level,span,x1,y1,width,height));
  end photoLevel;

  function photoRadiance "The photograph at a point of the ground, averaged over about the width of ground that looks at it; linear"
    input Real photo[:,1];
    input Real terrain[20];
    input Real east; input Real north;
    input Real footprint "Width on the ground of what looks, m";
    output Real rgb[3];
  protected
    Real x; Real y; Real lod; Real blend; Integer level; Integer span; Integer width; Integer height; Integer top; Real stored[3];
  algorithm
    width := integer(terrain[15]);
    height := integer(terrain[16]);
    top := integer(terrain[17]);
    x := (east-terrain[12])/terrain[14];
    y := (terrain[13]-north)/terrain[14];
    lod := min(top,max(0,log(max(1e-6,footprint/terrain[14]))/0.6931471805599453));
    level := min(top,integer(floor(lod)));
    blend := lod-level;
    span := power2(level);
    stored := photoLevel(photo,level,span,x,y,width,height);
    if blend > 1e-3 and level < top then
      stored := (1-blend)*stored+blend*photoLevel(photo,level+1,2*span,x,y,width,height);
    end if;
    // Entries are display-encoded; the blend above is of encoded values, as a display would make it.
    rgb := terrain[18]*{(stored[1]/255)^2.2,(stored[2]/255)^2.2,(stored[3]/255)^2.2};
  end photoRadiance;

  function airlight "Radiance after a path through hazy air: what is left of it, plus the light the air scatters in"
    input Real radiance[3]; input Real distance "m";
    input Real haze[4] "Fraction of light lost per metre, then the radiance of a long path of air";
    output Real seen[3];
  protected Real through;
  algorithm
    through := exp(-haze[1]*distance);
    seen := through*radiance+(1-through)*haze[2:4];
  end airlight;

  function worldSensorPixel "One ray into a triangle scene with a surveyed ground in it. Packed as RumocaRays.sceneSensorPixel; on the ground the material is -1, the triangle row is the cell, the next entry the half of the cell, then the fractions within the cell"
    input Real row; input Real col; input Real width; input Real height;
    input Real pose[7] "Camera pose in the world: position, then a scalar-first quaternion; x looks, y is left, z is up";
    input Real fovY "Vertical field of view, rad";
    input Real nodes[:,20];
    input Real triangles[:,9];
    input Real attributes[:,19];
    input Real materials[:,8];
    input Real texels[:,3];
    input Real bodies[:,12];
    input Real heights[:,1];
    input Real summits[:,1];
    input Real photo[:,1];
    input Real terrain[20];
    input Real sunDirection[3] "Unit, toward the sun";
    input Real sunRadiance[3];
    input Real range "Longest distance that returns, m";
    input Real haze[4];
    input Real spread "Angle one ray stands for, rad: the width of a pixel, or of its part";
    output Real packed[11];
  protected
    Real inBody[3]; Real ray[3]; Real origin[3]; Real ground[8]; Real hit[6]; Real apart[4]; Real facing; Real position[3]; Real surface[11];
  algorithm
    inBody := RumocaRays.cameraRay(row,col,width,height,fovY);
    ray := RumocaRender.rotate(pose[4:7],inBody);
    origin := pose[1:3];
    apart := {terrain[1],terrain[2],terrain[1]+terrain[4]*terrain[3],terrain[2]+terrain[5]*terrain[3]};
    ground := terrainRay(origin,ray,heights,summits,terrain,range);
    // The scenery's own ground under the survey does not count; its triangles elsewhere and every moving body do.
    hit := RumocaRays.sceneRay(origin,ray,nodes,triangles,bodies,ground[1],0,apart);
    if hit[2] > 0.5 then
      surface := RumocaRays.sceneSurface(origin,ray,hit,nodes,triangles,attributes,materials,texels,bodies,sunDirection,sunRadiance,range,apart);
      packed := cat(1,{hit[1]*inBody[1],surface[2]},airlight(surface[3:5],hit[1],haze),surface[6:11]);
    elseif ground[2] > 0.5 then
      // The photograph already holds the light and the shadows of the day it was taken: it is shown, not lit again.
      // A ray that grazes the ground covers more of it; the photograph is averaged over the geometric mean of the two widths.
      facing := abs(ray[3]-ground[6]*ray[1]-ground[7]*ray[2])/sqrt(1+ground[6]*ground[6]+ground[7]*ground[7]);
      position := origin+ground[1]*ray;
      packed := cat(1,{ground[1]*inBody[1],-1},
        airlight(photoRadiance(photo,terrain,position[1],position[2],ground[1]*spread/sqrt(max(0.05,facing))),ground[1],haze),
        {hit[5]+ground[8],ground[2],ground[5],ground[3],ground[4],0});
    else
      packed := cat(1,{0,0},airlight(RumocaRender.skyRadiance(ray,sunDirection),(if ray[3] > 0.02 then 1500/ray[3] else 75000),haze),{hit[5]+ground[8],0,0,0,0,0});
    end if;
  end worldSensorPixel;

  function worldSensorArea "A pixel's radiance averaged over its area and over the time its shutter is open, on a 3 x 3 grid; depth and surface at its center when the shutter opens"
    input Real row; input Real col; input Real width; input Real height;
    input Real pose[7] "Camera pose when the first row's exposure begins";
    input Real poseEnd[7] "Camera pose one pose interval later";
    input Real opens "When this row's exposure begins, as a fraction of the pose interval";
    input Real shutter "How long the shutter is open, as a fraction of the pose interval";
    input Real fovY;
    input Real nodes[:,20]; input Real triangles[:,9]; input Real attributes[:,19]; input Real materials[:,8]; input Real texels[:,3];
    input Real bodies[:,12];
    input Real heights[:,1]; input Real summits[:,1]; input Real photo[:,1]; input Real terrain[20];
    input Real sunDirection[3]; input Real sunRadiance[3]; input Real range; input Real haze[4];
    output Real packed[11];
  protected
    Real part[11]; Real total[3]; Real visited; Real centre[11]; Real spread; Real moment;
  algorithm
    total := {0,0,0};
    visited := 0;
    spread := 2*tan(fovY/2)/height/3;
    for i in 1:3 loop
      for j in 1:3 loop
        // Each part of the pixel is sampled at its own moment of the exposure, in an order that
        // does not sweep across the pixel.
        moment := opens+shutter*(mod(4*(3*(i-1)+j-1),9)+0.5)/9;
        part := worldSensorPixel(row+(i-0.5)/3-0.5,col+(j-0.5)/3-0.5,width,height,RumocaSensors.shutterPose(pose,poseEnd,moment),fovY,
          nodes,triangles,attributes,materials,texels,bodies,heights,summits,photo,terrain,sunDirection,sunRadiance,range,haze,spread);
        total := total+part[3:5];
        visited := visited+part[6];
      end for;
    end for;
    centre := worldSensorPixel(row,col,width,height,RumocaSensors.shutterPose(pose,poseEnd,opens),fovY,
      nodes,triangles,attributes,materials,texels,bodies,heights,summits,photo,terrain,sunDirection,sunRadiance,range,haze,3*spread);
    packed := cat(1,{centre[1],centre[2]},total/9,{visited+centre[6]},centre[7:11]);
  end worldSensorArea;

  partial model WorldSensor "A camera over a triangle scene with a surveyed ground in it"
    extends RumocaRays.Camera;
    parameter Integer nNodes=1;
    parameter Integer nTriangles=1;
    parameter Integer nMaterials=1;
    parameter Integer nTexels=1;
    parameter Integer nHeights=1;
    parameter Integer nSummits=1;
    parameter Integer nPhoto=1;
    input Real terrain[20]=zeros(20) "Where the ground lies and how its tables are laid out";
    input Real haze[4]={0,0,0,0} "Fraction of light lost per metre of air, and the radiance of a long path of air";
    input Real shutter=0 "How long the shutter is open, as a fraction of the time from `pose` to `poseEnd`";
    input Real nodes[nNodes,20]=zeros(nNodes,20);
    input Real triangles[nTriangles,9]=zeros(nTriangles,9);
    input Real attributes[nTriangles,19]=zeros(nTriangles,19);
    input Real materials[nMaterials,8]=zeros(nMaterials,8);
    input Real texels[nTexels,3]=zeros(nTexels,3);
    input Real heights[nHeights,1]=zeros(nHeights,1);
    input Real summits[nSummits,1]=zeros(nSummits,1);
    input Real photo[nPhoto,1]=zeros(nPhoto,1);
  end WorldSensor;

  // The angle a pixel stands for is a variable of its own in the two models below. Written inside the call,
  // rumoca 0.12 copies every table argument element by element instead of passing it by reference.
  model WorldSensorPixel "Pixel kernel: one ray through each pixel's center"
    extends WorldSensor;
  protected
    Real spread(unit="rad") "Angle one pixel stands for";
  equation
    spread=2*tan(fovY/2)/height;
    packed=worldSensorPixel(at[1],at[2],width,height,from,fovY,nodes,triangles,attributes,materials,texels,bodies,
      heights,summits,photo,terrain,sunDirection,sunRadiance,range,haze,spread);
  end WorldSensorPixel;

  model WorldSensorArea "Pixel kernel: each pixel's area and exposure time integrated on a 3 x 3 grid"
    extends WorldSensor;
  equation
    packed=worldSensorArea(at[1],at[2],width,height,pose,poseEnd,readout*(row-0.5)/height,shutter,fovY,
      nodes,triangles,attributes,materials,texels,bodies,heights,summits,photo,terrain,sunDirection,sunRadiance,range,haze);
  end WorldSensorArea;

  model WorldSensorTrace "Pixel kernel: the single-ray camera, which also says what each pixel saw"
    extends WorldSensor;
    output Real triangle "Row of the triangle seen, or the cell of the ground; 0 for the sky";
    output Real occluder "Row of a triangle between the surface and the sun; on the ground, which half of the cell";
    output Real coordinate[2] "Texture coordinate at the surface; on the ground, the fractions within the cell";
  protected
    Real spread(unit="rad") "Angle one pixel stands for";
  equation
    spread=2*tan(fovY/2)/height;
    packed=worldSensorPixel(at[1],at[2],width,height,from,fovY,nodes,triangles,attributes,materials,texels,bodies,
      heights,summits,photo,terrain,sunDirection,sunRadiance,range,haze,spread);
    triangle=packed[7];
    occluder=packed[8];
    coordinate=packed[9:10];
  end WorldSensorTrace;
end RumocaTerrain;
