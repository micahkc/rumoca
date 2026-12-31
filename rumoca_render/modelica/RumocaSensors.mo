package RumocaSensors "What a sensor does to the ideal image: models of measurement, shared by every camera kernel"

  // Integer arithmetic modulo the prime 2^31-1, exact in 64-bit integers, so every device draws the same numbers.
  function stir "A squaring step: nearby seeds leave it unrelated"
    input Integer x; input Integer salt; output Integer y;
  protected Integer r;
  algorithm
    // Reduced before it is squared: the square of a larger seed would not fit in 64 bits.
    r := mod(x,2147483647);
    y := mod(r*r+salt,2147483647);
  end stir;

  function advance "One step of the minimal standard multiplicative sequence"
    input Integer x; output Integer y;
  algorithm
    y := mod(x*48271,2147483647);
  end advance;

  function standardNormal "A repeatable draw, about normal with unit variance, for one pixel of one frame"
    input Real row; input Real col; input Real frame; input Real channel "Which quantity this draw is for";
    output Real z;
  protected
    Integer h; Real total;
  algorithm
    h := stir(integer(row)+7919*integer(col)+104729,12345);
    h := stir(h+1299709*integer(frame)+15485863*integer(channel),6789);
    h := stir(h+1,1013);
    h := stir(h+1,7);
    total := 0;
    // The sum of twelve uniform draws has unit variance; its tails end at six deviations.
    for k in 1:12 loop
      h := advance(h+1);
      total := total+h/2147483647.0;
    end for;
    z := total-6;
  end standardNormal;

  function stereoDepth "Depth as a stereo depth camera reports it: noise and steps in disparity, limits in range"
    input Real depth "True depth along the optical axis, m; 0 where nothing returns";
    input Real row; input Real col; input Real frame;
    input Real focalBaseline "Focal length in pixels times the baseline, pixel m";
    input Real disparityNoise "Standard deviation of the matching error, pixels";
    input Real disparityStep "Smallest disparity difference reported, pixels; 0 for none";
    input Real nearest "Shortest depth reported, m";
    input Real farthest "Longest depth reported, m";
    output Real measured "0 where the camera reports nothing";
  protected
    Real disparity;
  algorithm
    measured := 0;
    if depth > 0 then
      disparity := focalBaseline/depth;
      if disparityNoise > 0 then
        disparity := disparity+disparityNoise*standardNormal(row,col,frame,1);
      end if;
      if disparityStep > 0 then
        disparity := disparityStep*floor(disparity/disparityStep+0.5);
      end if;
      if disparity > 0 then
        measured := focalBaseline/disparity;
        if measured < nearest or measured > farthest then
          measured := 0;
        end if;
      end if;
    end if;
  end stereoDepth;

  function imageNoise "Radiance with shot and read noise, as a linear sensor reports it"
    input Real rgb[3] "Linear radiance scaled so 1 fills a pixel's well";
    input Real row; input Real col; input Real frame;
    input Real well "Electrons that fill a pixel; 1e9 or more means no noise";
    input Real read "Read noise, electrons";
    output Real measured[3];
  algorithm
    measured := rgb;
    if well < 1e9 then
      for c in 1:3 loop
        measured[c] := max(0,rgb[c]+sqrt(max(0,rgb[c])/well+(read/well)^2)*standardNormal(row,col,frame,1+c));
      end for;
    end if;
  end imageNoise;

  function idealPixel "Where a pinhole camera of the same focal length sees what this pixel sees through a lens with distortion"
    input Real row; input Real col; input Real width; input Real height;
    input Real fovY "Vertical field of view of the pinhole camera, rad";
    input Real distortion[5] "Radial k1, k2, tangential p1, p2, radial k3, in OpenCV's order; zeros for no distortion";
    output Real at[2] "Row and column, fractional";
  protected
    Real focal; Real xd; Real yd; Real x; Real y; Real r2; Real radial;
  algorithm
    focal := (height/2)/tan(fovY/2);
    xd := (col-0.5-width/2)/focal;
    yd := (row-0.5-height/2)/focal;
    x := xd;
    y := yd;
    // The distortion model gives the distorted point from the ideal one. Its inverse has no closed form:
    // eight rounds of the usual fixed-point step.
    for i in 1:8 loop
      r2 := x*x+y*y;
      radial := 1+r2*(distortion[1]+r2*(distortion[2]+r2*distortion[5]));
      x := (xd-(2*distortion[3]*x*y+distortion[4]*(r2+2*x*x)))/radial;
      y := (yd-(distortion[3]*(r2+2*y*y)+2*distortion[4]*x*y))/radial;
    end for;
    at := {y*focal+height/2+0.5,x*focal+width/2+0.5};
  end idealPixel;

  function shutterPose "The camera's pose while one row is read, for a sensor that reads its rows in turn between two poses"
    input Real first[7] "Pose when the first row is read";
    input Real last[7] "Pose when the readout that began at the first row would end";
    input Real fraction "How far through the readout this row is, 0 to 1";
    output Real pose[7];
  protected
    Real q[4]; Real side;
  algorithm
    side := if first[4]*last[4]+first[5]*last[5]+first[6]*last[6]+first[7]*last[7] < 0 then -1 else 1;
    q := (1-fraction)*first[4:7]+fraction*side*last[4:7];
    pose := cat(1,(1-fraction)*first[1:3]+fraction*last[1:3],q/sqrt(q*q));
  end shutterPose;

  model NoiseProbe "Pixel kernel that publishes the draws, to check their statistics and that every device agrees"
    input Real row=1; input Real col=1; input Real frame=0;
    output Real rgb[3];
  equation
    rgb={standardNormal(row,col,frame,1),standardNormal(row,col,frame,2),stereoDepth(4.0,row,col,frame,19.0,0.08,0.0,0.2,10.0)};
  end NoiseProbe;
end RumocaSensors;
