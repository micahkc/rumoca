#!/usr/bin/env bash
# Fetch and build ORB-SLAM3, an estimator to test recordings with (harness/flight_slam.py), into out/tools.
# It is a separate program under its own license (GPLv3); nothing of it is part of this project.
# Needs cmake, a C++14 compiler, OpenCV 4.4 or later, Eigen 3, Boost serialization, OpenSSL, GLEW and
# OpenGL headers (Ubuntu: libopencv-dev libeigen3-dev libboost-serialization-dev libssl-dev libglew-dev).
# Steps whose result is already there are skipped. About 15 minutes and 2 GB.
set -euo pipefail
tools="$(cd "$(dirname "$0")/.." && pwd)/out/tools"
mkdir -p "$tools" && cd "$tools"
run() { systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 "$@"; }

# Pangolin: ORB-SLAM3 links its viewer library even when no window is opened.
if [ ! -f prefix/lib/libpangolin.so ]; then
  [ -d Pangolin ] || git clone -q --depth 1 --branch v0.6 https://github.com/stevenlovegrove/Pangolin.git
  mkdir -p Pangolin/build
  (cd Pangolin/build && run cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$tools/prefix" -DBUILD_EXAMPLES=OFF -DBUILD_TOOLS=OFF \
      -DBUILD_TESTS=OFF -DBUILD_PANGOLIN_PYTHON=OFF -DBUILD_PANGOLIN_FFMPEG=OFF -DBUILD_PANGOLIN_LIBOPENEXR=OFF -DBUILD_PANGOLIN_VIDEO=OFF \
      -DCMAKE_CXX_FLAGS="-include cstdint -include limits -w" > cmake.log 2>&1 && run make -j8 > make.log 2>&1 && make install > install.log 2>&1)
fi

if [ ! -f ORB_SLAM3/lib/libORB_SLAM3.so ]; then
  [ -d ORB_SLAM3 ] || git clone -q --depth 1 https://github.com/UZ-SLAMLab/ORB_SLAM3.git      # built here at 4452a3c (v1.0)
  cd ORB_SLAM3
  sed -i 's/++11/++14/g' CMakeLists.txt                                                        # its headers need C++14 with current compilers
  # No viewer window: the examples are run unattended.
  sed -i 's/System::IMU_MONOCULAR, true)/System::IMU_MONOCULAR, false)/' Examples/Monocular-Inertial/mono_inertial_euroc.cc
  sed -i 's/System::RGBD,true)/System::RGBD,false)/' Examples/RGB-D/rgbd_tum.cc
  sed -i 's/System::MONOCULAR,true)/System::MONOCULAR,false)/' Examples/Monocular/mono_tum.cc
  for lib in DBoW2 g2o Sophus; do
    mkdir -p Thirdparty/$lib/build
    (cd Thirdparty/$lib/build && run cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_FLAGS="-w" -DBUILD_TESTS=OFF -DBUILD_EXAMPLES=OFF > cmake.log 2>&1 && run make -j8 > make.log 2>&1)
  done
  [ -f Vocabulary/ORBvoc.txt ] || tar -xf Vocabulary/ORBvoc.txt.tar.gz -C Vocabulary
  mkdir -p build
  (cd build && run cmake .. -DCMAKE_BUILD_TYPE=Release -DPangolin_DIR="$tools/prefix/lib/cmake/Pangolin" -DCMAKE_CXX_FLAGS="-w" > cmake.log 2>&1 && run make -j6 > make.log 2>&1)
fi
echo "ORB-SLAM3 is in $tools/ORB_SLAM3"
