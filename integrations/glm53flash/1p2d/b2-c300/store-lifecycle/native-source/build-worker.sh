set -eu
cd /work
export PATH=/work/tool/cmake/bin:$PATH
export PYTHONPATH=/work/tool/nanobind
export CMAKE_PREFIX_PATH=/work/sysdeps/usr
export CPLUS_INCLUDE_PATH=/work/tool/boost:/work/tool/msgpack/include
export LD_LIBRARY_PATH=/work/build-cuda/mooncake-common:/work/sysdeps/usr/lib/x86_64-linux-gnu:/work/sysdeps/lib/x86_64-linux-gnu:/work/tool/ssl/lib:/opt/mooncake-abi3/lib
args=(-S src -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DCURL_LIBRARY_RELEASE=/opt/mooncake-abi3/lib/libcurl.so.4 -DENABLE_DEBUG_SYMBOLS=OFF
 -DBUILD_UNIT_TESTS=OFF -DBUILD_BENCHMARK=OFF -DBUILD_EXAMPLES=OFF
 -DJSONCPP_INCLUDE_DIR=/work/sysdeps/usr/include/jsoncpp -DJSONCPP_LIBRARY=/work/sysdeps/usr/lib/x86_64-linux-gnu/libjsoncpp.so
 -DASIO_INCLUDE_DIR=/work/tool/ylt/include/ylt/thirdparty
 -DWITH_STORE_RUST=OFF -DWITH_EP=OFF -DUSE_CUDA=ON -DSKBUILD_SABI_COMPONENT=python -DSKBUILD_SABI_VERSION=3.12 -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.2/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=120 -DUSE_TENT=OFF -DUSE_EVENT_DRIVEN_COMPLETION=ON
 -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DFETCHCONTENT_SOURCE_DIR_YALANTINGLIBS=/work/tool/ylt
 -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=/work/tool/gtest -DFETCHCONTENT_SOURCE_DIR_BOOST_HEADERS=/work/tool/boost -DOPENSSL_ROOT_DIR=/work/tool/ssl)
cmake "${args[@]}"
cmake --build build-cuda --target store engine --parallel 1
sha256sum build-cuda/mooncake-integration/{engine,_store}.abi3.so
readelf -d build-cuda/mooncake-integration/_store.abi3.so
readelf -d build-cuda/mooncake-integration/engine.abi3.so
