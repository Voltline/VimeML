#!/bin/bash
# Builds Vime's patched librime (Vime repo: Dependencies/VimeRime/Sources/CRime, with its C bridge)
# as a Linux shared library, with the defines of VimeRime's Package.swift. Run inside WSL/Linux:
#   bash build_vimerime.sh <CRime dir> <boost_1_90_0 dir> <out dir>
# The vendored Boost is trimmed to what Apple platforms need, so a full Boost 1.90 header tree is
# used instead; leveldb's port_config.h is switched from macOS (F_FULLFSYNC) to Linux (fdatasync)
# in the build's own copy of the sources.
set -euo pipefail
crime=$(realpath "$1"); boost=$(realpath "$2"); out=$(realpath -m "$3")
mkdir -p "$out/obj"
rm -rf "$out/src"; cp -r "$crime" "$out/src"; src=$out/src; v=$src/vendor
sed -i 's/#define HAVE_FDATASYNC 0/#define HAVE_FDATASYNC 1/; s/#define HAVE_FULLFSYNC 1/#define HAVE_FULLFSYNC 0/' \
  "$v/leveldb/port/port_config.h"
flags=(-O2 -fPIC -w -DNDEBUG -DBOOST_DLL_USE_STD_FS -DRIME_EXTRA_MODULES= '-DRIME_VERSION="vime"'
  -DYAML_CPP_STATIC_DEFINE -DLEVELDB_PLATFORM_POSIX -DOpencc_BUILT_AS_STATIC '-DOPENCC_VERSION="vime"'
  '-DPKGDATADIR=""' '-DLOCALEDIR=""' '-DPACKAGE_NAME="opencc"' '-DOPENCC_SEGMENTATION_PLUGIN_DIR=""'
  -I"$src/include" -I"$boost" -I"$v/librime/src" -I"$v/librime/include" -I"$v/yaml-cpp/include"
  -I"$v/leveldb" -I"$v/leveldb/include" -I"$v/marisa/include" -I"$v/marisa/lib" -I"$v/opencc"
  -I"$v/opencc/opencc" -I"$v/opencc/deps/rapidjson-1.1.0")
compile() {
  f=$1; o="$out/obj/$(echo "${f#./}" | tr '/' '_').o"
  [ -f "$o" ] && return 0
  case $f in *.c) gcc "${flags[@]}" -c "$src/$f" -o "$o" ;; *) g++ -std=c++17 "${flags[@]}" -c "$src/$f" -o "$o" ;; esac
}
(cd "$src" && find . \( -name '*.cc' -o -name '*.cpp' -o -name '*.c' \) | sort) \
  | xargs -P "$(nproc)" -I{} bash -c "$(declare -p flags src out); $(declare -f compile); compile {}"
g++ -shared -o "$out/libvimerime.so" "$out"/obj/*.o -lpthread
echo "built $out/libvimerime.so"
