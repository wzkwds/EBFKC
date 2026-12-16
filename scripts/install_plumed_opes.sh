#!/usr/bin/env bash
# Add the upstream OPES action to the active Linux Conda environment.
set -euo pipefail

prefix=$(python -c 'import sys; print(sys.prefix)')
version=$("$prefix/bin/plumed" info --long-version)
if [[ "$version" != 2.9.2 ]]; then
    echo "Expected PLUMED 2.9.2, found $version in $prefix" >&2
    exit 1
fi

work=$(mktemp -d)
trap 'rm -f "$work/OPESmetad.cpp" "$work/ebfkc_opes.so"; rmdir "$work"' EXIT
cd "$work"
curl -fsSL --retry 3 https://raw.githubusercontent.com/plumed/plumed2/v2.9.2/src/opes/OPESmetad.cpp -o OPESmetad.cpp
echo "fe01b176fd03083dce21e4331820ef0361ce803335b0ee773a42327b112472f3  OPESmetad.cpp" | sha256sum -c -

# Build only the optional action. Leave Conda's shared libraries intact.
"${CXX:-g++}" -std=c++11 -O3 -fPIC -fopenmp -shared -I"$prefix/include/plumed" \
    OPESmetad.cpp -L"$prefix/lib" -Wl,-rpath,"$prefix/lib" -lplumedKernel -o ebfkc_opes.so
install -m 755 ebfkc_opes.so "$prefix/lib/ebfkc_opes.so"
echo "Installed OPES_METAD in $prefix/lib/ebfkc_opes.so"
