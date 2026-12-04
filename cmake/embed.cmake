# Usage: cmake -DIN=kernels.metal -DOUT=kernels_src.h -P embed.cmake
file(READ ${IN} CONTENT)
file(WRITE ${OUT} "#pragma once\nstatic const char* const kKernelSource = R\"GEMETAL(${CONTENT})GEMETAL\";\n")
