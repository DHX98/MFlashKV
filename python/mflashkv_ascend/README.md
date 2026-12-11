# mflashkv-ascend

Optional Python engine and POSIX shared-memory metadata index for running MFlashKV on Ascend 950DT/950PR hosts.

## Build

```bash
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
export MFLASHKV_ROOT=/path/to/MFlashKV
pip install --no-build-isolation ./python/mflashkv_ascend
```

## Pure-CPU Metadata Unit Tests

```bash
g++ -std=c++17 -O2 -Wall -Wextra -pthread \
  -Ipython/mflashkv_ascend/csrc \
  python/mflashkv_ascend/tests/test_shm_meta.cpp \
  -o /tmp/test_shm_meta -lrt && /tmp/test_shm_meta
```
