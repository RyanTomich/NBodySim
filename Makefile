CC ?= cc
LTO ?= 1
ifeq ($(LTO),1)
LTO_FLAGS := -flto
else ifeq ($(LTO),0)
LTO_FLAGS :=
else
$(error LTO must be 0 or 1)
endif

OPENMP ?= 1
ifeq ($(shell uname -s),Darwin)
ifeq ($(shell uname -m),arm64)
BREW_PREFIX := /opt/homebrew
else
BREW_PREFIX := /usr/local
endif
ifneq ($(wildcard $(BREW_PREFIX)/opt/libomp/include/omp.h),)
OMPFLAGS ?= -Xclang -fopenmp -isystem $(BREW_PREFIX)/opt/libomp/include
OMPLIBS ?= -L$(BREW_PREFIX)/opt/libomp/lib -lomp
else ifneq ($(wildcard $(BREW_PREFIX)/opt/llvm/bin/clang),)
OMPFLAGS ?= -Xclang -fopenmp -idirafter $(shell $(BREW_PREFIX)/opt/llvm/bin/clang -print-resource-dir)/include
OMPLIBS ?= -L$(BREW_PREFIX)/opt/llvm/lib -lomp
else
OMPFLAGS ?= -Xclang -fopenmp -isystem $(BREW_PREFIX)/opt/libomp/include
OMPLIBS ?= -L$(BREW_PREFIX)/opt/libomp/lib -lomp
endif
else
OMPFLAGS ?= -fopenmp
OMPLIBS ?= -fopenmp
endif
ifeq ($(OPENMP),1)
OPENMP_FLAGS := $(OMPFLAGS) -DNBODY_REQUIRE_OPENMP
OPENMP_LIBS := $(OMPLIBS)
else ifeq ($(OPENMP),0)
OPENMP_FLAGS :=
OPENMP_LIBS :=
else
$(error OPENMP must be 0 or 1)
endif

CFLAGS ?= -std=c17 -Wall -Wextra -Wpedantic
override CFLAGS += -O3 -g -fno-omit-frame-pointer -fno-fast-math -UNDEBUG $(LTO_FLAGS)
LDLIBS += -lm

.PHONY: all test clean print-config

all: build/simulate build/distribution_bench

SIM_SOURCES := src/forces.c src/integrate.c
SIM_CFLAGS = $(filter-out -std=%,$(CFLAGS)) -std=c23 -D_POSIX_C_SOURCE=200809L
ifeq ($(OPENMP),0)
SIM_CFLAGS += -Wno-unknown-pragmas
endif

build/simulate: src/main.c $(SIM_SOURCES) src/nbody.h Makefile | build
	$(CC) $(CPPFLAGS) $(LDFLAGS) $(SIM_CFLAGS) $(OPENMP_FLAGS) $(filter %.c,$^) $(LDLIBS) $(OPENMP_LIBS) -o $@

# Record the compiler and effective flags at build time for evaluation jobs.
define record_evaluation_build
	@{ $(CC) --version && printf '%s\n' 'CC=$(CC)' 'OPENMP=$(OPENMP)' 'LTO=$(LTO)' \
	    'flags=$(CPPFLAGS) $(SIM_CFLAGS) $(OPENMP_FLAGS) $(LDFLAGS) $(LDLIBS) $(OPENMP_LIBS)'; } > $@.build.txt
endef

build/timestep_bench: bench/timesteps/driver.c bench/comparison/force_io.h $(SIM_SOURCES) src/nbody.h Makefile | build
	$(CC) $(CPPFLAGS) $(LDFLAGS) $(SIM_CFLAGS) $(OPENMP_FLAGS) -Isrc -Ibench/comparison $< src/forces.c $(LDLIBS) $(OPENMP_LIBS) -o $@
	$(record_evaluation_build)

build/distribution_bench: bench/distribution.c src/benchmark.c $(SIM_SOURCES) src/nbody.h Makefile | build
	$(CC) $(CPPFLAGS) $(LDFLAGS) $(SIM_CFLAGS) $(OPENMP_FLAGS) $< $(SIM_SOURCES) $(LDLIBS) $(OPENMP_LIBS) -o $@
	$(record_evaluation_build)

build:
	mkdir -p $@

test: export PYTHONDONTWRITEBYTECODE := 1
test: all build/nbody_force build/timestep_bench
	python3 tests/test_timesteps.py
	python3 tests/test_rebound.py
	python3 tests/test_exafmm.py
	python3 tests/test_evaluation.py
	python3 tests/test_gen_scenario.py
	python3 tests/test_distribution_suite.py
	python3 tests/test_distribution.py

print-config:
	@printf '%s\n' 'CC=$(CC)' 'LTO=$(LTO)' 'LTO_FLAGS=$(LTO_FLAGS)' \
	    'OPENMP=$(OPENMP)' 'OPENMP_FLAGS=$(OPENMP_FLAGS)' 'OPENMP_LIBS=$(OPENMP_LIBS)' \
	    'CPPFLAGS=$(CPPFLAGS)' 'CFLAGS=$(CFLAGS)' 'LDFLAGS=$(LDFLAGS)' 'LDLIBS=$(LDLIBS)'

clean:
	rm -rf build

# Optional force comparison against locally built upstream libraries.
REBOUND_DIR ?= third_party/rebound
EXAFMM_DIR ?= third_party/exafmm-t
EXAFMM_CPPFLAGS ?=
ifeq ($(shell uname -s),Darwin)
EXAFMM_LIBS ?= -lfftw3 -framework Accelerate
else
EXAFMM_LIBS ?= -lfftw3 -llapack -lblas
endif

.PHONY: external-force-benchmark
external-force-benchmark: build/distribution_bench build/nbody_force build/rebound_force build/exafmm_force

build/nbody_force: bench/comparison/nbody_force.c bench/comparison/force_io.h $(SIM_SOURCES) src/nbody.h Makefile | build
	$(CC) $(CPPFLAGS) $(LDFLAGS) $(SIM_CFLAGS) $(OPENMP_FLAGS) -Isrc $(filter %.c,$^) $(LDLIBS) $(OPENMP_LIBS) -o $@
	$(record_evaluation_build)

build/rebound_force: bench/comparison/rebound_force.c bench/comparison/force_io.h $(REBOUND_DIR)/librebound.so Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(OPENMP_FLAGS) -isystem $(REBOUND_DIR)/src $< \
	    $(abspath $(REBOUND_DIR)/librebound.so) $(LDLIBS) $(OPENMP_LIBS) -o $@

build/exafmm_force: bench/comparison/exafmm_force.cpp bench/comparison/force_io.h Makefile | build
	$(CXX) $(CPPFLAGS) $(EXAFMM_CPPFLAGS) -O3 -std=c++17 $(OPENMP_FLAGS) -isystem $(EXAFMM_DIR)/include \
	    $< $(EXAFMM_LIBS) $(OPENMP_LIBS) -o $@
	@{ $(CXX) --version && printf '%s\n' 'OPENMP=$(OPENMP)' \
	    'flags=$(CPPFLAGS) $(EXAFMM_CPPFLAGS) -O3 -std=c++17 $(OPENMP_FLAGS) $(EXAFMM_LIBS) $(OPENMP_LIBS)'; } > $@.build.txt
