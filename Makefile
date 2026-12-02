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

SOURCES := $(wildcard legacy/*.c)
LIB_SOURCES := $(filter-out legacy/main.c,$(SOURCES))
TEST_SOURCES := $(wildcard tests/*.c) $(LIB_SOURCES)
BENCH_SOURCES := $(wildcard bench/*.c) $(LIB_SOURCES)
HEADERS := $(wildcard legacy/*.h legacy/generated/*.h tests/*.h bench/*.h)

.PHONY: all test clean print-config

all: build/simulate build/distribution_bench

ifneq ($(wildcard legacy/main.c),)
all: build/app build/bench
endif

SIM_SOURCES := src/forces.c src/integrate.c src/online.c
SIM_CFLAGS = $(filter-out -std=%,$(CFLAGS)) -std=c23 -D_POSIX_C_SOURCE=200809L
ifeq ($(OPENMP),0)
SIM_CFLAGS += -Wno-unknown-pragmas
endif

build/simulate: src/study.c $(SIM_SOURCES) src/nbody.h Makefile | build
	$(CC) $(CPPFLAGS) $(LDFLAGS) $(SIM_CFLAGS) $(OPENMP_FLAGS) $(filter %.c,$^) $(LDLIBS) $(OPENMP_LIBS) -o $@

# Record the compiler and effective flags at build time for evaluation jobs.
define record_evaluation_build
	@{ $(CC) --version && printf '%s\n' 'CC=$(CC)' 'OPENMP=$(OPENMP)' 'LTO=$(LTO)' \
	    'flags=$(CPPFLAGS) $(SIM_CFLAGS) $(OPENMP_FLAGS) $(LDFLAGS) $(LDLIBS) $(OPENMP_LIBS)'; } > $@.build.txt
endef

build/timestep_bench: bench/timesteps/driver.c bench/comparison/force_io.h $(SIM_SOURCES) src/nbody.h Makefile | build
	$(CC) $(CPPFLAGS) $(LDFLAGS) $(SIM_CFLAGS) $(OPENMP_FLAGS) -Isrc -Ibench/comparison $(filter %.c,$^) $(LDLIBS) $(OPENMP_LIBS) -o $@
	$(record_evaluation_build)

build/distribution_bench: src/benchmark.c $(SIM_SOURCES) src/nbody.h Makefile | build
	$(CC) $(CPPFLAGS) $(LDFLAGS) $(SIM_CFLAGS) $(OPENMP_FLAGS) $(filter %.c,$^) $(LDLIBS) $(OPENMP_LIBS) -o $@
	$(record_evaluation_build)

build/app: $(SOURCES) $(HEADERS) Makefile | build
	$(CC) $(CPPFLAGS) $(LDFLAGS) $(CFLAGS) $(OPENMP_FLAGS) -Ilegacy $(SOURCES) $(LDLIBS) $(OPENMP_LIBS) -o $@

# The REBOUND comparison uses the same timer plus the existing untimed team check.
build/bench_grouped_compare: override CPPFLAGS += -DNBODY_BENCH_OPENMP
build/bench build/bench_grouped_compare: $(BENCH_SOURCES) $(HEADERS) Makefile | build
	$(CC) $(CPPFLAGS) $(LDFLAGS) $(CFLAGS) $(OPENMP_FLAGS) -Ilegacy $(BENCH_SOURCES) $(LDLIBS) $(OPENMP_LIBS) -o $@

REBOUND_SRC := third_party/rebound/src
ifeq ($(shell uname -s),Darwin)
REBOUND_LIB_ID := -Wl,-install_name,@rpath/librebound.so
REBOUND_RPATH := @loader_path
else
REBOUND_RPATH := $$ORIGIN
endif

.PHONY: rebound-benchmark
rebound-benchmark: build/bench_grouped_compare build/bench_rebound

build/librebound.so: $(REBOUND_SRC)/Makefile $(REBOUND_SRC)/Makefile.defs $(wildcard $(REBOUND_SRC)/*.[chs]) Makefile | build
	$(MAKE) -B -C $(REBOUND_SRC) OPENMP=1 QUADRUPOLE=0 SERVER=0 MPI=0 OPENGL=0 FFTW=0 \
	    CC="$(CC)" OPT="$(CPPFLAGS) $(CFLAGS) -Wno-strict-prototypes -D_GNU_SOURCE -fPIC $(OMPFLAGS)" \
	    LIB="$(LDFLAGS) $(LDLIBS) $(OMPLIBS) $(REBOUND_LIB_ID)"
	cp $(REBOUND_SRC)/librebound.so $@

build/bench_rebound: bench/comparison/rebound_driver.c legacy/io.c legacy/parse.c legacy/state.c $(HEADERS) build/librebound.so
	$(CC) $(CPPFLAGS) $(LDFLAGS) $(CFLAGS) $(OPENMP_FLAGS) -DOPENMP -Ilegacy -isystem $(REBOUND_SRC) \
	    $(filter %.c,$^) -Lbuild -lrebound -Wl,-rpath,'$(REBOUND_RPATH)' $(LDLIBS) $(OPENMP_LIBS) -o $@

# Serial, opt-in per-step observation; ordinary benchmark binaries are unchanged.
build/bench_steps: $(BENCH_SOURCES) $(HEADERS) Makefile | build
	$(CC) $(CPPFLAGS) $(LDFLAGS) $(CFLAGS) -DNBODY_BENCH_STEPS -Ibench -Ilegacy $(BENCH_SOURCES) $(LDLIBS) -o $@

.PHONY: sweep-binary
sweep-binary: output = "$${SWEEP_BINARY:?Set SWEEP_BINARY to the output path}"
build/bench_steps_openmp: output = $@
build/bench_steps_openmp: | build
sweep-binary build/bench_steps_openmp: $(BENCH_SOURCES) $(HEADERS) Makefile
	$(CC) $(CPPFLAGS) $(LDFLAGS) $(CFLAGS) $(OPENMP_FLAGS) -DNBODY_BENCH_STEPS -DNBODY_BENCH_OPENMP -Ibench -Ilegacy $(BENCH_SOURCES) $(LDLIBS) $(OPENMP_LIBS) -o $(output)

build/tests: $(TEST_SOURCES) $(HEADERS) Makefile | build
	$(CC) $(CPPFLAGS) $(LDFLAGS) $(CFLAGS) $(OPENMP_FLAGS) -Ilegacy $(TEST_SOURCES) $(LDLIBS) $(OPENMP_LIBS) -o $@

build:
	mkdir -p $@

test: all build/nbody_force build/timestep_bench
	python3 tests/test_timesteps.py
	python3 tests/test_evaluation.py
	python3 tests/test_gen_scenario.py
	python3 tests/test_distribution_suite.py
	python3 tests/test_figures.py
	python3 tests/test_distribution.py

ifneq ($(wildcard legacy/main.c),)
.PHONY: test-legacy
test: test-legacy
test-legacy: build/app build/bench build/tests build/bench_steps
	./build/tests
	sh tests/test_cli.sh
	sh tests/test_bench.sh
	python3 tests/test_comparison.py
	python3 tests/test_profile_barnes_hut.py
	python3 tests/test_solver_sweep.py

ifeq ($(OPENMP),1)
test-legacy: build/bench_steps_openmp
endif
endif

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
