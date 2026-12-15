# Belady-Guided Page Replacement Simulator — Build & Verification Makefile
# Supports Release, Debug, ASan+UBSan, and TSan builds without external CMake/GTest deps.

CC       := gcc
CXX      := g++
BUILD_DIR := build
BUILD_TYPE ?= release

COMMON_WARN := -Wall -Wextra -Wpedantic -Werror -Wshadow -Wconversion
CFLAGS_BASE := -std=c17 $(COMMON_WARN) -Iinclude -MMD -MP
CXXFLAGS_BASE := -std=c++17 $(COMMON_WARN) -Iinclude -MMD -MP
LDFLAGS_BASE := -lpthread -lrt

ifeq ($(BUILD_TYPE),release)
    OPT_FLAGS := -O3 -DNDEBUG
    SAN_FLAGS :=
    OUT_DIR   := $(BUILD_DIR)
else ifeq ($(BUILD_TYPE),debug)
    OPT_FLAGS := -O0 -g3
    SAN_FLAGS :=
    OUT_DIR   := $(BUILD_DIR)/debug
else ifeq ($(BUILD_TYPE),asan)
    OPT_FLAGS := -O1 -g -fno-omit-frame-pointer
    SAN_FLAGS := -fsanitize=address,undefined
    OUT_DIR   := $(BUILD_DIR)/asan
else ifeq ($(BUILD_TYPE),tsan)
    OPT_FLAGS := -O1 -g -fno-omit-frame-pointer
    SAN_FLAGS := -fsanitize=thread
    OUT_DIR   := $(BUILD_DIR)/tsan
else
    $(error Unknown BUILD_TYPE '$(BUILD_TYPE)'. Use release|debug|asan|tsan)
endif

CFLAGS   := $(CFLAGS_BASE) $(OPT_FLAGS) $(SAN_FLAGS)
CXXFLAGS := $(CXXFLAGS_BASE) $(OPT_FLAGS) $(SAN_FLAGS)
LDFLAGS  := $(SAN_FLAGS) $(LDFLAGS_BASE)

# Core common objects (SPEC-001)
COMMON_CPP_SRCS := \
    src/common/trace_io.cpp \
    src/common/workloads.cpp

# Predictor C objects (SPEC-002 bootstrap / SPEC-004 trained)
PRED_C_SRCS := \
    src/predictor/features.c \
    src/predictor/predictor.c

# VM simulator objects (SPEC-002)
VM_CPP_SRCS := \
    src/vm/policy.cpp \
    src/vm/simulator.cpp

# POSIX IPC & concurrent replay objects (SPEC-003)
IPC_C_SRCS := \
    src/ipc/shm_ring.c

IPC_CPP_SRCS := \
    src/ipc/concurrent_runner.cpp

COMMON_OBJS := $(patsubst src/%.cpp,$(OUT_DIR)/obj/%.o,$(COMMON_CPP_SRCS))
PRED_OBJS   := $(patsubst src/%.c,$(OUT_DIR)/obj/%.o,$(PRED_C_SRCS))
VM_OBJS     := $(patsubst src/%.cpp,$(OUT_DIR)/obj/%.o,$(VM_CPP_SRCS))
IPC_OBJS    := $(patsubst src/%.c,$(OUT_DIR)/obj/%.o,$(IPC_C_SRCS)) \
               $(patsubst src/%.cpp,$(OUT_DIR)/obj/%.o,$(IPC_CPP_SRCS))

# Binaries
TRACEGEN_BIN   := $(OUT_DIR)/belady-tracegen
SIM_BIN        := $(OUT_DIR)/belady-sim
CONCURRENT_BIN := $(OUT_DIR)/belady-concurrent
BENCH_PRED_BIN := $(OUT_DIR)/belady-bench-pred
REAL_PROBE_BIN := $(OUT_DIR)/belady-real-probe

# Unit test binaries
TEST_TRACE_BIN  := $(OUT_DIR)/tests/test_trace_format
TEST_VM_BIN     := $(OUT_DIR)/tests/test_vm_policies
TEST_SHM_BIN    := $(OUT_DIR)/tests/test_shm_ring
TEST_PARITY_BIN := $(OUT_DIR)/tests/test_parity_golden

ALL_BINS := $(TRACEGEN_BIN) $(SIM_BIN) $(CONCURRENT_BIN) $(BENCH_PRED_BIN) $(REAL_PROBE_BIN)
ALL_TESTS := $(TEST_TRACE_BIN) $(TEST_VM_BIN) $(TEST_SHM_BIN) $(TEST_PARITY_BIN)

DEPS := $(shell find $(OUT_DIR)/obj -name '*.d' 2>/dev/null)

.PHONY: all build test test-cpp test-integration test-py sanitizers traces train bench plots demo report verify-all clean help

all: build

build: $(ALL_BINS)

$(OUT_DIR)/obj/%.o: src/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(OUT_DIR)/obj/%.o: src/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

$(OUT_DIR)/obj/tests/%.o: tests/%.cpp
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -Itests/cpp -c $< -o $@

$(TRACEGEN_BIN): $(COMMON_OBJS) $(OUT_DIR)/obj/apps/trace_gen_main.o
	@mkdir -p $(dir $@)
	$(CXX) $^ $(LDFLAGS) -o $@

$(SIM_BIN): $(COMMON_OBJS) $(PRED_OBJS) $(VM_OBJS) $(OUT_DIR)/obj/apps/sim_main.o
	@mkdir -p $(dir $@)
	$(CXX) $^ $(LDFLAGS) -o $@

$(CONCURRENT_BIN): $(COMMON_OBJS) $(PRED_OBJS) $(VM_OBJS) $(IPC_OBJS) $(OUT_DIR)/obj/apps/concurrent_main.o
	@mkdir -p $(dir $@)
	$(CXX) $^ $(LDFLAGS) -o $@

$(BENCH_PRED_BIN): $(PRED_OBJS) $(OUT_DIR)/obj/apps/bench_predictor_main.o
	@mkdir -p $(dir $@)
	$(CC) $^ $(LDFLAGS) -o $@

$(REAL_PROBE_BIN): $(OUT_DIR)/obj/apps/real_workload_probe.o
	@mkdir -p $(dir $@)
	$(CC) $^ $(LDFLAGS) -o $@

$(TEST_TRACE_BIN): $(COMMON_OBJS) $(OUT_DIR)/obj/tests/cpp/test_trace_format.o
	@mkdir -p $(dir $@)
	$(CXX) $^ $(LDFLAGS) -o $@

$(TEST_VM_BIN): $(COMMON_OBJS) $(PRED_OBJS) $(VM_OBJS) $(OUT_DIR)/obj/tests/cpp/test_vm_policies.o
	@mkdir -p $(dir $@)
	$(CXX) $^ $(LDFLAGS) -o $@

$(TEST_SHM_BIN): $(COMMON_OBJS) $(PRED_OBJS) $(VM_OBJS) $(IPC_OBJS) $(OUT_DIR)/obj/tests/cpp/test_shm_ring.o
	@mkdir -p $(dir $@)
	$(CXX) $^ $(LDFLAGS) -o $@

$(TEST_PARITY_BIN): $(PRED_OBJS) $(OUT_DIR)/obj/tests/cpp/test_parity_golden.o
	@mkdir -p $(dir $@)
	$(CXX) $^ $(LDFLAGS) -o $@

test-cpp: $(ALL_BINS) $(ALL_TESTS)
	@echo "=== Running C/C++ Unit Tests ($(BUILD_TYPE)) ==="
	$(TEST_TRACE_BIN)
	$(TEST_VM_BIN)
	$(TEST_SHM_BIN)
	@if [ -f tests/golden/parity_vectors.bin ]; then \
		$(TEST_PARITY_BIN); \
	else \
		echo "Skipping test_parity_golden (run 'make traces && make train' first)"; \
	fi

test-integration: $(ALL_BINS)
	@echo "=== Running Integration, Determinism, Binary & /dev/shm Audits ==="
	bash tests/integration/test_binary_audit.sh
	bash tests/integration/test_determinism.sh
	bash tests/integration/test_shm_cleanup.sh

test-py: $(ALL_BINS)
	@echo "=== Running Python pytest Suite ==="
	uv run --project python pytest tests/python -v

test: test-cpp test-integration test-py

sanitizers:
	@echo "=== Building & Testing with ASan + UBSan ==="
	$(MAKE) BUILD_TYPE=asan test-cpp
	@echo "=== Building & Testing with ThreadSanitizer (TSan) ==="
	$(MAKE) BUILD_TYPE=tsan $(BUILD_DIR)/tsan/tests/test_shm_ring
	$(BUILD_DIR)/tsan/tests/test_shm_ring

traces: $(TRACEGEN_BIN)
	@mkdir -p data/traces/train data/traces/val data/traces/test data/traces/test/w3_split
	@echo "=== Generating Reproducible Train / Val / Test Traces (SPEC-001) ==="
	@for seed in 1001 1002; do \
		$(TRACEGEN_BIN) --workload scan_polluted   --seed $$seed --accesses 500000 --output data/traces/train/scan_polluted_seed$$seed.btrace; \
		$(TRACEGEN_BIN) --workload strided_matrix  --seed $$seed --accesses 500000 --output data/traces/train/strided_matrix_seed$$seed.btrace; \
		$(TRACEGEN_BIN) --workload multiproc_mixed --seed $$seed --accesses 500000 --output data/traces/train/multiproc_mixed_seed$$seed.btrace; \
	done
	@$(TRACEGEN_BIN) --workload scan_polluted   --seed 2001 --vaddr-offset 0x01000000 --accesses 500000 --output data/traces/val/scan_polluted_seed2001.btrace
	@$(TRACEGEN_BIN) --workload strided_matrix  --seed 2001 --vaddr-offset 0x01000000 --accesses 500000 --output data/traces/val/strided_matrix_seed2001.btrace
	@$(TRACEGEN_BIN) --workload multiproc_mixed --seed 2001 --vaddr-offset 0x01000000 --accesses 500000 --output data/traces/val/multiproc_mixed_seed2001.btrace
	@for seed in 3001 3002 3003 3004 3005; do \
		$(TRACEGEN_BIN) --workload scan_polluted   --seed $$seed --accesses 500000 --output data/traces/test/scan_polluted_seed$$seed.btrace; \
		$(TRACEGEN_BIN) --workload strided_matrix  --seed $$seed --accesses 500000 --output data/traces/test/strided_matrix_seed$$seed.btrace; \
		$(TRACEGEN_BIN) --workload multiproc_mixed --seed $$seed --accesses 500000 --output data/traces/test/multiproc_mixed_seed$$seed.btrace; \
		$(TRACEGEN_BIN) --workload uniform_random  --seed $$seed --accesses 250000 --output data/traces/test/uniform_random_seed$$seed.btrace; \
	done
	@$(TRACEGEN_BIN) --workload multiproc_mixed --seed 3001 --accesses 500000 --split-by-pid --output data/traces/test/w3_split

train:
	@echo "=== Training Offline Belady Classifiers & Exporting C Headers (SPEC-004) ==="
	uv run --project python python -m belady_ml.train \
		--train-dir data/traces/train \
		--val-dir data/traces/val \
		--capacities 128 256 512 \
		--out-model-dir data/models \
		--export-headers include/predictor \
		--export-golden tests/golden/parity_vectors.bin

bench: $(ALL_BINS)
	@echo "=== Running Full Benchmark Matrix (SPEC-005 Experiments 1-4) ==="
	uv run --project python python -m belady_ml.run_benchmarks

plots:
	@echo "=== Generating 4-Way Publication Figures (SPEC-005) ==="
	uv run --project python python -m belady_ml.plot_results

demo: $(ALL_BINS)
	bash scripts/run_demo.sh

report:
	@echo "=== Building Living Word Report (output/OS_Project_241407_241447_241479.docx) ==="
	uv run --project python python -m belady_ml.build_report

verify-all:
	@echo "=== Running Full End-to-End Verification Pipeline (SPEC-006) ==="
	$(MAKE) build
	$(MAKE) test
	$(MAKE) sanitizers
	$(MAKE) bench
	$(MAKE) plots
	$(MAKE) report
	$(MAKE) test-py
	$(MAKE) demo

clean:
	rm -rf $(BUILD_DIR)

help:
	@echo "Targets: build | test | test-cpp | test-integration | test-py | sanitizers | traces | train | bench | plots | demo | report | verify-all | clean"
	@echo "Options: BUILD_TYPE=release|debug|asan|tsan"

-include $(DEPS)
