CXX ?= c++
CPPFLAGS ?=
CXXFLAGS ?= -O2 -g
TEST_FLAGS = -std=c++20 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -pthread
OUTPUT ?= ../../.tmp/hy-mt3-test

UNAME_M := $(shell uname -m)

.PHONY: test sanitize scalar-test

$(OUTPUT):
	mkdir -p $(OUTPUT)

ifeq ($(UNAME_M),x86_64)
AVX512_FLAGS := -mavx512f -mavx512bw -mavx512dq -mavx512vl -mavx512vnni -mavx512vbmi -mfma -mf16c
HAVE_AVX512 := $(shell $(CXX) -x c++ $(AVX512_FLAGS) -fsyntax-only - < /dev/null >/dev/null 2>&1 && echo 1 || echo 0)

AVX512_DEFS :=
AVX512_OBJ :=
AVX512_SAN_OBJ :=
ifeq ($(HAVE_AVX512),1)
AVX512_DEFS := -DMTRAN_LLM_HAVE_AVX512
AVX512_OBJ := $(OUTPUT)/llm_ops_avx512.o
AVX512_SAN_OBJ := $(OUTPUT)/llm_ops_avx512-sanitize.o
endif

test: $(OUTPUT)/llm-ops-test $(OUTPUT)/llm-ops-scalar-test
	$(OUTPUT)/llm-ops-test
	$(OUTPUT)/llm-ops-scalar-test

sanitize: $(OUTPUT)/llm-ops-test-sanitize
	$(OUTPUT)/llm-ops-test-sanitize

$(OUTPUT)/llm_ops_avx2.o: llm_ops_avx2.cc llm_ops_internal.h | $(OUTPUT)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(TEST_FLAGS) -DMTRAN_LLM_HAVE_AVX2 -mavx2 -mfma -mf16c -c $< -o $@

$(OUTPUT)/llm_ops_vnni.o: llm_ops_vnni.cc llm_ops_internal.h | $(OUTPUT)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(TEST_FLAGS) -DMTRAN_LLM_HAVE_VNNI -mavx2 -mavxvnni -mfma -mf16c -c $< -o $@

$(OUTPUT)/llm_ops_avx512.o: llm_ops_avx512.cc llm_ops_internal.h | $(OUTPUT)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(TEST_FLAGS) -DMTRAN_LLM_HAVE_AVX512 $(AVX512_FLAGS) -c $< -o $@

$(OUTPUT)/llm-ops-test: llm_ops.cc llm_ops_test.cc llm_ops.h llm_ops_internal.h $(OUTPUT)/llm_ops_avx2.o $(OUTPUT)/llm_ops_vnni.o $(AVX512_OBJ) | $(OUTPUT)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(TEST_FLAGS) -DMTRAN_LLM_HAVE_AVX2 -DMTRAN_LLM_HAVE_VNNI $(AVX512_DEFS) llm_ops.cc llm_ops_test.cc $(OUTPUT)/llm_ops_avx2.o $(OUTPUT)/llm_ops_vnni.o $(AVX512_OBJ) $(LDFLAGS) -o $@

$(OUTPUT)/llm_ops_avx2-sanitize.o: llm_ops_avx2.cc llm_ops_internal.h | $(OUTPUT)
	$(CXX) $(CPPFLAGS) -O1 -g $(TEST_FLAGS) -DMTRAN_LLM_HAVE_AVX2 -mavx2 -mfma -mf16c -fsanitize=address,undefined -fno-omit-frame-pointer -c $< -o $@

$(OUTPUT)/llm_ops_vnni-sanitize.o: llm_ops_vnni.cc llm_ops_internal.h | $(OUTPUT)
	$(CXX) $(CPPFLAGS) -O1 -g $(TEST_FLAGS) -DMTRAN_LLM_HAVE_VNNI -mavx2 -mavxvnni -mfma -mf16c -fsanitize=address,undefined -fno-omit-frame-pointer -c $< -o $@

$(OUTPUT)/llm_ops_avx512-sanitize.o: llm_ops_avx512.cc llm_ops_internal.h | $(OUTPUT)
	$(CXX) $(CPPFLAGS) -O1 -g $(TEST_FLAGS) -DMTRAN_LLM_HAVE_AVX512 $(AVX512_FLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer -c $< -o $@

$(OUTPUT)/llm-ops-test-sanitize: llm_ops.cc llm_ops_test.cc llm_ops.h llm_ops_internal.h $(OUTPUT)/llm_ops_avx2-sanitize.o $(OUTPUT)/llm_ops_vnni-sanitize.o $(AVX512_SAN_OBJ) | $(OUTPUT)
	$(CXX) $(CPPFLAGS) -O1 -g $(TEST_FLAGS) -DMTRAN_LLM_HAVE_AVX2 -DMTRAN_LLM_HAVE_VNNI $(AVX512_DEFS) -fsanitize=address,undefined -fno-omit-frame-pointer llm_ops.cc llm_ops_test.cc $(OUTPUT)/llm_ops_avx2-sanitize.o $(OUTPUT)/llm_ops_vnni-sanitize.o $(AVX512_SAN_OBJ) $(LDFLAGS) -o $@
else
test: $(OUTPUT)/llm-ops-scalar-test
	$(OUTPUT)/llm-ops-scalar-test

sanitize: $(OUTPUT)/llm-ops-test-sanitize
	$(OUTPUT)/llm-ops-test-sanitize

$(OUTPUT)/llm-ops-test-sanitize: llm_ops.cc llm_ops_test.cc llm_ops.h llm_ops_internal.h | $(OUTPUT)
	$(CXX) $(CPPFLAGS) -O1 -g $(TEST_FLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer llm_ops.cc llm_ops_test.cc $(LDFLAGS) -o $@
endif

scalar-test: $(OUTPUT)/llm-ops-scalar-test
	$(OUTPUT)/llm-ops-scalar-test

$(OUTPUT)/llm-ops-scalar-test: llm_ops.cc llm_ops_test.cc llm_ops.h llm_ops_internal.h | $(OUTPUT)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(TEST_FLAGS) llm_ops.cc llm_ops_test.cc $(LDFLAGS) -o $@
