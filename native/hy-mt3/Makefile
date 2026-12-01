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
test: $(OUTPUT)/llm-ops-test $(OUTPUT)/llm-ops-scalar-test
	$(OUTPUT)/llm-ops-test
	$(OUTPUT)/llm-ops-scalar-test

sanitize: $(OUTPUT)/llm-ops-test-sanitize
	$(OUTPUT)/llm-ops-test-sanitize

$(OUTPUT)/llm_ops_avx2.o: llm_ops_avx2.cc llm_ops_internal.h | $(OUTPUT)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(TEST_FLAGS) -DMTRAN_LLM_HAVE_AVX2 -mavx2 -mfma -mf16c -c $< -o $@

$(OUTPUT)/llm_ops_vnni.o: llm_ops_vnni.cc llm_ops_internal.h | $(OUTPUT)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(TEST_FLAGS) -DMTRAN_LLM_HAVE_VNNI -mavx2 -mavxvnni -mfma -mf16c -c $< -o $@

$(OUTPUT)/llm-ops-test: llm_ops.cc llm_ops_test.cc llm_ops.h llm_ops_internal.h $(OUTPUT)/llm_ops_avx2.o $(OUTPUT)/llm_ops_vnni.o | $(OUTPUT)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(TEST_FLAGS) -DMTRAN_LLM_HAVE_AVX2 -DMTRAN_LLM_HAVE_VNNI llm_ops.cc llm_ops_test.cc $(OUTPUT)/llm_ops_avx2.o $(OUTPUT)/llm_ops_vnni.o $(LDFLAGS) -o $@

$(OUTPUT)/llm_ops_avx2-sanitize.o: llm_ops_avx2.cc llm_ops_internal.h | $(OUTPUT)
	$(CXX) $(CPPFLAGS) -O1 -g $(TEST_FLAGS) -DMTRAN_LLM_HAVE_AVX2 -mavx2 -mfma -mf16c -fsanitize=address,undefined -fno-omit-frame-pointer -c $< -o $@

$(OUTPUT)/llm_ops_vnni-sanitize.o: llm_ops_vnni.cc llm_ops_internal.h | $(OUTPUT)
	$(CXX) $(CPPFLAGS) -O1 -g $(TEST_FLAGS) -DMTRAN_LLM_HAVE_VNNI -mavx2 -mavxvnni -mfma -mf16c -fsanitize=address,undefined -fno-omit-frame-pointer -c $< -o $@

$(OUTPUT)/llm-ops-test-sanitize: llm_ops.cc llm_ops_test.cc llm_ops.h llm_ops_internal.h $(OUTPUT)/llm_ops_avx2-sanitize.o $(OUTPUT)/llm_ops_vnni-sanitize.o | $(OUTPUT)
	$(CXX) $(CPPFLAGS) -O1 -g $(TEST_FLAGS) -DMTRAN_LLM_HAVE_AVX2 -DMTRAN_LLM_HAVE_VNNI -fsanitize=address,undefined -fno-omit-frame-pointer llm_ops.cc llm_ops_test.cc $(OUTPUT)/llm_ops_avx2-sanitize.o $(OUTPUT)/llm_ops_vnni-sanitize.o $(LDFLAGS) -o $@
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
