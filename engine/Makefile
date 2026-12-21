UNAME_S := $(shell uname -s)

CXX := clang++
CXXFLAGS ?= -std=c++17 -O2 -g -Wall -Wextra -Wpedantic
LDFLAGS ?=
LDLIBS ?=

ifeq ($(UNAME_S),Darwin)
LDFLAGS += -framework Accelerate
endif

BUILD_DIR := build
CORE_DIR := core
CORE_SRCS := $(shell find $(CORE_DIR) -name '*.cpp' ! -name '*_test.cpp' 2>/dev/null)
CORE_HDRS := $(shell find $(CORE_DIR) -name '*.h' 2>/dev/null)
CORE_TEST_SRCS := $(shell find $(CORE_DIR) -name '*_test.cpp' 2>/dev/null)
CORE_TEST_BINS := $(patsubst $(CORE_DIR)/%.cpp,$(BUILD_DIR)/core/%,$(CORE_TEST_SRCS))

MODEL_DIRS := $(shell find models -mindepth 1 -maxdepth 1 -type d 2>/dev/null)
MODEL_NAMES := $(notdir $(MODEL_DIRS))
MODEL_BINS := $(addprefix $(BUILD_DIR)/models/,$(addsuffix /llm-engine,$(MODEL_NAMES)))

all: $(MODEL_BINS)

# Every model folder is compiled into its own executable. There is no shared
# engine library: each folder contains its own main, loader, tokenizer,
# transformer, sampler and generation loop.
.SECONDEXPANSION:
$(BUILD_DIR)/models/%/llm-engine: $$(shell find models/$$* -name '*.cpp' -o -name '*.h' -o -name '*.hpp') $(CORE_SRCS) $(CORE_HDRS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -I$(CORE_DIR) -Imodels/$* $(filter %.cpp,$^) -o $@ $(LDFLAGS) $(LDLIBS)

$(BUILD_DIR)/core/%: $(CORE_DIR)/%.cpp $(CORE_SRCS) $(CORE_HDRS)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -I$(CORE_DIR) $(CORE_DIR)/$*.cpp $(CORE_SRCS) -o $@ $(LDFLAGS) $(LDLIBS)

test: $(CORE_TEST_BINS)
	@for bin in $(CORE_TEST_BINS); do echo "== $$bin"; $$bin || exit 1; done
	@for dir in $(MODEL_DIRS); do \
		if [ -f $$dir/Makefile ]; then $(MAKE) -C $$dir test; fi; \
	done

clean:
	rm -rf $(BUILD_DIR)
