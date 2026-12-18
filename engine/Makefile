UNAME_S := $(shell uname -s)

CXX := clang++
CXXFLAGS ?= -std=c++17 -O2 -g -Wall -Wextra -Wpedantic
LDFLAGS ?=
LDLIBS ?=

ifeq ($(UNAME_S),Darwin)
LDFLAGS += -framework Accelerate
endif

BUILD_DIR := build
MODEL_DIRS := $(shell find models -mindepth 1 -maxdepth 1 -type d 2>/dev/null)
MODEL_NAMES := $(notdir $(MODEL_DIRS))
MODEL_BINS := $(addprefix $(BUILD_DIR)/models/,$(addsuffix /llm-engine,$(MODEL_NAMES)))

all: $(MODEL_BINS)

# Every model folder is compiled into its own executable. There is no shared
# engine library: each folder contains its own main, loader, tokenizer,
# transformer, sampler and generation loop.
.SECONDEXPANSION:
$(BUILD_DIR)/models/%/llm-engine: $$(wildcard models/$$*/*.cpp) $$(wildcard models/$$*/*.h) $$(wildcard models/$$*/*.hpp)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -Imodels/$* $(filter %.cpp,$^) -o $@ $(LDFLAGS) $(LDLIBS)

test:
	@for dir in $(MODEL_DIRS); do \
		if [ -f $$dir/Makefile ]; then $(MAKE) -C $$dir test; fi; \
	done

clean:
	rm -rf $(BUILD_DIR)
