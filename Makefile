APP := chessmaster
CXX := clang++

SRC_DIR := src
INC_DIR := include
BUILD_DIR := build

SRCS := $(wildcard $(SRC_DIR)/*.cpp)
OBJS := $(patsubst $(SRC_DIR)/%.cpp,$(BUILD_DIR)/%.o,$(SRCS))

CXXFLAGS := -std=c++20 -Wall -Wextra -Wpedantic -arch arm64 -I$(INC_DIR)
LDFLAGS := -arch arm64

SFML_CFLAGS := $(shell pkg-config --cflags sfml-graphics sfml-window sfml-system 2>/dev/null)
SFML_LIBS := $(shell pkg-config --libs sfml-graphics sfml-window sfml-system 2>/dev/null)

ifeq ($(strip $(SFML_LIBS)),)
SFML_SEARCH_PREFIX := $(strip $(shell \
for d in \
  "$(shell brew --prefix sfml 2>/dev/null)" \
  "$(shell brew --prefix sfml@2 2>/dev/null)" \
  /opt/homebrew \
  /usr/local; do \
  if [ -f "$$d/include/SFML/Graphics.hpp" ]; then \
    echo "$$d"; \
    break; \
  fi; \
done))

ifeq ($(strip $(SFML_SEARCH_PREFIX)),)
$(error SFML not found. Install with: brew install sfml pkg-config)
endif

SFML_CFLAGS := -I$(SFML_SEARCH_PREFIX)/include
SFML_LIBS := -L$(SFML_SEARCH_PREFIX)/lib -lsfml-graphics -lsfml-window -lsfml-system
endif

CXXFLAGS += $(SFML_CFLAGS)
LDLIBS := $(SFML_LIBS)

.PHONY: all debug release run clean

all: debug

debug: CXXFLAGS += -O0 -g3

debug: $(APP)

release: CXXFLAGS += -O3 -DNDEBUG
release: $(APP)

$(APP): $(OBJS)
	$(CXX) $(LDFLAGS) $^ -o $@ $(LDLIBS)

$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

run: debug
	./$(APP)

clean:
	rm -rf $(BUILD_DIR) $(APP)
