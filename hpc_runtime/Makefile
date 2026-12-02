CXX       ?= g++
MPICXX    ?= mpicxx
USE_MPI   ?= 0

ROOT_DIR  := $(abspath ..)
BUILD_DIR ?= $(ROOT_DIR)/build/hpc_rt

CXXFLAGS  := -std=c++17 -O3 -march=native -fopenmp -Wall -Wextra -fPIC \
             -Iinclude -I$(ROOT_DIR)/include
LDFLAGS   := -fopenmp -lrt -lpthread

ifeq ($(USE_MPI),1)
  COMPILER := $(MPICXX)
  CXXFLAGS += -DHPC_RT_USE_MPI
else
  COMPILER := $(CXX)
endif

LIB_RECON_OBJ := $(BUILD_DIR)/mp_reconstruct.o
LIB_RT_SO     := $(BUILD_DIR)/libhpc_rt.so
BIN_AGENT     := $(BUILD_DIR)/hpc-rt-agent
BIN_DEMO_NODE := $(BUILD_DIR)/mpi_cgfdm_rt_node

.PHONY: all clean

all: $(LIB_RT_SO) $(BIN_AGENT) $(BIN_DEMO_NODE)

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(LIB_RECON_OBJ): $(ROOT_DIR)/src/reconstruct/mp_reconstruct.cpp $(ROOT_DIR)/include/mp_reconstruct.hpp $(ROOT_DIR)/include/mp_types.hpp | $(BUILD_DIR)
	$(CXX) -std=c++17 -O3 -fopenmp -fPIC -Wall -Wextra -I$(ROOT_DIR)/include -c $< -o $@

$(LIB_RT_SO): src/libhpc_rt.cpp $(LIB_RECON_OBJ) include/hpc_rt.h include/hpc_rt_shm.h include/hpc_rt_hal.h | $(BUILD_DIR)
	$(COMPILER) $(CXXFLAGS) -shared src/libhpc_rt.cpp $(LIB_RECON_OBJ) -o $@ $(LDFLAGS)

$(BIN_AGENT): src/hpc_rt_agent.cpp include/hpc_rt_shm.h | $(BUILD_DIR)
	$(CXX) -std=c++17 -O3 -Wall -Wextra -Iinclude src/hpc_rt_agent.cpp -o $@ -lrt -lpthread

$(BIN_DEMO_NODE): $(ROOT_DIR)/benchmarks/agentic_rt_demo/mpi_cgfdm_rt_node.cpp $(LIB_RT_SO) include/hpc_rt.h | $(BUILD_DIR)
	$(COMPILER) $(CXXFLAGS) $< -L$(BUILD_DIR) -Wl,-rpath,$(BUILD_DIR) -lhpc_rt -o $@ $(LDFLAGS)

clean:
	rm -rf $(BUILD_DIR)
