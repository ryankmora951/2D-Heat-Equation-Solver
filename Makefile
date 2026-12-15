ARCH ?= sm_120
NVCC = nvcc
CXX = g++
NVFLAGS = -O3 -std=c++17 -arch=$(ARCH) -Iinclude
CXXFLAGS = -O3 -std=c++17 -fopenmp -Wall -Iinclude

.PHONY: all clean

all: bin/hello

bin/hello: src/hello.cu include/cuda_check.h
	mkdir -p bin
	$(NVCC) $(NVFLAGS) src/hello.cu -o bin/hello

clean:
	rm -rf bin
