NVCC = nvcc
ARCH = -arch=sm_75
OPTIM = -O2

all: matrix_mul

matrix_mul: matrix_mul.cu
	$(NVCC) $(ARCH) $(OPTIM) -o matrix_mul matrix_mul.cu

run: matrix_mul
	./matrix_mul 1024

profile: matrix_mul
	nvprof ./matrix_mul 1024

clean:
	rm -f matrix_mul *.o

.PHONY: all run profile clean
