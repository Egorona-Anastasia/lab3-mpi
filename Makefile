CC      := mpicc
CFLAGS  := -O2 -Wall -Wextra -std=c11
LDFLAGS := -lm

.PHONY: all run run_matrix run_npoints task2 clean

all: task1/matrixxvector task2/cannon task3/n_points

task1/matrixxvector: task1/matrixxvector.c
	$(CC) $(CFLAGS) $^ -o task1/matrixxvector $(LDFLAGS)

task2/cannon: task2/cannon.c
	$(CC) $(CFLAGS) $^ -o task2/cannon $(LDFLAGS)

task3/n_points: task3/n_points.c
	$(CC) $(CFLAGS) $^ -o task3/n_points $(LDFLAGS)

run: run_matrix run_cannon run_npoints

run_matrix: task1/matrixxvector
	mpiexec -n 4 ./task1/matrixxvector all 512 512

run_cannon: task2/cannon
	mpiexec -n 4 ./task2/cannon

run_npoints: task3/n_points
	mpiexec -n 4 ./task3/n_points 1.0 task3/input.txt

clean:
	rm -f task1/matrixxvector task2/cannon task3/n_points task1/*.o task2/*.o task3/*.o