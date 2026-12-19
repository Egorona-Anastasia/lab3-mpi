CC      := mpicc
CFLAGS  := -O2 -Wall -Wextra -std=c11
LDFLAGS := -lm

.PHONY: all task2 clean

all: task2

task2: task2/cannon.c
	$(CC) $(CFLAGS) $^ -o task2/cannon $(LDFLAGS)

clean:
	rm -f task2/cannon task2/*.o