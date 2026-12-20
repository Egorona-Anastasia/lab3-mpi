#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define G 6.67430e-11
#define STEPS 1000

struct Point {
    double mass;
    double x, y, z;
    double vx, vy, vz;
};

struct Force {
    double x, y, z;
};

void calculate_forces(int my_rank, int comm_sz, int n, struct Point* points, struct Force* local_forces) {
    int start = my_rank * n / comm_sz;
    int end = (my_rank + 1) * n / comm_sz;

    for (int i = start; i < end; ++i) {
        for (int j = i + 1; j < n; ++j) {
            double dx = points[j].x - points[i].x;
            double dy = points[j].y - points[i].y;
            double dz = points[j].z - points[i].z;
            double r2 = dx * dx + dy * dy + dz * dz;

            if (r2 == 0.0) {
                continue;
            }

            double r = sqrt(r2);
            double k = G * points[i].mass * points[j].mass / (r2 * r);

            double fx = k * dx;
            double fy = k * dy;
            double fz = k * dz;

            local_forces[i].x += fx;
            local_forces[i].y += fy;
            local_forces[i].z += fz;

            local_forces[j].x -= fx;
            local_forces[j].y -= fy;
            local_forces[j].z -= fz;
        }
    }
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int comm_sz;
    int my_rank;
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);

    if (argc != 3 && argc != 4) {
        if (my_rank == 0) {
            printf("Неверное количество аргументов.\n");
        }
        MPI_Finalize();
        return 1;
    }

    char* endptr;
    double tend = strtod(argv[1], &endptr);

    if (endptr == argv[1] || *endptr != '\0' || tend <= 0.0) {
        if (my_rank == 0) {
            printf("Конечное время должно быть положительным числом.\n");
        }
        MPI_Finalize();
        return 1;
    }

    int err = 0;
    int n = 0;
    struct Point* points = NULL;

    if (my_rank == 0) {
        FILE* in = fopen(argv[2], "r");

        if (in == NULL) {
            perror("Ошибка открытия входного файла");
            err = 1;
        } else {
            if (fscanf(in, "%d", &n) != 1 || n <= 0) {
                printf("Неверное количество точек.\n");
                fclose(in);
                err = 1;
            } else {
                points = malloc((size_t)n * sizeof(struct Point));
                for (int i = 0; i < n; ++i) {
                    struct Point* p = &points[i];
                    if (fscanf(in, "%lf %lf %lf %lf %lf %lf %lf",
                               &p->mass, &p->x, &p->y, &p->z,
                               &p->vx, &p->vy, &p->vz) != 7 || p->mass <= 0.0) {
                        printf("Неверные данные точки %d.\n", i + 1);
                        fclose(in);
                        free(points);
                        points = NULL;
                        err = 1;
                        break;
                    }
                }
                if (!err) {
                    fclose(in);
                }
            }
        }
    }

    MPI_Bcast(&err, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (err) {
        MPI_Finalize();
        return 1;
    }

    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (my_rank != 0) {
        points = malloc((size_t)n * sizeof(struct Point));
    }

    MPI_Datatype point_type;
    MPI_Type_contiguous(7, MPI_DOUBLE, &point_type);
    MPI_Type_commit(&point_type);

    MPI_Bcast(points, n, point_type, 0, MPI_COMM_WORLD);

    struct Force* local_forces = calloc((size_t)n, sizeof(struct Force));
    struct Force* forces = calloc((size_t)n, sizeof(struct Force));

    FILE* out = NULL;
    if (my_rank == 0) {
        out = fopen("n_points.csv", "w");

        if (out == NULL) {
            perror("Ошибка открытия выходного файла");
            MPI_Finalize();
            return 1;
        }

        fprintf(out, "t");
        for (int i = 0; i < n; ++i) {
            fprintf(out, ",x%d,y%d", i + 1, i + 1);
        }
        fprintf(out, "\n");
        fprintf(out, "%.10e", 0.0);
        for (int i = 0; i < n; ++i) {
            fprintf(out, ",%.10e,%.10e", points[i].x, points[i].y);
        }
        fprintf(out, "\n");
    }

    double dt = tend / STEPS;
    double total_time = 0.0;
    double t1 = 0.0;
    double t2 = 0.0;

    for (int step = 1; step <= STEPS; ++step) {
        if (my_rank == 0) {
            t1 = MPI_Wtime();
        }

        for (int i = 0; i < n; ++i) {
            local_forces[i].x = 0.0;
            local_forces[i].y = 0.0;
            local_forces[i].z = 0.0;
        }

        calculate_forces(my_rank, comm_sz, n, points, local_forces);

        MPI_Allreduce(local_forces, forces, n * 3, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

        for (int i = 0; i < n; ++i) {
            points[i].x += points[i].vx * dt;
            points[i].y += points[i].vy * dt;
            points[i].z += points[i].vz * dt;

            points[i].vx += forces[i].x / points[i].mass * dt;
            points[i].vy += forces[i].y / points[i].mass * dt;
            points[i].vz += forces[i].z / points[i].mass * dt;
        }

        if (my_rank == 0) {
            t2 = MPI_Wtime();
            total_time += t2 - t1;

            fprintf(out, "%.10e", step * dt);
            for (int i = 0; i < n; ++i) {
                fprintf(out, ",%.10e,%.10e", points[i].x, points[i].y);
            }
            fprintf(out, "\n");
        }
    }

    if (my_rank == 0) {
        printf("Время вычислений: %.6f секунд\n", total_time);
        fclose(out);
    }

    MPI_Type_free(&point_type);
    free(points);
    free(local_forces);
    free(forces);

    MPI_Finalize();
    return 0;
}