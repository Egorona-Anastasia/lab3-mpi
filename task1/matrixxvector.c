#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

void input_vec(int my_rank, int n, int *vec, int verbose) {
    if (my_rank == 0) {
        if (verbose) {
            printf("Вектор: ");
        }
        for (int i = 0; i < n; ++i) {
            vec[i] = rand() % 5;
            if (verbose) {
                printf("%d ", vec[i]);
            }
        }
        if (verbose) {
            printf("\n");
        }
    }
    MPI_Bcast(vec, n, MPI_INT, 0, MPI_COMM_WORLD);
}

void input_matrix(int my_rank, int r, int c, int *mat, int verbose) {
    if (my_rank == 0) {
        if (verbose) {
            printf("Матрица:\n");
        }
        for (int i = 0; i < r; ++i) {
            for (int j = 0; j < c; ++j) {
                mat[i * c + j] = rand() % 5;
                if (verbose) {
                    printf("%d ", mat[i * c + j]);
                }
            }
            if (verbose) {
                printf("\n");
            }
        }
    }
}

void print_vec(int my_rank, const char *name, int *v, int n) {
    if (my_rank == 0) {
        printf("%s: ", name);
        for (int i = 0; i < n; ++i) {
            printf("%d ", v[i]);
        }
        printf("\n");
    }
}

int checksum(int *v, int n) {
    int s = 0;
    for (int i = 0; i < n; ++i) {
        s += v[i];
    }
    return s;
}

void row_partition(int my_rank, int comm_sz, int r, int c, int *mat_root, int *vec, int *res_root) {
    if (r % comm_sz != 0) {
        if (my_rank == 0) {
            printf("Количество строк должно делиться на количество процессов.\n");
        }
        MPI_Finalize();
        exit(1);
    }

    int local_r = r / comm_sz;
    int *local_mat = calloc(local_r * c, sizeof(int));
    int *local_res = calloc(local_r, sizeof(int));

    if (my_rank == 0) {
        MPI_Scatter(mat_root, local_r * c, MPI_INT, local_mat, local_r * c, MPI_INT, 0, MPI_COMM_WORLD);
    } else {
        MPI_Scatter(NULL, local_r * c, MPI_INT, local_mat, local_r * c, MPI_INT, 0, MPI_COMM_WORLD);
    }

    for (int i = 0; i < local_r; ++i) {
        for (int j = 0; j < c; ++j) {
            local_res[i] += local_mat[i * c + j] * vec[j];
        }
    }

    if (my_rank == 0) {
        MPI_Gather(local_res, local_r, MPI_INT, res_root, local_r, MPI_INT, 0, MPI_COMM_WORLD);
    } else {
        MPI_Gather(local_res, local_r, MPI_INT, NULL, local_r, MPI_INT, 0, MPI_COMM_WORLD);
    }

    free(local_mat);
    free(local_res);
}

void col_partition(int my_rank, int comm_sz, int r, int c, int *mat_root, int *vec, int *res_root) {
    if (c % comm_sz != 0) {
        if (my_rank == 0) {
            printf("Количество столбцов должно делиться на количество процессов.\n");
        }
        MPI_Finalize();
        exit(1);
    }

    int local_c = c / comm_sz;
    int *local_mat = calloc(r * local_c, sizeof(int));
    int *partial = calloc(r, sizeof(int));

    if (my_rank == 0) {
        for (int i = 0; i < r; ++i) {
            for (int j = 0; j < local_c; ++j) {
                local_mat[i * local_c + j] = mat_root[i * c + j];
            }
        }
        MPI_Datatype col_type;
        MPI_Type_vector(r, local_c, c, MPI_INT, &col_type);
        MPI_Type_commit(&col_type);
        for (int p = 1; p < comm_sz; ++p) {
            MPI_Send(mat_root + p * local_c, 1, col_type, p, 0, MPI_COMM_WORLD);
        }
        MPI_Type_free(&col_type);
    } else {
        MPI_Recv(local_mat, r * local_c, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    for (int i = 0; i < r; ++i) {
        for (int j = 0; j < local_c; ++j) {
            partial[i] += local_mat[i * local_c + j] * vec[my_rank * local_c + j];
        }
    }

    if (my_rank == 0) {
        MPI_Reduce(partial, res_root, r, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    } else {
        MPI_Reduce(partial, NULL, r, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
    }

    free(local_mat);
    free(partial);
}

void block_partition(int my_rank, int comm_sz, int r, int c, int *mat_root, int *vec, int *res_root) {
    int p1 = -1;
    int p2 = -1;
    int start = (int)sqrt(comm_sz);
    for (int d = start; d >= 1; --d) {
        if (comm_sz % d != 0) {
            continue;
        }
        int a = d;
        int b = comm_sz / d;
        if (r % a == 0 && c % b == 0) {
            p1 = a;
            p2 = b;
            break;
        }
        if (r % b == 0 && c % a == 0) {
            p1 = b;
            p2 = a;
            break;
        }
    }
    if (p1 == -1) {
        if (my_rank == 0) {
            printf("Невозможно разбить матрицу на блоки для %d процессов.\n", comm_sz);
        }
        MPI_Finalize();
        exit(1);
    }

    int dims[2] = {p1, p2};
    int periods[2] = {0, 0};
    MPI_Comm cart_comm;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart_comm);

    int cart_rank;
    MPI_Comm_rank(cart_comm, &cart_rank);

    int coords[2];
    MPI_Cart_coords(cart_comm, cart_rank, 2, coords);
    int row_blk = coords[0];
    int col_blk = coords[1];

    int local_r = r / p1;
    int local_c = c / p2;

    int *local_mat = calloc(local_r * local_c, sizeof(int));
    int *partial = calloc(local_r, sizeof(int));

    if (cart_rank == 0) {
        MPI_Datatype block_type;
        MPI_Type_vector(local_r, local_c, c, MPI_INT, &block_type);
        MPI_Type_commit(&block_type);
        for (int p = 0; p < comm_sz; ++p) {
            int p_coords[2];
            MPI_Cart_coords(cart_comm, p, 2, p_coords);
            int pr = p_coords[0];
            int pc = p_coords[1];
            if (p == 0) {
                for (int i = 0; i < local_r; ++i) {
                    for (int j = 0; j < local_c; ++j) {
                        local_mat[i * local_c + j] = mat_root[i * c + j];
                    }
                }
            } else {
                MPI_Send(mat_root + pr * local_r * c + pc * local_c, 1, block_type, p, 0, cart_comm);
            }
        }
        MPI_Type_free(&block_type);
    } else {
        MPI_Recv(local_mat, local_r * local_c, MPI_INT, 0, 0, cart_comm, MPI_STATUS_IGNORE);
    }

    for (int i = 0; i < local_r; ++i) {
        for (int j = 0; j < local_c; ++j) {
            partial[i] += local_mat[i * local_c + j] * vec[col_blk * local_c + j];
        }
    }

    int remain_row[2] = {0, 1};
    MPI_Comm row_comm;
    MPI_Cart_sub(cart_comm, remain_row, &row_comm);

    int *row_res = calloc(local_r, sizeof(int));
    MPI_Reduce(partial, row_res, local_r, MPI_INT, MPI_SUM, 0, row_comm);

    int remain_col[2] = {1, 0};
    MPI_Comm col_comm;
    MPI_Cart_sub(cart_comm, remain_col, &col_comm);

    if (col_blk == 0) {
        if (row_blk == 0) {
            MPI_Gather(row_res, local_r, MPI_INT, res_root, local_r, MPI_INT, 0, col_comm);
        } else {
            MPI_Gather(row_res, local_r, MPI_INT, NULL, local_r, MPI_INT, 0, col_comm);
        }
    }

    MPI_Comm_free(&row_comm);
    MPI_Comm_free(&col_comm);
    MPI_Comm_free(&cart_comm);
    free(local_mat);
    free(partial);
    free(row_res);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int comm_sz, my_rank;
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);

    int mode = 0, verbose = 0;
    int r = 0, c = 0;
    int err = 0;

    if (my_rank == 0) {
        if (argc < 4) {
            err = 2;
        } else {
            if (strcmp(argv[1], "row") == 0) {
                mode = 1;
            } else if (strcmp(argv[1], "col") == 0) {
                mode = 2;
            } else if (strcmp(argv[1], "block") == 0) {
                mode = 3;
            } else if (strcmp(argv[1], "all") == 0) {
                mode = 0;
            } else {
                err = 1;
            }
            r = atoi(argv[2]);
            c = atoi(argv[3]);
            if (r <= 0 || c <= 0) {
                err = 3;
            }
            if (argc > 4) {
                verbose = 1;
            }
        }
    }

    MPI_Bcast(&err, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (err) {
        if (my_rank == 0) {
            if (err == 2) {
                printf("Пример входных данных: %s [Режим: row|col|block|all] r c [С выводом результата: verbose]\n", argv[0]);
            } else if (err == 1) {
                printf("Неизвестный режим: %s\n", argv[1]);
            } else {
                printf("Размеры матрицы должны быть положительными.\n");
            }
        }
        MPI_Finalize();
        return 1;
    }

    MPI_Bcast(&mode, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&r, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&c, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&verbose, 1, MPI_INT, 0, MPI_COMM_WORLD);

    int *vec = calloc(c, sizeof(int));
    input_vec(my_rank, c, vec, verbose);

    int *mat = NULL;
    if (my_rank == 0) {
        mat = calloc(r * c, sizeof(int));
    }
    input_matrix(my_rank, r, c, mat, verbose);

    int *res_row = NULL, *res_col = NULL, *res_block = NULL;
    if (my_rank == 0) {
        res_row = calloc(r, sizeof(int));
        res_col = calloc(r, sizeof(int));
        res_block = calloc(r, sizeof(int));
    }

    double t1, t2;
    if (mode == 0 || mode == 1) {
        MPI_Barrier(MPI_COMM_WORLD);
        t1 = MPI_Wtime();
        row_partition(my_rank, comm_sz, r, c, mat, vec, res_row);
        MPI_Barrier(MPI_COMM_WORLD);
        t2 = MPI_Wtime();
        if (my_rank == 0) {
            printf("Время по строкам: %.6f с\n", t2 - t1);
            if (verbose) {
                print_vec(0, "Результат по строкам", res_row, r);
            } else {
                printf("Контрольная сумма по строкам: %d\n", checksum(res_row, r));
            }
        }
    }

    if (mode == 0 || mode == 2) {
        MPI_Barrier(MPI_COMM_WORLD);
        t1 = MPI_Wtime();
        col_partition(my_rank, comm_sz, r, c, mat, vec, res_col);
        MPI_Barrier(MPI_COMM_WORLD);
        t2 = MPI_Wtime();
        if (my_rank == 0) {
            printf("Время по столбцам: %.6f с\n", t2 - t1);
            if (verbose) {
                print_vec(0, "Результат по столбцам", res_col, r);
            } else {
                printf("Контрольная сумма по столбцам: %d\n", checksum(res_col, r));
            }
        }
    }

    if (mode == 0 || mode == 3) {
        MPI_Barrier(MPI_COMM_WORLD);
        t1 = MPI_Wtime();
        block_partition(my_rank, comm_sz, r, c, mat, vec, res_block);
        MPI_Barrier(MPI_COMM_WORLD);
        t2 = MPI_Wtime();
        if (my_rank == 0) {
            printf("Время по блокам: %.6f с\n", t2 - t1);
            if (verbose) {
                print_vec(0, "Результат по блокам", res_block, r);
            } else {
                printf("Контрольная сумма по блокам: %d\n", checksum(res_block, r));
            }
        }
    }

    free(vec);
    if (my_rank == 0) {
        free(mat);
        free(res_row);
        free(res_col);
        free(res_block);
    }

    MPI_Finalize();
    return 0;
}