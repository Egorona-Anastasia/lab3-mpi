#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int n; // размерность матрицы n на n 
int n_pad; // доп. обязательно кратная q (для ровненьких блоков)
int q; // сторона решетки q = sqrt(comm_sz)
int m; // один блок m = n_pad/q
int comm_sz;  // число процессов

// читаем n, проверяем что p = q^2, считаем n_pad и m
void InputDims(int my_rank, int *n_out)
{
    if (my_rank == 0)
    {
        printf("Enter_matrix_size_n: ");
        scanf("%d", n_out);
    }
    MPI_Bcast(n_out, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // проверка, что число процессов квадратное (нужно для решетки q на q)
    q = (int)round(sqrt((double)comm_sz));
    if (q * q != comm_sz)
    {
        if (my_rank == 0)
            printf("Error: number of processes must be a perfect square (q^2)!\n");
        MPI_Finalize();
        exit(1);
    }

    // достраиваем до границы, чтоб все блоки были m на m
    // n_pad = q * ceil(n/q)
    n_pad = ((*n_out + q - 1) / q) * q;
    m = n_pad / q;
}

// генерим матрицу на нулевом процессе + раскидываем блоки через MPI_Scatter
void InputMatrix(int my_rank, int *local_mat)
{
    int block_elems = m * m;
    int *packed = NULL;

    if (my_rank == 0)
    {
        packed = calloc(comm_sz * block_elems, sizeof(int));
        // упаковка блоков в порядке rank = i*q + j
        for (int bi = 0; bi < q; bi++)
        {
            for (int bj = 0; bj < q; bj++)
            {
                int rank = bi * q + bj;
                int *blk = packed + rank * block_elems;
                for (int r = 0; r < m; r++)
                {
                    for (int c = 0; c < m; c++)
                    {
                        int gr = bi * m + r;
                        int gc = bj * m + c;
                        // реализуем разницу в пределах исх. матрицы и за пределами (ранд или 0)
                        if (gr < n && gc < n)
                            blk[r * m + c] = rand() % 5;
                        else
                            blk[r * m + c] = 0;
                    }
                }
            }
        }
    }

    // раскидываем блоки по процессам
    MPI_Scatter(packed, block_elems, MPI_INT, local_mat, block_elems, MPI_INT, 0, MPI_COMM_WORLD);
    if (my_rank == 0)
        free(packed);
}

// начальный сдвиг блоков по Кэннону: 
// строка i матрицы A сдвигается влево на i,
// столбец j матрицы B сдвигается вверх на j
void CannonInitialShift(int *local_A, int *local_B, MPI_Comm comm_2d, int coords[2])
{
    int i = coords[0];
    int j = coords[1];
    int block_elems = m * m;
    int src_coords[2], dst_coords[2];
    int src_A, dst_A, src_B, dst_B;
    int *tmp_A = calloc(block_elems, sizeof(int));
    int *tmp_B = calloc(block_elems, sizeof(int));

    // матрица A: 
    // процесс (i,j) 
    // получает из (i, (j+i)%q)
    // отправляет в (i, (j-i+q)%q)
    src_coords[0] = i;
    src_coords[1] = (j + i) % q;
    dst_coords[0] = i;
    dst_coords[1] = (j - i + q) % q;

    MPI_Cart_rank(comm_2d, src_coords, &src_A);
    MPI_Cart_rank(comm_2d, dst_coords, &dst_A);
    MPI_Sendrecv(local_A, block_elems, MPI_INT, dst_A, 10, tmp_A, block_elems, MPI_INT, src_A, 10, comm_2d, MPI_STATUS_IGNORE);
    for (int k = 0; k < block_elems; k++)
        local_A[k] = tmp_A[k];

    // матрица B:
    // процесс (i,j)
    // получает из ((i+j)%q, j)
    // отправляет в ((i-j+q)%q, j)
    src_coords[0] = (i + j) % q;
    src_coords[1] = j;
    dst_coords[0] = (i - j + q) % q;
    dst_coords[1] = j;

    MPI_Cart_rank(comm_2d, src_coords, &src_B);
    MPI_Cart_rank(comm_2d, dst_coords, &dst_B);

    MPI_Sendrecv(local_B, block_elems, MPI_INT, dst_B, 20, tmp_B, block_elems, MPI_INT, src_B, 20, comm_2d, MPI_STATUS_IGNORE);
    for (int k = 0; k < block_elems; k++)
        local_B[k] = tmp_B[k];

    free(tmp_A);
    free(tmp_B);
}

// локал умножение блоков C += A * B
void BlockMatMulAcc(int *C, const int *A, const int *B)
{
    for (int i = 0; i < m; i++)
    {
        for (int k = 0; k < m; k++)
        {
            int aik = A[i * m + k];
            const int *B_row = B + k * m;
            int *C_row = C + i * m;
            for (int j = 0; j < m; j++)
                C_row[j] += aik * B_row[j];
        }
    }
}

// основной цикл Кэннона (q итераций типа "умножить -> сдвинуть A влево -> сдвинуть B вверх")
void CannonMultiply(int *local_C, int *local_A, int *local_B, MPI_Comm comm_2d)
{
    int block_elems = m * m;
    int src, dst;

    for (int step = 0; step < q; step++)
    {
        // накапливаем C += A * B
        BlockMatMulAcc(local_C, local_A, local_B);

        // сдвиги (на последнем шаге уже не нужны)
        if (step < q - 1)
        {
            // A (dim=1, disp=1)
            MPI_Cart_shift(comm_2d, 1, 1, &src, &dst);
            MPI_Sendrecv_replace(local_A, block_elems, MPI_INT, dst, 30, src, 30, comm_2d, MPI_STATUS_IGNORE);

            // B (dim=0, disp=1)
            MPI_Cart_shift(comm_2d, 0, 1, &src, &dst);
            MPI_Sendrecv_replace(local_B, block_elems, MPI_INT, dst, 40, src, 40, comm_2d, MPI_STATUS_IGNORE);
        }
    }
}

// собираем блоки C через MPI_Gather (на процессе 0)
void GatherAndPrint(int my_rank, const int *local_C)
{
    int block_elems = m * m;
    int *packed_C = NULL;

    if (my_rank == 0)
        packed_C = calloc(comm_sz * block_elems, sizeof(int));

    MPI_Gather(local_C, block_elems, MPI_INT, packed_C, block_elems, MPI_INT, 0, MPI_COMM_WORLD);

    if (my_rank == 0)
    {
        if (n <= 8)
        {
            // вспомогательный чек
            printf("Result_matrix_C (%d x %d):\n", n, n);
            for (int r = 0; r < n; r++)
            {
                for (int c = 0; c < n; c++)
                {
                    int bi = r / m;
                    int bj = c / m;
                    int lr = r % m;
                    int lc = c % m;
                    int rank = bi * q + bj;
                    printf("%d ", packed_C[rank * block_elems + lr * m + lc]);
                }
                printf("\n");
            }
        }
        else
        {
            // для больших n только контрольная сумма (чтобы код не выкинулся)
            long long checksum = 0;
            for (int bi = 0; bi < q; bi++)
            {
                for (int bj = 0; bj < q; bj++)
                {
                    int rank = bi * q + bj;
                    int *blk = packed_C + rank * block_elems;
                    for (int r = 0; r < m; r++)
                    {
                        int gr = bi * m + r;
                        if (gr >= n) continue;
                        for (int c = 0; c < m; c++)
                        {
                            int gc = bj * m + c;
                            if (gc >= n) continue;
                            checksum += blk[r * m + c];
                        }
                    }
                }
            }
            printf("Checksum_C = %lld\n", checksum);
        }
        free(packed_C);
    }
}

int main(int argc, char **argv)
{
    int my_rank;

    MPI_Init(&argc, &argv);
    MPI_Comm_size(MPI_COMM_WORLD, &comm_sz);
    MPI_Comm_rank(MPI_COMM_WORLD, &my_rank);

    // n можно передать аргументом
    if (argc > 1)
    {
        n = atoi(argv[1]);
        MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

        // та же проверка p = q^2
        q = (int)round(sqrt((double)comm_sz));
        if (q * q != comm_sz)
        {
            if (my_rank == 0)
                printf("Error: comm_sz must be q^2!\n");
            MPI_Finalize();
            return 1;
        }
        n_pad = ((n + q - 1) / q) * q;
        m = n_pad / q;
    }
    else
    {
        InputDims(my_rank, &n);
    }

    // 2д решетка q на q с периодичностью (нужна для циклических сдвигов)
    int dims[2] = {q, q};
    int periods[2] = {1, 1};
    MPI_Comm comm_2d;
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &comm_2d);

    int coords[2];
    MPI_Cart_coords(comm_2d, my_rank, 2, coords);

    int block_elems = m * m;
    int *local_A = calloc(block_elems, sizeof(int));
    int *local_B = calloc(block_elems, sizeof(int));
    int *local_C = calloc(block_elems, sizeof(int));

    // генерация и раздача исход. блоков
    InputMatrix(my_rank, local_A);
    InputMatrix(my_rank, local_B);

    // начальный сдвиг по Кэннону + замер
    double t_init_start = MPI_Wtime();
    CannonInitialShift(local_A, local_B, comm_2d, coords);
    double t_init_end = MPI_Wtime();

    // основной цикл умножения + замер
    MPI_Barrier(comm_2d);
    double t_comp_start = MPI_Wtime();
    CannonMultiply(local_C, local_A, local_B, comm_2d);
    double t_comp_end = MPI_Wtime();

    double local_init_time = t_init_end - t_init_start;
    double local_comp_time = t_comp_end - t_comp_start;
    double global_init_time = 0.0, global_comp_time = 0.0;

    // берем максимум по процессам - кто дольше работал, тот и определил время
    MPI_Reduce(&local_init_time, &global_init_time, 1, MPI_DOUBLE, MPI_MAX, 0, comm_2d);
    MPI_Reduce(&local_comp_time, &global_comp_time, 1, MPI_DOUBLE, MPI_MAX, 0, comm_2d);
    GatherAndPrint(my_rank, local_C);

    if (my_rank == 0)
    {
        double T_exp = global_init_time + global_comp_time;

        // теоретическая оценка по формуле из приложенного учебника:
        // T_p = q*(n^2/p * (2n/q - 1) + n^2/p)*tau + (2q+2)*(alpha + w*(n^2/p)/beta)
        double p = (double)comm_sz;
        double tau = 1e-9; // 1 нс на операцию
        double alpha = 1e-5; // латентность 10 мкс
        double w = sizeof(int); // 4 байта
        double beta = 1e8; // 100 МБ/с

        double T_model = q * ((n * n / p) * (2.0 * n / q - 1.0) + (n * n / p)) * tau + (2.0 * q + 2.0) * (alpha + w * (n * n / p) / beta);

        printf("\n_-_Cannon Algorithm Benchmark_-_\n");
        printf("n = %d, n_pad = %d, q = %d, p = %d, block = %d x %d\n", n, n_pad, q, comm_sz, m, m);
        printf("Init_shift_time = %.6f s\n", global_init_time);
        printf("Compute_time = %.6f s\n", global_comp_time);
        printf("Total_time_Tp = %.6f s\n", T_exp);
        printf("Theoretical_Tp = %.6f s (Eq. 7.16)\n", T_model);
    }
    free(local_A);
    free(local_B);
    free(local_C);
    MPI_Comm_free(&comm_2d);
    MPI_Finalize();
    return 0;
}