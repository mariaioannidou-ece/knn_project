#include <stdio.h>
#include <stdlib.h>
#include <matio.h>//.mat arxeia
#include <pthread.h>//gia ta threads profanws
#include <cblas.h>//openblas gia tous pinakes
#include <math.h>
#include <sys/time.h>//για τον χρονο

// antallagh dekadikwn apostasewn mesw deiktwn
void swap_double(double *a, double *b) {
     double temp = *a; *a = *b; *b = temp;
    }

// gia antallagh akeraiwn deiktwn
void swap_int(int *a, int *b) { 
    int temp = *a; *a = *b; *b = temp;
 }

 //mikra left megala right apo pivot
int partition(double arr[], int idx[], int l, int r) {
    double pivot = arr[r];
    int i = l - 1;
    //comparison
    for (int j = l; j <= r - 1; j++) {
        if (arr[j] <= pivot) {
            i++;
            swap_double(&arr[i], &arr[j]);//swap numera kai idx
            swap_int(&idx[i], &idx[j]);
        }
    }
    swap_double(&arr[i + 1], &arr[r]);
    swap_int(&idx[i + 1], &idx[r]);
    return i + 1;//thesh pivot
} 
//briskei k mikroterous arithmous, kanoume anazhthsh
void quick_select(double arr[], int idx[], int l, int r, int k) {
    if (k > 0 && k <= r - l + 1) {
        int pos = partition(arr, idx, l, r);
        if (pos - l == k - 1) return;
        if (pos - l > k - 1) quick_select(arr, idx, l, pos - 1, k);
        else quick_select(arr, idx, pos + 1, r, k - pos + l - 1);
    }
}

// dedomena thread
typedef struct {
    int start_idx;//ksekinhma 
    int end_idx;//ws pou ftanei
    int n;//dataset size
    int d;//dimensions
    int k;//geitones
    double *data_C;//datatable
    double *C_squared;
    double *final_idx; //edw tha mpoun geitones
} ThreadData;

// kathe thread
void* compute_knn_block(void* arg) {
    ThreadData *data = (ThreadData*)arg;//struct vlepei
    //to diko tou block
    int num_points = data->end_idx - data->start_idx;
    //dd mnhmhs
    double *D_block = (double*)malloc(num_points * data->n * sizeof(double));

    // OpenBLAS  -2cqt
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans,
                num_points, data->n, data->d,
                -2.0, data->data_C + data->start_idx, data->n,//c worker
                data->data_C, data->n,//q dataset
                0.0, D_block, num_points);//d result

    // gia apostaseis k idx Quick-Select
    double *temp_dist = (double*)malloc(data->n * sizeof(double));
    int *temp_idx = (int*)malloc(data->n * sizeof(int));

    for (int i = 0; i < num_points; i++) {
        for (int j = 0; j < data->n; j++) {
            int global_i = data->start_idx + i;//apo thread sto oliko
            D_block[i + j * num_points] += data->C_squared[global_i] + data->C_squared[j];//prothiki tetragwnwn
            if (D_block[i + j * num_points] < 0.0) D_block[i + j * num_points] = 0.0;
            
            temp_dist[j] = D_block[i + j * num_points];
            temp_idx[j] = j; //swzw stous temp
        }

        //vriskw me qs, tous k+1 mikroterous afou 1 tha einai o eaytos tou me distance 0
        quick_select(temp_dist, temp_idx, 0, data->n - 1, data->k + 1);

        // apothikeyw tous k geitones(oxi ton 1o)
        int global_point = data->start_idx + i;
        for (int m = 1; m <= data->k; m++) {
            // +1 gia na tairiazei me indexing ths matlab
            data->final_idx[global_point + (m - 1) * data->n] = (double)(temp_idx[m] + 1); 
            if (i == 0 && data->start_idx == 0) {
                printf("Γείτονας %d του Σημείου 0: %d\n", m, temp_idx[m] + 1);
            }
        }
    }
    //free memory apo malloc
    free(temp_dist); free(temp_idx); free(D_block);
    return NULL;
}

int main() {
    printf("Εκκίνηση προγράμματος k-NN...\n");

    // read data apo matlab
    mat_t *matfp = Mat_Open("data.mat", MAT_ACC_RDONLY);
    if (!matfp) return EXIT_FAILURE;
//load vars
    matvar_t *var_n = Mat_VarRead(matfp, "n"); int n = (int)(*(double*)var_n->data);
    matvar_t *var_d = Mat_VarRead(matfp, "d"); int d = (int)(*(double*)var_d->data);
    matvar_t *var_k = Mat_VarRead(matfp, "k"); int k = (int)(*(double*)var_k->data);
    matvar_t *var_C = Mat_VarRead(matfp, "C"); double *data_C = (double*)var_C->data;
//krataw c
    Mat_VarFree(var_n); Mat_VarFree(var_d); Mat_VarFree(var_k);

    // ginetai edw mia fora gia na mh to ksanakanoun ta threads kathe fora
    double *C_squared = (double*)malloc(n * sizeof(double));
    for (int i = 0; i < n; i++) {
        double sum = 0.0;
        for (int j = 0; j < d; j++) sum += data_C[i + j * n] * data_C[i + j * n];
        C_squared[i] = sum;
    }

    // telikos pinakas n*k MATLAB
    double *final_idx = (double*)malloc(n * k * sizeof(double));

    // PTHREADS START
    int NUM_THREADS = 4; 
    pthread_t threads[NUM_THREADS];
    ThreadData thread_data_array[NUM_THREADS];
    int chunk_size = n / NUM_THREADS;// posa tha parei kathe thread

    struct timeval start, end;
    gettimeofday(&start, NULL); // enarksh timer

    printf("\nΠαράλληλος υπολογισμός με %d Pthreads...\n", NUM_THREADS);
    for (int t = 0; t < NUM_THREADS; t++) {
        thread_data_array[t].start_idx = t * chunk_size;// apo pou ksekinaei
        //to teleftaio pairnei oti pairisepsei an diairesh oxi exact
        thread_data_array[t].end_idx = (t == NUM_THREADS - 1) ? n : (t + 1) * chunk_size;
        thread_data_array[t].n = n; 
        thread_data_array[t].d = d; 
        thread_data_array[t].k = k;
        thread_data_array[t].data_C = data_C;
        thread_data_array[t].C_squared = C_squared;
        thread_data_array[t].final_idx = final_idx;
        //dhmhourgia thread ksekinane thn knn
        pthread_create(&threads[t], NULL, compute_knn_block, &thread_data_array[t]);
    }
//perimenoume threads
    for (int t = 0; t < NUM_THREADS; t++) pthread_join(threads[t], NULL);

    gettimeofday(&end, NULL); // stop timer
    double time_taken = (end.tv_sec - start.tv_sec) + (end.tv_usec - start.tv_usec) * 1e-6;
    printf("ΧΡΟΝΟΣ ΕΚΤΕΛΕΣΗΣ: %f δευτερόλεπτα\n", time_taken);

    // eggrafh .mat sto results_c.mat
    mat_t *matfp_out = Mat_CreateVer("results_c.mat", NULL, MAT_FT_MAT5);// ftiaxnw neo arxeio
    size_t dims[2] = {n, k};// n grammes k sthles

    matvar_t *out_var = Mat_VarCreate("idx_c", MAT_C_DOUBLE, MAT_T_DOUBLE, 2, dims, final_idx, 0);
    Mat_VarWrite(matfp_out, out_var, MAT_COMPRESSION_NONE);
    //eleftherwsh
    Mat_VarFree(out_var);
    Mat_Close(matfp_out);
    
    printf("\nΤα αποτελέσματα αποθηκεύτηκαν στο 'results_c.mat'!\n");

    free(C_squared); free(final_idx); Mat_VarFree(var_C); Mat_Close(matfp);
    return EXIT_SUCCESS;
}