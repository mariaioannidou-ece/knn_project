#include <stdio.h>
#include <stdlib.h>
#include <matio.h>
#include <pthread.h>
#include <cblas.h> // Η βιβλιοθήκη της OpenBLAS!
#include <math.h>  // Για μαθηματικές πράξεις
#include <sys/time.h> // Για τη μέτρηση του χρόνου

// Βοηθητική συνάρτηση για ανταλλαγή δεκαδικών (αποστάσεων)
void swap_double(double *a, double *b) {
    double temp = *a; *a = *b; *b = temp;
}

// Βοηθητική συνάρτηση για ανταλλαγή ακεραίων (δεικτών)
void swap_int(int *a, int *b) {
    int temp = *a; *a = *b; *b = temp;
}

// Διαχωρισμός του πίνακα (Η καρδιά του Quick-Select)
int partition(double arr[], int idx[], int l, int r) {
    double pivot = arr[r];
    int i = l - 1;
    for (int j = l; j <= r - 1; j++) {
        if (arr[j] <= pivot) {
            i++;
            swap_double(&arr[i], &arr[j]);
            swap_int(&idx[i], &idx[j]);
        }
    }
    swap_double(&arr[i + 1], &arr[r]);
    swap_int(&idx[i + 1], &idx[r]);
    return i + 1;
}

// Ο αλγόριθμος Quick-Select (βρίσκει τους k μικρότερους)
void quick_select(double arr[], int idx[], int l, int r, int k) {
    if (k > 0 && k <= r - l + 1) {
        int pos = partition(arr, idx, l, r);
        if (pos - l == k - 1) return;
        if (pos - l > k - 1) quick_select(arr, idx, l, pos - 1, k);
        else quick_select(arr, idx, pos + 1, r, k - pos + l - 1);
    }
}

// 1. Το "Κουτί" (Struct) με τις οδηγίες για τον κάθε εργάτη
typedef struct {
    int start_idx;     // Από ποιο σημείο ξεκινάει να υπολογίζει αυτός ο εργάτης
    int end_idx;       // Μέχρι ποιο σημείο φτάνει
    int n;             // Συνολικός αριθμός σημείων στο dataset
    int d;
    int k;             // Αριθμός διαστάσεων
    double *data_C;    // Ο πίνακας με όλα τα δεδομένα (Corpus)
    double *C_squared; // Ο πίνακας με τα τετράγωνα που φτιάξαμε
} ThreadData;

// 2. Η Δουλειά του Εργάτη (Η συνάρτηση του Thread)
void* compute_knn_block(void* arg) {
    // Ξεπακετάρουμε το "κουτί" με τις οδηγίες
    ThreadData *data = (ThreadData*)arg;
    int num_points = data->end_idx - data->start_idx; // Πόσα σημεία ανέλαβε
    
    printf("-> Εργάτης: Ξεκίνησα! Υπολογίζω αποστάσεις από το σημείο %d έως το %d...\n", data->start_idx, data->end_idx);

    // Α. Δεσμεύουμε μνήμη ΜΟΝΟ για τον υπο-πίνακα αποστάσεων (num_points x n)
    double *D_block = (double*)malloc(num_points * data->n * sizeof(double));

    // Β. Η ΜΑΓΕΙΑ ΤΗΣ OpenBLAS: Υπολογίζει το (-2 * C * Q^T) αστραπιαία!
    // (Εδώ το C είναι το μπλοκ μας, και το Q είναι όλο το dataset αφού C==Q)
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasTrans,
                num_points, data->n, data->d,
                -2.0,                                     // Πολλαπλασιάζουμε με -2
                data->data_C + data->start_idx, data->n,  // Το μπλοκ μας (Μέρος του C)
                data->data_C, data->n,                    // Όλο το Dataset (Το Q^T)
                0.0,
                D_block, num_points);                     // Πού θα αποθηκευτεί το αποτέλεσμα

    // Γ. Προσθέτουμε τα τετράγωνα D = C^2 - 2CQ^T + Q^2
    // Τα τετράγωνα προστίθενται element-wise
    for (int i = 0; i < num_points; i++) {
        for (int j = 0; j < data->n; j++) {
            int global_i = data->start_idx + i;
            // O πίνακας είναι Column-Major, άρα η θέση είναι: [i + j * num_points]
            D_block[i + j * num_points] += data->C_squared[global_i] + data->C_squared[j];
            
            // Διορθώνουμε τυχόν αρνητικά νούμερα λόγω μικρών σφαλμάτων στρογγυλοποίησης του υπολογιστή
            if (D_block[i + j * num_points] < 0.0) {
                D_block[i + j * num_points] = 0.0;
            }
        }
    }

    printf("-> Εργάτης: Τελείωσα τον υπολογισμό του πίνακα! (Βρήκα τις αποστάσεις)\n");
    
// Δ. Εύρεση των k κοντινότερων γειτόνων με Quick-Select
    double *temp_dist = (double*)malloc(data->n * sizeof(double));
    int *temp_idx = (int*)malloc(data->n * sizeof(int));

    for (int i = 0; i < num_points; i++) {
        // 1. Αντιγράφουμε τις αποστάσεις του σημείου 'i' σε έναν προσωρινό πίνακα
        for (int j = 0; j < data->n; j++) {
            temp_dist[j] = D_block[i + j * num_points];
            temp_idx[j] = j; // Αρχικοποιούμε τους δείκτες (0, 1, 2, ..., n-1)
        }

        // 2. Τρέχουμε Quick-Select
        // Ζητάμε k+1 γείτονες, γιατί ο πρώτος πιο κοντινός θα είναι ο ίδιος του ο εαυτός!
        quick_select(temp_dist, temp_idx, 0, data->n - 1, data->k + 1);

        // 3. ΕΚΠΛΗΞΗ! Ας τυπώσουμε τους γείτονες του 1ου σημείου του Dataset (Point 0)
        // για να συγκρίνεις τα αποτελέσματα με αυτά που έβγαλε το MATLAB!
        if (i == 0 && data->start_idx == 0) {
            printf("\n=== ΟΙ %d ΠΙΟ ΚΟΝΤΙΝΟΙ ΓΕΙΤΟΝΕΣ ΤΟΥ ΣΗΜΕΙΟΥ 0 ===\n", data->k);
            for(int m = 1; m <= data->k; m++) { // Ξεκινάμε από το 1 για να προσπεράσουμε τον εαυτό του
                printf("Γείτονας %d: Σημείο Νο. %d (Απόσταση: %f)\n", m, temp_idx[m], sqrt(temp_dist[m]));
            }
            printf("==================================================\n\n");
        }
    }

    free(temp_dist);
    free(temp_idx);

    // Ελευθερώνουμε τη μνήμη αυτού του μπλοκ όταν τελειώσουμε
    free(D_block);
    
    return NULL;
}


int main() {
    printf("Εκκίνηση προγράμματος k-NN...\n");

    // 1. Άνοιγμα του αρχείου .mat
    mat_t *matfp = Mat_Open("data.mat", MAT_ACC_RDONLY);
    if (matfp == NULL) {
        fprintf(stderr, "Σφάλμα: Δεν μπορώ να ανοίξω το αρχείο.\n");
        return EXIT_FAILURE;
    }

    // 2. Διάβασμα μεταβλητών n, d, k
    matvar_t *var_n = Mat_VarRead(matfp, "n");
    matvar_t *var_d = Mat_VarRead(matfp, "d");
    matvar_t *var_k = Mat_VarRead(matfp, "k");

    int n = (int)(*(double*)var_n->data);
    int d = (int)(*(double*)var_d->data);
    int k = (int)(*(double*)var_k->data);

    Mat_VarFree(var_n); Mat_VarFree(var_d); Mat_VarFree(var_k);

    // 3. Διάβασμα του πίνακα Δεδομένων (C)
    matvar_t *var_C = Mat_VarRead(matfp, "C");
    double *data_C = (double*)var_C->data;

    printf("Επιτυχής φόρτωση! Βρέθηκαν n=%d σημεία, με d=%d διαστάσεις. Ψάχνουμε k=%d γείτονες.\n", n, d, k);

    // 4. Υπολογισμός του C^2 (Άθροισμα τετραγώνων για κάθε σημείο)
    // Δημιουργούμε έναν πίνακα που θα κρατάει 1 αριθμό για κάθε σημείο
    double *C_squared = (double*)malloc(n * sizeof(double));
    
    // Προσοχή: Το MATLAB αποθηκεύει τους πίνακες ανά στήλη (Column-Major).
    // Αυτό σημαίνει ότι το στοιχείο (γραμμή i, στήλη j) βρίσκεται στη θέση [i + j*n]
    for (int i = 0; i < n; i++) {
        double sum = 0.0;
        for (int j = 0; j < d; j++) {
            double val = data_C[i + j * n]; // Παίρνουμε τη συντεταγμένη
            sum += val * val;               // Την υψώνουμε στο τετράγωνο
        }
        C_squared[i] = sum; // Αποθηκεύουμε το άθροισμα για το σημείο i
    }

    printf("Υπολογίστηκε επιτυχώς το C^2 για όλα τα σημεία!\n");

    // --- ΠΑΡΑΛΛΗΛΟΣ ΥΠΟΛΟΓΙΣΜΟΣ ΜΕ PTHREADS ---
    
    int NUM_THREADS = 4; // Πόσους εργάτες θέλουμε
    pthread_t threads[NUM_THREADS];               // Οι ταυτότητες των εργατών
    ThreadData thread_data_array[NUM_THREADS];    // Τα "κουτιά" με τις οδηγίες τους

    // Υπολογίζουμε πόσα σημεία θα πάρει ο κάθε εργάτης
    int chunk_size = n / NUM_THREADS; 

    printf("\nΞεκινάμε τον παράλληλο υπολογισμό με %d pthreads...\n", NUM_THREADS);

    struct timeval start, end;
    gettimeofday(&start, NULL); // Ξεκινάει το χρονόμετρο!

    // 1. Δημιουργία και εκκίνηση των threads
    for (int t = 0; t < NUM_THREADS; t++) {
        thread_data_array[t].start_idx = t * chunk_size;
        
        // Ο τελευταίος εργάτης παίρνει ό,τι περισσεύει (σε περίπτωση που το n δεν διαιρείται ακριβώς)
        if (t == NUM_THREADS - 1) {
            thread_data_array[t].end_idx = n;
        } else {
            thread_data_array[t].end_idx = (t + 1) * chunk_size;
        }
        
        // Δίνουμε και τα υπόλοιπα δεδομένα στο κουτί του εργάτη 't'
        thread_data_array[t].n = n;
        thread_data_array[t].d = d;
        thread_data_array[t].k = k;
        thread_data_array[t].data_C = data_C;
        thread_data_array[t].C_squared = C_squared;

        // Φτιάχνουμε τον εργάτη και του λέμε να ξεκινήσει τη συνάρτηση compute_knn_block!
        pthread_create(&threads[t], NULL, compute_knn_block, (void*)&thread_data_array[t]);
    }

    // 2. Αναμονή (Join) - Το κεντρικό πρόγραμμα περιμένει να τελειώσουν όλοι!
    for (int t = 0; t < NUM_THREADS; t++) {
        pthread_join(threads[t], NULL);
    }

    gettimeofday(&end, NULL); // Σταματάει το χρονόμετρο!
    
    // Υπολογισμός του χρόνου σε δευτερόλεπτα
    double time_taken = (end.tv_sec - start.tv_sec) * 1e6;
    time_taken = (time_taken + (end.tv_usec - start.tv_usec)) * 1e-6;
    printf("\nΧΡΟΝΟΣ ΕΚΤΕΛΕΣΗΣ (Pthreads): %f δευτερόλεπτα\n", time_taken);

    printf("\nΌλοι οι εργάτες τελείωσαν! Ο παράλληλος k-NN ολοκληρώθηκε με επιτυχία.\n");

    

    // --- Επόμενο βήμα: Η cblas_dgemm και τα pthreads! ---

    // 5. Καθαρισμός μνήμης
    free(C_squared);
    Mat_VarFree(var_C);
    Mat_Close(matfp);

    printf("Το πρόγραμμα τερμάτισε επιτυχώς.\n");
    return EXIT_SUCCESS;
}