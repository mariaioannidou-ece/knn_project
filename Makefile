# Ορίζουμε τον compiler που θα χρησιμοποιήσουμε
CC = gcc

# Ορίζουμε το όνομα του τελικού προγράμματος
TARGET = knn_program

# Ορίζουμε τις βιβλιοθήκες που χρειαζόμαστε
LIBS = -lmatio -lopenblas -lpthread -lm

# Αυτός είναι ο βασικός κανόνας. Λέει: Για να φτιάξεις το TARGET, χρειάζεσαι το main.c
$(TARGET): main.c
	$(CC) main.c -o $(TARGET) $(LIBS) -O3

run: $(TARGET)
	./$(TARGET)
# Ένας κανόνας για να "καθαρίζουμε" τον φάκελο από τα παραγόμενα αρχεία
clean:
	rm -f $(TARGET)