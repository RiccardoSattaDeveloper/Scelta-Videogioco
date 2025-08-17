from pandas import read_csv
from sklearn.tree import DecisionTreeClassifier

giocatori = read_csv('giocatori.csv') # Caricamento del dataset da file CSV

X = giocatori.drop(columns=['videogame']) # X = variabili indipendenti (input del modello): 'genere' e 'anni'
y = giocatori['videogame'] # y = variabile dipendente (output da predire): 'videogame'

modello = DecisionTreeClassifier() # Creazione di un classificatore ad albero decisionale

modello.fit(X.values, y.values) # Addestramento del modello sugli input (X) e i target (y)

previsione = modello.predict([[0, 28]]) # Predizione del genere di videogame preferito da un giocatore di genere 1 (maschio) di 28 anni

print(previsione) # Stampa delle previsioni