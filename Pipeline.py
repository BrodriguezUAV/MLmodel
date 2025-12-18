# -*- coding: utf-8 -*-
"""
Created on Wed Dec 17 18:21:58 2025
NumPy y Pandas son bibliotecas fundamentales de Python para la ciencia de datos: 
    NumPy proporciona arrays multidimensionales eficientes y operaciones matemáticas 
    rápidas (su núcleo son los ndarray), mientras que Pandas se basa en NumPy para 
    ofrecer estructuras de datos como el DataFrame (tablas con etiquetas) y 
    herramientas avanzadas para manipulación, análisis y limpieza de datos 
    tabulares
@author: 51956
# X contiene todas las columnas excepto la última (features)
X = df.iloc[:,:-1].values  

# y contiene solo la última columna (target)
y = df.iloc[:,-1].values

"""

import numpy as np
import pandas as pd

training_data=pd.read_csv('storepurchasedata.csv')
training_data.describe()
"""Features"""
X=training_data.iloc[:,:-1].values 
"""Target - ultima columna"""
y=training_data.iloc[:,-1].values
"""Separando data entrenamiento 80% y data test 20%"""
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=0)

"""feature scale para que las variables "FEATURES" esten en el 
mismo rango"""
from sklearn.preprocessing import StandardScaler
sc=StandardScaler()
X_train=sc.fit_transform(X_train)
X_test=sc.transform(X_test)
"""StandardScaler distribuye la data de modo que el promedio 
es cero y las desviacion estandar es uno"""

"""Construir modelo clasificación, se usa KNN classifier"""
from sklearn.neighbors import KNeighborsClassifier
classifier=KNeighborsClassifier(n_neighbors=5,metric='minkowski',p=2)
"""Model Taining"""
classifier.fit(X_train,y_train)
"""prediccion"""
y_pred=classifier.predict(X_test)
"""probabilidad
Columna 1 [:,1]): Probabilidad de la clase positiva (1)
Columna 0 ([:,0]): Probabilidad de la clase negativa (0)"""
y_probabilidad=classifier.predict_proba(X_test)[:,1]
y_probabilidad2=classifier.predict_proba(X_test)[:,0]

"""MATRIX confusion"""
from sklearn.metrics import confusion_matrix
cm=confusion_matrix(y_test, y_pred)

from sklearn.metrics import accuracy_score
print(accuracy_score(y_test, y_pred))

from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))

"""nueva prediccion"""
n_pre=classifier.predict(sc.transform(np.array([[40,70000]])))
n_probabilidad2=classifier.predict_proba(sc.transform(np.array([[40,70000]])))[:,1]

"""Picking the model and standard scaler"""
"""wb el archivo esta abierto para escribir en modo binario"""
import pickle
model_file="clasificacion.pickle"
pickle.dump(classifier,open(model_file,'wb'))

scaler_file="sc.pickle"
pickle.dump(sc,open(scaler_file,'wb'))


