import sys
import os

def calcular_promedio(lista):
    total = sum(lista)
    return total / len(lista)

class Procesador:
    def __init__(self, datos):
        self.datos = datos

    def procesar(self):
        resultado = []
        for item in self.datos:
            resultado.append(item * 2)
        return resultado

def dividir(a, b):
    return a / b

print(dividir(10, 0))