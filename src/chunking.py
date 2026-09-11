import ast
import sys
from typing import Union, List, Tuple
from .data_models import MinimalSource


class PythonChunker:
    def __init__(self, txt: str, path: str,
                 chunk_size_limit: int = 2000):
        self.original_txt = txt
        self.path: str = path

        # Guarda el index del comienzo de la linea para luego con ast
        # sumar el lineno
        self.start_offsets: List[int] = [0]

        self.chunk_size_limit: int = chunk_size_limit
        self.chunks: List[MinimalSource] = []

    def parse(self) -> ast.Module:
        self.calculate_file_start_offsets()
        tree = ast.parse(self.original_txt)
        return tree
    
    def chunking(self, tree: Union[ast.Module, ast.stmt], stop: bool = False) -> None:
        chunk_size: int = 0
        first_index = 0 #Posicion del primer caracter que va en el chunk respecto a su archivo
        last_index = 0

        for unit in tree.body:

            unit_size = self.get_unit_size(unit) # Tamaño de caracteres de la unidad

            if unit_size > self.chunk_size_limit: # Tamaño de la unidad MAS grande que el limite de tamaño?
                if chunk_size > 0:
                    self.save_chunk(first_index, last_index)
                    chunk_size = 0
                print(f"\nThe Unit is too big! ({unit_size} > {self.chunk_size_limit}) ")

                if hasattr(unit, "body"):
                    if stop:                    #QUITAR
                        self.module_info(unit)  #QUITAR
                        sys.exit()              #QUITAR
                    self.chunking(unit) # Se deberia de hacer una recursividad para dividir por los hijos?
                else:
                    print(self.original_txt[self.get_first_char_index(unit):self.get_first_char_index(unit) + 20],"...")
                    if not self.check_unit(unit, first_index, last_index):
                        raise ValueError("Chunking wrong formated")
                    
                    
                    # Aqui va la logica de corte de texto
            else:
                if chunk_size + unit_size > self.chunk_size_limit: # Hay hueco en el chunk?
                    print(f"\nChunk is full: {chunk_size} + {unit_size}"
                          f" ({chunk_size + unit_size}) > {self.chunk_size_limit}")
                    if chunk_size > 0:
                        self.save_chunk(first_index, last_index)
                        chunk_size = 0
                if chunk_size == 0:
                    first_index = self.get_first_char_index(unit)
                last_index = self.get_last_char_index(unit) # Actualizamos el final del chunk con el final de la ultima unit que se podia añadir
                chunk_size += unit_size
            if stop:                      #QUITAR
                self.module_info(unit)    #QUITAR
                sys.exit()                #QUITAR
        if chunk_size > 0:
            self.save_chunk(first_index, last_index)
                
    
    def get_unit_size(self, unit: Union[ast.Module, ast.stmt]) -> int:
        txt: str = ast.get_source_segment(self.original_txt, unit)
        return len(txt)

    def check_unit(self, unit, first: int, last: int) -> bool:
        return (self.original_txt
                [self.get_first_char_index(unit)
                 :
                 self.get_first_char_index(unit)
                 ] == ast.get_source_segment(self.original_txt,unit))

    # region Indexs
    def get_first_char_index(self, unit: Union[ast.Module, ast.stmt]) -> int:
        """
        Devuelve la posicion en el archivo del primer caracter de la unidad
        """
        return self.start_offsets[unit.lineno -1] + unit.col_offset

    def get_last_char_index(self, unit: Union[ast.Module, ast.stmt]) -> int:
        """
        Devuelve la posicion en el archivo del ultimo caracter de la unidad
        """
        return self.start_offsets[unit.end_lineno - 1] + unit.end_col_offset

    def get_unit_indexs(self, unit: Union[ast.Module, ast.stmt]) -> Tuple[int, int]:
            """
            Devuelve el start_index y end_index (respecto al archivo) de la unidad
            """
            return (self.get_first_char_index(unit),
                    self.get_last_char_index(unit))
    #endregion

    def save_chunk(self, first_index: int, last_index: int) -> None:
        self.chunks.append(MinimalSource(file_path=self.path,
                                         first_character_index=first_index,
                                         last_character_index=last_index))


    def calculate_file_start_offsets(self) -> None:
        """
        Recorre todo el archivo y calcula la pos del primer caracter por linea
        """
        lines = self.original_txt.splitlines()
        for line in lines:
            self.start_offsets.append(self.start_offsets[-1] + len(line) + 1)

            

    def module_info(self, unit: Union[ast.Module, ast.stmt]) -> None:
        print("===",str(type(unit))[12:-2], "===")
        print("size: ", self.get_unit_size(unit))
        print(f"ln: {unit.lineno},Col {unit.col_offset + 1}")
        print(f"ln: {unit.end_lineno},Col {unit.end_col_offset + 1}\n")

    def generate_chunk_files(self) -> None:
        for i, chunk in enumerate(self.chunks):
            file = f"chunk_test/chunk_{i}.txt"
            with open(file, "w") as f:
                txt = self.original_txt[chunk.first_character_index:chunk.last_character_index]
                f.write(txt)



