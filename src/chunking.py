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
        self.tree = ast.parse(self.original_txt)
        return self.tree

    def chunking(self, tree) -> None:

        for unit in tree.body:

            unit_size = self.get_unit_size(unit) #Calcula el tamaño de la unidad

    def chunking_old(self, tree: Union[ast.Module, ast.stmt]) -> None:
        chunk_size: int = 0
        chunk_first_index: int = 0 #Posicion del primer caracter que va en el chunk respecto a su archivo
        chunk_last_index: int = 0

        for unit in tree.body:

            unit_size = self.get_unit_size(unit) # last_char_unit - first_char_unit

            # Comprobar que el chunk esta vacio para ver desde donde comienza
            if chunk_size == 0:
                chunk_first_index = self.get_first_char_index(unit)
            print(f"\nUnit size: {unit_size}")

            print(f"{unit_size} > {self.chunk_size_limit}?") # Tamaño de la unidad MAS grande que el limite de tamaño?
            if unit_size > self.chunk_size_limit: # Tamaño de la unidad MAS grande que el limite de tamaño?
                if chunk_size > 0:
                    print("unidad siguiente + grande que el limite")
                    self.save_chunk(chunk_first_index, chunk_last_index) # Se guarda el chunk anterior
                    chunk_size = 0
                print(f"\nThe Unit is too big! ({unit_size} > {self.chunk_size_limit}) ")

                if hasattr(unit, "body"):
                    self.chunking(unit)
                else:
                    if not self.check_unit(unit):
                        raise ValueError("Chunking wrong formated")
                    chunk_last_index = self.get_first_char_index(unit)
                    print("split text: ")
                    while (chunk_last_index < self.get_last_char_index(unit)):
                        chunk_last_index += self.chunk_size_limit
                        print("creado \"subchunk\"")
                        if chunk_last_index > self.get_last_char_index(unit):
                            self.save_chunk(chunk_first_index, self.get_last_char_index(unit))
                        else:
                            self.save_chunk(chunk_first_index, chunk_last_index)
                            chunk_first_index = chunk_last_index

                    
            else:
                print(f"{self.get_last_char_index(unit) - chunk_first_index} > {self.chunk_size_limit}?")
                if (self.get_last_char_index(unit) - chunk_first_index) > self.chunk_size_limit:
                    # print(f"\nChunk is full ({chunk_size}/{self.chunk_size_limit}): {chunk_size} + {unit_size} [{self.get_last_char_index(unit) - chunk_first_index}]> {self.chunk_size_limit}")

                    if chunk_size > 0:
                        # print("la unidad no puede entrar en el chunk, se guarda el que esta ya")
                        self.save_chunk(chunk_first_index, chunk_last_index)
                        chunk_size = 0

                if chunk_size == 0:
                    chunk_first_index = self.get_first_char_index(unit) #Se deja el primer caracter del chunk como el primer caracter de la unidad que entraba
                chunk_last_index = self.get_last_char_index(unit)
                chunk_size = chunk_last_index - chunk_first_index
            # print(f"unit({unit_size}) ([{chunk_first_index}:{self.get_last_char_index(unit)}]({self.get_last_char_index(unit) - chunk_first_index}|{chunk_size}))")
        if chunk_size > 0:
            # print("guardado el resto")
            self.save_chunk(chunk_first_index, chunk_last_index)
    
    def get_unit_size(self, unit: Union[ast.Module, ast.stmt]) -> int:
        return self.get_last_char_index(unit) - self.get_first_char_index(unit)

    def check_unit(self, unit) -> bool:
        return (self.original_txt
                [self.get_first_char_index(unit)
                 :
                 self.get_last_char_index(unit)
                 ] == ast.get_source_segment(self.original_txt, unit))

    # region Indexs
    def get_first_char_index(self, unit: Union[ast.Module, ast.stmt]) -> int:
        """
        Devuelve la posicion en el archivo del primer caracter de la unidad
        """
        return self.start_offsets[unit.lineno - 1] + unit.col_offset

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

    def chunk_plane_text(self, )

    def save_chunk(self, first_index: int, last_index: int) -> None:
        print(f"Save Chunk[{len(self.chunks)}] ({last_index - first_index}/{self.chunk_size_limit})[{first_index}:{last_index}]")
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


class ChunkBuilder:
    def __init__(self):
        self.first_index: int = 0
        self.last_index: int = 0