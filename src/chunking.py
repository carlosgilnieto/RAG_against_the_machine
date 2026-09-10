import ast
from typing import Optional, List, Tuple
from .data_models import MinimalSource


class PythonChunker:
    def __init__(self, txt: str, path: str,
                 chunk_size_limit: int = 2000):
        self.original_txt = txt
        self.path: str = path
        self.tree: Optional[ast.Module] = None

        self.start_offsets: List[int] = [0]

        # Guarda el index del comienzo de la linea para luego con ast
        # sumar el lineno
        self.size_limit: int = chunk_size_limit
        self.chunks: List[MinimalSource] = []

    def parse(self) -> ast.Module:
        self.calculate_file_start_offsets()
        self.tree = ast.parse(self.original_txt)
        return self.tree

    def chunking(self):
        chunk_size = 0
        first_index = 0
        last_index = 0
        for unit in self.tree.body:
            # self.module_info(unit)
            size = self.get_unit_size(unit) # Da el tamaño de la unidad
            if size <= self.size_limit - chunk_size: # Comprueba si esa unidad se puede meter en un chunk
                if chunk_size == 0:
                    start, _ = self.get_character_index(unit)
                    first_index = start #Se actualiza el primer caracter con la primera unidad

                chunk_size += size # Añade el tamaño de la unidad a lo que lleva el chunk
                print(f"{chunk_size}/{self.size_limit}")

            else:
                last_index = first_index + size
                self.chunks.append(MinimalSource(file_path=self.path,
                                                 first_character_index=first_index,
                                                 last_character_index=last_index))
                if size < self.size_limit:
                    chunk_size = 0
                    if chunk_size == 0:
                        start, _ = self.get_character_index(unit)
                        first_index = start #Se actualiza el primer caracter con la primera unidad
    
                    chunk_size += size # Añade el tamaño de la unidad a lo que lleva el chunk
                    print(f"{chunk_size}/{self.size_limit}")
                else:
                    print(f"Too big for the chunk {size}")
                # print(self.original_txt[first_index:last_index] == ast.get_source_segment(self.original_txt, unit))
    
    def get_unit_size(self, unit: ast.Module) -> int:
        txt: str = ast.get_source_segment(self.original_txt, unit)
        return len(txt)

    def get_character_index(self, unit: ast.Module) -> Tuple[int, int]:
            """
            Devuelve el start_index y end_index (respecto al archivo) de la unidad
            """
            start_col = self.start_offsets[unit.lineno -1]
            end_col = self.start_offsets[unit.end_lineno - 1] + unit.end_col_offset
            return (start_col, end_col)

    def new_chunk(self, unit: ast.Module):
        """Devuelve el index del primer caracter del numero chunk"""
        start, _ = self.get_character_index(unit)
        return start


    def calculate_file_start_offsets(self):
        """
        Recorre todo el archivo y calcula la pos del primer caracter por linea
        """
        lines = self.original_txt.splitlines()
        for line in lines:
            self.start_offsets.append(self.start_offsets[-1] + len(line) + 1)

            

    def module_info(self, unit: ast.Module) -> None:
        print("\n===",str(type(unit))[12:-2], "===")
        print("size: ", self.get_unit_size(unit))
        print(f"ln: {unit.lineno},Col {unit.col_offset + 1}")
        print(f"ln: {unit.end_lineno},Col {unit.end_col_offset + 1}")


