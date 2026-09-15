import ast
from re import Match, compile, match

from typing import Union, List, Optional, Tuple
from .data_models import MinimalSource

from abc import ABC, abstractmethod


class Chunker(ABC):
    def __init__(self, txt: str, path: str,
                 chunk_size_limit: int = 2000):
        self.chunks: List[MinimalSource] = []
        self.original_txt: str = txt
        self.path: str = path
        self.chunk_size_limit = chunk_size_limit
        self.start_offsets: List[int] = [0]
        ...

    @abstractmethod
    def chunk(self) -> List[MinimalSource]:
        """
        self.chunks = [...]  # calculas y asignas aquí dentro
        return self.chunks
        """
        ...

    def generate_chunk_files(self, chunks: List[MinimalSource]) -> None: # DEBUG
        for i, chunk in enumerate(chunks):
            file = f"chunk_test/chunk_{i}.txt"
            with open(file, "w") as f:
                txt = self.original_txt[chunk.first_character_index:
                                        chunk.last_character_index]
                f.write(txt)

    def calculate_file_start_offsets(self) -> List[int]:
        """
        Recorre todo el archivo y calcula la pos del primer caracter por linea
        """
        offsets: List[int] = [0]

        lines = self.original_txt.splitlines()
        for line in lines:
            offsets.append(offsets[-1] + len(line) + 1)
        self.start_offsets = offsets
        return self.start_offsets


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

    def chunking(self, tree: ast.Module) -> None:

        builder = ChunkBuilder(self.chunk_size_limit)

        for unit in tree.body:
            if builder.exceeds_limit(self.get_unit_size(unit)): # Si la unidad es más grande que el limite de chunk
                if builder.get_size() > 0:
                    self.save_chunk(builder)
                builder = ChunkBuilder(self.chunk_size_limit)

                if hasattr(unit, "body"):
                    #recursividad
                    self.chunking(unit)
                else:
                    #bucle para dividir por el limite de chunk
                    self.chunking_by_lenght(unit)

            else:
                if not builder.will_fit(self.get_last_char_index(unit)): # Si la unidad NO tiene espacio en el chunk
                    if builder.get_size() > 0:
                        self.save_chunk(builder)
                    builder = ChunkBuilder(self.chunk_size_limit)

                builder.add_unit(self.get_first_char_index(unit),
                                 self.get_last_char_index(unit))
        if builder.get_size() > 0:
            self.save_chunk(builder)

    def chunking_by_lenght(self, unit: ast.Module) -> None:
        last_index = self.get_last_char_index(unit)
        first_index = self.get_first_char_index(unit)
        limit_index = first_index

        while (limit_index < last_index):
            limit_index += self.chunk_size_limit
            builder = ChunkBuilder(self.chunk_size_limit)
            builder.add_unit(first_index, min(limit_index, last_index))
            self.save_chunk(builder)
            first_index = limit_index

    def check_unit(self, unit) -> bool:
        return (self.original_txt
                [self.get_first_char_index(unit)
                 :
                 self.get_last_char_index(unit)
                 ] == ast.get_source_segment(self.original_txt, unit))

    # region Indexs
    def get_unit_size(self, unit: Union[ast.Module, ast.stmt]) -> int:
        """Calcula el tamaño de la unidad"""
        return self.get_last_char_index(unit) - self.get_first_char_index(unit)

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
    #endregion

    def save_chunk(self, builder: 'ChunkBuilder') -> None:
        """Crea un MinimalSource"""
        first_index = builder.first_index
        last_index = builder.last_index
        print(f"Save Chunk[{len(self.chunks)}] ({last_index - first_index}/{self.chunk_size_limit})[{first_index}:{last_index}]")
        self.chunks.append(builder.to_minimal_source(self.path))

    def calculate_file_start_offsets(self) -> None:
        """
        Recorre todo el archivo y calcula la pos del primer caracter por linea
        """
        lines = self.original_txt.splitlines()
        for line in lines:
            self.start_offsets.append(self.start_offsets[-1] + len(line) + 1)

    def generate_chunk_files(self) -> None: # DEBUG
        for i, chunk in enumerate(self.chunks):
            file = f"chunk_test/chunk_{i}.txt"
            with open(file, "w") as f:
                txt = self.original_txt[chunk.first_character_index:chunk.last_character_index]
                f.write(txt)

    def module_info(self, unit: Union[ast.Module, ast.stmt]) -> None: # DEBUG
        print("===",str(type(unit))[12:-2], "===")
        print("size: ", self.get_unit_size(unit))
        print(f"ln: {unit.lineno},Col {unit.col_offset + 1}")
        print(f"ln: {unit.end_lineno},Col {unit.end_col_offset + 1}\n")


class ChunkBuilder:
    def __init__(self, size_limit: int):

        self.first_index: Optional[int] = None
        self.last_index: Optional[int] = None

        self.size_limit = size_limit

    def add_unit(self, start: int, last: int) -> None:
        """
        Añade una unidad al chunk
        """
        if self.first_index is None:
            self.first_index = start
        self.last_index = last

    def get_size(self) -> int:
        if self.first_index is None or self.last_index is None:
            return 0
        return self.last_index - self.first_index

    def to_minimal_source(self, path: str) -> MinimalSource:
        if self.first_index is None or self.last_index is None:
            raise ValueError("Error getting indexs of unit")
        return MinimalSource(file_path=path,
                             first_character_index=self.first_index,
                             last_character_index=self.last_index)

#region Limits
    def exceeds_limit(self, unit_size: int) -> bool:
        """
        Comprueba si el tamaño de la unidad es mayor que limite de chunk
        """
        return unit_size > self.size_limit

    def will_fit(self, last_index: int) -> bool:
        """
        Comprueba si hay hueco para la unidad en el chunk
        """
        if self.first_index is None:
            return True
        return last_index - self.first_index < self.size_limit
#endregion


class MdChunker_Old:
    def __init__(self, txt: str, path: str,
                 chunk_size_limit: int = 2000):
        self.original_txt = txt
        self.path = path

        self.start_offsets: List[int] = [0]

        self.chunk_size_limit: int = chunk_size_limit
        self.chunks: List[MinimalSource] = []

    def parse(self) -> List[str]:
        self.calculate_file_start_offsets()

    def calculate_file_start_offsets(self) -> None:
        """
        Recorre todo el archivo y calcula la pos del primer caracter por linea
        """
        lines = self.original_txt.splitlines()
        for line in lines:
            self.start_offsets.append(self.start_offsets[-1] + len(line) + 1)


class MdChunker(Chunker):
    def __init__(self, txt, path,
                 chunk_size_limit=2000):
        super().__init__(txt, path, chunk_size_limit)

    def chunk(self) -> List[MinimalSource]:
        self.start_offsets = self.calculate_file_start_offsets()
        self.chunks = [...]
        return self.chunks

    def parse(self):
        """
        Divide el texto en encabezados y asigna los hijos de mayor a menor nivel
        Tambien añade bloques de código al texto
        """
        stack: List[MdNode] = []
        in_code_block: bool = False # Cambia si la linea empieza por ```

        for line, i in enumerate(self.original_txt.splitlines()):

            # Si la linea es de inicio bloque código, cambia la variable hasta que se encuentre otra
            if self.is_code_block(line):
                in_code_block = not in_code_block

            # Si se está en un bloque de codigo se añade la linea directamente
            if in_code_block:
                stack[-1].add_line(line)

            else:
                # Se Comprueba si la linea es un encabezado
                match_header = self.is_header(line)
                if match_header:
                    body = self.add_node(i + 1, match_header)
                    stack.append[body]
                else:
                    if len()
                    stack[-1].add_line(line)

    def add_node(self, line_n: int, match_header: Match[str]) -> 'MdNode':
        return MdNode(lvl=match_header.group(1),
                      header=match_header.group(2),
                      start=self.start_offsets[line_n + 1])

    def is_header(self, line: str) -> Optional[Match[str]]:
        header_pattern = compile(r'^(#{1,6})\s+(.*)')
        return header_pattern.match(line)

    def is_code_block(self, line: str) -> bool:
        code_pattern = compile(r'^\s*```')
        if code_pattern:
            return True
        return False


class MdNode:
    def __init__(self, lvl: int, header: str, start: int):
        self.header_pattern = compile(r'^(#{1,6})\s+(.*)')
        self.lvl: int = lvl
        self.header: str = header

        self.raw_section: str
        self.start: int = start
        self.last: int

        self.body_lines: List[str] = []

        self.childrens: List[MdNode] = []

    def parse(self, txt: str) -> List['MdNode']:
        self.raw_section = txt

        lines = txt.split("\n")
        header_info = self.get_header(lines[0])
        if header_info is None:
            raise ValueError("Error parsing md file")
        self.lvl, self.header = header_info

    def add_line(self, line: str) -> None:
        self.body_lines.append(line)

    def get_header(self, line: str) -> Optional[Tuple[int, str]]:
        match = self.header_pattern.match(line)
        if match:
            return (len(match.group(1)), match.group(2))
        return None



