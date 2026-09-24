import ast
import re
from tqdm import trange

from abc import ABC, abstractmethod
from typing import List, Tuple, Optional, Generic, TypeVar

from src.data_models import MinimalSource


T = TypeVar("T")  # Tipado Generico de variable
ChunkWithSource = Tuple[str, MinimalSource]


def make_chunks(paths: List[str],
                max_chunk_size) -> List[ChunkWithSource]:

    # Tengo que combrobar que el archivo tiene contenido

    chunks: List[ChunkWithSource] = []

    for i in trange(len(paths), desc="Open files from data/raw and chunking"):
        path = paths[i]
        filename = path.split("/")[-1]
        extension = filename.split(".")[-1]

        with open(path, "r") as f:
            
            txt = f.read()
            if len(txt.strip()) == 0:
                continue

            if extension == "py":
                chunker = PyChunker(txt, path=path,
                                    max_chunk_size=max_chunk_size)
            else:
                chunker = MdChunker(txt, path=path,
                                    max_chunk_size=max_chunk_size)
            chunker.chunk()
            # chunker.generate_chunk_files(chunker.chunks, filename)
            chunks += chunker.chunks
    print(f"Generated {len(chunks)} chunks")
    return chunks


class Chunker(ABC, Generic[T]):
    def __init__(self, txt: str, path: str,
                 max_chunk_size: int):
        self.chunks: List[ChunkWithSource] = []
        self.original_txt: str = txt
        self.path: str = path
        self.max_chunk_size: int = max_chunk_size
        self.start_offsets: List[int] = [0]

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

    def chunk(self) -> List[MinimalSource]:
        self.start_offsets = self.calculate_file_start_offsets()
        tree = self.parse()
        self.chunking(tree)
        return self.chunks

    @abstractmethod
    def parse(self) -> List[T]:
        ...

    def chunking(self, tree: List[T]) -> None:

        builder = ChunkBuilder(self.max_chunk_size)

        for unit in tree:
            if builder.exceeds_limit(self.get_unit_size(unit)): # Si la unidad es más grande que el limite de chunk
                if builder.get_size() > 0:
                    self.save_chunk(builder)
                builder = ChunkBuilder(self.max_chunk_size)

                childrens: Optional[List[T]] = self.get_children(unit)
                if childrens is not None:
                    #recursividad
                    self.chunking(childrens)
                else:
                    #bucle para dividir por el limite de chunk
                    self.chunking_by_lenght(unit)

            else:
                if not builder.will_fit(self.get_last_char_index(unit)): # Si la unidad NO tiene espacio en el chunk
                    if builder.get_size() > 0:
                        self.save_chunk(builder)
                    builder = ChunkBuilder(self.max_chunk_size)

                builder.add_unit(self.get_first_char_index(unit),
                                 self.get_last_char_index(unit))
        if builder.get_size() > 0:
            self.save_chunk(builder)

    def chunking_by_lenght(self, unit: T) -> None:
        last_index = self.get_last_char_index(unit)
        first_index = self.get_first_char_index(unit)
        limit_index = first_index

        while (limit_index < last_index):
            limit_index += self.max_chunk_size
            builder = ChunkBuilder(self.max_chunk_size)
            builder.add_unit(first_index, min(limit_index, last_index))
            self.save_chunk(builder)
            first_index = limit_index

    def save_chunk(self, builder: 'ChunkBuilder') -> None:
        """Crea un MinimalSource"""
        first_index = builder.first_index
        last_index = builder.last_index
        # print(f"Save Chunk[{len(self.chunks)}] ({last_index - first_index}/{self.chunk_size_limit})[{first_index}:{last_index}]")
        txt: str = self.original_txt[first_index:last_index]
        self.chunks.append((txt, builder.to_minimal_source(self.path)))

    @abstractmethod
    def get_children(self, unit: T) -> Optional[List[T]]:
        ...

    # region Indexs
    @abstractmethod
    def get_unit_size(self, unit: T) -> int:
        """Calcula el tamaño de la unidad"""
        ...

    @abstractmethod
    def get_first_char_index(self, unit: T) -> int:
        """
        Devuelve la posicion en el archivo del primer caracter de la unidad
        """
        ...

    @abstractmethod
    def get_last_char_index(self, unit: T) -> int:
        """
        Devuelve la posicion en el archivo del ultimo caracter de la unidad
        """
        ...
    #endregion

    def generate_chunk_files(self, chunks: List[MinimalSource], file_name: str) -> None: # DEBUG
        n_files = 0
        for i, chunk in enumerate(chunks):
            file = f"tests/{file_name}_{i}.txt"
            with open(file, "w") as f:
                txt = self.original_txt[chunk.first_character_index:
                                        chunk.last_character_index]
                f.write(txt)
                n_files += 1
        print(f"generados {n_files} archivos")


class PyChunker(Chunker[ast.stmt]):
    def __init__(self, txt: str, path: str,
                 max_chunk_size: int = 2000):
        super().__init__(txt, path, max_chunk_size)

    def parse(self) -> List[ast.stmt]:
        tree: ast.Module = ast.parse(self.original_txt)
        return tree.body

    def get_children(self, unit: ast.stmt) -> Optional[List[ast.stmt]]:
        if hasattr(unit, "body"):
            body: List[ast.stmt] = unit.body
            return body
        return None

    # region Indexs
    def get_unit_size(self, unit: ast.stmt) -> int:
        """Calcula el tamaño de la unidad"""
        return self.get_last_char_index(unit) - self.get_first_char_index(unit)

    def get_first_char_index(self, unit: ast.stmt) -> int:
        """
        Devuelve la posicion en el archivo del primer caracter de la unidad
        """
        return self.start_offsets[unit.lineno - 1] + unit.col_offset

    def get_last_char_index(self, unit: ast.stmt) -> int:
        """
        Devuelve la posicion en el archivo del ultimo caracter de la unidad
        """
        return self.start_offsets[unit.end_lineno - 1] + unit.end_col_offset
    #endregion

    def module_info(self, unit: ast.stmt) -> None: # DEBUG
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

# region Limits
    def exceeds_limit(self, unit_size: int) -> bool:
        """
        Comprueba si el tamaño de la unidad es mayor que limite de chunk
        """
        # print(f"{unit_size} > {self.size_limit}")
        return unit_size > self.size_limit

    def will_fit(self, last_index: int) -> bool:
        """
        Comprueba si hay hueco para la unidad en el chunk
        """
        if self.first_index is None:
            return True
        return last_index - self.first_index < self.size_limit
# endregion


class MdNode:
    def __init__(self, lvl: int, start: int, header: str):
        self.lvl: int = lvl

        self.header = header
        self.start_index: int = start
        self.last_index: Optional[int] = None

        self.body_lines: List[str] = []

        self.childrens: Optional[List[MdNode]] = None

    def __str__(self) -> str:
        return self.header

    def add_line(self, line: str) -> None:
        self.body_lines.append(line)

    def add_children(self, node: 'MdNode') -> None:
        if not self.childrens:
            self.childrens = []
        self.childrens.append(node)


class MdChunker(Chunker[MdNode]):
    def __init__(self, txt: str, path: str,
                 max_chunk_size: int = 2000):
        super().__init__(txt, path, max_chunk_size)

        self.header_pattern = re.compile(r'^(#{1,6})\s+(.*)')
        self.code_pattern = re.compile(r'^\s*```')

    def parse(self) -> List[MdNode]:
        """
        Divide el texto en encabezados y asigna los hijos de mayor a menor nivel
        Tambien añade bloques de código al texto
        """
        stack: List[MdNode] = [MdNode(0, 0, "START")]
        in_code_block: bool = False  # Cambia si la linea empieza por ```

        for i, line in enumerate(self.original_txt.splitlines()):
            # Si la linea es de inicio bloque código, cambia la variable hasta que se encuentre otra
            if self.is_code_block(line):
                in_code_block = not in_code_block

            # Si se está en un bloque de codigo se añade la linea directamente
            elif not in_code_block:
                # Se Comprueba si la linea es un encabezado
                match_header = self.header_pattern.match(line)
                if match_header:
                    newLvl = len(match_header.group(1))

                    while stack and stack[-1].lvl >= newLvl:  # Sacar los bloques que este al mismo o por encima de nivel
                        self.close_node(stack, self.start_offsets[i])

                    body = self.create_node(i, match_header)
                    stack.append(body)

            stack[-1].add_line(line)

        while len(stack) != 1:
            self.close_node(stack, len(self.original_txt))
        stack[-1].last_index = len(self.original_txt)
        return stack

# region Parse Utils
    def create_node(self, line_n: int, match: re.Match) -> 'MdNode':
        return MdNode(lvl=len(match.group(1)),
                      header=match.group(2),
                      start=self.start_offsets[line_n])

    def close_node(self, stack: List[MdNode], last_index: int) -> None:
        stack[-1].last_index = last_index  # Poner el index del final del texto al apartado que se cierra
        child_node = stack.pop()

        if child_node.childrens and child_node.body_lines:
            body_node = MdNode(child_node.lvl,
                               child_node.start_index,
                               child_node.header)
            body_node.last_index = child_node.childrens[0].start_index
            stack[-1].add_children(body_node)

        stack[-1].add_children(child_node)  # Añades el bloque sacado como hijo del anterior

    def is_code_block(self, line: str) -> bool:
        """Comprueba que sea una linea bloque de codigo"""
        if self.code_pattern.match(line):
            return True
        return False
# endregion

    def get_children(self, unit: MdNode) -> Optional[List[MdNode]]:
        return unit.childrens

# region Indexs
    def get_unit_size(self, node: MdNode) -> int:
        """Calcula el tamaño de la unidad"""
        return node.last_index - node.start_index

    def get_first_char_index(self, node: MdNode) -> int:
        """
        Devuelve la posicion en el archivo del primer caracter de la unidad
        """
        return node.start_index

    def get_last_char_index(self, node: MdNode) -> int:
        """
        Devuelve la posicion en el archivo del ultimo caracter de la unidad
        """
        return node.last_index
# endregion

    def parse_debug(self, tree: List[MdNode], n: int) -> None:
        """Debug Split Based on Headers"""
        print()
        for i, node in enumerate(tree):
            print(node.header, f"[{len(node.childrens) if node.childrens else 0}]")
            txt = ""
            if node.childrens:
                for x in node.childrens:
                    txt += f"; {x}"
                print(" ", txt[1:])
            file = f"tests/{n}_{node.header}_{i}.md"
            with open(file, "w") as f:
                txt = self.original_txt[node.start_index:node.last_index]
                f.write(txt)

            if node.childrens:
                self.parse_debug(node.childrens, n + 1)
