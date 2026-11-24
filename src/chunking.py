import ast
import re

from tqdm import tqdm
from pathlib import Path
from abc import ABC, abstractmethod
from typing import List, Dict, Tuple, Optional, Generic, TypeVar, Sequence

from src.data_models import MinimalSource, Chunk
from src.errors import RagError


T = TypeVar("T")
ChunkWithSource = Tuple[str, MinimalSource]


def make_chunks(paths: Sequence[Path | str],
                max_chunk_size: int) -> Dict[str, List[Chunk]]:
    """
    Read corpus files and split them into chunks.

    Each file is read as UTF-8 text and processed with ``PyChunker``
    for Python files or ``MdChunker`` for any other extension. Empty
    files are skipped.

    Args:
        paths: Paths to the corpus files to process.
        max_chunk_size: Maximum size of each chunk in characters.

    Returns:
        A list of ``Chunk`` objects generated from all input files.

    Raises:
        RagError: If a Python file cannot be parsed because of a
            syntax error.
    """
    file_chunks: Dict[str, List[Chunk]] = {}
    chunker: Optional[PyChunker | MdChunker] = None

    nb_chunks = 0
    if len(paths) == 0:
        return {}
    for path in tqdm(paths, desc="Chunking"):
        if isinstance(path, Path):
            file_path = path.as_posix()
            suffix = path.suffix
        else:
            file_path = path
            suffix = Path(path).suffix
        with open(file_path, "r", encoding="utf-8") as f:

            txt = f.read()
            if len(txt.strip()) == 0:
                file_chunks[file_path] = []
                continue

            if suffix == ".py":
                chunker = PyChunker(txt, path=file_path,
                                    max_chunk_size=max_chunk_size)
            else:
                chunker = MdChunker(txt, path=file_path,
                                    max_chunk_size=max_chunk_size)
            try:
                chunker.chunk()
            except SyntaxError as e:
                raise RagError(f"{e.args[0]}: "
                               f"{path} (line: {e.args[1][1]})")
            nb_chunks += len(chunker.chunks)
            file_chunks[file_path] = chunker.chunks
    print(f"Generated {nb_chunks} new chunks")
    return file_chunks


class Chunker(ABC, Generic[T]):
    """
    Abstract base class for splitting a text into chunks.

    Subclasses define how to parse the text into units, how to find
    the character offsets of each unit, and how to derive the header
    context used to label chunks.

    Attributes:
        chunks: Chunks generated so far.
        original_txt: Full text being split.
        path: Path of the source file.
        max_chunk_size: Maximum size of each chunk in characters.
        start_offsets: Character offset of the start of each line.
        lines: Lines of the original text.
    """

    def __init__(self, txt: str, path: str,
                 max_chunk_size: int):
        """
        Initialize the chunker.

        Args:
            txt: Full text to split into chunks.
            path: Path of the file the text was read from.
            max_chunk_size: Maximum size of each chunk in characters.
        """
        self.chunks: List[Chunk] = []
        self.original_txt: str = txt
        self.path: str = path
        self.max_chunk_size: int = max_chunk_size
        self.start_offsets: List[int] = [0]
        self.lines: List[str] = []

    def calculate_file_start_offsets(self) -> List[int]:
        """
        Compute the character offset where each line starts.

        The result contains one more entry than there are lines, so
        the final entry marks the end of the last line.

        Returns:
            A list where item ``i`` is the character offset of the
            start of line ``i``.
        """
        offsets: List[int] = [0]

        self.lines = self.original_txt.split("\n")
        for line in self.lines:
            offsets.append(offsets[-1] + (len(line) + 1))
        self.start_offsets = offsets
        return self.start_offsets

    def chunk(self) -> List[Chunk]:
        """
        Parse the text and generate its chunks.

        Returns:
            The list of chunks stored in ``self.chunks``.
        """
        self.start_offsets = self.calculate_file_start_offsets()
        tree = self.parse()
        self.chunking(tree, [])
        return self.chunks

    @abstractmethod
    def parse(self) -> List[T]:
        """
        Parse the text into the top-level units to be chunked.

        Returns:
            The list of top-level units of type ``T``.
        """
        ...

    def chunking(self, tree: List[T], context: List[str]) -> None:
        """
        Split a list of units into chunks recursively.

        Units are accumulated in a ``ChunkBuilder`` until the size
        limit is reached. Units that are too large are split by
        length or, when they have children, processed recursively
        with an extended header context.

        Args:
            tree: Units to split at the current level.
            context: Header labels inherited from parent units.

        Returns:
            None. Generated chunks are appended to ``self.chunks``.
        """

        builder = ChunkBuilder(self.max_chunk_size)

        for unit in tree:
            if builder.exceeds_limit(self.get_unit_size(unit)):
                if builder.get_size() > 0:
                    self.save_chunk(builder, context)
                builder = ChunkBuilder(self.max_chunk_size)

                childrens: Optional[List[T]] = self.get_children(unit)
                if childrens is not None:

                    header_end = self.get_first_char_index(childrens[0])
                    header_start = self.get_first_char_index(unit)
                    if ((header_end > header_start)
                            and ((header_end -
                                  header_start) <= self.max_chunk_size)):
                        builder.add_unit(header_start, header_end)
                        self.save_chunk(builder, context)
                        builder = ChunkBuilder(self.max_chunk_size)
                    else:
                        self.chunking_by_lenght(header_start, header_end,
                                                context)

                    label: Optional[str] = self.get_context_label(unit)
                    new_context: List[str] = context
                    if label and (not context or label != context[-1]):
                        new_context = context + [label]
                    self.chunking(childrens, new_context)
                else:
                    self.chunking_by_lenght(self.get_first_char_index(unit),
                                            self.get_last_char_index(unit),
                                            context)

            else:
                if not builder.will_fit(self.get_last_char_index(unit)):
                    if builder.get_size() > 0:
                        self.save_chunk(builder, context)
                    builder = ChunkBuilder(self.max_chunk_size)

                builder.add_unit(self.get_first_char_index(unit),
                                 self.get_last_char_index(unit))
        if builder.get_size() > 0:
            self.save_chunk(builder, context)

    def chunking_by_lenght(self,
                           first_index: int,
                           last_index: int,
                           context: List[str]) -> None:
        """
        Split a character range into fixed-size chunks.

        Args:
            first_index: Character offset where the range starts.
            last_index: Character offset where the range ends.
            context: Header labels inherited from parent units.

        Returns:
            None. Generated chunks are appended to ``self.chunks``.
        """
        limit_index = first_index

        while (limit_index < last_index):
            limit_index += self.max_chunk_size
            builder = ChunkBuilder(self.max_chunk_size)
            builder.add_unit(first_index, min(limit_index, last_index))
            self.save_chunk(builder, context)
            first_index = limit_index

    def save_chunk(self, builder: 'ChunkBuilder', context: List[str]) -> None:
        """
        Build a chunk from a builder and append it to the list.

        Args:
            builder: Builder holding the character range of the
                chunk.
            context: Header labels inherited from parent units.

        Returns:
            None. The chunk is appended to ``self.chunks``.

        Raises:
            ValueError: If the builder has no valid character range.
        """
        first_index = builder.first_index
        last_index = builder.last_index
        txt: str = self.original_txt[first_index:last_index]
        chunk = Chunk(text=txt,
                      source=builder.to_minimal_source(self.path),
                      context="> ".join(context))
        self.chunks.append(chunk)

    @abstractmethod
    def get_children(self, unit: T) -> Optional[List[T]]:
        """
        Return the child units of a unit.

        Args:
            unit: Unit whose children are requested.

        Returns:
            The child units, or ``None`` if the unit has no
            children.
        """
        ...

    # region Indexs
    @abstractmethod
    def get_unit_size(self, unit: T) -> int:
        """
        Return the size of a unit in characters.

        Args:
            unit: Unit to measure.

        Returns:
            The number of characters covered by ``unit``.
        """
        ...

    @abstractmethod
    def get_first_char_index(self, unit: T) -> int:
        """
        Return the character offset where a unit starts.

        Args:
            unit: Unit to locate.

        Returns:
            The character offset of the first character of ``unit``.
        """
        ...

    @abstractmethod
    def get_last_char_index(self, unit: T) -> int:
        """
        Return the character offset just after a unit.

        Args:
            unit: Unit to locate.

        Returns:
            The character offset just after the last character of
            ``unit``.
        """
        ...
    # endregion

    @abstractmethod
    def get_context_label(self, unit: T) -> Optional[str]:
        """
        Return the header label associated with a unit.

        Args:
            unit: Unit to inspect.

        Returns:
            The header label for ``unit``, or ``None`` if it has no
            label.
        """
        ...

    def generate_chunk_files(self,
                             chunks: List[MinimalSource],
                             file_name: str) -> None:
        """
        Write each chunk to a separate file for debugging.

        Args:
            chunks: Sources whose text ranges will be written.
            file_name: Prefix used to name the output files.

        Returns:
            None. Files are written under the ``tests`` directory.
        """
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
    """
    Chunker that splits Python source code using its AST.

    Each top-level statement is treated as a unit, and nested
    statements are processed recursively when a statement is too
    large to fit in a single chunk.
    """

    def __init__(self, txt: str, path: str,
                 max_chunk_size: int = 2000):
        """
        Initialize the Python chunker.

        Args:
            txt: Python source code to split.
            path: Path of the source file.
            max_chunk_size: Maximum size of each chunk in characters.
        """
        super().__init__(txt, path, max_chunk_size)

    def parse(self) -> List[ast.stmt]:
        """
        Parse the source code into top-level AST statements.

        Returns:
            The list of top-level statements in the module body.

        Raises:
            SyntaxError: If the source code is not valid Python.
        """
        tree: ast.Module = ast.parse(self.original_txt)
        return tree.body

    def get_children(self, unit: ast.stmt) -> Optional[List[ast.stmt]]:
        """
        Return the statements nested inside a statement.

        Args:
            unit: Statement whose body is requested.

        Returns:
            The statements in ``unit.body``, or ``None`` if the
            statement has no body.
        """
        if hasattr(unit, "body"):
            body: List[ast.stmt] = unit.body
            return body
        return None

    def get_context_label(self, unit: ast.stmt) -> Optional[str]:
        """
        Return the name of a class or function statement.

        Args:
            unit: Statement to inspect.

        Returns:
            The class or function name, or ``None`` for other
            statements.
        """
        if isinstance(unit, (ast.ClassDef,
                             ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            return unit.name
        return None

    # region Indexs
    def get_unit_size(self, unit: ast.stmt) -> int:
        """
        Return the size of a statement in characters.

        Args:
            unit: Statement to measure.

        Returns:
            The number of characters covered by ``unit``.
        """
        return self.get_last_char_index(unit) - self.get_first_char_index(unit)

    def get_first_char_index(self, unit: ast.stmt) -> int:
        """
        Return the character offset where a statement starts.

        Decorators are included, so the offset points to the first
        decorator when present.

        Args:
            unit: Statement to locate.

        Returns:
            The character offset of the first character of ``unit``.
        """
        line = unit.lineno
        col = self._char_col(unit.lineno, unit.col_offset)
        decorators = getattr(unit, "decorator_list", [])
        if decorators:
            first = decorators[0]
            line = first.lineno
            col = self._char_col(first.lineno, first.col_offset) - 1
            # col = first.col_offset - 1
        return self.start_offsets[line - 1] + col

    def get_last_char_index(self, unit: ast.stmt) -> int:
        """
        Return the character offset just after a statement.

        Args:
            unit: Statement to locate.

        Returns:
            The character offset just after the last character of
            ``unit``.

        Raises:
            ValueError: If the statement has no end position.
        """
        if (unit.end_col_offset is None or
                unit.end_lineno is None):
            raise ValueError(f"Unit is not close: {unit}")
        return (self.start_offsets[unit.end_lineno - 1]
                + self._char_col(unit.end_lineno, unit.end_col_offset))
    # endregion

    def _char_col(self, line_no: int, byte_col: int) -> int:
        """
        Convert a UTF-8 byte column to a character column.

        Args:
            line_no: One-based line number.
            byte_col: Column offset in UTF-8 bytes.

        Returns:
            The equivalent column offset in characters.
        """
        line = self.lines[line_no - 1]
        if line.isascii():
            return byte_col
        line_in_bytes = line.encode()
        return len(line_in_bytes[:byte_col].decode())

    def module_info(self, unit: ast.stmt) -> None:
        """
        Print debugging information about a statement.

        Args:
            unit: Statement to describe.

        Returns:
            None. Information is printed to standard output.
        """
        print("===", str(type(unit))[12:-2], "===")
        print("size: ", self.get_unit_size(unit))
        print(f"ln: {unit.lineno},Col {unit.col_offset + 1}")
        print(f"ln: {unit.end_lineno},Col {(unit.end_col_offset or 0) + 1}\n")


class ChunkBuilder():
    """
    Accumulate character ranges while building a single chunk.

    Attributes:
        first_index: Character offset where the chunk starts, or
            ``None`` when no unit has been added.
        last_index: Character offset where the chunk ends, or
            ``None`` when no unit has been added.
        size_limit: Maximum size of the chunk in characters.
    """

    def __init__(self, size_limit: int):
        """
        Initialize the builder.

        Args:
            size_limit: Maximum size of the chunk in characters.
        """

        self.first_index: Optional[int] = None
        self.last_index: Optional[int] = None

        self.size_limit = size_limit

    def add_unit(self, start: int, last: int) -> None:
        """
        Extend the chunk to include a unit.

        Args:
            start: Character offset where the unit starts.
            last: Character offset where the unit ends.

        Returns:
            None.
        """
        if self.first_index is None:
            self.first_index = start
        self.last_index = last

    def get_size(self) -> int:
        """
        Return the current size of the chunk.

        Returns:
            The number of characters accumulated, or 0 if no unit
            has been added.
        """
        if self.first_index is None or self.last_index is None:
            return 0
        return self.last_index - self.first_index

    def to_minimal_source(self, path: str) -> MinimalSource:
        """
        Build a minimal source describing the chunk range.

        Args:
            path: Path of the source file.

        Returns:
            A ``MinimalSource`` with the file path and the chunk
            character range.

        Raises:
            ValueError: If the chunk has no character range.
        """
        if self.first_index is None or self.last_index is None:
            raise ValueError("Error getting indexs of unit")
        return MinimalSource(file_path=path,
                             first_character_index=self.first_index,
                             last_character_index=self.last_index)

# region Limits
    def exceeds_limit(self, unit_size: int) -> bool:
        """
        Check whether a unit is larger than the chunk size limit.

        Args:
            unit_size: Size of the unit in characters.

        Returns:
            ``True`` if ``unit_size`` exceeds ``size_limit``,
            otherwise ``False``.
        """
        return unit_size > self.size_limit

    def will_fit(self, last_index: int) -> bool:
        """
        Check whether a range fits in the remaining chunk space.

        Args:
            last_index: Character offset where the candidate range
                ends.

        Returns:
            ``True`` if the range fits in the chunk, otherwise
            ``False``. An empty builder always fits.
        """
        if self.first_index is None:
            return True
        return last_index - self.first_index < self.size_limit
# endregion


class MdNode():
    """
    Node representing a Markdown header and its content.

    Attributes:
        lvl: Header level, from 1 to 6.
        header: Header text without the leading ``#`` characters.
        start_index: Character offset where the node starts.
        last_index: Character offset where the node ends, or
            ``None`` while the node is still open.
        body_lines: Lines belonging to this node.
        childrens: Child nodes, or ``None`` if none were added.
    """

    def __init__(self, lvl: int, start: int, header: str):
        """
        Initialize a Markdown node.

        Args:
            lvl: Header level, from 1 to 6.
            start: Character offset where the node starts.
            header: Header text without the leading ``#`` characters.
        """
        self.lvl: int = lvl

        self.header = header
        self.start_index: int = start
        self.last_index: Optional[int] = None

        self.body_lines: List[str] = []

        self.childrens: Optional[List[MdNode]] = None

    def __str__(self) -> str:
        """
        Return the header text.

        Returns:
            The node header.
        """
        return self.header

    def add_line(self, line: str) -> None:
        """
        Append a line to the node body.

        Args:
            line: Line of text to append.

        Returns:
            None.
        """
        self.body_lines.append(line)

    def add_children(self, node: 'MdNode') -> None:
        """
        Append a child node.

        Args:
            node: Child node to add.

        Returns:
            None.
        """
        if not self.childrens:
            self.childrens = []
        self.childrens.append(node)


class MdChunker(Chunker[MdNode]):
    """
    Chunker that splits Markdown text by headers.

    Headers are parsed into a tree of ``MdNode`` objects, with code
    blocks excluded from header detection. Sections that are too
    large are split by length.
    """

    def __init__(self, txt: str, path: str,
                 max_chunk_size: int = 2000):
        """
        Initialize the Markdown chunker.

        Args:
            txt: Markdown text to split.
            path: Path of the source file.
            max_chunk_size: Maximum size of each chunk in characters.
        """
        super().__init__(txt, path, max_chunk_size)

        self.header_pattern = re.compile(r'^(#{1,6})\s+(.*)')
        self.code_pattern = re.compile(r'^\s*```')

    def parse(self) -> List[MdNode]:
        """
        Parse the Markdown text into a tree of header nodes.

        Headers are nested according to their level, and fenced code
        blocks are treated as regular text so their ``#`` lines are
        not interpreted as headers.

        Returns:
            A list containing the root node of the header tree.
        """
        stack: List[MdNode] = [MdNode(0, 0, "START")]
        in_code_block: bool = False

        for i, line in enumerate(self.lines):
            if self.is_code_block(line):
                in_code_block = not in_code_block

            elif not in_code_block:
                match_header = self.header_pattern.match(line)
                if match_header:
                    newLvl = len(match_header.group(1))

                    while stack and stack[-1].lvl >= newLvl:
                        self.close_node(stack, self.start_offsets[i])

                    body = self.create_node(i, match_header)
                    stack.append(body)

            stack[-1].add_line(line)

        while len(stack) != 1:
            self.close_node(stack, len(self.original_txt))
        stack[-1].last_index = len(self.original_txt)
        return stack

# region Parse Utils
    def create_node(self, line_n: int, match: re.Match[str]) -> 'MdNode':
        """
        Create a node from a header match.

        Args:
            line_n: Zero-based index of the header line.
            match: Regular expression match for the header.

        Returns:
            A new ``MdNode`` for the header.
        """
        return MdNode(lvl=len(match.group(1)),
                      header=match.group(2),
                      start=self.start_offsets[line_n])

    def close_node(self, stack: List[MdNode], last_index: int) -> None:
        """
        Close the current node and attach it to its parent.

        Args:
            stack: Stack of open nodes; the last item is closed.
            last_index: Character offset where the closed node ends.

        Returns:
            None.
        """
        stack[-1].last_index = last_index
        child_node = stack.pop()

        # if child_node.childrens and child_node.body_lines:
        #     body_node = MdNode(child_node.lvl,
        #                        child_node.start_index,
        #                        child_node.header)
        #     body_node.last_index = child_node.childrens[0].start_index
        #     stack[-1].add_children(body_node)

        stack[-1].add_children(child_node)

    def is_code_block(self, line: str) -> bool:
        """
        Check whether a line starts or ends a fenced code block.

        Args:
            line: Line of Markdown text.

        Returns:
            ``True`` if the line contains a code fence, otherwise
            ``False``.
        """
        if self.code_pattern.match(line):
            return True
        return False
# endregion

    def get_context_label(self, unit: MdNode) -> Optional[str]:
        """
        Return the header of a Markdown node.

        Args:
            unit: Node to inspect.

        Returns:
            The node header.
        """
        return unit.header

    def get_children(self, unit: MdNode) -> Optional[List[MdNode]]:
        """
        Return the child nodes of a Markdown node.

        Args:
            unit: Node whose children are requested.

        Returns:
            The child nodes, or ``None`` if the node has none.
        """
        return unit.childrens

# region Indexs
    def get_unit_size(self, node: MdNode) -> int:
        """
        Return the size of a Markdown node in characters.

        Args:
            node: Node to measure.

        Returns:
            The number of characters covered by ``node``.

        Raises:
            ValueError: If the node has not been closed.
        """
        if node.last_index is None:
            raise ValueError(f"MdNode is not close: {node.header}")
        return node.last_index - node.start_index

    def get_first_char_index(self, node: MdNode) -> int:
        """
        Return the character offset where a node starts.

        Args:
            node: Node to locate.

        Returns:
            The character offset of the first character of ``node``.
        """
        return node.start_index

    def get_last_char_index(self, node: MdNode) -> int:
        """
        Return the character offset just after a node.

        Args:
            node: Node to locate.

        Returns:
            The character offset just after the last character of
            ``node``.

        Raises:
            ValueError: If the node has not been closed.
        """
        if node.last_index is None:
            raise ValueError(f"MdNode is not close: {node.header}")
        return node.last_index
# endregion

    def parse_debug(self, tree: List[MdNode], n: int) -> None:
        """
        Print and dump a Markdown header tree for debugging.

        Args:
            tree: Nodes to inspect.
            n: Recursion depth, used in output file names.

        Returns:
            None. Information is printed and files are written under
            the ``tests`` directory.
        """
        print()
        for i, node in enumerate(tree):
            print(node.header,
                  f"[{len(node.childrens) if node.childrens else 0}]")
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
