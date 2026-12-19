"""Onda 2: lê os PDFs de docs/ e gera os chunks."""

import logging
import re
from pathlib import Path

import pdfplumber
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# O pdfminer avisa sobre fontes sem FontBBox, o que não afeta a extração.
logging.getLogger("pdfminer").setLevel(logging.ERROR)
logger = logging.getLogger(__name__)

FOOTER = re.compile(r"^.*Página \d+ de \d+$", re.MULTILINE)
BLOCK_START = r"CLÁUSULA \d|\d+\.\d+\. |Contratos de \d+ meses|ATENÇÃO:"


def clean_text(text: str) -> str:
    """Remove o rodapé e desfaz as quebras de linha do layout, mantendo as cláusulas."""
    text = FOOTER.sub("", text)
    text = re.sub(r"(?<=\w)-\n(?=\w)", "-", text)
    text = re.sub(rf"\n(?!{BLOCK_START})", " ", text)
    return re.sub(r" {2,}", " ", text).strip()


def table_to_text(rows: list[list[str | None]]) -> str:
    """Repete o cabeçalho em cada linha, para o valor não se separar do seu significado."""
    header, *body = [[clean_text(cell or "") for cell in row] for row in rows]
    return "\n".join(
        " | ".join(f"{name}: {value}" for name, value in zip(header, row)) for row in body
    )


def _text_between(page, top: float, bottom: float) -> str:
    def inside(obj) -> bool:
        return top <= (obj["top"] + obj["bottom"]) / 2 < bottom

    return clean_text(page.filter(inside).extract_text() or "")


def page_text(page) -> str:
    parts, cursor = [], 0
    for table in sorted(page.find_tables(), key=lambda t: t.bbox[1]):
        _, top, _, bottom = table.bbox
        parts += [_text_between(page, cursor, top), table_to_text(table.extract())]
        cursor = bottom
    parts.append(_text_between(page, cursor, page.height))
    return "\n".join(part for part in parts if part)


def load_pdf(path: Path) -> list[Document]:
    """Um Document por página."""
    with pdfplumber.open(path) as pdf:
        return [
            Document(page_content=page_text(page), metadata={"fonte": path.name, "pagina": number})
            for number, page in enumerate(pdf.pages, start=1)
        ]


def load_documents(docs_dir: Path) -> tuple[list[Document], list[str]]:
    """Devolve as páginas lidas e os nomes dos PDFs que não puderam ser lidos."""
    pages, unreadable = [], []
    for path in sorted(docs_dir.glob("*.pdf")):
        try:
            pages += load_pdf(path)
        except Exception:
            # Um PDF corrompido pode falhar de muitas formas e não deve derrubar os demais.
            logger.exception("Falha ao ler %s", path.name)
            unreadable.append(path.name)
    return pages, unreadable


def split_documents(pages: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    # Corta só entre palavras. Com separadores de parágrafo ou frase, o LangChain
    # descarta o overlap sempre que a última frase é maior que ele.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=[r"(?<=\s)", ""],
        is_separator_regex=True,
    )
    chunks = splitter.split_documents(pages)
    for number, chunk in enumerate(chunks, start=1):
        chunk.metadata["chunk"] = number
    return chunks
