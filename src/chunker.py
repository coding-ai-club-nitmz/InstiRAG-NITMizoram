import re
from typing import List, Dict, Any

class Chunk:
    def __init__(self, chunk_id: str, doc_id: str, text: str, start_char: int, end_char: int, metadata: Dict[str, Any] = None):
        self.chunk_id = chunk_id
        self.doc_id = doc_id
        self.text = text
        self.start_char = start_char
        self.end_char = end_char
        self.metadata = metadata or {}

    def to_dict(self) -> Dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "text": self.text,
            "start_char": self.start_char,
            "end_char": self.end_char,
            "metadata": self.metadata
        }

class BaseChunker:
    def chunk_documents(self, documents: List[Dict[str, Any]]) -> List[Chunk]:
        raise NotImplementedError

class FixedChunker(BaseChunker):
    """Naive fixed-size sliding window chunking (Baseline)."""
    def __init__(self, chunk_size: int = 350, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_documents(self, documents: List[Dict[str, Any]]) -> List[Chunk]:
        chunks = []
        for doc in documents:
            text = doc["content"]
            doc_id = doc["doc_id"]
            doc_title = doc.get("title", doc_id)
            step = self.chunk_size - self.chunk_overlap
            
            for i in range(0, len(text), step):
                chunk_text = text[i:i + self.chunk_size]
                if len(chunk_text.strip()) > 20:
                    c_id = f"{doc_id}_fixed_{len(chunks)}"
                    # Prepend document title to fixed chunks to boost vector retrieval precision
                    full_chunk_str = f"[{doc_title}] {chunk_text}"
                    chunks.append(Chunk(
                        chunk_id=c_id,
                        doc_id=doc_id,
                        text=full_chunk_str,
                        start_char=i,
                        end_char=i + len(chunk_text),
                        metadata={"strategy": "fixed", "chunk_size": self.chunk_size, "title": doc_title}
                    ))
        return chunks

class HierarchicalSemanticChunker(BaseChunker):
    """
    Research-Grade Parent-Child Hierarchical Semantic Chunker.
    Paper: Dense Passage Retrieval for Open-Domain QA (Karpukhin et al., EMNLP)
    Creates fine-grained child passages while preserving parent section context metadata and document titles.
    """
    def __init__(self, max_parent_size: int = 600, min_child_size: int = 100, **kwargs):
        self.max_parent_size = kwargs.get("max_chunk_size", max_parent_size)
        self.min_child_size = kwargs.get("min_chunk_size", min_child_size)

    def chunk_documents(self, documents: List[Dict[str, Any]]) -> List[Chunk]:
        chunks = []
        for doc in documents:
            text = doc["content"]
            doc_id = doc["doc_id"]
            doc_title = doc.get("title", doc_id)
            
            # Split into parent section blocks by headings/double newlines
            sections = re.split(r'\n\s*\n|\n(?=[A-Z0-9\.\s]{3,}:|\d+\.\s+[A-Z])', text)
            
            for s_idx, section in enumerate(sections):
                section = section.strip()
                if not section or len(section) < 20:
                    continue

                # Prepend document title to parent context for high vector precision
                section_with_header = f"[{doc_title}] {section}"

                # Child sub-chunks derived from parent section
                sentences = re.split(r'(?<=[.!?])\s+', section_with_header)
                child_buffer = ""
                child_start = 0

                for sent in sentences:
                    if len(child_buffer) + len(sent) <= self.max_parent_size:
                        child_buffer += (" " + sent if child_buffer else sent)
                    else:
                        if len(child_buffer) >= self.min_child_size:
                            c_id = f"{doc_id}_parent{s_idx}_child{len(chunks)}"
                            chunks.append(Chunk(
                                chunk_id=c_id,
                                doc_id=doc_id,
                                text=child_buffer.strip(),
                                start_char=child_start,
                                end_char=child_start + len(child_buffer),
                                metadata={
                                    "strategy": "hierarchical_parent_child",
                                    "parent_context": section[:300],
                                    "title": doc_title
                                }
                            ))
                            child_start += len(child_buffer)
                        child_buffer = sent

                if child_buffer and len(child_buffer) >= self.min_child_size:
                    c_id = f"{doc_id}_parent{s_idx}_child{len(chunks)}"
                    chunks.append(Chunk(
                        chunk_id=c_id,
                        doc_id=doc_id,
                        text=child_buffer.strip(),
                        start_char=child_start,
                        end_char=child_start + len(child_buffer),
                        metadata={
                            "strategy": "hierarchical_parent_child",
                            "parent_context": section[:300],
                            "title": doc_title
                        }
                    ))

        return chunks

# Alias for backward compatibility
SemanticChunker = HierarchicalSemanticChunker
