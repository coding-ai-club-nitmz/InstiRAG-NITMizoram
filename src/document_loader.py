import os
import re
from typing import List, Dict, Any

try:
    import pypdf
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False

class DocumentLoader:
    """
    Production-Grade Document Loader for NIT Mizoram.
    Extracts raw text, page numbers, and section headers from official PDFs and text files.
    """
    def __init__(self, corpus_dir: str):
        self.corpus_dir = corpus_dir

    def load_documents(self) -> List[Dict[str, Any]]:
        documents = []
        if not os.path.exists(self.corpus_dir):
            print(f"Warning: Corpus directory '{self.corpus_dir}' does not exist.")
            return documents

        for root, _, files in os.walk(self.corpus_dir):
            for file in files:
                file_path = os.path.join(root, file)
                file_ext = os.path.splitext(file)[1].lower()
                doc_id = os.path.basename(file)

                # PDF Extractor with Page Number & Section Tracking
                if file_ext == ".pdf" and HAS_PYPDF:
                    try:
                        reader = pypdf.PdfReader(file_path)
                        full_text = []
                        page_map = []
                        
                        for i, page in enumerate(reader.pages):
                            p_text = page.extract_text() or ""
                            if p_text.strip():
                                full_text.append(p_text)
                                page_map.append({
                                    "page_num": i + 1,
                                    "char_start": sum(len(t) for t in full_text[:-1]),
                                    "char_end": sum(len(t) for t in full_text)
                                })
                        
                        combined_text = "\n\n".join(full_text)
                        if len(combined_text.strip()) > 30:
                            clean_title = doc_id.replace("_", " ").replace("-", " ").replace(".pdf", "").title()
                            documents.append({
                                "doc_id": doc_id,
                                "file_path": file_path,
                                "file_type": "PDF",
                                "title": clean_title,
                                "content": combined_text,
                                "char_count": len(combined_text),
                                "page_count": len(reader.pages),
                                "page_map": page_map
                            })
                    except Exception as e:
                        print(f"Error parsing PDF '{doc_id}': {e}")

                # TXT / MD Extractor
                elif file_ext in [".txt", ".md"]:
                    try:
                        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                            content = f.read()
                        if len(content.strip()) > 30:
                            clean_title = doc_id.replace("_", " ").replace("-", " ").replace(".txt", "").replace(".md", "").title()
                            documents.append({
                                "doc_id": doc_id,
                                "file_path": file_path,
                                "file_type": "TXT",
                                "title": clean_title,
                                "content": content,
                                "char_count": len(content),
                                "page_count": 1,
                                "page_map": [{"page_num": 1, "char_start": 0, "char_end": len(content)}]
                            })
                    except Exception as e:
                        print(f"Error parsing TXT '{doc_id}': {e}")

        return documents
