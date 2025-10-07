import logging
import os
import tempfile
import warnings
from abc import ABC, abstractmethod
from typing import Optional, List

# Suppress LangChain deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

logger = logging.getLogger(__name__)

try:
    from langchain_community.document_loaders import (
        PyPDFLoader, Docx2txtLoader, TextLoader,
        UnstructuredFileLoader, UnstructuredEPubLoader,
        JSONLoader, BSHTMLLoader
    )
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    print("⚠️ LangChain not available, using fallback loaders")

try:
    import pypandoc
    PYPANDOC_AVAILABLE = True
except ImportError:
    PYPANDOC_AVAILABLE = False
    logger.debug("pypandoc not available; advanced converters disabled")

try:
    from pdf2image import convert_from_path
    PDF2IMAGE_AVAILABLE = True
except ImportError:
    PDF2IMAGE_AVAILABLE = False
    logger.debug("pdf2image not available; OCR fallback disabled")

try:
    import pytesseract
    PYTESSERACT_AVAILABLE = True
except ImportError:
    PYTESSERACT_AVAILABLE = False
    logger.debug("pytesseract not available; OCR fallback disabled")


class BaseFileHandler(ABC):
    """Base class for file handlers"""
    
    @abstractmethod
    def extract_text(self, filepath: str) -> str:
        pass
    
    @staticmethod
    def safe_read(filepath: str) -> str:
        """Safely read file with encoding handling"""
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            with open(filepath, 'r', encoding='utf-8-sig') as f:
                return f.read()
        except Exception as e:
            raise ValueError(f"Failed to read file {filepath}: {str(e)}")

class LangChainFileHandler(BaseFileHandler):
    """Enhanced file handler using LangChain loaders"""
    
    def __init__(self):
        if not LANGCHAIN_AVAILABLE:
            raise ImportError("LangChain is required for this handler")
        self.pandoc_handler = PandocFileHandler() if PYPANDOC_AVAILABLE else None
        if PDF2IMAGE_AVAILABLE and PYTESSERACT_AVAILABLE:
            try:
                self.ocr_handler = PDFOCRHandler()
            except Exception as ocr_error:
                logger.debug("Failed to initialize PDF OCR handler: %s", ocr_error)
                self.ocr_handler = None
        else:
            self.ocr_handler = None
    
    def extract_text(self, filepath: str) -> str:
        """Extract text using LangChain loaders with error handling"""
        try:
            loader = self._get_loader(filepath)
            documents = loader.load()
            
            if not documents:
                raise ValueError("LangChain loader returned no documents")
            
            # Combine all document pages/sections
            text_content = "\n\n".join([doc.page_content for doc in documents])
            cleaned_text = self._clean_text(text_content)
            
            # If the cleaned text is unexpectedly short, attempt OCR for PDFs
            if cleaned_text and len(cleaned_text) >= 30:
                return cleaned_text
            
            file_ext = os.path.splitext(filepath)[1].lower()
            if file_ext == '.pdf' and self.ocr_handler:
                logger.info("🔍 LangChain output too small for %s, switching to OCR", filepath)
                return self.ocr_handler.extract_text(filepath)
            
            if cleaned_text:
                return cleaned_text
            
            raise ValueError("LangChain returned empty content")
            
        except Exception as e:
            error_message = str(e)
            logger.warning(f"❌ LangChain loader failed for {filepath}: {error_message}")
            
            # Specific recovery for Pandoc-related failures
            if self.pandoc_handler and any(keyword in error_message.lower() for keyword in ["no pandoc", "unsupported file format", "epub", ".doc"]):
                try:
                    logger.info(f"🔄 Falling back to pypandoc conversion for {filepath}")
                    return self.pandoc_handler.extract_text(filepath)
                except Exception as pandoc_error:
                    logger.error(f"❌ pypandoc fallback failed for {filepath}: {pandoc_error}")
            
            file_ext = os.path.splitext(filepath)[1].lower()
            if file_ext == '.pdf' and self.ocr_handler:
                logger.info("🔍 Falling back to OCR extraction for %s", filepath)
                return self.ocr_handler.extract_text(filepath)
            
            # Fallback to basic handler
            return FallbackFileHandler().extract_text(filepath)
    
    def _get_loader(self, filepath: str):
        """Get appropriate LangChain loader for file type"""
        file_ext = os.path.splitext(filepath)[1].lower()
        
        loader_map = {
            '.pdf': PyPDFLoader,
            '.docx': Docx2txtLoader,
            '.doc': Docx2txtLoader,
            '.txt': TextLoader,
            '.json': lambda path: JSONLoader(path, jq_schema='.', text_content=False),
            '.jsonl': lambda path: JSONLoader(path, jq_schema='.', text_content=False),
            '.html': BSHTMLLoader,
            '.htm': BSHTMLLoader,
            '.epub': UnstructuredEPubLoader,
        }
        
        if file_ext in loader_map:
            return loader_map[file_ext](filepath)
        else:
            # Use unstructured loader as fallback
            return UnstructuredFileLoader(filepath)
    
    def _clean_text(self, text: str) -> str:
        """Clean extracted text while preserving Arabic content"""
        # Remove excessive whitespace but preserve Arabic text structure
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            if line and not line.isspace():
                # Preserve Arabic punctuation and diacritics
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)

class FallbackFileHandler(BaseFileHandler):
    """Fallback handler when LangChain is not available"""
    
    def __init__(self):
        self.pandoc_handler = PandocFileHandler() if PYPANDOC_AVAILABLE else None
        if PDF2IMAGE_AVAILABLE and PYTESSERACT_AVAILABLE:
            try:
                self.ocr_handler = PDFOCRHandler()
            except Exception as ocr_error:
                logger.debug("Failed to initialize OCR handler: %s", ocr_error)
                self.ocr_handler = None
        else:
            self.ocr_handler = None
    
    def extract_text(self, filepath: str) -> str:
        """Basic text extraction for common formats"""
        file_ext = os.path.splitext(filepath)[1].lower()
        
        if file_ext in ['.txt', '.json', '.jsonl']:
            return self.safe_read(filepath)
        
        if file_ext == '.pdf':
            # Prefer Pandoc, fallback to OCR if output too small or conversion fails
            if self.pandoc_handler:
                try:
                    text = self.pandoc_handler.extract_text(filepath)
                    if text and len(text) >= 30:
                        return text
                    logger.info("Pandoc output too small for %s; trying OCR", filepath)
                except Exception as pandoc_error:
                    logger.debug("Pandoc conversion failed for %s: %s", filepath, pandoc_error)
            if self.ocr_handler:
                logger.info(f"🔄 Using OCR fallback for {filepath}")
                return self.ocr_handler.extract_text(filepath)
            raise ValueError("PDF processing requires pandoc or OCR support")
        
        if self.pandoc_handler:
            logger.info(f"🔄 Using pypandoc fallback for {filepath}")
            return self.pandoc_handler.extract_text(filepath)
        
        raise ValueError(f"Unsupported file format for fallback: {file_ext}")

class PandocFileHandler(BaseFileHandler):
    """File handler leveraging pypandoc for rich text conversion"""
    
    def __init__(self):
        if not PYPANDOC_AVAILABLE:
            raise ImportError("pypandoc is required for this handler")
    
    def extract_text(self, filepath: str) -> str:
        try:
            # Convert to plain UTF-8 text
            text = pypandoc.convert_file(filepath, 'plain', format=None)
            if not text or not text.strip():
                raise ValueError("pypandoc returned empty content")
            return text.strip()
        except OSError as e:
            raise ValueError(
                f"Pandoc conversion failed for {filepath}: {e}. "
                "Ensure pandoc is installed and accessible."
            )
        except Exception as e:
            raise ValueError(f"Unexpected pandoc error for {filepath}: {e}")

class PDFOCRHandler(BaseFileHandler):
    """Fallback handler using Tesseract OCR for scanned PDFs"""
    
    def __init__(self, dpi: int = 300, languages: str = "ara+eng"):
        if not (PDF2IMAGE_AVAILABLE and PYTESSERACT_AVAILABLE):
            raise ImportError("pdf2image and pytesseract are required for OCR")
        self.dpi = dpi
        self.languages = languages
    
    def extract_text(self, filepath: str) -> str:
        try:
            pages = convert_from_path(filepath, dpi=self.dpi)
        except Exception as e:
            raise ValueError(f"Failed to convert PDF to images for OCR: {e}")
        
        ocr_text_parts: List[str] = []
        for index, page in enumerate(pages):
            try:
                text = pytesseract.image_to_string(page, lang=self.languages)
                text = text.strip()
                if text:
                    ocr_text_parts.append(text)
            except Exception as ocr_error:
                logger.warning("OCR failed on %s page %s: %s", filepath, index + 1, ocr_error)
        
        if not ocr_text_parts:
            raise ValueError("OCR did not produce any text")
        
        return "\n\n".join(ocr_text_parts)

class FileHandlerFactory:
    """Factory to create appropriate file handlers"""
    
    @staticmethod
    def get_handler(filepath: str) -> BaseFileHandler:
        """Get the best available handler for the file"""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")
        
        # Check if LangChain is available and file type is supported
        supported_extensions = ['.pdf', '.docx', '.doc', '.rtf', '.txt', '.json',
                               '.jsonl', '.html', '.htm', '.epub']
        
        file_ext = os.path.splitext(filepath)[1].lower()
        
        if file_ext not in supported_extensions:
            raise ValueError(f"Unsupported file format: {file_ext}")
        
        if LANGCHAIN_AVAILABLE:
            return LangChainFileHandler()
        
        # LangChain unavailable: rely on fallback strategies
        handler = FallbackFileHandler()
        if file_ext in ['.txt', '.json', '.jsonl'] or PYPANDOC_AVAILABLE:
            return handler
        
        raise ValueError(f"LangChain or pypandoc required for {file_ext} files")

# Utility function for quick text extraction
def extract_text_from_file(filepath: str) -> str:
    """Convenience function to extract text from any supported file"""
    handler = FileHandlerFactory.get_handler(filepath)
    return handler.extract_text(filepath)
