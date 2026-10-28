"""Offline EasyOCR wrapper for English and Hindi documents."""

from __future__ import annotations

from typing import Any


class DocumentOCR:
    """EasyOCR reader configured not to download model assets at inference."""

    def __init__(
        self,
        languages: list[str] | None = None,
        model_storage_directory: str | None = None,
        gpu: bool | str = False,
    ) -> None:
        self.languages = languages or ["en", "hi"]
        self.model_storage_directory = model_storage_directory
        self.gpu = gpu
        self._reader: Any | None = None

    def _ensure_reader(self) -> Any:
        if self._reader is not None:
            return self._reader
        try:
            import easyocr
        except ImportError as exc:
            raise RuntimeError("EasyOCR is required for document OCR.") from exc
        kwargs: dict[str, Any] = {"gpu": self.gpu, "download_enabled": False}
        if self.model_storage_directory:
            kwargs["model_storage_directory"] = self.model_storage_directory
        self._reader = easyocr.Reader(self.languages, **kwargs)
        return self._reader

    def read(self, image: object) -> tuple[str, list[Any]]:
        """Return joined OCR text and raw OCR boxes/confidences."""
        results = self._ensure_reader().readtext(image, detail=1, paragraph=False)
        text = " ".join(str(item[1]) for item in results if len(item) >= 2).strip()
        return text, results
