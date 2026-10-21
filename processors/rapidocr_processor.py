import re
import unicodedata
from pathlib import Path

import cv2
from rapidocr import RapidOCR

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
UPSCALE = 3  # small text OCRs much better when enlarged
# px border added after upscaling; text touching the crop edge often goes undetected
NAME_PADDING = 15
ID_PADDING = 10
# RapidOCR's text detector resizes every image before searching it; its default ("min", 736)
# enlarges the short side to 736 px, turning a 954x150 name banner into ~4700x736 and taking
# ~1 s. Capping the long side reads names 5x faster and more accurately, but the tiny id line
# reads best with the default.
NAME_DET_LIMIT = {"Det.limit_type": "max", "Det.limit_side_len": 960}
ID_DET_LIMIT = {}


class RapidOCRProcessor:
    def __init__(self, upscale=UPSCALE, name_padding=NAME_PADDING, id_padding=ID_PADDING, threads=-1):
        # threads caps the CPU cores each read uses (-1 = all), leaving room for other work
        self.upscale = upscale
        self.name_padding = name_padding
        self.id_padding = id_padding
        self.name_engine = self.__engine(NAME_DET_LIMIT, threads)
        self.id_engine = self.__engine(ID_DET_LIMIT, threads)

    def __engine(self, det_limit, threads):
        return RapidOCR(
            params={
                "Det.model_path": str(MODELS_DIR / "det.onnx"),
                "Cls.model_path": str(MODELS_DIR / "cls.onnx"),
                "Rec.model_path": str(MODELS_DIR / "rec.onnx"),
                "EngineConfig.onnxruntime.intra_op_num_threads": threads,
                **det_limit,
            }
        )

    def extract_name(self, image_array):
        raw = self.__read(self.name_engine, image_array, self.name_padding)
        return raw, self.__clean_text(raw)

    def extract_id(self, image_array):
        # CardProcessor parses the raw id text itself, so there is no cleaning here
        return self.__read(self.id_engine, image_array, self.id_padding)

    def __read(self, engine, image_array, padding):
        if self.upscale != 1:
            image_array = cv2.resize(image_array, None, fx=self.upscale, fy=self.upscale,
                                     interpolation=cv2.INTER_CUBIC)
        if padding:
            image_array = cv2.copyMakeBorder(image_array, padding, padding, padding, padding,
                                             cv2.BORDER_REPLICATE)
        result = engine(image_array)
        return " ".join(result.txts).strip() if result.txts else ""

    def __clean_text(self, raw: str) -> str:
        # Match the database's simple_name: "Mr. Smee 3" -> "mr smee", "Pongo OL' RASCAL" -> "pongo ol' rascal"
        if not raw:
            return ""

        # Drop the cost/strength/willpower digits that share the name banner
        words = [word for word in raw.split() if not word.isdigit()]
        text = " ".join(words).lower().replace("’", "'").replace("‘", "'")
        # Strip accents ("Félix" -> "felix"), then keep only what simple_name keeps
        text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
        cleaned = re.sub(r"[^a-z0-9 '&*\-]+", "", text)

        return " ".join(cleaned.split())
